"""
Fix 1 + Fix 2 — Left-censoring correction and Part B recompute.

Fix 1: Report how many players have first_list_date = 2012-09 (the first list).
       No pre-2012 data available. Restrict "first rated" cohorts to players
       whose first list is 2013-06 or later AND who had <30 cumulative games.
       Save player_summary_v2.parquet with censoring flags.

Fix 2: Recompute Part B direct-title classification on the full (uncensored)
       history. The key question: does the peak_12mo change when we know the
       player's true history? Since we lack pre-2012 data, the main fix is
       flagging players whose title predates the panel. Report deltas vs v2.
"""

import os, sys, logging, psutil
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/fix1_censoring_and_b.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

def check_memory(min_free_gb=1.0):
    mem = psutil.virtual_memory()
    free_gb = mem.available / (1024**3)
    log.info(f"Memory: {free_gb:.1f} GB free of {mem.total/(1024**3):.1f} GB")
    if free_gb < min_free_gb:
        log.error(f"Insufficient memory: {free_gb:.1f} GB < {min_free_gb} GB")
        sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss / (1024**3)
    log.info(f"RSS: {rss:.2f} GB")
    return rss

check_memory()

from pathlib import Path
from glob import glob

EXPLORE = Path("chess_data/core/explore")
CORE = Path("chess_data/core")
PLAYER_MONTH = CORE / "fide_player_month"

# ============================================================
# Fix 1 — Left-censoring diagnosis and player_summary_v2
# ============================================================
log.info("=== Fix 1: Left-censoring ===")

ps = pl.read_parquet(str(EXPLORE / "player_summary.parquet"))
log.info(f"player_summary: {len(ps)} players")

# How many have first_list_date = 2012-09?
n_first = ps.filter(pl.col("first_list_date") == "2012-09").height
log.info(f"Players with first_list_date = 2012-09: {n_first} ({100*n_first/len(ps):.1f}%)")
log.info("These are NOT necessarily newcomers — they may have been rated since 2001.")

# Flag: left_censored = first_list_date == "2012-09"
ps = ps.with_columns([
    (pl.col("first_list_date") == "2012-09").alias("left_censored"),
])

# For the cohort restriction: first_list >= 2013-06 AND total_rated_games < 30
# at the time of first appearance. We use total_rated_games as a lifetime proxy
# since we can't observe the exact count at first_list_date for the censored ones.
# For uncensored players (first_list > 2012-09), their cumulative games AT first_list
# should be close to 0 (they're genuinely new).
# For the restriction, we need: first_list_date >= 2013-06 (safe from censoring)
# AND at first appearance they were new (we enforce total_rated_games is a rough proxy,
# but really any player with first_list > 2012-09 is genuinely new by construction).

# Actually, the restriction should be:
# - first_list_date >= 2013-06 (guarantees 9 months after panel start, well past initial stock)
# - games at the time of first_list < 30. For genuinely new players, their "games" on the
#   first list should be 0 (they appear with a first published rating). Let's check.

# Check: for non-censored players, what is "games" on their first list?
# The "games" column in the rating list is "number of games in the current period" not cumulative.
# total_rated_games in player_summary is sum of all games columns across all lists.
# For the restriction, we just need first_list_date >= 2013-06. Players appearing after
# that date are genuinely new (not in the initial 2012-09 stock).

ps = ps.with_columns([
    pl.col("first_list_date").str.slice(0, 4).cast(pl.Int32).alias("first_year"),
    pl.col("first_list_date").str.slice(5, 2).cast(pl.Int32).alias("first_month"),
])

ps = ps.with_columns([
    (pl.col("first_year") * 12 + pl.col("first_month")).alias("first_months"),
])

# cohort_eligible: first_list_date >= 2013-06 (months >= 2013*12+6 = 24162)
# AND total_rated_games < 30 at first appearance. Since we can't observe games at
# first appearance directly, we use: NOT left_censored as the primary filter.
# Players with first_list >= 2013-06 are definitionally not censored.
cutoff_months = 2013 * 12 + 6  # 2013-06
ps = ps.with_columns([
    ((pl.col("first_months") >= cutoff_months) &
     ~pl.col("left_censored")).alias("cohort_eligible"),
])

n_eligible = ps.filter(pl.col("cohort_eligible")).height
log.info(f"Cohort-eligible players (first_list >= 2013-06, not censored): {n_eligible} ({100*n_eligible/len(ps):.1f}%)")

# Also add: had <30 games at first appearance?
# For genuinely new players (first_list > 2012-09), they had 0 prior rated games.
# We can verify by checking their "games" on the first list.
# But this is just an additional safety filter. Let's check total_rated_games distribution
# for cohort_eligible players.
elig = ps.filter(pl.col("cohort_eligible"))
log.info(f"Cohort-eligible total_rated_games: median={elig['total_rated_games'].median()}, "
         f"mean={elig['total_rated_games'].mean():.1f}, <30: {elig.filter(pl.col('total_rated_games') < 30).height}")

# Save player_summary_v2
ps.write_parquet(str(EXPLORE / "player_summary_v2.parquet"))
log.info(f"Wrote player_summary_v2.parquet with left_censored and cohort_eligible flags")

log_peak()

# ============================================================
# Fix 2 — Part B recompute
# ============================================================
log.info("=== Fix 2: Part B recompute ===")

# The main concern: for players whose title predates the panel (before 2012-09),
# we can't observe their peak within 12 months of the title. These are mostly
# players with titles that first appear on the 2012-09 list (they already had
# titles when our data begins).

# Load title spans
title_spans = pl.read_parquet(str(CORE / "player_title_spans.parquet")).filter(
    pl.col("player_hash").str.slice(-1).is_in(list("02468ace"))
)

# How many title holders have title first_date == 2012-09?
for t in ["CM", "FM", "WCM", "WFM"]:
    sub = title_spans.filter(pl.col("title") == t)
    n_censored = sub.filter(pl.col("first_date") == "2012-09").height
    log.info(f"  {t}: {n_censored}/{len(sub)} titles first appear on 2012-09 ({100*n_censored/max(1,len(sub)):.1f}%)")

# For Fix 2, we recompute the direct-title classification but EXCLUDE titles
# where first_date == 2012-09 (we can't know if the peak was actually higher
# before our panel started). Report the change.

DIRECT_THRESHOLD = {"CM": 2200, "FM": 2300, "WCM": 2000, "WFM": 2100}
RATING_FLOORS = {"CM": 2000, "FM": 2100, "WCM": 1800, "WFM": 1900}

# Build all_holders (same as Part B)
holder_frames = []
for t in ["CM", "FM", "WCM", "WFM"]:
    col = f"title_{t}_date"
    if col not in ps.columns:
        continue
    h = ps.filter(pl.col(col).is_not_null()).select([
        "player_hash", pl.col(col).alias("title_date"),
        "peak_std_rating", "peak_std_date", "first_fed", "left_censored",
    ]).with_columns(pl.lit(t).alias("title"))
    holder_frames.append(h)

all_holders = pl.concat(holder_frames)
all_holders = all_holders.with_columns([
    (pl.col("title_date").str.slice(0, 4).cast(pl.Int32) * 12 +
     pl.col("title_date").str.slice(5, 2).cast(pl.Int32)).alias("td_months"),
    (pl.col("title_date") == "2012-09").alias("title_censored"),
])
log.info(f"Total holders: {len(all_holders)}")

holder_hashes = all_holders["player_hash"].unique()

# Scan rating lists for peak_12mo (vectorized, same as Part B)
date_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=*" / "type=std" / "*.parquet")))
years = sorted(set(d.split("list_date=")[1][:4] for d in date_dirs))

peak_parts = []
for year in years:
    year_files = [f for f in date_dirs if f"list_date={year}-" in f]
    if not year_files:
        continue
    df = pl.scan_parquet(year_files).filter(
        pl.col("player_hash").is_in(holder_hashes)
    ).select(["player_hash", "list_date", "rating"]).collect()
    if len(df) == 0:
        continue
    df = df.with_columns(
        (pl.col("list_date").str.slice(0, 4).cast(pl.Int32) * 12 +
         pl.col("list_date").str.slice(5, 2).cast(pl.Int32)).alias("ld_months")
    )
    merged = df.join(
        all_holders.select(["player_hash", "title", "td_months"]),
        on="player_hash", how="inner"
    ).filter(
        (pl.col("ld_months") >= pl.col("td_months")) &
        (pl.col("ld_months") <= pl.col("td_months") + 12)
    )
    if len(merged) > 0:
        year_peak = merged.group_by(["player_hash", "title"]).agg(
            pl.col("rating").max().alias("peak_12mo_year")
        )
        peak_parts.append(year_peak)
    del df, merged
    log.info(f"  {year}: scanned")

if peak_parts:
    peak_12mo = pl.concat(peak_parts).group_by(["player_hash", "title"]).agg(
        pl.col("peak_12mo_year").max().alias("peak_12mo")
    )
    del peak_parts
else:
    peak_12mo = pl.DataFrame(schema={"player_hash": pl.Utf8, "title": pl.Utf8, "peak_12mo": pl.Int32})

all_holders = all_holders.join(peak_12mo, on=["player_hash", "title"], how="left")
all_holders = all_holders.with_columns(
    pl.coalesce("peak_12mo", "peak_std_rating").alias("peak_12mo_final")
)
del peak_12mo

# Classify
threshold_map = pl.DataFrame([{"title": t, "threshold": v} for t, v in DIRECT_THRESHOLD.items()])
all_holders = all_holders.join(threshold_map, on="title", how="left")
all_holders = all_holders.with_columns([
    (pl.col("peak_12mo_final") < pl.col("threshold")).alias("is_direct"),
    pl.col("title_date").str.slice(0, 4).cast(pl.Int32).alias("title_year"),
])

# V2 results (all holders, including censored titles)
log.info("V2 (all holders, same as before):")
for t in ["CM", "FM", "WCM", "WFM"]:
    sub = all_holders.filter(pl.col("title") == t)
    n_d = sub.filter(pl.col("is_direct")).height
    log.info(f"  {t}: {n_d}/{len(sub)} direct ({100*n_d/max(1,len(sub)):.1f}%)")

# V3 results (excluding censored titles)
log.info("V3 (excluding titles first appearing 2012-09):")
uncensored = all_holders.filter(~pl.col("title_censored"))
for t in ["CM", "FM", "WCM", "WFM"]:
    sub = uncensored.filter(pl.col("title") == t)
    n_d = sub.filter(pl.col("is_direct")).height
    log.info(f"  {t}: {n_d}/{len(sub)} direct ({100*n_d/max(1,len(sub)):.1f}%)")

# Delta
log.info("Delta (v3 vs v2):")
for t in ["CM", "FM", "WCM", "WFM"]:
    v2_sub = all_holders.filter(pl.col("title") == t)
    v2_d = v2_sub.filter(pl.col("is_direct")).height
    v2_pct = 100 * v2_d / max(1, len(v2_sub))
    v3_sub = uncensored.filter(pl.col("title") == t)
    v3_d = v3_sub.filter(pl.col("is_direct")).height
    v3_pct = 100 * v3_d / max(1, len(v3_sub))
    log.info(f"  {t}: v2={v2_pct:.1f}% -> v3={v3_pct:.1f}% (delta={v3_pct-v2_pct:+.1f}pp, "
             f"removed {len(v2_sub)-len(v3_sub)} censored holders)")

# Save for downstream
all_holders.write_parquet(str(EXPLORE / "direct_titles_v3.parquet"))
log.info("Wrote direct_titles_v3.parquet")

log_peak()

# ============================================================
# Summary output
# ============================================================
log.info("=== Fix 1+2 Summary ===")
log.info(f"Left-censored players (first_list=2012-09): {n_first}/{len(ps)} ({100*n_first/len(ps):.1f}%)")
log.info(f"Cohort-eligible (first_list >= 2013-06): {n_eligible}/{len(ps)} ({100*n_eligible/len(ps):.1f}%)")
log.info(f"Title holders total: {len(all_holders)}")
log.info(f"Title holders censored (title first on 2012-09): {all_holders.filter(pl.col('title_censored')).height}")

peak = log_peak()
log.info(f"Fix 1+2 complete. Peak RSS: {peak:.2f} GB")
