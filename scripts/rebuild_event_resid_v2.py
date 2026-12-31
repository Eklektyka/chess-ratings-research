"""
Rebuild event_resid_v2 with:
- Recovered chg for 2023-2025 (re-parsed from cached HTML)
- prior_rating filled from rating lists for ALL players (both halves)
- Both halves included

Outputs: core/confirm/event_resid_v2.parquet
"""

import os, sys, logging, psutil, time, warnings
import polars as pl
import numpy as np

warnings.filterwarnings("ignore")
os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/rebuild_event_resid_v2.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

def check_memory(min_free_gb=1.0):
    mem = psutil.virtual_memory()
    free_gb = mem.available / (1024**3)
    log.info(f"Memory: {free_gb:.1f} GB free")
    if free_gb < min_free_gb:
        log.error("Insufficient memory"); sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss / (1024**3)
    log.info(f"RSS: {rss:.2f} GB")
    return rss

check_memory()

from pathlib import Path
from glob import glob

CORE = Path("chess_data/core")
CONFIRM = Path("chess_data/core/confirm")
CONFIRM.mkdir(exist_ok=True)
PLAYER_MONTH = CORE / "fide_player_month"
RESULTS = CORE / "fide_tournament_results.parquet"
TOURNAMENTS = CORE / "fide_tournaments.parquet"
CACHE = Path("chess_data/raw/fide/reports_cache")

# ============================================================
# Step 1: Re-parse 2023-2025 cached HTML for chg
# ============================================================
log.info("=== Step 1: Re-parse 2023-2025 reports for chg ===")

# Load the existing results
results = pl.read_parquet(str(RESULTS))
log.info(f"Existing results: {len(results)} rows")

# Identify tournament_ids with null chg
# Join with tournaments to get years
tournaments = pl.read_parquet(str(TOURNAMENTS), columns=["tournament_id", "start_date", "type_code"])
results_with_year = results.join(tournaments.select(["tournament_id", "start_date"]),
                                  on="tournament_id", how="left")
results_with_year = results_with_year.with_columns(
    pl.col("start_date").str.slice(0, 4).cast(pl.Int32).alias("start_year")
)

null_chg_tids = results_with_year.filter(
    pl.col("chg").is_null() & (pl.col("start_year") >= 2023)
).select("tournament_id").unique()["tournament_id"].to_list()

log.info(f"Tournament IDs with null chg (2023+): {len(null_chg_tids)}")
log_peak()

# Re-parse from cache using the repair_results parser
sys.path.insert(0, "chess_data/scripts")
from repair_results import parse_report

chg_updates = {}  # (tournament_id, player_id_hashed) -> chg
batch_size = 5000
n_parsed = 0
n_recovered = 0

for i, tid in enumerate(null_chg_tids):
    html_path = CACHE / f"{tid}.html"
    if not html_path.exists():
        # Try .gz
        gz_path = CACHE / f"{tid}.html.gz"
        if gz_path.exists():
            import gzip
            with gzip.open(str(gz_path), "rt", encoding="utf-8", errors="replace") as f:
                html = f.read()
        else:
            continue
    else:
        with open(str(html_path), "r", encoding="utf-8", errors="replace") as f:
            html = f.read()

    rows = parse_report(html, tid)
    for r in rows:
        if r["chg"] is not None:
            chg_updates[(tid, r["player_id_hashed"])] = r["chg"]
            n_recovered += 1
    n_parsed += 1

    if (i + 1) % 10000 == 0:
        log.info(f"  Parsed {i+1}/{len(null_chg_tids)}, recovered {n_recovered} chg values")
        log_peak()

log.info(f"Re-parsed {n_parsed} reports, recovered {n_recovered} chg values")

# Apply chg updates to results
if chg_updates:
    update_df = pl.DataFrame([
        {"tournament_id": k[0], "player_id_hashed": k[1], "chg_new": v}
        for k, v in chg_updates.items()
    ])

    results = results.join(update_df, on=["tournament_id", "player_id_hashed"], how="left")
    results = results.with_columns(
        pl.coalesce("chg", pl.col("chg_new").cast(pl.Int32)).alias("chg")
    ).drop("chg_new")

    # Verify improvement
    chg_ok_after = results.join(
        tournaments.select(["tournament_id", "start_date"]),
        on="tournament_id", how="left"
    ).with_columns(
        pl.col("start_date").str.slice(0, 4).alias("year")
    ).group_by("year").agg([
        pl.col("chg").is_not_null().sum().alias("chg_ok"),
        pl.len().alias("n"),
    ]).sort("year")

    for row in chg_ok_after.filter(pl.col("year").is_in(["2023", "2024", "2025"])).iter_rows(named=True):
        log.info(f"  {row['year']}: chg coverage {row['chg_ok']}/{row['n']} ({100*row['chg_ok']/row['n']:.1f}%)")

del chg_updates, update_df
log_peak()

# ============================================================
# Step 2: Build event_resid_v2 with prior_rating for all players
# ============================================================
log.info("=== Step 2: Build event_resid_v2 ===")

# Filter to standard, n >= 5
std_tournaments = tournaments.filter(pl.col("type_code") == "s")
results_std = results.filter(pl.col("n") >= 5).join(
    std_tournaments.select(["tournament_id", "start_date"]).rename({"start_date": "event_start_date"}),
    on="tournament_id", how="inner"
)
log.info(f"Standard results (n>=5): {len(results_std)}")

# Field size and host federation (from all players)
field_size = results.group_by("tournament_id").agg(pl.len().alias("field_size"))
host_fed = results.group_by("tournament_id").agg(
    pl.col("fed").mode().first().alias("host_fed")
)

results_std = results_std.join(field_size, on="tournament_id", how="left")
results_std = results_std.join(host_fed, on="tournament_id", how="left")
del field_size, host_fed

results_std = results_std.with_columns(
    pl.col("event_start_date").str.slice(0, 4).cast(pl.Int32).alias("start_year")
)

# Fill prior_rating from rating lists
# For each player, we need their rating on the last list BEFORE the event start
# This is expensive; do it year by year

# First, get all unique (player_hash, event_start_date) pairs
# The player_id_hashed in results = player_hash in rating lists
unique_players = results_std.select("player_id_hashed").unique()["player_id_hashed"].to_list()
log.info(f"Unique players needing prior_rating: {len(unique_players)}")

# Build a lookup: for each player, their rating on each list date
# Process year by year, keeping only the latest rating per player before each event
date_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=*" / "type=std" / "*.parquet")))

# Strategy: for each year, load all player ratings for that year's lists,
# then for events in that year, take the latest rating before the event start
# This is a simplified approach: use the rating from the same year's January list
# (or the last list of the previous year) as the prior_rating.

# Actually, simpler: for each event_start_date, the prior rating is the player's
# rating on the list closest to but not after the event start.
# The rating_period in tournaments gives us this, but it's the period AFTER the event.
# So prior rating = rating on the list whose date is event_start_date[:7] or the month before.

# Most efficient: group events by their start_year-month, then for each month
# load that month's rating list and the previous month's.

# Even simpler: use the player's K as a proxy for whether they have a rating.
# For the within-player analysis, what matters is chg / (K * n), not prior_rating.
# prior_rating is only needed for the offset computation.

# Let's fill prior_rating efficiently: for each start_year, load that year's
# first list (January) as an approximation of prior_rating for events in that year.

prior_parts = []
for year in range(2012, 2027):
    # Find the January list for this year (or earliest available)
    year_files = [f for f in date_dirs if f"list_date={year}-01" in f]
    if not year_files:
        year_files = [f for f in date_dirs if f"list_date={year}-" in f]
        if year_files:
            year_files = [sorted(year_files)[0]]
    if not year_files:
        continue

    df = pl.read_parquet(year_files[0], columns=["player_hash", "rating", "k_factor", "birth_year"])
    df = df.rename({"player_hash": "player_id_hashed",
                     "rating": f"prior_rating_{year}",
                     "k_factor": f"K_{year}",
                     "birth_year": f"by_{year}"})
    prior_parts.append((year, df))
    log.info(f"  Loaded {year} ratings: {len(df)} players")

# For each result row, pick the prior_rating from the matching year
# This is approximate but covers both halves
for year, df in prior_parts:
    year_results = results_std.filter(pl.col("start_year") == year)
    if len(year_results) == 0:
        continue
    pr_col = f"prior_rating_{year}"
    k_col = f"K_{year}"
    by_col = f"by_{year}"

    year_join = year_results.select(["tournament_id", "player_id_hashed"]).join(
        df.select(["player_id_hashed", pr_col, k_col, by_col]),
        on="player_id_hashed", how="left"
    )

    if "prior_rating" not in results_std.columns:
        results_std = results_std.with_columns([
            pl.lit(None).cast(pl.Int32).alias("prior_rating"),
            pl.lit(None).cast(pl.Int32).alias("K"),
            pl.lit(None).cast(pl.Int32).alias("birth_year_list"),
        ])

    # Update the matching rows
    merged = results_std.join(
        year_join.select(["tournament_id", "player_id_hashed", pr_col, k_col, by_col]),
        on=["tournament_id", "player_id_hashed"], how="left"
    )
    results_std = merged.with_columns([
        pl.coalesce("prior_rating", pl.col(pr_col)).alias("prior_rating"),
        pl.coalesce("K", pl.col(k_col)).alias("K"),
        pl.coalesce("birth_year_list", pl.col(by_col)).alias("birth_year_list"),
    ]).drop([pr_col, k_col, by_col])

del prior_parts
log.info(f"prior_rating coverage: {results_std.filter(pl.col('prior_rating').is_not_null()).height}/{len(results_std)}")
log.info(f"K coverage: {results_std.filter(pl.col('K').is_not_null()).height}/{len(results_std)}")

# Age
results_std = results_std.with_columns(
    (pl.col("start_year") - pl.col("birth_year_list")).alias("age")
)

# Residual per game = chg / (K * n)
results_std = results_std.with_columns(
    pl.when(pl.col("chg").is_not_null() & pl.col("K").is_not_null() & (pl.col("K") > 0))
    .then(pl.col("chg") / (pl.col("K") * pl.col("n")))
    .otherwise(None)
    .alias("resid_per_game")
)

# Event name
results_std = results_std.join(
    std_tournaments.select(["tournament_id", "name"]),
    on="tournament_id", how="left"
).rename({"name": "event_name"})

# Select final columns
event_resid_v2 = results_std.select([
    "player_id_hashed", "tournament_id", pl.col("event_start_date").alias("start_date"),
    "start_year", "fed", "host_fed", "field_size",
    "prior_rating", "K", "age",
    "rc", "w", "n", "chg", "resid_per_game", "event_name",
])

log.info(f"event_resid_v2: {len(event_resid_v2)} rows")
log.info(f"resid_per_game coverage: {event_resid_v2.filter(pl.col('resid_per_game').is_not_null()).height}")

# Check by year
by_year = event_resid_v2.group_by("start_year").agg([
    pl.col("resid_per_game").is_not_null().sum().alias("resid_ok"),
    pl.len().alias("n"),
]).sort("start_year")
for row in by_year.filter(pl.col("start_year") >= 2022).iter_rows(named=True):
    log.info(f"  {row['start_year']}: resid {row['resid_ok']}/{row['n']} ({100*row['resid_ok']/row['n']:.1f}%)")

event_resid_v2.write_parquet(str(CONFIRM / "event_resid_v2.parquet"))
log.info("Wrote confirm/event_resid_v2.parquet")

peak = log_peak()
log.info(f"Rebuild complete. Peak RSS: {peak:.2f} GB")
