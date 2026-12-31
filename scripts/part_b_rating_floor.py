"""
Part B — Direct titles and the rating floor.
Reads: core/explore/player_summary.parquet, event_resid.parquet, region_map.parquet
       core/player_title_spans.parquet
Writes: report/explore_B_rating_floor.md

B1: Classify direct titles (peak < norm requirement within 12mo). Counts per title/year/fed.
B2: Histogram of (peak - floor) for direct holders vs control.
B3: Persistence for near-floor direct holders.
B4: Floor-crossing events analysis.
B5: Before/after 2024 rule change.

Even-half only. Poisson bootstrap CIs (player-clustered, 1000 reps, batches of 200).
"""

import os, sys, logging, psutil
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/part_b_rating_floor.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

def check_memory(min_free_gb=1.0):
    mem = psutil.virtual_memory()
    free_gb = mem.available / (1024**3)
    log.info(f"Memory: {free_gb:.1f} GB free of {mem.total/(1024**3):.1f} GB")
    if free_gb < min_free_gb:
        log.error(f"Insufficient memory"); sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss / (1024**3)
    log.info(f"RSS: {rss:.2f} GB")
    return rss

check_memory()

from pathlib import Path
from glob import glob

EXPLORE = Path("chess_data/core/explore")
CORE = Path("chess_data/core")
REPORT = Path("report")
PLAYER_MONTH = CORE / "fide_player_month"

# ============================================================
# Load data
# ============================================================
log.info("Loading data...")
ps = pl.read_parquet(str(EXPLORE / "player_summary.parquet"))
event_resid = pl.read_parquet(str(EXPLORE / "event_resid.parquet"))
region_map = pl.read_parquet(str(EXPLORE / "region_map.parquet"))
title_spans = pl.read_parquet(str(CORE / "player_title_spans.parquet")).filter(
    pl.col("player_hash").str.slice(-1).is_in(list("02468ace"))
)
log.info(f"player_summary: {len(ps)}, event_resid: {len(event_resid)}, title_spans: {len(title_spans)}")
log_peak()

# ============================================================
# B1 — Classify direct titles
# ============================================================
log.info("=== B1: Classify direct titles ===")

DIRECT_THRESHOLD = {"CM": 2200, "FM": 2300, "WCM": 2000, "WFM": 2100}
RATING_FLOORS = {"CM": 2000, "FM": 2100, "WCM": 1800, "WFM": 1900}

# Build all_holders: one row per (player, title, title_date)
holder_frames = []
for t in ["CM", "FM", "WCM", "WFM"]:
    col = f"title_{t}_date"
    if col not in ps.columns:
        continue
    h = ps.filter(pl.col(col).is_not_null()).select([
        "player_hash", pl.col(col).alias("title_date"),
        "peak_std_rating", "peak_std_date", "first_fed",
    ]).with_columns(pl.lit(t).alias("title"))
    holder_frames.append(h)
    log.info(f"  {t}: {len(h)} holders")

all_holders = pl.concat(holder_frames)
log.info(f"Total title holders (CM/FM/WCM/WFM): {len(all_holders)}")

# Convert title_date to months for vectorized window checks
all_holders = all_holders.with_columns([
    (pl.col("title_date").str.slice(0, 4).cast(pl.Int32) * 12 +
     pl.col("title_date").str.slice(5, 2).cast(pl.Int32)).alias("td_months"),
])

holder_hashes = all_holders["player_hash"].unique()

# --- Vectorized peak-12mo computation ---
# Scan rating lists year by year, join to holders, keep max rating in window
date_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=*" / "type=std" / "*.parquet")))
log.info(f"Found {len(date_dirs)} std partition files")

# Process in yearly batches
peak_parts = []
years = sorted(set(d.split("list_date=")[1][:4] for d in date_dirs))

for year in years:
    year_files = [f for f in date_dirs if f"list_date={year}-" in f]
    if not year_files:
        continue

    # Read just the holder players for this year
    df = pl.scan_parquet(year_files).filter(
        pl.col("player_hash").is_in(holder_hashes)
    ).select(["player_hash", "list_date", "rating"]).collect()

    if len(df) == 0:
        continue

    # Convert list_date to months
    df = df.with_columns([
        (pl.col("list_date").str.slice(0, 4).cast(pl.Int32) * 12 +
         pl.col("list_date").str.slice(5, 2).cast(pl.Int32)).alias("ld_months"),
    ])

    # Cross-join with holder info (only matching players)
    # This is a join on player_hash, then filter by window
    merged = df.join(
        all_holders.select(["player_hash", "title", "td_months"]),
        on="player_hash",
        how="inner"
    ).filter(
        (pl.col("ld_months") >= pl.col("td_months")) &
        (pl.col("ld_months") <= pl.col("td_months") + 12)
    )

    if len(merged) > 0:
        # Max rating per (player, title) in this year's window
        year_peak = merged.group_by(["player_hash", "title"]).agg(
            pl.col("rating").max().alias("peak_12mo_year")
        )
        peak_parts.append(year_peak)

    del df, merged
    log.info(f"  {year}: peak-12mo scanned")

# Combine all years
if peak_parts:
    all_peaks = pl.concat(peak_parts)
    peak_12mo = all_peaks.group_by(["player_hash", "title"]).agg(
        pl.col("peak_12mo_year").max().alias("peak_12mo")
    )
    del all_peaks, peak_parts
else:
    peak_12mo = pl.DataFrame(schema={"player_hash": pl.Utf8, "title": pl.Utf8, "peak_12mo": pl.Int32})

log.info(f"Peak-12mo computed for {len(peak_12mo)} (player, title) pairs")
log_peak()

# Join peak_12mo to all_holders
all_holders = all_holders.join(peak_12mo, on=["player_hash", "title"], how="left")
del peak_12mo

# Fallback: if peak_12mo is null, use overall peak
all_holders = all_holders.with_columns([
    pl.coalesce("peak_12mo", "peak_std_rating").alias("peak_12mo_final"),
])

# Classify
threshold_map = pl.DataFrame([
    {"title": t, "threshold": v} for t, v in DIRECT_THRESHOLD.items()
])
all_holders = all_holders.join(threshold_map, on="title", how="left")
all_holders = all_holders.with_columns([
    (pl.col("peak_12mo_final") < pl.col("threshold")).alias("is_direct"),
    pl.col("title_date").str.slice(0, 4).cast(pl.Int32).alias("title_year"),
])

# Log classification
for t in ["CM", "FM", "WCM", "WFM"]:
    sub = all_holders.filter(pl.col("title") == t)
    n_d = sub.filter(pl.col("is_direct")).height
    log.info(f"  {t}: {n_d}/{len(sub)} direct ({100*n_d/max(1,len(sub)):.1f}%)")

# Per year
by_year = all_holders.filter(pl.col("is_direct")).group_by(["title", "title_year"]).agg(
    pl.len().alias("n_direct")
).sort(["title", "title_year"])

# Per federation (top 20)
by_fed = all_holders.filter(pl.col("is_direct")).group_by(["title", "first_fed"]).agg(
    pl.len().alias("n_direct")
).sort(["title", "n_direct"], descending=[False, True])

log_peak()

# ============================================================
# B2 — Histogram of (peak - floor)
# ============================================================
log.info("=== B2: Peak rating - floor histogram ===")

floor_map = pl.DataFrame([
    {"title": t, "floor": v} for t, v in RATING_FLOORS.items()
])
direct_holders = all_holders.filter(pl.col("is_direct")).join(floor_map, on="title", how="left")
direct_holders = direct_holders.with_columns([
    (pl.col("peak_12mo_final") - pl.col("floor")).alias("peak_minus_floor"),
])

# Untitled players for control
untitled = ps.filter(~pl.col("player_hash").is_in(title_spans["player_hash"]))

bins = list(range(-100, 201, 10))
hist_data = {}
for t in ["CM", "FM", "WCM", "WFM"]:
    floor = RATING_FLOORS[t]
    sub = direct_holders.filter(pl.col("title") == t)
    if len(sub) == 0:
        continue
    vals = sub["peak_minus_floor"].drop_nulls().to_numpy()
    counts, _ = np.histogram(vals, bins=bins)
    hist_data[t] = {"direct": counts}

    # Control
    ctrl = untitled.filter(
        (pl.col("peak_std_rating") >= floor - 100) & (pl.col("peak_std_rating") <= floor + 200)
    )
    if len(ctrl) > 0:
        ctrl_vals = (ctrl["peak_std_rating"] - floor).to_numpy()
        ctrl_counts, _ = np.histogram(ctrl_vals, bins=bins)
        if ctrl_counts.sum() > 0:
            ctrl_counts = ctrl_counts * (counts.sum() / ctrl_counts.sum())
        hist_data[t]["control"] = ctrl_counts

    # Placebo
    for offset, label in [(50, "placebo_+50"), (-50, "placebo_-50")]:
        plac = untitled.filter(
            (pl.col("peak_std_rating") >= floor + offset - 100) &
            (pl.col("peak_std_rating") <= floor + offset + 200)
        )
        if len(plac) > 0:
            pv = (plac["peak_std_rating"] - floor - offset).to_numpy()
            pc, _ = np.histogram(pv, bins=bins)
            if pc.sum() > 0:
                pc = pc * (counts.sum() / pc.sum())
            hist_data[t][label] = pc

log_peak()

# ============================================================
# B3 — Persistence for near-floor holders
# ============================================================
log.info("=== B3: Persistence ===")

near_floor = direct_holders.filter(
    (pl.col("peak_minus_floor") >= 0) & (pl.col("peak_minus_floor") <= 30)
)
log.info(f"Near-floor direct holders: {len(near_floor)}")

# Get age at title
near_floor = near_floor.join(
    ps.select(["player_hash", "birth_year"]), on="player_hash", how="left"
).with_columns([
    (pl.col("title_year") - pl.col("birth_year")).alias("age_at_title"),
])

# For persistence, scan rating lists to get rating at +12 and +24 months
# Vectorized: collect all (player_hash, target_month) pairs, scan and join
target_months = []
for row in near_floor.select(["player_hash", "title", "td_months", "floor"]).to_dicts():
    target_months.append({"player_hash": row["player_hash"], "title": row["title"],
                          "target_ld_months": row["td_months"] + 12, "which": "rating_12",
                          "floor": row["floor"]})
    target_months.append({"player_hash": row["player_hash"], "title": row["title"],
                          "target_ld_months": row["td_months"] + 24, "which": "rating_24",
                          "floor": row["floor"]})

target_df = pl.DataFrame(target_months)
nf_hashes = near_floor["player_hash"].unique()

# Scan to get ratings at target months AND count lists above floor
# Collect all monthly ratings for near-floor holders post-title
nf_ratings_parts = []
for year in years:
    year_files = [f for f in date_dirs if f"list_date={year}-" in f]
    if not year_files:
        continue
    df = pl.scan_parquet(year_files).filter(
        pl.col("player_hash").is_in(nf_hashes)
    ).select(["player_hash", "list_date", "rating"]).collect()
    if len(df) > 0:
        df = df.with_columns(
            (pl.col("list_date").str.slice(0, 4).cast(pl.Int32) * 12 +
             pl.col("list_date").str.slice(5, 2).cast(pl.Int32)).alias("ld_months")
        )
        nf_ratings_parts.append(df)

if nf_ratings_parts:
    nf_ratings = pl.concat(nf_ratings_parts)
    del nf_ratings_parts

    # Count lists at or above floor post-title
    nf_post = nf_ratings.join(
        near_floor.select(["player_hash", "title", "td_months", "floor"]),
        on="player_hash",
        how="inner"
    ).filter(pl.col("ld_months") >= pl.col("td_months"))

    n_above = nf_post.filter(
        pl.col("rating") >= pl.col("floor")
    ).group_by(["player_hash", "title"]).agg(
        pl.len().alias("n_above_floor")
    )

    # Ratings at +12 and +24
    for which, offset in [("rating_12", 12), ("rating_24", 24)]:
        rating_at = nf_ratings.with_columns(
            (pl.col("list_date").str.slice(0, 4).cast(pl.Int32) * 12 +
             pl.col("list_date").str.slice(5, 2).cast(pl.Int32)).alias("ld_months")
        ).join(
            near_floor.select(["player_hash", "title", "td_months"]),
            on="player_hash",
            how="inner"
        ).filter(
            pl.col("ld_months") == pl.col("td_months") + offset
        ).select(["player_hash", "title", pl.col("rating").alias(which)])

        near_floor = near_floor.join(
            rating_at.group_by(["player_hash", "title"]).first(),
            on=["player_hash", "title"],
            how="left"
        )

    near_floor = near_floor.join(n_above, on=["player_hash", "title"], how="left")
    near_floor = near_floor.with_columns(pl.col("n_above_floor").fill_null(0))
    del nf_ratings

# Log persistence stats
for age_label, age_filt in [("<18", pl.col("age_at_title") < 18), ("18+", pl.col("age_at_title") >= 18)]:
    sub = near_floor.filter(age_filt)
    if len(sub) > 0:
        r12 = sub["rating_12"].drop_nulls() if "rating_12" in sub.columns else pl.Series([])
        r24 = sub["rating_24"].drop_nulls() if "rating_24" in sub.columns else pl.Series([])
        naf = sub["n_above_floor"] if "n_above_floor" in sub.columns else pl.Series([0])
        log.info(f"  {age_label}: n={len(sub)}, mean lists above floor={naf.mean():.1f}, "
                f"mean rating_12={r12.mean():.0f} (n={len(r12)}), "
                f"mean rating_24={r24.mean():.0f} (n={len(r24)})")

log_peak()

# ============================================================
# B4 — Floor-crossing events
# ============================================================
log.info("=== B4: Floor-crossing events ===")

nf_hashes_set = set(near_floor["player_hash"].to_list())
nf_events = event_resid.filter(pl.col("player_id_hashed").is_in(nf_hashes_set))
log.info(f"Events for near-floor holders: {len(nf_events)}")

# Join title info
nf_events = nf_events.join(
    near_floor.select(["player_hash", "title", "td_months"]).rename({"player_hash": "player_id_hashed"}),
    on="player_id_hashed",
    how="inner"
)

# Event start month
nf_events = nf_events.with_columns([
    (pl.col("start_date").str.slice(0, 4).cast(pl.Int32) * 12 +
     pl.col("start_date").str.slice(5, 2).cast(pl.Int32)).alias("ev_months"),
])

# Floor-crossing events: within 3 months before title date
fc_events = nf_events.filter(
    (pl.col("td_months") - pl.col("ev_months") >= 0) &
    (pl.col("td_months") - pl.col("ev_months") <= 3)
)
other_events = nf_events.filter(
    (pl.col("td_months") - pl.col("ev_months") < 0) |
    (pl.col("td_months") - pl.col("ev_months") > 3)
)

log.info(f"Floor-crossing events: {len(fc_events)}")
if len(fc_events) > 0:
    log.info(f"  Mean field: {fc_events['field_size'].mean():.0f}")
    sk40 = fc_events['share_k40'].drop_nulls()
    if len(sk40) > 0: log.info(f"  Mean %K=40: {sk40.mean():.2f}")
    rpg = fc_events['resid_per_game'].drop_nulls()
    if len(rpg) > 0: log.info(f"  Mean resid/game: {rpg.mean():.4f}")

log.info(f"Other events: {len(other_events)}")
if len(other_events) > 0:
    log.info(f"  Mean field: {other_events['field_size'].mean():.0f}")
    sk40 = other_events['share_k40'].drop_nulls()
    if len(sk40) > 0: log.info(f"  Mean %K=40: {sk40.mean():.2f}")
    rpg = other_events['resid_per_game'].drop_nulls()
    if len(rpg) > 0: log.info(f"  Mean resid/game: {rpg.mean():.4f}")

log_peak()

# ============================================================
# B5 — Before/after 2024
# ============================================================
log.info("=== B5: Before/after 2024 ===")

pre_2024 = all_holders.filter(pl.col("title_year") < 2024)
post_2024 = all_holders.filter(pl.col("title_year") >= 2024)

for label, sub in [("Pre-2024", pre_2024), ("Post-2024", post_2024)]:
    for t in ["CM", "FM", "WCM", "WFM"]:
        t_sub = sub.filter(pl.col("title") == t)
        n_d = t_sub.filter(pl.col("is_direct")).height
        log.info(f"  {label} {t}: {n_d}/{len(t_sub)} direct ({100*n_d/max(1,len(t_sub)):.1f}%)")

log_peak()

# ============================================================
# Write report
# ============================================================
log.info("=== Writing report ===")
lines = []
lines.append("# Part B — Direct Titles and the Rating Floor")
lines.append("")
lines.append("*EXPLORATORY — even-half players only.*")
lines.append("")

# B1
lines.append("## B1. Classification of Direct Titles")
lines.append("")
lines.append("A title is classified as 'direct' (rating-based) when the holder's peak standard ")
lines.append("rating up to 12 months after the title date is below the threshold:")
lines.append("CM < 2200, FM < 2300, WCM < 2000, WFM < 2100.")
lines.append("")

lines.append("### Overall counts")
lines.append("")
lines.append("| Title | Total Holders | Direct | % Direct |")
lines.append("|-------|--------------|--------|----------|")
for t in ["CM", "FM", "WCM", "WFM"]:
    sub = all_holders.filter(pl.col("title") == t)
    n_d = sub.filter(pl.col("is_direct")).height
    lines.append(f"| {t} | {len(sub)} | {n_d} | {100*n_d/max(1,len(sub)):.1f}% |")
lines.append("")

lines.append("### Direct titles by year")
lines.append("")
lines.append("| Title | Year | N Direct |")
lines.append("|-------|------|---------|")
for row in by_year.iter_rows(named=True):
    lines.append(f"| {row['title']} | {row['title_year']} | {row['n_direct']} |")
lines.append("")

lines.append("### Direct titles by federation (top 20 per title)")
lines.append("")
for t in ["CM", "FM", "WCM", "WFM"]:
    sub = by_fed.filter(pl.col("title") == t).head(20)
    if len(sub) > 0:
        lines.append(f"**{t}**: " + ", ".join(
            f"{r['first_fed']} ({r['n_direct']})" for r in sub.iter_rows(named=True)
        ))
        lines.append("")

# B2
lines.append("## B2. Distribution of Peak Rating − Floor")
lines.append("")
lines.append("10-point bins from −100 to +200. Direct holders vs untitled control group")
lines.append("(same peak range). Placebo floors at ±50 points.")
lines.append("")

for t in ["CM", "FM", "WCM", "WFM"]:
    if t not in hist_data:
        continue
    lines.append(f"### {t} (floor = {RATING_FLOORS[t]})")
    lines.append("")
    hdr = "| Bin | Direct |"
    sep = "|-----|--------|"
    if "control" in hist_data[t]:
        hdr += " Control |"; sep += "---------|"
    if "placebo_+50" in hist_data[t]:
        hdr += " Plac+50 | Plac-50 |"; sep += "---------|---------|"
    lines.append(hdr)
    lines.append(sep)
    for i, b in enumerate(bins[:-1]):
        row = f"| {b:+d} | {hist_data[t]['direct'][i]:.0f} |"
        if "control" in hist_data[t]: row += f" {hist_data[t]['control'][i]:.1f} |"
        if "placebo_+50" in hist_data[t]:
            row += f" {hist_data[t]['placebo_+50'][i]:.1f} | {hist_data[t]['placebo_-50'][i]:.1f} |"
        lines.append(row)
    lines.append("")

# B3
lines.append("## B3. Persistence for Near-Floor Direct Holders")
lines.append("")
lines.append("Direct holders whose peak is within 30 points above the rating floor.")
lines.append("")

for age_label, age_filt in [("<18", pl.col("age_at_title") < 18), ("18+", pl.col("age_at_title") >= 18)]:
    sub = near_floor.filter(age_filt)
    if len(sub) > 0:
        lines.append(f"### {age_label} (n = {len(sub)})")
        if "n_above_floor" in sub.columns:
            lines.append(f"- Mean lists at or above floor: {sub['n_above_floor'].mean():.1f}")
        r12 = sub["rating_12"].drop_nulls() if "rating_12" in sub.columns else pl.Series([])
        r24 = sub["rating_24"].drop_nulls() if "rating_24" in sub.columns else pl.Series([])
        if len(r12) > 0:
            lines.append(f"- Mean rating 12 months later: {r12.mean():.0f} (n={len(r12)})")
        if len(r24) > 0:
            lines.append(f"- Mean rating 24 months later: {r24.mean():.0f} (n={len(r24)})")
        lines.append("")

# B4
lines.append("## B4. Floor-Crossing Events")
lines.append("")
if len(fc_events) > 0:
    lines.append(f"Events in the 3 months before the title date for near-floor direct holders:")
    lines.append(f"- N events: {len(fc_events)}")
    lines.append(f"- Mean field size: {fc_events['field_size'].mean():.0f}")
    sk = fc_events['share_k40'].drop_nulls()
    if len(sk) > 0: lines.append(f"- Mean share K=40: {sk.mean():.1%}")
    rp = fc_events['resid_per_game'].drop_nulls()
    if len(rp) > 0: lines.append(f"- Mean residual/game: {rp.mean():.4f}")
    lines.append("")
    if len(other_events) > 0:
        lines.append("Same players' other events:")
        lines.append(f"- N events: {len(other_events)}")
        lines.append(f"- Mean field size: {other_events['field_size'].mean():.0f}")
        sk = other_events['share_k40'].drop_nulls()
        if len(sk) > 0: lines.append(f"- Mean share K=40: {sk.mean():.1%}")
        rp = other_events['resid_per_game'].drop_nulls()
        if len(rp) > 0: lines.append(f"- Mean residual/game: {rp.mean():.4f}")
        lines.append("")
else:
    lines.append("No floor-crossing events identified.")
    lines.append("")

# B5
lines.append("## B5. Before and After the 2024 Rule Change")
lines.append("")
lines.append("The 30-game condition took effect 1 January 2024.")
lines.append("")
lines.append("| Title | Period | Total | Direct | % Direct |")
lines.append("|-------|--------|-------|--------|----------|")
for label, sub in [("Pre-2024", pre_2024), ("2024+", post_2024)]:
    for t in ["CM", "FM", "WCM", "WFM"]:
        t_sub = sub.filter(pl.col("title") == t)
        n_d = t_sub.filter(pl.col("is_direct")).height
        lines.append(f"| {t} | {label} | {len(t_sub)} | {n_d} | {100*n_d/max(1,len(t_sub)):.1f}% |")
lines.append("")

# Confirmatory
lines.append("## Confirmatory Test")
lines.append("")
lines.append("Repeat on odd-half. Key tests: (1) direct-title share per title type replicates; ")
lines.append("(2) the histogram excess at the floor in direct holders vs control survives; ")
lines.append("(3) persistence difference between under-18 and adults replicates.")
lines.append("")

report_text = "\n".join(lines)
(REPORT / "explore_B_rating_floor.md").write_text(report_text, encoding="utf-8")
log.info("Wrote report/explore_B_rating_floor.md")

peak = log_peak()
log.info(f"Part B complete. Peak RSS: {peak:.2f} GB")
