"""
Fix 5 — 2024 anomalies.

9) CM/WCM titles by first-appearance month, 2022-2026.
   For 2024 excess: rating at title date, months since last rated game,
   federation, whether the floor was crossed in March 2024 FIDE adjustment.

10) Transfers by month, 2022-2026, by origin/destination.
    Top 10 origin→dest pairs in 2024, check if administrative.
"""

import os, sys, logging, psutil
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/fix5_2024_anomalies.log", mode="w"),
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

EXPLORE = Path("chess_data/core/explore")
CORE = Path("chess_data/core")
PLAYER_MONTH = CORE / "fide_player_month"

# ============================================================
# Load
# ============================================================
log.info("Loading data...")
ps = pl.read_parquet(str(EXPLORE / "player_summary_v2.parquet"))
title_spans = pl.read_parquet(str(CORE / "player_title_spans.parquet")).filter(
    pl.col("player_hash").str.slice(-1).is_in(list("02468ace"))
)
fed_changes = pl.read_parquet(str(EXPLORE / "fed_changes.parquet"))
log.info(f"ps: {len(ps)}, title_spans: {len(title_spans)}, fed_changes: {len(fed_changes)}")

log_peak()

# ============================================================
# 9) CM/WCM titles by month, 2022-2026
# ============================================================
log.info("=== CM/WCM titles by month ===")

for t in ["CM", "WCM"]:
    spans = title_spans.filter(
        (pl.col("title") == t) &
        (pl.col("first_date") >= "2022-01") &
        (pl.col("first_date") <= "2026-11")
    )
    by_month = spans.group_by("first_date").agg(pl.len().alias("n")).sort("first_date")
    log.info(f"\n{t} titles by first-appearance month:")
    for row in by_month.iter_rows(named=True):
        log.info(f"  {row['first_date']}: {row['n']}")

# 2024 excess analysis for CM
log.info("\n=== 2024 CM excess analysis ===")
cm_2024 = title_spans.filter(
    (pl.col("title") == "CM") &
    (pl.col("first_date").str.starts_with("2024"))
)
log.info(f"CM titles first appearing in 2024: {len(cm_2024)}")

# Join player info: rating at title date, federation, last game info
cm_2024 = cm_2024.join(
    ps.select(["player_hash", "first_fed", "peak_std_rating", "peak_std_date",
                "total_rated_games", "first_list_date", "left_censored"]),
    on="player_hash", how="left"
)

# Rating at title date: use the rating from the list closest to the title date
# We'll check if title first_date is 2024-03 specifically (the FIDE adjustment month)
cm_2024 = cm_2024.with_columns([
    (pl.col("first_date") == "2024-03").alias("march_2024"),
])

n_march = cm_2024.filter(pl.col("march_2024")).height
log.info(f"CM titles first appearing March 2024: {n_march}")
log.info(f"CM titles first appearing other 2024 months: {len(cm_2024) - n_march}")

# Federation distribution for March 2024 CMs
if n_march > 0:
    march_feds = cm_2024.filter(pl.col("march_2024")).group_by("first_fed").agg(
        pl.len().alias("n")
    ).sort("n", descending=True)
    log.info(f"March 2024 CM titles by federation (top 20):")
    log.info(march_feds.head(20).to_pandas().to_string())

# Get rating at title date for March 2024 CMs
# Need to look at the 2024-03 rating list
date_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=2024-03" / "type=std" / "*.parquet")))
if date_dirs:
    march_list = pl.read_parquet(date_dirs[0], columns=["player_hash", "rating", "games"])
    march_list = march_list.filter(
        pl.col("player_hash").str.slice(-1).is_in(list("02468ace"))
    )

    # Also get Feb 2024 list for comparison
    feb_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=2024-02" / "type=std" / "*.parquet")))
    if feb_dirs:
        feb_list = pl.read_parquet(feb_dirs[0], columns=["player_hash", "rating"])
        feb_list = feb_list.rename({"rating": "rating_feb"})

        # Join to see who crossed 2000 between Feb and March
        march_cm_hashes = cm_2024.filter(pl.col("march_2024"))["player_hash"]
        crossing = march_list.filter(
            pl.col("player_hash").is_in(march_cm_hashes)
        ).join(feb_list, on="player_hash", how="left")

        crossing = crossing.with_columns([
            (pl.col("rating") >= 2000).alias("at_2000_march"),
            (pl.col("rating_feb") < 2000).alias("below_2000_feb"),
        ])

        crossed_in_march = crossing.filter(
            pl.col("at_2000_march") & pl.col("below_2000_feb")
        ).height
        already_above = crossing.filter(
            pl.col("at_2000_march") & ~pl.col("below_2000_feb")
        ).height
        log.info(f"\nMarch 2024 CMs who crossed 2000 between Feb and March: {crossed_in_march}")
        log.info(f"March 2024 CMs already at 2000+ in Feb: {already_above}")
        log.info(f"March 2024 CMs not found in Feb list: {len(march_cm_hashes) - len(crossing)}")

        # Rating distribution at March 2024
        march_ratings = crossing["rating"].describe()
        log.info(f"March 2024 CM ratings:\n{march_ratings}")

        # Games = 0 in March (meaning rating changed without playing)
        zero_games = crossing.filter(pl.col("games") == 0).height
        log.info(f"March 2024 CMs with 0 games in March period: {zero_games}/{len(crossing)}")

        # Rating change without games = FIDE adjustment
        no_game_cross = crossing.filter(
            (pl.col("games") == 0) & pl.col("at_2000_march") & pl.col("below_2000_feb")
        ).height
        log.info(f"Crossed 2000 with 0 games (pure adjustment): {no_game_cross}")

# Same analysis for WCM (floor 1800)
log.info("\n=== 2024 WCM excess analysis ===")
wcm_2024 = title_spans.filter(
    (pl.col("title") == "WCM") &
    (pl.col("first_date").str.starts_with("2024"))
)
log.info(f"WCM titles first appearing in 2024: {len(wcm_2024)}")

wcm_2024 = wcm_2024.with_columns(
    (pl.col("first_date") == "2024-03").alias("march_2024")
)
n_march_wcm = wcm_2024.filter(pl.col("march_2024")).height
log.info(f"WCM titles first appearing March 2024: {n_march_wcm}")

# Check which month has the most
wcm_by_month = wcm_2024.group_by("first_date").agg(pl.len().alias("n")).sort("n", descending=True)
log.info(f"WCM 2024 by month:\n{wcm_by_month.to_pandas().to_string()}")

log_peak()

# ============================================================
# 10) Federation transfers by month, 2022-2026
# ============================================================
log.info("=== Federation transfers by month ===")

fc = fed_changes.with_columns(
    pl.col("to_date").alias("transfer_month")
).filter(
    (pl.col("transfer_month") >= "2022-01") &
    (pl.col("transfer_month") <= "2026-11")
)

by_month = fc.group_by("transfer_month").agg(pl.len().alias("n")).sort("transfer_month")
log.info("Transfers by month:")
for row in by_month.iter_rows(named=True):
    if row["n"] >= 5:
        log.info(f"  {row['transfer_month']}: {row['n']}")

# 2024 transfers: top 10 origin->dest pairs
fc_2024 = fc.filter(pl.col("transfer_month").str.starts_with("2024"))
top_pairs = fc_2024.group_by(["from_fed", "to_fed"]).agg(
    pl.len().alias("n")
).sort("n", descending=True).head(10)
log.info(f"\n2024 top 10 origin→dest pairs:")
log.info(top_pairs.to_pandas().to_string())

# Check if the top pairs reflect admin changes
# (e.g., if one origin has many players moving to same dest in same month)
for row in top_pairs.iter_rows(named=True):
    fr, to = row["from_fed"], row["to_fed"]
    pair_months = fc_2024.filter(
        (pl.col("from_fed") == fr) & (pl.col("to_fed") == to)
    ).group_by("transfer_month").agg(pl.len().alias("n")).sort("transfer_month")
    concentrated = pair_months.filter(pl.col("n") >= 3)
    if len(concentrated) > 0:
        log.info(f"  {fr}→{to} ({row['n']}): months with >=3: {concentrated.to_dicts()}")

log_peak()

peak = log_peak()
log.info(f"Fix 5 complete. Peak RSS: {peak:.2f} GB")
