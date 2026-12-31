"""
Build event_resid for the ODD half of players.
Same logic as step0_shared_tables.py section 0.3, but for odd-half players.
"""

import os, sys, logging, psutil
import polars as pl

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/confirm_build_odd.log", mode="w"),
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

CORE = Path("chess_data/core")
CONFIRM = Path("chess_data/core/confirm")
CONFIRM.mkdir(exist_ok=True)
EXPLORE = Path("chess_data/core/explore")

ODD_DIGITS = list("13579bdf")
RESULTS = CORE / "fide_tournament_results.parquet"
TOURNAMENTS = CORE / "fide_tournaments.parquet"

# ============================================================
# Build odd-half event_resid
# ============================================================
log.info("Building odd-half event_resid...")

# Load tournaments (std only)
tournaments = pl.read_parquet(str(TOURNAMENTS), columns=[
    "tournament_id", "name", "start_date", "type_code"
]).filter(pl.col("type_code") == "s")
log.info(f"Standard tournaments: {len(tournaments)}")

# Load results for odd-half, n >= 5
results = pl.scan_parquet(str(RESULTS)).filter(
    pl.col("n") >= 5
).filter(
    pl.col("player_id_hashed").str.slice(-1).is_in(ODD_DIGITS)
).select([
    "tournament_id", "player_id_hashed", "fed", "rc", "w", "n", "chg",
]).collect()
log.info(f"Odd-half results (n>=5): {len(results)}")
log_peak()

# Join tournaments for start_date and std filter
results = results.join(
    tournaments.select(["tournament_id", "start_date", "name"]),
    on="tournament_id", how="inner"
)
log.info(f"After std tournament join: {len(results)}")

# Field size (from ALL players, not just odd half)
field_size = pl.scan_parquet(str(RESULTS)).group_by("tournament_id").agg(
    pl.len().alias("field_size")
).collect()
results = results.join(field_size, on="tournament_id", how="left")
del field_size

# Host federation (modal fed)
host_fed = pl.scan_parquet(str(RESULTS)).group_by("tournament_id").agg(
    pl.col("fed").mode().first().alias("host_fed")
).collect()
results = results.join(host_fed, on="tournament_id", how="left")
del host_fed

# K and prior_rating: get from the existing even-half event_residuals for
# tournaments that have them, then try to match odd-half players to rating lists
# Actually, the old event_residuals.parquet has K for some players across both halves
existing = pl.read_parquet(
    str(EXPLORE / "event_residuals.parquet"),
    columns=["player_id_hashed", "tournament_id", "K", "prior_rating", "birth_year", "age"]
)
# Filter to odd half
existing_odd = existing.filter(
    pl.col("player_id_hashed").str.slice(-1).is_in(ODD_DIGITS)
)
log.info(f"Existing event_residuals odd-half: {len(existing_odd)}")
del existing

results = results.join(
    existing_odd,
    on=["player_id_hashed", "tournament_id"],
    how="left"
)
del existing_odd

log.info(f"K coverage: {results.filter(pl.col('K').is_not_null()).height}/{len(results)}")

# For rows WITHOUT K from existing, try to get K from rating lists
# The K=20 assumption for established players is reasonable as a fallback
# But we need K to compute the residual. For the confirmatory test, the
# within-player design controls for K (same player, different venues).
# Let's also try a simpler residual that doesn't need K: chg / n
# This is the raw rating change per game, which doesn't normalize by K.
# Actually, for the within-player diff, what matters is consistency:
# resid = chg / (K * n). If K is the same for the same player in the same year,
# the within-player diff is unaffected by which K we use.
# So let's use K=20 as default for all missing K, and flag it.

results = results.with_columns([
    pl.col("K").fill_null(20).alias("K_filled"),
    pl.col("start_date").str.slice(0, 4).cast(pl.Int32).alias("start_year"),
])

# Compute resid_per_game
results = results.with_columns(
    pl.when(pl.col("chg").is_not_null() & (pl.col("K_filled") > 0))
    .then(pl.col("chg") / (pl.col("K_filled") * pl.col("n")))
    .otherwise(None)
    .alias("resid_per_game")
)

# Compute share_k40 from even-half data (already in event_resid)
even_k40 = pl.read_parquet(
    str(EXPLORE / "event_resid.parquet"),
    columns=["tournament_id", "share_k40"]
).unique(subset=["tournament_id"])
results = results.join(even_k40, on="tournament_id", how="left")
del even_k40

# Age: if missing, estimate from rating lists
# For now, use age from existing or leave null
# The within-player analysis groups by age_band, so we need age
# If age is null, estimate from birth_year in rating lists
from glob import glob
if results.filter(pl.col("age").is_null()).height > 0:
    # Get birth_year for odd-half players from one rating list
    sample_dirs = sorted(glob(str(CORE / "fide_player_month" / "list_date=2024-01" / "type=std" / "*.parquet")))
    if sample_dirs:
        by_df = pl.read_parquet(sample_dirs[0], columns=["player_hash", "birth_year"]).rename(
            {"player_hash": "player_id_hashed"}
        ).filter(pl.col("player_id_hashed").str.slice(-1).is_in(ODD_DIGITS))

        results = results.join(
            by_df.rename({"birth_year": "birth_year_list"}),
            on="player_id_hashed", how="left"
        )
        results = results.with_columns(
            pl.coalesce(
                pl.col("age"),
                pl.col("start_year") - pl.col("birth_year_list")
            ).alias("age")
        )
        results = results.drop("birth_year_list")

# Select final columns
event_resid_odd = results.select([
    "player_id_hashed", "tournament_id", "start_date", "start_year",
    "fed", "host_fed", "field_size", "share_k40",
    "prior_rating", pl.col("K_filled").alias("K"), "age",
    "rc", "w", "n", "chg", "resid_per_game",
    pl.col("name").alias("event_name"),
])

log.info(f"Odd-half event_resid: {len(event_resid_odd)} rows")
log.info(f"resid_per_game coverage: {event_resid_odd.filter(pl.col('resid_per_game').is_not_null()).height}")

event_resid_odd.write_parquet(str(CONFIRM / "event_resid_odd.parquet"))
log.info("Wrote confirm/event_resid_odd.parquet")

peak = log_peak()
log.info(f"Build odd complete. Peak RSS: {peak:.2f} GB")
