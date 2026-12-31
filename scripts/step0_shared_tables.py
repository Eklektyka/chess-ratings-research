"""
Step 0 — Build shared tables for the exploratory study.
Outputs:
  core/explore/player_summary.parquet   (0.2)
  core/explore/event_resid.parquet      (0.3)
  core/explore/fed_changes.parquet      (0.4)
  core/explore/region_map.parquet       (0.5)

Rules:
  - Even-half only (last hex digit of player_hash is even: 0,2,4,6,8,a,c,e)
  - Lazy scans, process one year at a time, sink small aggregates
  - Peak memory target < 3 GB; check 6 GB free at start
  - Single process, no pandas, no row loops
"""

import os, sys, time, traceback, logging, psutil

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/step0_shared_tables.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

def check_memory(min_free_gb=1.0):
    mem = psutil.virtual_memory()
    free_gb = mem.available / (1024**3)
    log.info(f"Memory: {free_gb:.1f} GB free of {mem.total/(1024**3):.1f} GB")
    if free_gb < min_free_gb:
        log.error(f"Insufficient memory: {free_gb:.1f} GB < {min_free_gb} GB required")
        sys.exit(1)

def log_peak_memory():
    proc = psutil.Process()
    rss = proc.memory_info().rss / (1024**3)
    log.info(f"Current RSS: {rss:.2f} GB")
    return rss

def is_even_hash(h: str) -> bool:
    """Last hex digit is even: 0,2,4,6,8,a,c,e"""
    return h[-1] in "02468ace"

check_memory()

import polars as pl
import numpy as np
from pathlib import Path
from glob import glob

CORE = Path("chess_data/core")
EXPLORE = CORE / "explore"
EXPLORE.mkdir(exist_ok=True)

PLAYER_MONTH = CORE / "fide_player_month"
RESULTS = CORE / "fide_tournament_results.parquet"
TOURNAMENTS = CORE / "fide_tournaments.parquet"
TITLE_SPANS = CORE / "player_title_spans.parquet"

# ============================================================
# 0.5 — Region map (do first, used by later steps)
# ============================================================
log.info("=== Step 0.5: Region map ===")

# Federation -> continent, sub-region
# Based on FIDE zone assignments and ISO geography
REGION_MAP = {
    # Europe (Zone 1)
    "ALB": ("Europe", "Europe"), "AND": ("Europe", "Europe"), "ARM": ("Europe", "Europe"),
    "AUT": ("Europe", "Europe"), "AZE": ("Europe", "Europe"), "BLR": ("Europe", "Europe"),
    "BEL": ("Europe", "Europe"), "BIH": ("Europe", "Europe"), "BUL": ("Europe", "Europe"),
    "CRO": ("Europe", "Europe"), "CYP": ("Europe", "Europe"), "CZE": ("Europe", "Europe"),
    "DEN": ("Europe", "Europe"), "ENG": ("Europe", "Europe"), "ESP": ("Europe", "Europe"),
    "EST": ("Europe", "Europe"), "FAI": ("Europe", "Europe"), "FIN": ("Europe", "Europe"),
    "FRA": ("Europe", "Europe"), "GEO": ("Europe", "Europe"), "GER": ("Europe", "Europe"),
    "GRE": ("Europe", "Europe"), "GCI": ("Europe", "Europe"), "HUN": ("Europe", "Europe"),
    "ICE": ("Europe", "Europe"), "IRL": ("Europe", "Europe"), "ISR": ("Europe", "Europe"),
    "ITA": ("Europe", "Europe"), "JCI": ("Europe", "Europe"), "KOS": ("Europe", "Europe"),
    "LAT": ("Europe", "Europe"), "LIE": ("Europe", "Europe"), "LTU": ("Europe", "Europe"),
    "LUX": ("Europe", "Europe"), "MKD": ("Europe", "Europe"), "MLT": ("Europe", "Europe"),
    "MDA": ("Europe", "Europe"), "MNC": ("Europe", "Europe"), "MNE": ("Europe", "Europe"),
    "NED": ("Europe", "Europe"), "NOR": ("Europe", "Europe"), "POL": ("Europe", "Europe"),
    "POR": ("Europe", "Europe"), "ROU": ("Europe", "Europe"), "RUS": ("Europe", "Europe"),
    "SCO": ("Europe", "Europe"), "SRB": ("Europe", "Europe"), "SVK": ("Europe", "Europe"),
    "SLO": ("Europe", "Europe"), "SUI": ("Europe", "Europe"), "SWE": ("Europe", "Europe"),
    "TUR": ("Europe", "Europe"), "UKR": ("Europe", "Europe"), "WLS": ("Europe", "Europe"),
    "SMR": ("Europe", "Europe"), "FID": ("Europe", "Europe"), "MON": ("Europe", "Europe"),
    # Americas (Zone 2)
    "USA": ("Americas", "Americas"), "CAN": ("Americas", "Americas"),
    "MEX": ("Americas", "Americas"), "CUB": ("Americas", "Americas"),
    "BRA": ("Americas", "Americas"), "ARG": ("Americas", "Americas"),
    "COL": ("Americas", "Americas"), "PER": ("Americas", "Americas"),
    "VEN": ("Americas", "Americas"), "CHI": ("Americas", "Americas"),
    "ECU": ("Americas", "Americas"), "PAR": ("Americas", "Americas"),
    "URU": ("Americas", "Americas"), "BOL": ("Americas", "Americas"),
    "CRC": ("Americas", "Americas"), "DOM": ("Americas", "Americas"),
    "ESA": ("Americas", "Americas"), "GUA": ("Americas", "Americas"),
    "HAI": ("Americas", "Americas"), "HON": ("Americas", "Americas"),
    "JAM": ("Americas", "Americas"), "NCA": ("Americas", "Americas"),
    "PAN": ("Americas", "Americas"), "PUR": ("Americas", "Americas"),
    "TTO": ("Americas", "Americas"), "BAR": ("Americas", "Americas"),
    "BER": ("Americas", "Americas"), "ISV": ("Americas", "Americas"),
    "BIZ": ("Americas", "Americas"), "GUY": ("Americas", "Americas"),
    "SUR": ("Americas", "Americas"), "AHO": ("Americas", "Americas"),
    "ARU": ("Americas", "Americas"), "BAH": ("Americas", "Americas"),
    "CAY": ("Americas", "Americas"), "IVB": ("Americas", "Americas"),
    "LCA": ("Americas", "Americas"), "SKN": ("Americas", "Americas"),
    "VIN": ("Americas", "Americas"), "GRN": ("Americas", "Americas"),
    "ANT": ("Americas", "Americas"), "DMA": ("Americas", "Americas"),
    "MRT": ("Americas", "Americas"),
    # Asia — South (Zone 3.7)
    "IND": ("Asia", "South Asia"), "SRI": ("Asia", "South Asia"),
    "BAN": ("Asia", "South Asia"), "PAK": ("Asia", "South Asia"),
    "NEP": ("Asia", "South Asia"), "BHU": ("Asia", "South Asia"),
    "MDV": ("Asia", "South Asia"), "AFG": ("Asia", "South Asia"),
    # Asia — East (Zone 3.5b)
    "CHN": ("Asia", "East Asia"), "JPN": ("Asia", "East Asia"),
    "KOR": ("Asia", "East Asia"), "MGL": ("Asia", "East Asia"),
    "TPE": ("Asia", "East Asia"), "HKG": ("Asia", "East Asia"),
    "MAC": ("Asia", "East Asia"),
    # Asia — Southeast (Zone 3.3)
    "PHI": ("Asia", "Southeast Asia"), "VIE": ("Asia", "Southeast Asia"),
    "MAS": ("Asia", "Southeast Asia"), "INA": ("Asia", "Southeast Asia"),
    "SGP": ("Asia", "Southeast Asia"), "THA": ("Asia", "Southeast Asia"),
    "MYA": ("Asia", "Southeast Asia"), "CAM": ("Asia", "Southeast Asia"),
    "LAO": ("Asia", "Southeast Asia"), "BRU": ("Asia", "Southeast Asia"),
    "TLS": ("Asia", "Southeast Asia"),
    # Asia — Central (Zone 3.1)
    "KAZ": ("Asia", "Central Asia"), "UZB": ("Asia", "Central Asia"),
    "KGZ": ("Asia", "Central Asia"), "TKM": ("Asia", "Central Asia"),
    "TJK": ("Asia", "Central Asia"),
    # Asia — West (Zone 3.2)
    "IRI": ("Asia", "West Asia"), "IRQ": ("Asia", "West Asia"),
    "UAE": ("Asia", "West Asia"), "QAT": ("Asia", "West Asia"),
    "BRN": ("Asia", "West Asia"), "KUW": ("Asia", "West Asia"),
    "OMA": ("Asia", "West Asia"), "YEM": ("Asia", "West Asia"),
    "SYR": ("Asia", "West Asia"), "JOR": ("Asia", "West Asia"),
    "LBN": ("Asia", "West Asia"), "PLE": ("Asia", "West Asia"),
    "KSA": ("Asia", "West Asia"),
    # Africa (Zone 4)
    "RSA": ("Africa", "Africa"), "EGY": ("Africa", "Africa"),
    "ALG": ("Africa", "Africa"), "TUN": ("Africa", "Africa"),
    "MAR": ("Africa", "Africa"), "LBA": ("Africa", "Africa"),
    "NIG": ("Africa", "Africa"), "NGR": ("Africa", "Africa"),
    "KEN": ("Africa", "Africa"), "UGA": ("Africa", "Africa"),
    "ZAM": ("Africa", "Africa"), "ZIM": ("Africa", "Africa"),
    "BOT": ("Africa", "Africa"), "NAM": ("Africa", "Africa"),
    "MOZ": ("Africa", "Africa"), "ANG": ("Africa", "Africa"),
    "MWI": ("Africa", "Africa"), "MAD": ("Africa", "Africa"),
    "MRI": ("Africa", "Africa"), "SEY": ("Africa", "Africa"),
    "ETH": ("Africa", "Africa"), "TAN": ("Africa", "Africa"),
    "RWA": ("Africa", "Africa"), "BDI": ("Africa", "Africa"),
    "SEN": ("Africa", "Africa"), "CIV": ("Africa", "Africa"),
    "GHA": ("Africa", "Africa"), "CMR": ("Africa", "Africa"),
    "GAB": ("Africa", "Africa"), "CGO": ("Africa", "Africa"),
    "COD": ("Africa", "Africa"), "TOG": ("Africa", "Africa"),
    "BEN": ("Africa", "Africa"), "MLI": ("Africa", "Africa"),
    "BUR": ("Africa", "Africa"), "GUI": ("Africa", "Africa"),
    "SLE": ("Africa", "Africa"), "LBR": ("Africa", "Africa"),
    "GAM": ("Africa", "Africa"), "CHA": ("Africa", "Africa"),
    "SOM": ("Africa", "Africa"), "SUD": ("Africa", "Africa"),
    "SSD": ("Africa", "Africa"), "ERI": ("Africa", "Africa"),
    "DJI": ("Africa", "Africa"), "COM": ("Africa", "Africa"),
    "CPV": ("Africa", "Africa"), "GNB": ("Africa", "Africa"),
    "STP": ("Africa", "Africa"), "GEQ": ("Africa", "Africa"),
    "CAF": ("Africa", "Africa"), "LES": ("Africa", "Africa"),
    "SWZ": ("Africa", "Africa"),
    # Oceania (Zone 3.5a / 3.6)
    "AUS": ("Oceania", "Oceania"), "NZL": ("Oceania", "Oceania"),
    "FIJ": ("Oceania", "Oceania"), "PNG": ("Oceania", "Oceania"),
    "SAM": ("Oceania", "Oceania"), "GUM": ("Oceania", "Oceania"),
    "PLW": ("Oceania", "Oceania"), "SOL": ("Oceania", "Oceania"),
    "TGA": ("Oceania", "Oceania"), "VAN": ("Oceania", "Oceania"),
    "NRU": ("Oceania", "Oceania"), "MHL": ("Oceania", "Oceania"),
    "FSM": ("Oceania", "Oceania"), "NCL": ("Oceania", "Oceania"),
}

region_df = pl.DataFrame([
    {"fed": k, "continent": v[0], "sub_region": v[1]}
    for k, v in REGION_MAP.items()
])
region_df.write_parquet(str(EXPLORE / "region_map.parquet"))
log.info(f"Region map: {len(region_df)} federations")

# Print summary
for cont in ["Europe", "Americas", "Asia", "Africa", "Oceania"]:
    sub = region_df.filter(pl.col("continent") == cont)
    subs = sub.group_by("sub_region").agg(pl.len().alias("n"))
    log.info(f"  {cont}: {len(sub)} feds — {subs.to_dicts()}")

log_peak_memory()

# ============================================================
# 0.2 — Player summary
# ============================================================
log.info("=== Step 0.2: Player summary ===")

# We need: first list date, first rating, age at first rating, fed at first,
# peak std rating and date, K at peak, total rated games.
# Process year by year to control memory.

# Get list of all date partitions (std only for peak rating)
date_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=*" / "type=std" / "*.parquet")))
log.info(f"Found {len(date_dirs)} std partition files")

# Also need title info from player_title_spans
title_spans = pl.read_parquet(str(TITLE_SPANS))
# Filter to even-half
title_spans = title_spans.filter(
    pl.col("player_hash").str.slice(-1).is_in(list("02468ace"))
)
log.info(f"Title spans (even half): {len(title_spans)} rows")

# Process in yearly chunks to build player summary
all_summaries = []
years = sorted(set(d.split("list_date=")[1][:4] for d in date_dirs))
log.info(f"Years to process: {years[0]} to {years[-1]}")

for year in years:
    year_files = [f for f in date_dirs if f"list_date={year}-" in f]
    if not year_files:
        continue

    # Scan all months for this year
    df = pl.scan_parquet(year_files).select([
        "player_hash", "list_date", "fed", "rating", "games", "k_factor", "birth_year"
    ]).filter(
        pl.col("player_hash").str.slice(-1).is_in(list("02468ace"))
    ).filter(
        pl.col("rating") > 0
    ).collect()

    if len(df) == 0:
        continue

    # Per player: first appearance info, peak rating, total games
    summary = df.group_by("player_hash").agg([
        # First appearance in this year
        pl.col("list_date").min().alias("first_date_year"),
        pl.col("rating").first().alias("first_rating_year"),  # won't be correct, need sort
        pl.col("fed").first().alias("first_fed_year"),
        pl.col("birth_year").first().alias("birth_year"),
        # Peak rating
        pl.col("rating").max().alias("peak_rating_year"),
        # Total games this year
        pl.col("games").sum().alias("games_year"),
    ])

    # Get first-appearance details (sort by list_date first)
    first_rows = df.sort("list_date").group_by("player_hash").first().select([
        "player_hash",
        pl.col("list_date").alias("first_date_year"),
        pl.col("rating").alias("first_rating_year"),
        pl.col("fed").alias("first_fed_year"),
        pl.col("birth_year"),
    ])

    # Get peak rating details
    peak_rows = df.sort("rating", descending=True).group_by("player_hash").first().select([
        "player_hash",
        pl.col("rating").alias("peak_rating_year"),
        pl.col("list_date").alias("peak_date_year"),
        pl.col("k_factor").alias("peak_k_year"),
    ])

    # Games sum
    games_sum = df.group_by("player_hash").agg(
        pl.col("games").sum().alias("games_year")
    )

    yearly = first_rows.join(peak_rows, on="player_hash", how="left").join(
        games_sum, on="player_hash", how="left"
    )

    all_summaries.append(yearly)
    del df, summary, first_rows, peak_rows, games_sum, yearly
    log.info(f"  {year}: processed, RSS={log_peak_memory():.2f} GB")

# Combine all years
log.info("Combining yearly summaries...")
combined = pl.concat(all_summaries)
del all_summaries

# Now aggregate across years per player
player_summary = combined.sort("first_date_year").group_by("player_hash").agg([
    pl.col("first_date_year").first().alias("first_list_date"),
    pl.col("first_rating_year").first().alias("first_rating"),
    pl.col("first_fed_year").first().alias("first_fed"),
    pl.col("birth_year").first().alias("birth_year"),
    pl.col("peak_rating_year").max().alias("peak_std_rating"),
    pl.col("games_year").sum().alias("total_rated_games"),
])

# Get peak date and K: need to find which year had the peak
# Re-scan to find the exact peak
peak_info = combined.sort("peak_rating_year", descending=True).group_by("player_hash").first().select([
    "player_hash",
    pl.col("peak_date_year").alias("peak_std_date"),
    pl.col("peak_k_year").alias("peak_k"),
])

player_summary = player_summary.join(peak_info, on="player_hash", how="left")
del combined, peak_info

# Compute age at first rating
player_summary = player_summary.with_columns([
    (pl.col("first_list_date").str.slice(0, 4).cast(pl.Int32) - pl.col("birth_year")).alias("age_at_first_rating"),
])

# Join title spans — pivot to one column per title
title_pivot = title_spans.group_by("player_hash").agg([
    pl.struct(["title", "first_date"]).alias("titles")
])

# Expand titles into separate columns for each title type
for t in ["GM", "IM", "FM", "CM", "WGM", "WIM", "WFM", "WCM"]:
    t_df = title_spans.filter(pl.col("title") == t).select([
        "player_hash",
        pl.col("first_date").alias(f"title_{t}_date"),
    ]).group_by("player_hash").first()  # take earliest if duplicates
    player_summary = player_summary.join(t_df, on="player_hash", how="left")
    del t_df

del title_spans

log.info(f"Player summary: {len(player_summary)} players")
log.info(f"Columns: {player_summary.columns}")
player_summary.write_parquet(str(EXPLORE / "player_summary.parquet"))
log.info(f"Wrote player_summary.parquet")
log_peak_memory()

# ============================================================
# 0.3 — Enriched event_resid.parquet
# ============================================================
log.info("=== Step 0.3: Enriched event residuals ===")

# Load tournaments for start_date, type_code, city
tournaments = pl.read_parquet(str(TOURNAMENTS), columns=[
    "tournament_id", "name", "start_date", "type_code", "city"
])
# Keep only standard time control
tournaments = tournaments.filter(pl.col("type_code") == "s")
log.info(f"Standard tournaments: {len(tournaments)}")

# Load results — stream with filters
# We need: tournament_id, player_id_hashed, fed, rc, w, n, chg, rp_computed
# Filter n >= 5 and even-half players
results = pl.scan_parquet(str(RESULTS)).filter(
    pl.col("n") >= 5
).filter(
    pl.col("player_id_hashed").str.slice(-1).is_in(list("02468ace"))
).select([
    "tournament_id", "player_id_hashed", "fed", "rc", "w", "n", "chg",
]).collect()

log.info(f"Results (even, n>=5): {len(results)}")
log_peak_memory()

# Join with tournaments for start_date and type_code filter
results = results.join(
    tournaments.select(["tournament_id", "start_date", "name"]),
    on="tournament_id",
    how="inner"
)
log.info(f"Results after tournament join (std only): {len(results)}")

# Field size per tournament (from ALL players, not just even half)
field_size = pl.scan_parquet(str(RESULTS)).group_by("tournament_id").agg(
    pl.len().alias("field_size")
).collect()

results = results.join(field_size, on="tournament_id", how="left")
del field_size

# Share unrated/K=40: need to get K from rating lists
# For each player in each event, we need their K at the time
# We have this in the existing event_residuals table partially
# But we need to rebuild because the existing one lacks federation/host/field info

# Get K and birth_year by joining player to their nearest rating list
# This is expensive — use the existing event_residuals for K where available
existing_resid = pl.read_parquet(
    str(EXPLORE / "event_residuals.parquet"),
    columns=["player_id_hashed", "tournament_id", "K", "prior_rating", "birth_year", "age"]
)
log.info(f"Existing event_residuals: {len(existing_resid)}")

results = results.join(
    existing_resid,
    on=["player_id_hashed", "tournament_id"],
    how="left"
)
del existing_resid

# For rows missing K/prior_rating, fill from results data
# prior_rating can be approximated from rc and chg
# K is not in results — for those without a match, we'll use K=40 as unknown
log.info(f"K coverage: {results.filter(pl.col('K').is_not_null()).height}/{len(results)}")

# Compute share of K=40 or unrated per tournament
# "Unrated" means K=40 in FIDE's system (new players)
# We need K for ALL players in each tournament, not just even-half
# Use existing event_residuals for this
all_resid = pl.read_parquet(
    str(EXPLORE / "event_residuals.parquet"),
    columns=["player_id_hashed", "tournament_id", "K"]
)

k40_share = all_resid.group_by("tournament_id").agg([
    (pl.col("K") == 40).mean().alias("share_k40"),
]).filter(pl.col("share_k40").is_not_null())
del all_resid

results = results.join(k40_share, on="tournament_id", how="left")
del k40_share

# Host federation: modal federation of the field (from all players)
host_fed = pl.scan_parquet(str(RESULTS)).group_by("tournament_id").agg(
    pl.col("fed").mode().first().alias("host_fed")
).collect()

results = results.join(host_fed, on="tournament_id", how="left")
del host_fed

# Compute residual per game = chg / (K * n)
# But chg might be null for 2024-2025 — use fallback
results = results.with_columns([
    pl.col("start_date").str.slice(0, 4).cast(pl.Int32).alias("start_year"),
])

# Residual: chg / (K * n) — only where both are available
results = results.with_columns([
    pl.when(pl.col("K").is_not_null() & (pl.col("K") > 0) & pl.col("chg").is_not_null())
    .then(pl.col("chg") / (pl.col("K") * pl.col("n")))
    .otherwise(None)
    .alias("resid_per_game")
])

# Select final columns
event_resid = results.select([
    "player_id_hashed",
    "tournament_id",
    "start_date",
    "start_year",
    "fed",           # player federation at the time
    "host_fed",      # host federation (modal)
    "field_size",
    "share_k40",     # share of field that is K=40
    pl.col("prior_rating").alias("prior_rating"),
    "K",
    "age",
    "rc",
    "w",
    "n",
    "chg",
    "resid_per_game",
    "name",           # tournament name for Part A matching
]).rename({"name": "event_name"})

log.info(f"Event resid: {len(event_resid)} rows, {event_resid.columns}")
event_resid.write_parquet(str(EXPLORE / "event_resid.parquet"))
log.info("Wrote event_resid.parquet")
log_peak_memory()

# ============================================================
# 0.4 — Federation changes
# ============================================================
log.info("=== Step 0.4: Federation changes ===")

# Process year by year: for each player, track fed changes
all_changes = []
prev_year_last = None  # last month of previous year for continuity

for year in years:
    year_files = [f for f in date_dirs if f"list_date={year}-" in f]
    if not year_files:
        continue

    df = pl.scan_parquet(year_files).select([
        "player_hash", "list_date", "fed"
    ]).filter(
        pl.col("player_hash").str.slice(-1).is_in(list("02468ace"))
    ).collect().sort(["player_hash", "list_date"])

    if prev_year_last is not None:
        df = pl.concat([prev_year_last, df])

    # Keep last month of this year for next iteration
    max_date = df["list_date"].max()
    prev_year_last = df.filter(pl.col("list_date") == max_date)

    # Detect changes: where fed differs from previous row for same player
    df = df.with_columns([
        pl.col("fed").shift(1).over("player_hash").alias("prev_fed"),
        pl.col("list_date").shift(1).over("player_hash").alias("prev_date"),
    ])

    changes = df.filter(
        pl.col("prev_fed").is_not_null() &
        (pl.col("fed") != pl.col("prev_fed"))
    ).select([
        "player_hash",
        pl.col("prev_fed").alias("from_fed"),
        pl.col("fed").alias("to_fed"),
        pl.col("prev_date").alias("from_date"),
        pl.col("list_date").alias("to_date"),
    ])

    if len(changes) > 0:
        all_changes.append(changes)

    del df, changes
    log.info(f"  {year}: fed changes processed")

if all_changes:
    fed_changes = pl.concat(all_changes)
    del all_changes
else:
    fed_changes = pl.DataFrame(schema={
        "player_hash": pl.Utf8, "from_fed": pl.Utf8, "to_fed": pl.Utf8,
        "from_date": pl.Utf8, "to_date": pl.Utf8
    })

log.info(f"Raw federation changes: {len(fed_changes)}")

# Exclude changes to/from "FID" (FIDE flag)
fed_changes_clean = fed_changes.filter(
    (pl.col("from_fed") != "FID") & (pl.col("to_fed") != "FID")
)

# Detect mass changes: same from_fed -> to_fed in the same month affecting many players
# (suspensions, renamings)
mass_changes = fed_changes_clean.group_by(["from_fed", "to_fed", "to_date"]).agg(
    pl.len().alias("n_players")
).filter(pl.col("n_players") >= 50)  # threshold for "mass"

log.info(f"Mass change events (>=50 players): {len(mass_changes)}")
if len(mass_changes) > 0:
    log.info(mass_changes.sort("n_players", descending=True).head(10).to_pandas().to_string())

# Exclude mass changes
if len(mass_changes) > 0:
    mass_keys = mass_changes.select(["from_fed", "to_fed", "to_date"])
    fed_changes_clean = fed_changes_clean.join(
        mass_keys, on=["from_fed", "to_fed", "to_date"], how="anti"
    )

log.info(f"Federation changes (clean): {len(fed_changes_clean)}")
fed_changes_clean.write_parquet(str(EXPLORE / "fed_changes.parquet"))

# Also save mass changes separately
if len(mass_changes) > 0:
    mass_changes.write_parquet(str(EXPLORE / "fed_mass_changes.parquet"))

log.info("Wrote fed_changes.parquet")
log_peak_memory()

# ============================================================
# Final summary
# ============================================================
log.info("=== Step 0 complete ===")
log.info(f"  player_summary: {pl.scan_parquet(str(EXPLORE / 'player_summary.parquet')).select(pl.len()).collect().item()} players")
log.info(f"  event_resid: {pl.scan_parquet(str(EXPLORE / 'event_resid.parquet')).select(pl.len()).collect().item()} rows")
log.info(f"  fed_changes: {pl.scan_parquet(str(EXPLORE / 'fed_changes.parquet')).select(pl.len()).collect().item()} changes")
log.info(f"  region_map: {pl.scan_parquet(str(EXPLORE / 'region_map.parquet')).select(pl.len()).collect().item()} feds")
peak = log_peak_memory()
log.info(f"Peak memory: {peak:.2f} GB")
