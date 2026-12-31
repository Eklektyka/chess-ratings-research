"""
Fix 3 — Part D redone.

Changes from v2:
3) Outcome: "published rating >= 2000 on at least 6 lists within 10 years"
   (not just peak ever reaches 2000).
4) Coverage: feds with >= 200 players; smaller ones pooled by sub-region.
5) Pool-supply control: n_active_2000+ and share; share of games abroad.
   Added to standardisation model.
6) Abroad residual with baseline subtracted (same age/rating/year).

Cohorts restricted to cohort_eligible from player_summary_v2 (Fix 1).
"""

import os, sys, logging, psutil
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/fix3_part_d_redo.log", mode="w"),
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

def poisson_bootstrap_mean(values, player_ids, n_reps=1000, batch_size=200):
    values = np.asarray(values, dtype=float)
    point = np.mean(values)
    unique_players = np.unique(player_ids)
    player_map = {p: i for i, p in enumerate(unique_players)}
    pidx = np.array([player_map[p] for p in player_ids])
    n_p = len(unique_players)
    rng = np.random.default_rng(42)
    boot = []
    for start in range(0, n_reps, batch_size):
        bn = min(batch_size, n_reps - start)
        W = rng.poisson(1, size=(bn, n_p)).astype(float)
        for b in range(bn):
            w = W[b][pidx]; ws = w.sum()
            if ws > 0: boot.append(np.dot(w, values) / ws)
    boot = np.array(boot)
    return point, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

check_memory()

from pathlib import Path
from glob import glob

EXPLORE = Path("chess_data/core/explore")
CORE = Path("chess_data/core")
PLAYER_MONTH = CORE / "fide_player_month"
REPORT = Path("report")

# ============================================================
# Load data
# ============================================================
log.info("Loading data...")
ps = pl.read_parquet(str(EXPLORE / "player_summary_v2.parquet"))
er = pl.read_parquet(str(EXPLORE / "event_resid.parquet"))
region_map = pl.read_parquet(str(EXPLORE / "region_map.parquet"))
log.info(f"player_summary_v2: {len(ps)}, event_resid: {len(er)}")

# Extended region map with detailed sub-regions for small feds
# Africa sub-regions, Caribbean, Central America, Andean, Southern Cone
DETAILED_SUBREGION = {
    # Africa
    "EGY": "North Africa", "ALG": "North Africa", "TUN": "North Africa",
    "MAR": "North Africa", "LBA": "North Africa",
    "NGR": "West Africa", "GHA": "West Africa", "CIV": "West Africa",
    "SEN": "West Africa", "MLI": "West Africa", "GUI": "West Africa",
    "BUR": "West Africa", "TOG": "West Africa", "BEN": "West Africa",
    "SLE": "West Africa", "LBR": "West Africa", "GAM": "West Africa",
    "NIG": "West Africa", "GNB": "West Africa", "CPV": "West Africa",
    "KEN": "East Africa", "UGA": "East Africa", "TAN": "East Africa",
    "RWA": "East Africa", "BDI": "East Africa", "ETH": "East Africa",
    "ERI": "East Africa", "SOM": "East Africa", "DJI": "East Africa",
    "SSD": "East Africa", "SUD": "East Africa", "COM": "East Africa",
    "MAD": "East Africa", "SEY": "East Africa", "MRI": "East Africa",
    "RSA": "Southern Africa", "ZIM": "Southern Africa", "ZAM": "Southern Africa",
    "BOT": "Southern Africa", "NAM": "Southern Africa", "MOZ": "Southern Africa",
    "MWI": "Southern Africa", "ANG": "Southern Africa", "SWZ": "Southern Africa",
    "LES": "Southern Africa",
    "CMR": "Central Africa", "GAB": "Central Africa", "CGO": "Central Africa",
    "COD": "Central Africa", "CHA": "Central Africa", "CAF": "Central Africa",
    "GEQ": "Central Africa", "STP": "Central Africa",
    # Americas
    "CUB": "Caribbean", "DOM": "Caribbean", "HAI": "Caribbean",
    "JAM": "Caribbean", "TTO": "Caribbean", "BAR": "Caribbean",
    "PUR": "Caribbean", "ISV": "Caribbean", "BAH": "Caribbean",
    "ARU": "Caribbean", "AHO": "Caribbean", "CAY": "Caribbean",
    "IVB": "Caribbean", "LCA": "Caribbean", "SKN": "Caribbean",
    "VIN": "Caribbean", "GRN": "Caribbean", "ANT": "Caribbean",
    "DMA": "Caribbean", "BER": "Caribbean",
    "MEX": "Central America", "GUA": "Central America", "CRC": "Central America",
    "ESA": "Central America", "HON": "Central America", "NCA": "Central America",
    "PAN": "Central America", "BIZ": "Central America",
    "COL": "Andean", "PER": "Andean", "VEN": "Andean",
    "ECU": "Andean", "BOL": "Andean",
    "ARG": "Southern Cone", "BRA": "Southern Cone", "CHI": "Southern Cone",
    "URU": "Southern Cone", "PAR": "Southern Cone",
    "USA": "North America", "CAN": "North America",
    "GUY": "North America", "SUR": "North America", "MRT": "North America",
}

# Merge with existing region_map
detail_df = pl.DataFrame([
    {"fed": k, "detailed_sub": v} for k, v in DETAILED_SUBREGION.items()
])
region_ext = region_map.join(detail_df, on="fed", how="left").with_columns(
    pl.coalesce("detailed_sub", "sub_region").alias("pool_region")
)

# Join pool_region to ps
ps = ps.join(
    region_ext.select(["fed", "pool_region"]).rename({"fed": "first_fed"}),
    on="first_fed", how="left"
)

log_peak()

# ============================================================
# D1-v3: Cohorts with censoring restriction
# ============================================================
log.info("=== D1-v3: Cohorts ===")

ps = ps.with_columns(
    pl.col("first_list_date").str.slice(0, 4).cast(pl.Int32).alias("first_year")
)

cohort = ps.filter(
    pl.col("cohort_eligible") &
    (pl.col("first_year") >= 2005) &
    (pl.col("first_year") <= 2019)
)
log.info(f"Cohort (eligible, 2005-2019): {len(cohort)}")

# Stratify
cohort = cohort.with_columns([
    pl.when(pl.col("first_rating") < 1400).then(pl.lit("<1400"))
    .when(pl.col("first_rating") < 1600).then(pl.lit("1400-1599"))
    .when(pl.col("first_rating") < 1800).then(pl.lit("1600-1799"))
    .when(pl.col("first_rating") < 2000).then(pl.lit("1800-1999"))
    .otherwise(pl.lit("2000+"))
    .alias("first_rating_band"),
    pl.when(pl.col("age_at_first_rating") < 12).then(pl.lit("<12"))
    .when(pl.col("age_at_first_rating") < 16).then(pl.lit("12-15"))
    .when(pl.col("age_at_first_rating") < 21).then(pl.lit("16-20"))
    .otherwise(pl.lit("21+"))
    .alias("age_band"),
])
cohort = cohort.filter(pl.col("first_rating_band") != "2000+")
log.info(f"Cohort after excluding first_rating >= 2000: {len(cohort)}")

# ============================================================
# D2-v3: New outcome — >=6 lists at 2000+ within 10 years
# ============================================================
log.info("=== D2-v3: New outcome (>=6 lists at 2000+) ===")

# We need to count how many monthly lists each player has rating >= 2000
# within 10 years of their first list. Process year by year.
date_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=*" / "type=std" / "*.parquet")))
cohort_hashes = set(cohort["player_hash"].to_list())

# Build a map: player_hash -> (first_months, first_months + 120)
cohort_window = cohort.select([
    "player_hash",
    (pl.col("first_list_date").str.slice(0, 4).cast(pl.Int32) * 12 +
     pl.col("first_list_date").str.slice(5, 2).cast(pl.Int32)).alias("start_m"),
]).with_columns(
    (pl.col("start_m") + 120).alias("end_m")  # 10 years = 120 months
)

# Count lists >= 2000 per player within window
count_parts = []
years = sorted(set(d.split("list_date=")[1][:4] for d in date_dirs))

for year in years:
    year_files = [f for f in date_dirs if f"list_date={year}-" in f]
    if not year_files:
        continue
    df = pl.scan_parquet(year_files).filter(
        pl.col("player_hash").is_in(cohort_hashes)
    ).select(["player_hash", "list_date", "rating"]).collect()
    if len(df) == 0:
        continue
    df = df.with_columns(
        (pl.col("list_date").str.slice(0, 4).cast(pl.Int32) * 12 +
         pl.col("list_date").str.slice(5, 2).cast(pl.Int32)).alias("ld_m")
    )
    # Join with window
    df = df.join(cohort_window, on="player_hash", how="inner")
    # Filter: within window AND rating >= 2000
    hits = df.filter(
        (pl.col("ld_m") >= pl.col("start_m")) &
        (pl.col("ld_m") <= pl.col("end_m")) &
        (pl.col("rating") >= 2000)
    ).group_by("player_hash").agg(pl.len().alias("n_lists_2000"))
    if len(hits) > 0:
        count_parts.append(hits)
    del df, hits
    log.info(f"  {year}: counted")

if count_parts:
    lists_2000 = pl.concat(count_parts).group_by("player_hash").agg(
        pl.col("n_lists_2000").sum().alias("n_lists_2000")
    )
    del count_parts
else:
    lists_2000 = pl.DataFrame(schema={"player_hash": pl.Utf8, "n_lists_2000": pl.UInt32})

cohort = cohort.join(lists_2000, on="player_hash", how="left")
cohort = cohort.with_columns(pl.col("n_lists_2000").fill_null(0))
cohort = cohort.with_columns(
    (pl.col("n_lists_2000") >= 6).alias("reached_2000_v3")
)

n_reached = cohort.filter(pl.col("reached_2000_v3")).height
log.info(f"Players reaching 2000 (>=6 lists): {n_reached}/{len(cohort)} ({100*n_reached/len(cohort):.1f}%)")

# Compare with old definition (peak >= 2000)
cohort = cohort.with_columns(
    (pl.col("peak_std_rating") >= 2000).alias("reached_2000_v2")
)
n_v2 = cohort.filter(pl.col("reached_2000_v2")).height
log.info(f"V2 definition (peak >= 2000): {n_v2}/{len(cohort)} ({100*n_v2/len(cohort):.1f}%)")
log.info(f"Delta: {n_reached - n_v2} fewer with v3 definition")

log_peak()

# ============================================================
# D3-v3: Standardised ranking
# ============================================================
log.info("=== D3-v3: Standardised ranking ===")

# Pool-supply: n_active_2000+ per federation-year, share of active, share abroad
# This is expensive; compute from event_resid
er_with_fed = er.select(["player_id_hashed", "tournament_id", "start_year", "fed",
                          "host_fed", "prior_rating"]).filter(
    pl.col("start_year").is_not_null()
)

# Active 2000+ per fed-year
active_2000 = er_with_fed.filter(
    pl.col("prior_rating") >= 2000
).group_by(["fed", "start_year"]).agg(
    pl.col("player_id_hashed").n_unique().alias("n_active_2000")
)

# Total active per fed-year
active_all = er_with_fed.group_by(["fed", "start_year"]).agg(
    pl.col("player_id_hashed").n_unique().alias("n_active_all")
)

# Share abroad per fed-year (host_fed != player fed)
abroad_share = er_with_fed.with_columns(
    (pl.col("host_fed") != pl.col("fed")).alias("is_abroad")
).group_by(["fed", "start_year"]).agg(
    pl.col("is_abroad").mean().alias("share_abroad")
)

pool_supply = active_all.join(active_2000, on=["fed", "start_year"], how="left").join(
    abroad_share, on=["fed", "start_year"], how="left"
).with_columns([
    pl.col("n_active_2000").fill_null(0),
    (pl.col("n_active_2000") / pl.col("n_active_all")).alias("pct_2000"),
])

log.info(f"Pool supply table: {len(pool_supply)} fed-years")

# Join pool supply to cohort (match by first_fed and first_year)
cohort = cohort.join(
    pool_supply.select(["fed", "start_year", "n_active_2000", "pct_2000", "share_abroad"])
    .rename({"fed": "first_fed", "start_year": "first_year"}),
    on=["first_fed", "first_year"], how="left"
)

# Pooled model WITHOUT pool-supply (baseline)
pooled_base = cohort.group_by(["first_rating_band", "age_band", "first_year"]).agg(
    pl.col("reached_2000_v3").mean().alias("pooled_rate"),
    pl.len().alias("cell_n"),
)
cohort = cohort.join(pooled_base.select(["first_rating_band", "age_band", "first_year", "pooled_rate"]),
                      on=["first_rating_band", "age_band", "first_year"], how="left")

# Pooled model WITH pool-supply
# Bin pct_2000 and share_abroad into quartiles for the model
cohort = cohort.with_columns([
    pl.when(pl.col("pct_2000").is_null()).then(pl.lit("Q_NA"))
    .when(pl.col("pct_2000") < 0.02).then(pl.lit("Q1"))
    .when(pl.col("pct_2000") < 0.05).then(pl.lit("Q2"))
    .when(pl.col("pct_2000") < 0.10).then(pl.lit("Q3"))
    .otherwise(pl.lit("Q4"))
    .alias("pct_2000_bin"),
    pl.when(pl.col("share_abroad").is_null()).then(pl.lit("A_NA"))
    .when(pl.col("share_abroad") < 0.10).then(pl.lit("A1"))
    .when(pl.col("share_abroad") < 0.25).then(pl.lit("A2"))
    .when(pl.col("share_abroad") < 0.50).then(pl.lit("A3"))
    .otherwise(pl.lit("A4"))
    .alias("abroad_bin"),
])

pooled_supply = cohort.group_by(["first_rating_band", "age_band", "first_year",
                                  "pct_2000_bin", "abroad_bin"]).agg(
    pl.col("reached_2000_v3").mean().alias("pooled_rate_supply"),
    pl.len().alias("cell_n_supply"),
)
cohort = cohort.join(
    pooled_supply.select(["first_rating_band", "age_band", "first_year",
                           "pct_2000_bin", "abroad_bin", "pooled_rate_supply"]),
    on=["first_rating_band", "age_band", "first_year", "pct_2000_bin", "abroad_bin"],
    how="left"
)

# Federation ranking: >= 200 players
fed_counts = cohort.group_by("first_fed").agg(pl.len().alias("n"))
large_feds = fed_counts.filter(pl.col("n") >= 200)["first_fed"].to_list()
small_feds = fed_counts.filter(pl.col("n") < 200)["first_fed"].to_list()
log.info(f"Feds with >= 200: {len(large_feds)}, smaller: {len(small_feds)}")

# For small feds, pool by pool_region
# Add pool_region to cohort (already done from ps join)

# Compute ranking for large feds
def compute_fed_ranking(df, feds, rate_col="pooled_rate", label="base"):
    results = []
    for fed in feds:
        sub = df.filter(pl.col("first_fed") == fed)
        if len(sub) < 20:
            continue
        obs = sub["reached_2000_v3"].mean()
        pred = sub[rate_col].mean()
        excess_arr = sub["reached_2000_v3"].cast(pl.Float64).to_numpy() - sub[rate_col].to_numpy()
        pids = sub["player_hash"].to_list()
        # Drop NaN
        mask = ~np.isnan(excess_arr)
        if mask.sum() < 20:
            continue
        pt, lo, hi = poisson_bootstrap_mean(excess_arr[mask], np.array(pids)[mask])
        results.append({"entity": fed, "type": "fed", "n": len(sub),
                        "obs": obs, "pred": pred, "excess": pt,
                        "ci_lo": lo, "ci_hi": hi, "model": label})
    return results

results_base = compute_fed_ranking(cohort, large_feds, "pooled_rate", "base")
results_supply = compute_fed_ranking(cohort, large_feds, "pooled_rate_supply", "supply")

# Pool small feds by region
regions = cohort.filter(pl.col("first_fed").is_in(small_feds))["pool_region"].unique().drop_nulls().to_list()
region_results_base = []
region_results_supply = []
for region in regions:
    sub = cohort.filter(
        pl.col("first_fed").is_in(small_feds) &
        (pl.col("pool_region") == region)
    )
    if len(sub) < 20:
        continue
    obs = sub["reached_2000_v3"].mean()
    pred = sub["pooled_rate"].mean()
    excess_arr = sub["reached_2000_v3"].cast(pl.Float64).to_numpy() - sub["pooled_rate"].to_numpy()
    pids = sub["player_hash"].to_list()
    mask = ~np.isnan(excess_arr)
    if mask.sum() < 20:
        continue
    pt, lo, hi = poisson_bootstrap_mean(excess_arr[mask], np.array(pids)[mask])
    region_results_base.append({"entity": region, "type": "region", "n": len(sub),
                                 "obs": obs, "pred": pred, "excess": pt,
                                 "ci_lo": lo, "ci_hi": hi, "model": "base"})
    # Supply model
    pred_s = sub["pooled_rate_supply"].mean()
    excess_s = sub["reached_2000_v3"].cast(pl.Float64).to_numpy() - sub["pooled_rate_supply"].to_numpy()
    mask_s = ~np.isnan(excess_s)
    if mask_s.sum() >= 20:
        pt_s, lo_s, hi_s = poisson_bootstrap_mean(excess_s[mask_s], np.array(pids)[mask_s])
        region_results_supply.append({"entity": region, "type": "region", "n": len(sub),
                                       "obs": obs, "pred": pred_s, "excess": pt_s,
                                       "ci_lo": lo_s, "ci_hi": hi_s, "model": "supply"})

all_results_base = results_base + region_results_base
all_results_supply = results_supply + region_results_supply

# Sort by excess
base_df = pl.DataFrame(all_results_base).sort("excess", descending=True)
supply_df = pl.DataFrame(all_results_supply).sort("excess", descending=True)

log.info("Top 20 (base model):")
log.info(base_df.head(20).to_pandas().to_string())
log.info("Bottom 20 (base model):")
log.info(base_df.tail(20).to_pandas().to_string())

log.info("Top 20 (supply model):")
log.info(supply_df.head(20).to_pandas().to_string())

log_peak()

# ============================================================
# D6-v3: Abroad residual with baseline subtracted
# ============================================================
log.info("=== D6-v3: Abroad residual with baseline ===")

# For each federation: mean residual abroad for 1900-2100 players
# MINUS the mean residual abroad of all players of same age band, rating band, year
er_abroad = er.filter(
    (pl.col("host_fed") != pl.col("fed")) &
    pl.col("resid_per_game").is_not_null() &
    (pl.col("prior_rating") >= 1900) &
    (pl.col("prior_rating") <= 2100)
)

# Age bands
er_abroad = er_abroad.with_columns([
    pl.when(pl.col("age") < 16).then(pl.lit("<16"))
    .when(pl.col("age") < 21).then(pl.lit("16-20"))
    .when(pl.col("age") < 41).then(pl.lit("21-40"))
    .otherwise(pl.lit("41+"))
    .alias("age_band"),
    pl.when(pl.col("prior_rating") < 1950).then(pl.lit("1900-1949"))
    .otherwise(pl.lit("1950-2100"))
    .alias("rating_bin"),
])

# Global baseline: mean residual by age_band x rating_bin x year
baseline = er_abroad.group_by(["age_band", "rating_bin", "start_year"]).agg(
    pl.col("resid_per_game").mean().alias("baseline_resid")
)

er_abroad = er_abroad.join(baseline, on=["age_band", "rating_bin", "start_year"], how="left")
er_abroad = er_abroad.with_columns(
    (pl.col("resid_per_game") - pl.col("baseline_resid")).alias("adj_resid")
)

# Per federation
top_entities = base_df.head(20)["entity"].to_list()
# Also do all large feds
d6_results = []
for fed in large_feds:
    sub = er_abroad.filter(pl.col("fed") == fed)
    n = len(sub)
    if n < 10:
        d6_results.append({"fed": fed, "n": n, "raw_resid": None, "adj_resid": None,
                            "ci_lo": None, "ci_hi": None})
        continue
    vals = sub["adj_resid"].drop_nulls().to_numpy()
    pids = sub["player_id_hashed"].to_list()
    # filter nulls
    mask = ~np.isnan(vals)
    if mask.sum() < 10:
        d6_results.append({"fed": fed, "n": n, "raw_resid": None, "adj_resid": None,
                            "ci_lo": None, "ci_hi": None})
        continue
    pt, lo, hi = poisson_bootstrap_mean(vals[mask], np.array(pids)[:len(vals)][mask])
    raw = sub["resid_per_game"].drop_nulls().mean()
    d6_results.append({"fed": fed, "n": n, "raw_resid": float(raw),
                        "adj_resid": pt, "ci_lo": lo, "ci_hi": hi})
    if n >= 30:
        log.info(f"  {fed}: n={n}, raw={raw:.4f}, adj={pt:.4f} [{lo:.4f}, {hi:.4f}]")

d6_df = pl.DataFrame(d6_results)

log_peak()

# ============================================================
# Save results
# ============================================================
base_df.write_parquet(str(EXPLORE / "d_ranking_base_v3.parquet"))
supply_df.write_parquet(str(EXPLORE / "d_ranking_supply_v3.parquet"))
d6_df.write_parquet(str(EXPLORE / "d6_abroad_v3.parquet"))
log.info("Saved ranking and abroad results")

peak = log_peak()
log.info(f"Fix 3 complete. Peak RSS: {peak:.2f} GB")
