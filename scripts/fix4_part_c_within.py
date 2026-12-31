"""
Fix 4 — Part C within-player paired analysis.

7) For players with >= 1 event at home and >= 1 abroad in the same calendar year:
   within-player (abroad − home) residual, by fed, age band, rating band.
   Also European players (abroad in Asia − home).
   Also German players in France (neutral pair).
8) Pre/post March 2024 comparison.
"""

import os, sys, logging, psutil
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/fix4_part_c_within.log", mode="w"),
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
EXPLORE = Path("chess_data/core/explore")
REPORT = Path("report")

# ============================================================
# Load
# ============================================================
log.info("Loading data...")
er = pl.read_parquet(str(EXPLORE / "event_resid.parquet"))
region_map = pl.read_parquet(str(EXPLORE / "region_map.parquet"))
log.info(f"event_resid: {len(er)}")

# Join host and player continents
er = er.join(
    region_map.select(["fed", pl.col("continent").alias("host_cont")]).rename({"fed": "host_fed"}),
    on="host_fed", how="left"
).join(
    region_map.select(["fed", pl.col("continent").alias("player_cont")]),
    on="fed", how="left"
)

# Filter to valid residuals
er = er.filter(pl.col("resid_per_game").is_not_null())

# Classify home/abroad
er = er.with_columns([
    (pl.col("host_fed") == pl.col("fed")).alias("is_home"),
    (pl.col("host_fed") != pl.col("fed")).alias("is_abroad"),
    pl.when(pl.col("age") < 16).then(pl.lit("<16"))
    .when(pl.col("age") < 21).then(pl.lit("16-20"))
    .when(pl.col("age") < 41).then(pl.lit("21-40"))
    .otherwise(pl.lit("41+"))
    .alias("age_band"),
    pl.when(pl.col("prior_rating") < 1800).then(pl.lit("<1800"))
    .when(pl.col("prior_rating") < 2000).then(pl.lit("1800-1999"))
    .when(pl.col("prior_rating") < 2200).then(pl.lit("2000-2199"))
    .when(pl.col("prior_rating") < 2400).then(pl.lit("2200-2399"))
    .otherwise(pl.lit("2400+"))
    .alias("rating_band"),
    pl.when(pl.col("start_date") < "2024-03").then(pl.lit("pre_2024"))
    .when(pl.col("start_date") >= "2024-06").then(pl.lit("post_2024"))
    .otherwise(pl.lit("transition"))
    .alias("period"),
])

log_peak()

# ============================================================
# Within-player paired analysis
# ============================================================
log.info("=== Within-player paired analysis ===")

TARGET_FEDS = ["IND", "CHN", "UZB", "KAZ", "VIE", "IRI", "PHI"]
RATING_BANDS = ["<1800", "1800-1999", "2000-2199", "2200-2399"]
AGE_BANDS = ["<16", "16-20", "21-40", "41+"]

def within_player_analysis(df, fed_filter, label, abroad_filter=None):
    """Compute within-player (abroad - home) for players with both in same year."""
    if abroad_filter is not None:
        sub = df.filter(fed_filter & abroad_filter)
    else:
        sub = df.filter(fed_filter)

    # For each player-year, compute mean resid at home and abroad
    home = sub.filter(pl.col("is_home")).group_by(
        ["player_id_hashed", "start_year", "age_band", "rating_band"]
    ).agg(
        pl.col("resid_per_game").mean().alias("resid_home"),
        pl.len().alias("n_home"),
    )

    abroad = sub.filter(pl.col("is_abroad")).group_by(
        ["player_id_hashed", "start_year", "age_band", "rating_band"]
    ).agg(
        pl.col("resid_per_game").mean().alias("resid_abroad"),
        pl.len().alias("n_abroad"),
    )

    paired = home.join(abroad, on=["player_id_hashed", "start_year", "age_band", "rating_band"],
                        how="inner")
    paired = paired.with_columns(
        (pl.col("resid_abroad") - pl.col("resid_home")).alias("diff")
    )

    results = []
    # Overall
    if len(paired) >= 10:
        vals = paired["diff"].to_numpy()
        pids = paired["player_id_hashed"].to_list()
        pt, lo, hi = poisson_bootstrap_mean(vals, pids)
        results.append({"group": f"{label} (all)", "age_band": "all", "rating_band": "all",
                        "n_pairs": len(paired), "n_players": paired["player_id_hashed"].n_unique(),
                        "diff": pt, "ci_lo": lo, "ci_hi": hi})
        log.info(f"  {label} all: n={len(paired)} pairs, diff={pt:.4f} [{lo:.4f}, {hi:.4f}]")

    # By age band
    for ab in AGE_BANDS:
        sub_ab = paired.filter(pl.col("age_band") == ab)
        if len(sub_ab) >= 10:
            vals = sub_ab["diff"].to_numpy()
            pids = sub_ab["player_id_hashed"].to_list()
            pt, lo, hi = poisson_bootstrap_mean(vals, pids)
            results.append({"group": label, "age_band": ab, "rating_band": "all",
                            "n_pairs": len(sub_ab), "n_players": sub_ab["player_id_hashed"].n_unique(),
                            "diff": pt, "ci_lo": lo, "ci_hi": hi})
            log.info(f"  {label} {ab}: n={len(sub_ab)}, diff={pt:.4f} [{lo:.4f}, {hi:.4f}]")

    # By age x rating
    for ab in AGE_BANDS:
        for rb in RATING_BANDS:
            sub_ar = paired.filter((pl.col("age_band") == ab) & (pl.col("rating_band") == rb))
            if len(sub_ar) >= 10:
                vals = sub_ar["diff"].to_numpy()
                pids = sub_ar["player_id_hashed"].to_list()
                pt, lo, hi = poisson_bootstrap_mean(vals, pids)
                results.append({"group": label, "age_band": ab, "rating_band": rb,
                                "n_pairs": len(sub_ar),
                                "n_players": sub_ar["player_id_hashed"].n_unique(),
                                "diff": pt, "ci_lo": lo, "ci_hi": hi})

    return results, paired

# Target federations
all_within = []
for fed_code in TARGET_FEDS:
    results, _ = within_player_analysis(
        er, pl.col("fed") == fed_code, fed_code
    )
    all_within.extend(results)

# European players (abroad in Asia - home)
log.info("European players (abroad in Asia vs home):")
euro_results, _ = within_player_analysis(
    er,
    (pl.col("player_cont") == "Europe"),
    "EUR→Asia",
    abroad_filter=(pl.col("host_cont") == "Asia")
)
all_within.extend(euro_results)

# German players in France (neutral pair)
log.info("German players in France vs home:")
# Need to handle: home = host_fed == GER, abroad = host_fed == FRA
ger_df = er.filter(pl.col("fed") == "GER")
home_ger = ger_df.filter(pl.col("host_fed") == "GER").group_by(
    ["player_id_hashed", "start_year", "age_band", "rating_band"]
).agg(pl.col("resid_per_game").mean().alias("resid_home"), pl.len().alias("n_home"))

abroad_fra = ger_df.filter(pl.col("host_fed") == "FRA").group_by(
    ["player_id_hashed", "start_year", "age_band", "rating_band"]
).agg(pl.col("resid_per_game").mean().alias("resid_abroad"), pl.len().alias("n_abroad"))

ger_fra = home_ger.join(abroad_fra, on=["player_id_hashed", "start_year", "age_band", "rating_band"],
                         how="inner")
ger_fra = ger_fra.with_columns((pl.col("resid_abroad") - pl.col("resid_home")).alias("diff"))

if len(ger_fra) >= 10:
    vals = ger_fra["diff"].to_numpy()
    pids = ger_fra["player_id_hashed"].to_list()
    pt, lo, hi = poisson_bootstrap_mean(vals, pids)
    all_within.append({"group": "GER→FRA", "age_band": "all", "rating_band": "all",
                        "n_pairs": len(ger_fra), "n_players": ger_fra["player_id_hashed"].n_unique(),
                        "diff": pt, "ci_lo": lo, "ci_hi": hi})
    log.info(f"  GER→FRA: n={len(ger_fra)} pairs, diff={pt:.4f} [{lo:.4f}, {hi:.4f}]")

log_peak()

# ============================================================
# Pre/post March 2024
# ============================================================
log.info("=== Pre/post March 2024 ===")

period_results = []
for period_label in ["pre_2024", "post_2024"]:
    er_period = er.filter(pl.col("period") == period_label)
    for fed_code in TARGET_FEDS:
        results, _ = within_player_analysis(
            er_period, pl.col("fed") == fed_code, f"{fed_code}_{period_label}"
        )
        for r in results:
            r["period"] = period_label
        period_results.extend(results)

log_peak()

# ============================================================
# Save results
# ============================================================
within_df = pl.DataFrame(all_within)
within_df.write_parquet(str(EXPLORE / "c_within_player_v3.parquet"))
if period_results:
    period_df = pl.DataFrame(period_results)
    period_df.write_parquet(str(EXPLORE / "c_within_period_v3.parquet"))

log.info("Saved within-player results")

peak = log_peak()
log.info(f"Fix 4 complete. Peak RSS: {peak:.2f} GB")
