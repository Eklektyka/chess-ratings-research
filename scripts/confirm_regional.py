"""
EX-4 Confirmatory: Regional underrating on the ODD half.
Registration commit: EX-4 (committed before this script runs).

H1 India within-player diff > 0 and >= 0.05
H2 China within-player diff > 0
H3 European intra-Europe baseline <= 0
H4 India post-reform < pre-reform
H5 Myanmar abroad residual <= 0 (negative control)
Report-only: UZB, KAZ, VIE, IRI
Rating-point offset for IND, CHN.
"""

import os, sys, logging, psutil, json, math
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/confirm_regional.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

def check_memory(min_free_gb=1.0):
    mem = psutil.virtual_memory()
    free_gb = mem.available / (1024**3)
    log.info(f"Memory: {free_gb:.1f} GB free of {mem.total/(1024**3):.1f} GB")
    if free_gb < min_free_gb:
        log.error(f"Insufficient memory: {free_gb:.1f} GB"); sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss / (1024**3)
    log.info(f"RSS: {rss:.2f} GB")
    return rss

ODD_DIGITS = list("13579bdf")

def is_odd_half(col):
    return pl.col(col).str.slice(-1).is_in(ODD_DIGITS)

def poisson_bootstrap_mean(values, player_ids, n_reps=2000, batch_size=200):
    """Player-clustered Poisson bootstrap. Returns (point, ci_lo, ci_hi)."""
    values = np.asarray(values, dtype=float)
    mask = ~np.isnan(values)
    values = values[mask]
    player_ids = np.asarray(player_ids)[mask] if hasattr(player_ids, '__len__') else np.asarray(player_ids)[mask]
    if len(values) < 2:
        return float('nan'), float('nan'), float('nan')
    point = float(np.mean(values))
    unique_players = np.unique(player_ids)
    player_map = {p: i for i, p in enumerate(unique_players)}
    pidx = np.array([player_map[p] for p in player_ids])
    n_p = len(unique_players)
    rng = np.random.default_rng(99)  # different seed from exploratory (42)
    boot = []
    for start in range(0, n_reps, batch_size):
        bn = min(batch_size, n_reps - start)
        W = rng.poisson(1, size=(bn, n_p)).astype(float)
        for b in range(bn):
            w = W[b][pidx]; ws = w.sum()
            if ws > 0:
                boot.append(float(np.dot(w, values) / ws))
    boot = np.array(boot)
    return point, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

check_memory()

from pathlib import Path
EXPLORE = Path("chess_data/core/explore")
CONFIRM = Path("chess_data/core/confirm")
CONFIRM.mkdir(exist_ok=True)
CORE = Path("chess_data/core")

# ============================================================
# Load odd-half event_resid (built by confirm_build_odd.py)
# ============================================================
log.info("Loading odd-half event_resid...")
er = pl.read_parquet(str(CONFIRM / "event_resid_odd.parquet"))
log.info(f"Odd-half event_resid: {len(er)}")

# Load region map
region_map = pl.read_parquet(str(EXPLORE / "region_map.parquet"))

# Join continents
er = er.join(
    region_map.select(["fed", pl.col("continent").alias("host_cont")]).rename({"fed": "host_fed"}),
    on="host_fed", how="left"
).join(
    region_map.select(["fed", pl.col("continent").alias("player_cont")]),
    on="fed", how="left"
)

# Filter to valid residuals
er = er.filter(pl.col("resid_per_game").is_not_null())
log.info(f"Odd-half with valid residual: {len(er)}")

# Add classification columns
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
    pl.when(pl.col("start_date") < "2024-03").then(pl.lit("pre"))
    .when(pl.col("start_date") >= "2024-06").then(pl.lit("post"))
    .otherwise(pl.lit("transition"))
    .alias("period"),
])

log_peak()

# ============================================================
# Within-player paired analysis helper
# ============================================================
def within_player(df, label):
    """Compute within-player (abroad − home) for players with both in same year."""
    home = df.filter(pl.col("is_home")).group_by(
        ["player_id_hashed", "start_year", "age_band", "rating_band"]
    ).agg(pl.col("resid_per_game").mean().alias("resid_home"),
           pl.len().alias("n_home"))

    abroad = df.filter(pl.col("is_abroad")).group_by(
        ["player_id_hashed", "start_year", "age_band", "rating_band"]
    ).agg(pl.col("resid_per_game").mean().alias("resid_abroad"),
           pl.len().alias("n_abroad"))

    paired = home.join(abroad,
        on=["player_id_hashed", "start_year", "age_band", "rating_band"],
        how="inner"
    ).with_columns(
        (pl.col("resid_abroad") - pl.col("resid_home")).alias("diff")
    )

    results = {}
    # Overall
    if len(paired) >= 5:
        vals = paired["diff"].to_numpy()
        pids = paired["player_id_hashed"].to_list()
        pt, lo, hi = poisson_bootstrap_mean(vals, pids)
        results["all"] = {"n_pairs": len(paired),
                          "n_players": paired["player_id_hashed"].n_unique(),
                          "diff": pt, "ci_lo": lo, "ci_hi": hi}
        log.info(f"  {label} all: n={len(paired)} pairs ({paired['player_id_hashed'].n_unique()} players), "
                 f"diff={pt:.4f} [{lo:.4f}, {hi:.4f}]")

    # By age band
    for ab in ["<16", "16-20", "21-40", "41+"]:
        sub = paired.filter(pl.col("age_band") == ab)
        if len(sub) >= 5:
            vals = sub["diff"].to_numpy()
            pids = sub["player_id_hashed"].to_list()
            pt, lo, hi = poisson_bootstrap_mean(vals, pids)
            results[ab] = {"n_pairs": len(sub),
                           "n_players": sub["player_id_hashed"].n_unique(),
                           "diff": pt, "ci_lo": lo, "ci_hi": hi}
            log.info(f"  {label} {ab}: n={len(sub)}, diff={pt:.4f} [{lo:.4f}, {hi:.4f}]")

    return results, paired

# ============================================================
# H1 — India
# ============================================================
log.info("=== H1: India ===")
ind = er.filter(pl.col("fed") == "IND")
h1_results, h1_paired = within_player(ind, "IND")

h1_pass = False
if "all" in h1_results:
    r = h1_results["all"]
    h1_pass = r["ci_lo"] > 0 and r["diff"] >= 0.05
    log.info(f"H1 verdict: {'PASS' if h1_pass else 'FAIL'} "
             f"(diff={r['diff']:.4f}, CI=[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}], threshold >=0.05)")

# ============================================================
# H2 — China
# ============================================================
log.info("=== H2: China ===")
chn = er.filter(pl.col("fed") == "CHN")
h2_results, h2_paired = within_player(chn, "CHN")

h2_pass = False
if "all" in h2_results:
    r = h2_results["all"]
    h2_pass = r["ci_lo"] > 0
    log.info(f"H2 verdict: {'PASS' if h2_pass else 'FAIL'} "
             f"(diff={r['diff']:.4f}, CI=[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}])")

# ============================================================
# H3 — European baseline
# ============================================================
log.info("=== H3: European intra-Europe baseline ===")
# European players travelling within Europe (host in Europe, player in Europe, host != player fed)
eur_intra = er.filter(
    (pl.col("player_cont") == "Europe") &
    (pl.col("host_cont") == "Europe")
)
h3_results, h3_paired = within_player(eur_intra, "EUR_intra")

h3_pass = False
h3_baseline = 0.0
if "all" in h3_results:
    r = h3_results["all"]
    h3_pass = r["ci_hi"] <= 0 or r["diff"] <= 0
    h3_baseline = r["diff"]
    log.info(f"H3 verdict: {'PASS' if h3_pass else 'FAIL'} "
             f"(diff={r['diff']:.4f}, CI=[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}])")

# Headline: India minus baseline
if "all" in h1_results and "all" in h3_results:
    headline = h1_results["all"]["diff"] - h3_baseline
    # Bootstrap the difference
    if len(h1_paired) >= 5 and len(h3_paired) >= 5:
        h1_vals = h1_paired["diff"].to_numpy()
        h1_pids = h1_paired["player_id_hashed"].to_list()
        h3_vals = h3_paired["diff"].to_numpy()
        h3_pids = h3_paired["player_id_hashed"].to_list()
        # Independent bootstrap for the difference
        rng = np.random.default_rng(99)
        boot_diff = []
        for _ in range(2000):
            # India
            u1 = np.unique(h1_pids)
            w1 = rng.poisson(1, size=len(u1)).astype(float)
            m1 = {p: i for i, p in enumerate(u1)}
            idx1 = np.array([m1[p] for p in h1_pids])
            ww1 = w1[idx1]; s1 = ww1.sum()
            # Europe
            u3 = np.unique(h3_pids)
            w3 = rng.poisson(1, size=len(u3)).astype(float)
            m3 = {p: i for i, p in enumerate(u3)}
            idx3 = np.array([m3[p] for p in h3_pids])
            ww3 = w3[idx3]; s3 = ww3.sum()
            if s1 > 0 and s3 > 0:
                boot_diff.append(np.dot(ww1, h1_vals)/s1 - np.dot(ww3, h3_vals)/s3)
        boot_diff = np.array(boot_diff)
        hl_lo, hl_hi = np.percentile(boot_diff, [2.5, 97.5])
        log.info(f"Headline (IND minus EUR baseline): {headline:.4f} [{hl_lo:.4f}, {hl_hi:.4f}]")

log_peak()

# ============================================================
# H4 — Reform effect
# ============================================================
log.info("=== H4: India reform (pre vs post March 2024) ===")
ind_pre = er.filter((pl.col("fed") == "IND") & (pl.col("period") == "pre"))
ind_post = er.filter((pl.col("fed") == "IND") & (pl.col("period") == "post"))

h4_pre, h4_pre_paired = within_player(ind_pre, "IND_pre")
h4_post, h4_post_paired = within_player(ind_post, "IND_post")

h4_pass = False
if "all" in h4_pre and "all" in h4_post:
    pre_d = h4_pre["all"]["diff"]
    post_d = h4_post["all"]["diff"]
    # Bootstrap the (pre - post) difference
    rng = np.random.default_rng(99)
    boot_reform = []
    pre_vals = h4_pre_paired["diff"].to_numpy()
    pre_pids = h4_pre_paired["player_id_hashed"].to_list()
    post_vals = h4_post_paired["diff"].to_numpy()
    post_pids = h4_post_paired["player_id_hashed"].to_list()
    for _ in range(2000):
        up = np.unique(pre_pids)
        wp = rng.poisson(1, size=len(up)).astype(float)
        mp = {p: i for i, p in enumerate(up)}
        idxp = np.array([mp[p] for p in pre_pids])
        wwp = wp[idxp]; sp = wwp.sum()
        uq = np.unique(post_pids)
        wq = rng.poisson(1, size=len(uq)).astype(float)
        mq = {p: i for i, p in enumerate(uq)}
        idxq = np.array([mq[p] for p in post_pids])
        wwq = wq[idxq]; sq = wwq.sum()
        if sp > 0 and sq > 0:
            boot_reform.append(np.dot(wwp, pre_vals)/sp - np.dot(wwq, post_vals)/sq)
    boot_reform = np.array(boot_reform)
    reform_pt = pre_d - post_d
    rf_lo, rf_hi = np.percentile(boot_reform, [2.5, 97.5])
    h4_pass = reform_pt > 0 and rf_lo > 0
    log.info(f"H4: pre={pre_d:.4f}, post={post_d:.4f}, diff={reform_pt:.4f} [{rf_lo:.4f}, {rf_hi:.4f}]")
    log.info(f"H4 verdict: {'PASS' if h4_pass else 'FAIL'}")
elif "all" in h4_pre:
    log.info(f"H4: pre={h4_pre['all']['diff']:.4f}, post: insufficient data")
    log.info("H4 verdict: FAIL (insufficient post-reform data)")
else:
    log.info("H4 verdict: FAIL (insufficient data)")

log_peak()

# ============================================================
# H5 — Myanmar negative control
# ============================================================
log.info("=== H5: Myanmar abroad residual ===")
mya_abroad = er.filter(
    (pl.col("fed") == "MYA") & pl.col("is_abroad") &
    (pl.col("prior_rating") >= 1900) & (pl.col("prior_rating") <= 2100)
)

# Baseline: all travellers' mean residual by age_band x rating_band x start_year
all_abroad = er.filter(pl.col("is_abroad"))
baseline = all_abroad.group_by(["age_band", "rating_band", "start_year"]).agg(
    pl.col("resid_per_game").mean().alias("baseline_resid")
)

mya_adj = mya_abroad.join(baseline, on=["age_band", "rating_band", "start_year"], how="left")
mya_adj = mya_adj.with_columns(
    (pl.col("resid_per_game") - pl.col("baseline_resid")).alias("adj_resid")
).filter(pl.col("adj_resid").is_not_null())

h5_pass = False
if len(mya_adj) >= 5:
    vals = mya_adj["adj_resid"].to_numpy()
    pids = mya_adj["player_id_hashed"].to_list()
    pt, lo, hi = poisson_bootstrap_mean(vals, pids)
    h5_pass = hi <= 0
    log.info(f"H5: MYA adj_resid={pt:.4f} [{lo:.4f}, {hi:.4f}], n={len(mya_adj)}")
    log.info(f"H5 verdict: {'PASS' if h5_pass else 'FAIL'}")
else:
    log.info(f"H5: MYA n={len(mya_adj)}, insufficient data")
    log.info("H5 verdict: FAIL (insufficient data)")

log_peak()

# ============================================================
# Report-only: UZB, KAZ, VIE, IRI
# ============================================================
log.info("=== Report-only: UZB, KAZ, VIE, IRI ===")
report_only = {}
for fed_code in ["UZB", "KAZ", "VIE", "IRI"]:
    sub = er.filter(pl.col("fed") == fed_code)
    res, _ = within_player(sub, fed_code)
    report_only[fed_code] = res

log_peak()

# ============================================================
# Rating-point offset
# ============================================================
log.info("=== Rating-point offset ===")

def fide_expected(rating_diff):
    """FIDE expected score: 1 / (1 + 10^(-d/400))"""
    return 1.0 / (1.0 + 10.0 ** (-rating_diff / 400.0))

def compute_offset(df, label):
    """Find d that zeroes mean residual. df must have prior_rating, rc, w, n."""
    df_np = df.select(["player_id_hashed", "prior_rating", "rc", "w", "n",
                        "age_band", "start_date"]).to_pandas()
    pr = df_np["prior_rating"].values.astype(float)
    rc = df_np["rc"].values.astype(float)
    w = df_np["w"].values.astype(float)
    n = df_np["n"].values.astype(float)
    pids = df_np["player_id_hashed"].values

    results = {}
    # For each d, compute adjusted residual
    d_range = np.arange(0, 205, 5)
    mean_resids = []
    for d in d_range:
        exp_score = fide_expected(pr + d - rc)
        adj_resid = (w / n) - exp_score
        mean_resids.append(np.mean(adj_resid))
    mean_resids = np.array(mean_resids)

    # Find d where mean residual crosses zero
    # Linear interpolation
    d_star = None
    for i in range(len(mean_resids) - 1):
        if mean_resids[i] >= 0 and mean_resids[i+1] < 0:
            # Interpolate
            d_star = d_range[i] + (0 - mean_resids[i]) / (mean_resids[i+1] - mean_resids[i]) * 5
            break
    if d_star is None:
        if mean_resids[-1] > 0:
            d_star = 200.0  # still positive at d=200
        else:
            d_star = 0.0

    # Bootstrap CI for d_star
    rng = np.random.default_rng(99)
    unique_p = np.unique(pids)
    p_map = {p: i for i, p in enumerate(unique_p)}
    pidx = np.array([p_map[p] for p in pids], dtype=np.intp)
    n_p = len(unique_p)
    boot_d = []
    for _ in range(2000):
        wt = rng.poisson(1, size=n_p).astype(float)
        ww = wt[pidx]
        ws = ww.sum()
        if ws == 0:
            continue
        for d in d_range:
            exp_s = fide_expected(pr + d - rc)
            adj_r = (w / n) - exp_s
            wmean = np.dot(ww, adj_r) / ws
            if d == 0:
                prev_wmean = wmean
                continue
            if prev_wmean >= 0 and wmean < 0:
                d_b = (d - 5) + (0 - prev_wmean) / (wmean - prev_wmean) * 5
                boot_d.append(d_b)
                break
            prev_wmean = wmean
        else:
            boot_d.append(200.0 if prev_wmean > 0 else 0.0)

    boot_d = np.array(boot_d)
    d_lo, d_hi = np.percentile(boot_d, [2.5, 97.5])

    log.info(f"  {label}: d*={d_star:.1f} [{d_lo:.1f}, {d_hi:.1f}]")
    return {"d_star": round(float(d_star), 1),
            "ci_lo": round(float(d_lo), 1),
            "ci_hi": round(float(d_hi), 1),
            "n": len(df_np)}

# IND in European events — use the FULL er (before resid_per_game filter)
# since the offset only needs w, n, prior_rating, rc
er_full = pl.read_parquet(str(CONFIRM / "event_resid_odd.parquet"))
er_full = er_full.join(
    region_map.select(["fed", pl.col("continent").alias("host_cont")]).rename({"fed": "host_fed"}),
    on="host_fed", how="left"
).with_columns([
    pl.when(pl.col("age") < 16).then(pl.lit("<16"))
    .when(pl.col("age") < 21).then(pl.lit("16-20"))
    .when(pl.col("age") < 41).then(pl.lit("21-40"))
    .otherwise(pl.lit("41+"))
    .alias("age_band"),
    pl.when(pl.col("start_date") < "2024-03").then(pl.lit("pre"))
    .when(pl.col("start_date") >= "2024-06").then(pl.lit("post"))
    .otherwise(pl.lit("transition"))
    .alias("period"),
])

ind_eur = er_full.filter(
    (pl.col("fed") == "IND") & (pl.col("host_cont") == "Europe") &
    pl.col("prior_rating").is_not_null() & pl.col("rc").is_not_null() &
    pl.col("w").is_not_null() & (pl.col("n") >= 5)
)

offset_results = {}
# IND overall
log.info("IND in Europe:")
offset_results["IND_all"] = compute_offset(ind_eur, "IND_all")

# IND by age band
for ab in ["<16", "16-20", "21-40", "41+"]:
    sub = ind_eur.filter(pl.col("age_band") == ab)
    if len(sub) >= 20:
        offset_results[f"IND_{ab}"] = compute_offset(sub, f"IND_{ab}")

# IND by period
for period, plabel in [("pre", "IND_pre"), ("post", "IND_post")]:
    sub = ind_eur.filter(pl.col("period") == period)
    if len(sub) >= 20:
        offset_results[plabel] = compute_offset(sub, plabel)

# CHN in European events
chn_eur = er_full.filter(
    (pl.col("fed") == "CHN") & (pl.col("host_cont") == "Europe") &
    pl.col("prior_rating").is_not_null() & pl.col("rc").is_not_null() &
    pl.col("w").is_not_null() & (pl.col("n") >= 5)
)
log.info("CHN in Europe:")
offset_results["CHN_all"] = compute_offset(chn_eur, "CHN_all")
for ab in ["<16", "16-20", "21-40", "41+"]:
    sub = chn_eur.filter(pl.col("age_band") == ab)
    if len(sub) >= 20:
        offset_results[f"CHN_{ab}"] = compute_offset(sub, f"CHN_{ab}")

log_peak()

# ============================================================
# Save all results as JSON for the report writer
# ============================================================
all_results = {
    "h1": h1_results, "h1_pass": h1_pass,
    "h2": h2_results, "h2_pass": h2_pass,
    "h3": h3_results, "h3_pass": h3_pass, "h3_baseline": h3_baseline,
    "headline": {"diff": float(headline) if 'headline' in dir() else None,
                 "ci_lo": float(hl_lo) if 'hl_lo' in dir() else None,
                 "ci_hi": float(hl_hi) if 'hl_hi' in dir() else None},
    "h4_pre": h4_pre, "h4_post": h4_post, "h4_pass": h4_pass,
    "h4_reform": {"diff": float(reform_pt) if 'reform_pt' in dir() else None,
                  "ci_lo": float(rf_lo) if 'rf_lo' in dir() else None,
                  "ci_hi": float(rf_hi) if 'rf_hi' in dir() else None},
    "h5": {"n": len(mya_adj), "adj_resid": float(pt) if len(mya_adj) >= 5 else None,
           "ci_lo": float(lo) if len(mya_adj) >= 5 else None,
           "ci_hi": float(hi) if len(mya_adj) >= 5 else None},
    "h5_pass": h5_pass,
    "report_only": report_only,
    "offset": offset_results,
}

# Write as JSON
import json

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

with open(str(CONFIRM / "confirm_regional_results.json"), "w") as f:
    json.dump(all_results, f, indent=2, cls=NpEncoder)

log.info("Saved confirm_regional_results.json")

peak = log_peak()
log.info(f"Confirmatory analysis complete. Peak RSS: {peak:.2f} GB")

# Print summary
log.info("=== VERDICTS ===")
log.info(f"H1 India:    {'PASS' if h1_pass else 'FAIL'}")
log.info(f"H2 China:    {'PASS' if h2_pass else 'FAIL'}")
log.info(f"H3 EUR base: {'PASS' if h3_pass else 'FAIL'}")
log.info(f"H4 Reform:   {'PASS' if h4_pass else 'FAIL'}")
log.info(f"H5 Myanmar:  {'PASS' if h5_pass else 'FAIL'}")
