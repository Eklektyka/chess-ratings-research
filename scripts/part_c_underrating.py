"""
Part C — Are some federations underrated?
Reads: core/explore/event_resid.parquet, region_map.parquet
Writes: report/explore_C_underrating.md

C1: Mean residual per game for selected Asian federations in European-hosted events,
    by age band and rating band, with CIs. Express as expected points over 10 games.
C2: Controls: same feds at home; Europeans in Asia; pre/post March 2024.
C3: State whether effect is adult or junior for each federation.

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
        logging.FileHandler("chess_data/scripts/part_c_underrating.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

def check_memory(min_free_gb=1.0):
    mem = psutil.virtual_memory()
    free_gb = mem.available / (1024**3)
    log.info(f"Memory: {free_gb:.1f} GB free")
    if free_gb < min_free_gb:
        log.error(f"Insufficient memory"); sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss / (1024**3)
    log.info(f"RSS: {rss:.2f} GB")
    return rss

def poisson_bootstrap_mean(values, player_ids, n_reps=1000, batch_size=200):
    """Player-clustered Poisson bootstrap for mean. Returns (point, ci_lo, ci_hi)."""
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
            w = W[b][pidx]
            ws = w.sum()
            if ws > 0:
                boot.append(np.dot(w, values) / ws)
    boot = np.array(boot)
    return point, np.percentile(boot, 2.5), np.percentile(boot, 97.5)

check_memory()

from pathlib import Path
EXPLORE = Path("chess_data/core/explore")
REPORT = Path("report")

# ============================================================
# Load data
# ============================================================
log.info("Loading data...")
er = pl.read_parquet(str(EXPLORE / "event_resid.parquet"))
region_map = pl.read_parquet(str(EXPLORE / "region_map.parquet"))
log.info(f"event_resid: {len(er)}")
log_peak()

# Join host continent to event_resid
host_region = region_map.select([
    pl.col("fed").alias("host_fed"),
    pl.col("continent").alias("host_continent"),
])
er = er.join(host_region, on="host_fed", how="left")

# Join player continent/sub_region
player_region = region_map.select([
    pl.col("fed"),
    pl.col("continent").alias("player_continent"),
    pl.col("sub_region").alias("player_sub_region"),
])
er = er.join(player_region, on="fed", how="left")

# Age band and rating band columns
er = er.with_columns([
    pl.when(pl.col("age") < 16).then(pl.lit("<16"))
    .when(pl.col("age") < 21).then(pl.lit("16-20"))
    .when(pl.col("age") < 41).then(pl.lit("21-40"))
    .otherwise(pl.lit("41+"))
    .alias("age_band"),
    pl.when(pl.col("prior_rating") < 1600).then(pl.lit("<1600"))
    .when(pl.col("prior_rating") < 1800).then(pl.lit("1600-1799"))
    .when(pl.col("prior_rating") < 2000).then(pl.lit("1800-1999"))
    .when(pl.col("prior_rating") < 2200).then(pl.lit("2000-2199"))
    .when(pl.col("prior_rating") < 2400).then(pl.lit("2200-2399"))
    .otherwise(pl.lit("2400+"))
    .alias("rating_band"),
])

# Filter to rows with valid residual
er_valid = er.filter(pl.col("resid_per_game").is_not_null())
log.info(f"Rows with valid residual: {len(er_valid)}")

# Target federations
TARGET_FEDS = ["IND", "CHN", "UZB", "KAZ", "VIE", "IRI", "PHI"]
RATING_BANDS_FOCUS = ["1600-1799", "1800-1999", "2000-2199", "2200-2399"]
AGE_BANDS = ["<16", "16-20", "21-40", "41+"]

# ============================================================
# C1 — Mean residual for target feds in European events
# ============================================================
log.info("=== C1: Target federations in European events ===")

europe_events = er_valid.filter(
    pl.col("host_continent") == "Europe"
)
log.info(f"Events hosted in Europe: {len(europe_events)}")

c1_results = []
for fed_code in TARGET_FEDS:
    sub = europe_events.filter(pl.col("fed") == fed_code)
    for ab in AGE_BANDS:
        for rb in RATING_BANDS_FOCUS:
            cell = sub.filter(
                (pl.col("age_band") == ab) & (pl.col("rating_band") == rb)
            )
            n = len(cell)
            if n < 10:
                c1_results.append({
                    "fed": fed_code, "age_band": ab, "rating_band": rb,
                    "n": n, "mean_resid": None, "ci_lo": None, "ci_hi": None,
                    "points_10g": None,
                })
                continue
            vals = cell["resid_per_game"].to_numpy()
            pids = cell["player_id_hashed"].to_list()
            pt, lo, hi = poisson_bootstrap_mean(vals, pids)
            # K is typically 20 for established, 40 for new
            # resid_per_game = chg / (K * n), so to get expected points gained over 10 games:
            # points = resid_per_game * K * 10 ... but K varies
            # Better: express as "rating points gained per 10 games" = mean_resid * mean_K * 10
            mean_K = cell["K"].drop_nulls().mean() if cell["K"].drop_nulls().len() > 0 else 20
            pts_10 = pt * mean_K * 10 if mean_K else None
            c1_results.append({
                "fed": fed_code, "age_band": ab, "rating_band": rb,
                "n": n, "mean_resid": pt, "ci_lo": lo, "ci_hi": hi,
                "points_10g": pts_10,
            })
            if n >= 30:
                log.info(f"  {fed_code} {ab} {rb}: n={n}, resid={pt:.4f} [{lo:.4f}, {hi:.4f}], ~{pts_10:.1f} pts/10g")

# Also by sub-region
log.info("By Asian sub-region in Europe:")
for sr in ["South Asia", "East Asia", "Southeast Asia", "Central Asia", "West Asia"]:
    sub = europe_events.filter(pl.col("player_sub_region") == sr)
    for ab in AGE_BANDS:
        for rb in RATING_BANDS_FOCUS:
            cell = sub.filter(
                (pl.col("age_band") == ab) & (pl.col("rating_band") == rb)
            )
            n = len(cell)
            if n < 30:
                continue
            vals = cell["resid_per_game"].to_numpy()
            pids = cell["player_id_hashed"].to_list()
            pt, lo, hi = poisson_bootstrap_mean(vals, pids)
            mean_K = cell["K"].drop_nulls().mean() if cell["K"].drop_nulls().len() > 0 else 20
            pts_10 = pt * mean_K * 10 if mean_K else None
            log.info(f"  {sr} {ab} {rb}: n={n}, resid={pt:.4f} [{lo:.4f}, {hi:.4f}], ~{pts_10:.1f} pts/10g")

log_peak()

# ============================================================
# C2 — Controls
# ============================================================
log.info("=== C2: Controls ===")

# Control 1: Same federations at home
c2_home = []
for fed_code in TARGET_FEDS:
    sub = er_valid.filter(
        (pl.col("fed") == fed_code) & (pl.col("host_fed") == fed_code)
    )
    for ab in AGE_BANDS:
        for rb in RATING_BANDS_FOCUS:
            cell = sub.filter(
                (pl.col("age_band") == ab) & (pl.col("rating_band") == rb)
            )
            n = len(cell)
            if n < 10:
                continue
            vals = cell["resid_per_game"].to_numpy()
            pids = cell["player_id_hashed"].to_list()
            pt, lo, hi = poisson_bootstrap_mean(vals, pids)
            mean_K = cell["K"].drop_nulls().mean() if cell["K"].drop_nulls().len() > 0 else 20
            pts_10 = pt * mean_K * 10 if mean_K else None
            c2_home.append({
                "fed": fed_code, "age_band": ab, "rating_band": rb,
                "n": n, "mean_resid": pt, "ci_lo": lo, "ci_hi": hi,
                "points_10g": pts_10,
            })
            if n >= 30:
                log.info(f"  Home {fed_code} {ab} {rb}: n={n}, resid={pt:.4f} [{lo:.4f}, {hi:.4f}]")

# Control 2: European players in Asian events
log.info("European players in Asian events:")
c2_euro_asia = []
euro_in_asia = er_valid.filter(
    (pl.col("player_continent") == "Europe") & (pl.col("host_continent") == "Asia")
)
for ab in AGE_BANDS:
    for rb in RATING_BANDS_FOCUS:
        cell = euro_in_asia.filter(
            (pl.col("age_band") == ab) & (pl.col("rating_band") == rb)
        )
        n = len(cell)
        if n < 10:
            continue
        vals = cell["resid_per_game"].to_numpy()
        pids = cell["player_id_hashed"].to_list()
        pt, lo, hi = poisson_bootstrap_mean(vals, pids)
        mean_K = cell["K"].drop_nulls().mean() if cell["K"].drop_nulls().len() > 0 else 20
        pts_10 = pt * mean_K * 10 if mean_K else None
        c2_euro_asia.append({
            "age_band": ab, "rating_band": rb,
            "n": n, "mean_resid": pt, "ci_lo": lo, "ci_hi": hi,
            "points_10g": pts_10,
        })
        if n >= 30:
            log.info(f"  EUR→Asia {ab} {rb}: n={n}, resid={pt:.4f} [{lo:.4f}, {hi:.4f}]")

# Pre/post March 2024 comparison
log.info("Pre/post March 2024:")
c2_period = []
for period_label, date_filter in [
    ("Pre-2024", (pl.col("start_date") < "2024-03")),
    ("Post-2024", (pl.col("start_date") >= "2024-06")),
]:
    for fed_code in TARGET_FEDS:
        sub = europe_events.filter(
            (pl.col("fed") == fed_code) & date_filter
        )
        n = len(sub)
        if n < 10:
            continue
        vals = sub["resid_per_game"].to_numpy()
        pids = sub["player_id_hashed"].to_list()
        pt, lo, hi = poisson_bootstrap_mean(vals, pids)
        mean_K = sub["K"].drop_nulls().mean() if sub["K"].drop_nulls().len() > 0 else 20
        pts_10 = pt * mean_K * 10 if mean_K else None
        c2_period.append({
            "fed": fed_code, "period": period_label,
            "n": n, "mean_resid": pt, "ci_lo": lo, "ci_hi": hi,
            "points_10g": pts_10,
        })
        log.info(f"  {period_label} {fed_code}: n={n}, resid={pt:.4f} [{lo:.4f}, {hi:.4f}]")

log_peak()

# ============================================================
# C3 — Adult vs junior statement
# ============================================================
log.info("=== C3: Adult vs junior ===")

c3_results = []
for fed_code in TARGET_FEDS:
    sub = europe_events.filter(pl.col("fed") == fed_code)
    for age_group, age_filt in [("Junior (<21)", pl.col("age") < 21), ("Adult (21+)", pl.col("age") >= 21)]:
        cell = sub.filter(age_filt)
        n = len(cell)
        if n < 10:
            c3_results.append({"fed": fed_code, "group": age_group, "n": n, "mean_resid": None, "ci_lo": None, "ci_hi": None})
            continue
        vals = cell["resid_per_game"].to_numpy()
        pids = cell["player_id_hashed"].to_list()
        pt, lo, hi = poisson_bootstrap_mean(vals, pids)
        c3_results.append({"fed": fed_code, "group": age_group, "n": n, "mean_resid": pt, "ci_lo": lo, "ci_hi": hi})
        log.info(f"  {fed_code} {age_group}: n={n}, resid={pt:.4f} [{lo:.4f}, {hi:.4f}]")

log_peak()

# ============================================================
# Write report
# ============================================================
log.info("=== Writing report ===")
lines = []
lines.append("# Part C — Are Some Federations Underrated?")
lines.append("")
lines.append("*EXPLORATORY — even-half players only.*")
lines.append("")

# C1
lines.append("## C1. Target Federations in European-Hosted Events")
lines.append("")
lines.append("Mean residual per game (resid_pg = chg/(K×n)) for players of selected federations ")
lines.append("competing in European-hosted standard events, by age and rating band.")
lines.append("Positive = outperforming expectations. 'Pts/10g' = expected rating points gained over 10 games.")
lines.append("")

# Build main table
c1_df = pl.DataFrame(c1_results)
c1_sig = c1_df.filter(pl.col("n") >= 10)
if len(c1_sig) > 0:
    lines.append("| Fed | Age | Rating | N | Resid | 95% CI | Pts/10g |")
    lines.append("|-----|-----|--------|---|-------|--------|---------|")
    for row in c1_sig.sort(["fed", "age_band", "rating_band"]).iter_rows(named=True):
        if row["mean_resid"] is None:
            continue
        ci = f"[{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]"
        p10 = f"{row['points_10g']:.1f}" if row['points_10g'] else "—"
        lines.append(f"| {row['fed']} | {row['age_band']} | {row['rating_band']} | "
                    f"{row['n']} | {row['mean_resid']:.4f} | {ci} | {p10} |")
    lines.append("")

# C2
lines.append("## C2. Controls")
lines.append("")

lines.append("### Same federations at home")
lines.append("")
if c2_home:
    c2h = pl.DataFrame(c2_home).filter(pl.col("n") >= 30)
    if len(c2h) > 0:
        lines.append("| Fed | Age | Rating | N | Resid | CI | Pts/10g |")
        lines.append("|-----|-----|--------|---|-------|-----|---------|")
        for row in c2h.sort(["fed", "age_band", "rating_band"]).iter_rows(named=True):
            ci = f"[{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]"
            p10 = f"{row['points_10g']:.1f}" if row['points_10g'] else "—"
            lines.append(f"| {row['fed']} | {row['age_band']} | {row['rating_band']} | "
                        f"{row['n']} | {row['mean_resid']:.4f} | {ci} | {p10} |")
        lines.append("")

lines.append("### European players in Asian-hosted events")
lines.append("")
if c2_euro_asia:
    lines.append("| Age | Rating | N | Resid | CI | Pts/10g |")
    lines.append("|-----|--------|---|-------|-----|---------|")
    for row in sorted(c2_euro_asia, key=lambda r: (r["age_band"], r["rating_band"])):
        ci = f"[{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]"
        p10 = f"{row['points_10g']:.1f}" if row['points_10g'] else "—"
        lines.append(f"| {row['age_band']} | {row['rating_band']} | "
                    f"{row['n']} | {row['mean_resid']:.4f} | {ci} | {p10} |")
    lines.append("")

lines.append("### Pre/post March 2024")
lines.append("")
if c2_period:
    lines.append("| Fed | Period | N | Resid | CI | Pts/10g |")
    lines.append("|-----|--------|---|-------|-----|---------|")
    for row in sorted(c2_period, key=lambda r: (r["fed"], r["period"])):
        ci = f"[{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]"
        p10 = f"{row['points_10g']:.1f}" if row['points_10g'] else "—"
        lines.append(f"| {row['fed']} | {row['period']} | "
                    f"{row['n']} | {row['mean_resid']:.4f} | {ci} | {p10} |")
    lines.append("")

# C3
lines.append("## C3. Adult vs Junior Effect")
lines.append("")
lines.append("| Fed | Group | N | Resid | CI | Statement |")
lines.append("|-----|-------|---|-------|-----|-----------|")
for row in sorted(c3_results, key=lambda r: (r["fed"], r["group"])):
    if row["mean_resid"] is None:
        lines.append(f"| {row['fed']} | {row['group']} | {row['n']} | — | — | insufficient data |")
        continue
    ci = f"[{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]"
    if row["ci_lo"] > 0:
        stmt = "significant positive"
    elif row["ci_hi"] < 0:
        stmt = "significant negative"
    else:
        stmt = "not significant"
    lines.append(f"| {row['fed']} | {row['group']} | {row['n']} | {row['mean_resid']:.4f} | {ci} | {stmt} |")
lines.append("")

# Federation-level statements
lines.append("### Summary by federation")
lines.append("")
for fed_code in TARGET_FEDS:
    fed_rows = [r for r in c3_results if r["fed"] == fed_code and r["mean_resid"] is not None]
    junior = [r for r in fed_rows if "Junior" in r["group"]]
    adult = [r for r in fed_rows if "Adult" in r["group"]]
    j_sig = junior and junior[0]["ci_lo"] and junior[0]["ci_lo"] > 0
    a_sig = adult and adult[0]["ci_lo"] and adult[0]["ci_lo"] > 0
    if j_sig and a_sig:
        lines.append(f"- **{fed_code}**: positive effect for both juniors and adults")
    elif j_sig and not a_sig:
        lines.append(f"- **{fed_code}**: effect appears for juniors only")
    elif not j_sig and a_sig:
        lines.append(f"- **{fed_code}**: effect appears for adults only")
    else:
        lines.append(f"- **{fed_code}**: no significant effect")
lines.append("")

# Confirmatory
lines.append("## Confirmatory Test")
lines.append("")
lines.append("Repeat on odd-half. Key test: the sign and rough magnitude of the residual for ")
lines.append("each federation × age group cell replicates. The pre/post-2024 comparison tests ")
lines.append("whether FIDE's K-factor or rating-floor reforms changed the pattern.")
lines.append("")

report_text = "\n".join(lines)
(REPORT / "explore_C_underrating.md").write_text(report_text, encoding="utf-8")
log.info("Wrote report/explore_C_underrating.md")

peak = log_peak()
log.info(f"Part C complete. Peak RSS: {peak:.2f} GB")
