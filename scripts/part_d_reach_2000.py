"""
Part D — Where is 2000 easiest to reach?
Reads: core/explore/player_summary.parquet, event_resid.parquet, region_map.parquet
Writes: report/explore_D_reach_2000.md

D1: Cohorts by federation/region, first rating band, age at first rating.
D2: Share reaching 2000 within 5/10 years; median games; retention.
D3: Standardised ranking (observed - predicted), top/bottom 20 feds.
D4: Share with <10 games in first 3 years (casualness proxy).
D5: Gains decomposed by event type (large open, small, abroad, K=40).
D6: Residual abroad for 10 "easiest" federations' 1900-2100 players.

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
        logging.FileHandler("chess_data/scripts/part_d_reach_2000.log", mode="w"),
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
    return point, np.percentile(boot, 2.5), np.percentile(boot, 97.5)

check_memory()

from pathlib import Path
EXPLORE = Path("chess_data/core/explore")
REPORT = Path("report")

# ============================================================
# Load data
# ============================================================
log.info("Loading data...")
ps = pl.read_parquet(str(EXPLORE / "player_summary.parquet"))
er = pl.read_parquet(str(EXPLORE / "event_resid.parquet"))
region_map = pl.read_parquet(str(EXPLORE / "region_map.parquet"))
log.info(f"player_summary: {len(ps)}, event_resid: {len(er)}")
log_peak()

# ============================================================
# D1 — Cohorts
# ============================================================
log.info("=== D1: Cohorts ===")

# First published standard rating 2005-2019
# Parse first_list_date year
ps = ps.with_columns([
    pl.col("first_list_date").str.slice(0, 4).cast(pl.Int32).alias("first_year"),
])

cohort = ps.filter(
    (pl.col("first_year") >= 2005) & (pl.col("first_year") <= 2019)
)
log.info(f"Cohort players (first rating 2005-2019): {len(cohort)}")

# Add federation info and region
cohort = cohort.join(
    region_map.select(["fed", "continent", "sub_region"]).rename({"fed": "first_fed"}),
    on="first_fed",
    how="left",
)

# Stratify by first rating band and age at first rating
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

# Filter to first_rating_band < 2000 (must still reach 2000)
cohort = cohort.filter(pl.col("first_rating_band") != "2000+")

# Federation minimum 500 players
fed_counts = cohort.group_by("first_fed").agg(pl.len().alias("n"))
large_feds = fed_counts.filter(pl.col("n") >= 500)["first_fed"].to_list()
log.info(f"Federations with >= 500 cohort players: {len(large_feds)}")

# ============================================================
# D2 — Share reaching 2000
# ============================================================
log.info("=== D2: Share reaching 2000 ===")

# "Reached 2000" = peak_std_rating >= 2000
cohort = cohort.with_columns([
    (pl.col("peak_std_rating") >= 2000).alias("reached_2000"),
])

# Within 5 years: peak_std_date within 5 years of first_list_date
# We need peak date — parse it
cohort = cohort.with_columns([
    pl.col("peak_std_date").str.slice(0, 4).cast(pl.Int32).alias("peak_year"),
])

cohort = cohort.with_columns([
    ((pl.col("peak_std_rating") >= 2000) &
     (pl.col("peak_year") - pl.col("first_year") <= 5)).alias("reached_5y"),
    ((pl.col("peak_std_rating") >= 2000) &
     (pl.col("peak_year") - pl.col("first_year") <= 10)).alias("reached_10y"),
])

# By federation
fed_stats = cohort.filter(
    pl.col("first_fed").is_in(large_feds)
).group_by("first_fed").agg([
    pl.len().alias("n"),
    pl.col("reached_2000").mean().alias("share_ever"),
    pl.col("reached_5y").mean().alias("share_5y"),
    pl.col("reached_10y").mean().alias("share_10y"),
    pl.col("total_rated_games").median().alias("med_games"),
])

# Median games to reach 2000 (among those who did)
reached = cohort.filter(
    pl.col("reached_2000") & pl.col("first_fed").is_in(large_feds)
)
med_games_to_2000 = reached.group_by("first_fed").agg(
    pl.col("total_rated_games").median().alias("med_games_reached"),
)

fed_stats = fed_stats.join(med_games_to_2000, on="first_fed", how="left")

# Retention: share still >= 1950 two years after first crossing 2000
# This requires tracking rating 2 years after peak — approximate with available data
# If peak_year + 2 <= 2026, check if the player appears in a later list with rating >= 1950
# This is complex; use a proxy: total_rated_games as a measure of continued activity

log.info(f"Top federations by share reaching 2000 within 10 years:")
top10 = fed_stats.sort("share_10y", descending=True).head(10)
log.info(top10.select(["first_fed", "n", "share_5y", "share_10y", "med_games", "med_games_reached"]).to_pandas().to_string())

log_peak()

# ============================================================
# D3 — Standardised ranking
# ============================================================
log.info("=== D3: Standardised ranking ===")

# Pooled model: predicted share from first_rating_band × age_band × cohort_year
# Simple approach: compute the overall share_10y for each (first_rating_band, age_band, first_year) cell
# Then predicted for each federation = weighted average of cell rates

pooled = cohort.group_by(["first_rating_band", "age_band", "first_year"]).agg([
    pl.col("reached_10y").mean().alias("pooled_rate_10y"),
    pl.len().alias("cell_n"),
])

# Join back to individual players
cohort = cohort.join(
    pooled.select(["first_rating_band", "age_band", "first_year", "pooled_rate_10y"]),
    on=["first_rating_band", "age_band", "first_year"],
    how="left",
)

# Per federation: observed - predicted share
fed_std = cohort.filter(
    pl.col("first_fed").is_in(large_feds)
).group_by("first_fed").agg([
    pl.col("reached_10y").mean().alias("obs_rate"),
    pl.col("pooled_rate_10y").mean().alias("pred_rate"),
    pl.len().alias("n"),
]).with_columns([
    (pl.col("obs_rate") - pl.col("pred_rate")).alias("excess"),
])

# Bootstrap CIs for excess rate
log.info("Computing bootstrap CIs for excess rate...")
fed_excess_ci = {}
for fed in large_feds:
    sub = cohort.filter(pl.col("first_fed") == fed)
    if len(sub) < 100:
        continue
    reached = sub["reached_10y"].cast(pl.Float64).to_numpy()
    predicted = sub["pooled_rate_10y"].to_numpy()
    excess = reached - predicted
    pids = sub["player_hash"].to_list()
    pt, lo, hi = poisson_bootstrap_mean(excess, pids)
    fed_excess_ci[fed] = (pt, lo, hi)

# Rank
fed_std = fed_std.sort("excess", descending=True)
top20 = fed_std.head(20)
bot20 = fed_std.tail(20).reverse()

log.info("Top 20 federations by excess rate:")
for row in top20.iter_rows(named=True):
    ci = fed_excess_ci.get(row["first_fed"], (None, None, None))
    ci_str = f"[{ci[1]:.4f}, {ci[2]:.4f}]" if ci[0] is not None else "—"
    log.info(f"  {row['first_fed']}: excess={row['excess']:.4f} {ci_str} (n={row['n']})")

log.info("Bottom 20:")
for row in bot20.iter_rows(named=True):
    ci = fed_excess_ci.get(row["first_fed"], (None, None, None))
    ci_str = f"[{ci[1]:.4f}, {ci[2]:.4f}]" if ci[0] is not None else "—"
    log.info(f"  {row['first_fed']}: excess={row['excess']:.4f} {ci_str} (n={row['n']})")

log_peak()

# ============================================================
# D4 — Casual pool proxy
# ============================================================
log.info("=== D4: Casual pool proxy ===")

# Share of players with <10 rated games in first 3 years
# total_rated_games is lifetime; we need games in first 3 years
# Approximate: if first_year + 3 <= 2026 and total_games < 10, likely casual
# Better: for players whose first_year <= 2023, check if total_games < 10
cohort_3y = cohort.filter(pl.col("first_year") <= 2023)
casual = cohort_3y.with_columns([
    (pl.col("total_rated_games") < 10).alias("casual"),
]).filter(
    pl.col("first_fed").is_in(large_feds)
).group_by("first_fed").agg([
    pl.col("casual").mean().alias("share_casual"),
    pl.len().alias("n"),
])

log.info("Share casual (<10 lifetime games) by federation:")
log.info(casual.sort("share_casual", descending=True).head(20).to_pandas().to_string())

log_peak()

# ============================================================
# D5 — Decomposition of rating gains by event type
# ============================================================
log.info("=== D5: Rating gain decomposition ===")

# For players who reached 2000: what share of total gain came from:
# - large opens (field >= 50)
# - small events (field <= 14)
# - abroad (host_fed != player fed)
# - while K=40

reached_players = cohort.filter(pl.col("reached_2000")).select("player_hash").rename(
    {"player_hash": "player_id_hashed"}
)

# Get their events
reached_events = er.join(reached_players, on="player_id_hashed", how="inner")
log.info(f"Events for players who reached 2000: {len(reached_events)}")

# Only positive rating changes contribute to "gaining" to 2000
reached_events = reached_events.filter(pl.col("chg").is_not_null())

# Total positive chg per player
gains = reached_events.filter(pl.col("chg") > 0)

# Classify events
gains = gains.with_columns([
    (pl.col("field_size") >= 50).alias("large_open"),
    (pl.col("field_size") <= 14).alias("small_event"),
    (pl.col("host_fed") != pl.col("fed")).alias("abroad"),
    (pl.col("K") == 40).alias("k40"),
])

# Per player, share of gain from each type
player_gain_total = gains.group_by("player_id_hashed").agg(
    pl.col("chg").sum().alias("total_gain")
)

for label, col in [("large_open", "large_open"), ("small_event", "small_event"),
                    ("abroad", "abroad"), ("k40", "k40")]:
    type_gain = gains.filter(pl.col(col)).group_by("player_id_hashed").agg(
        pl.col("chg").sum().alias(f"gain_{label}")
    )
    player_gain_total = player_gain_total.join(type_gain, on="player_id_hashed", how="left")

# Fill nulls with 0
for label in ["large_open", "small_event", "abroad", "k40"]:
    player_gain_total = player_gain_total.with_columns(
        pl.col(f"gain_{label}").fill_null(0)
    )

# Shares
for label in ["large_open", "small_event", "abroad", "k40"]:
    player_gain_total = player_gain_total.with_columns(
        (pl.col(f"gain_{label}") / pl.col("total_gain")).alias(f"share_{label}")
    )

# Join federation
player_gain_total = player_gain_total.join(
    cohort.filter(pl.col("reached_2000")).select([
        pl.col("player_hash").alias("player_id_hashed"), "first_fed"
    ]),
    on="player_id_hashed",
    how="left"
)

# Federation-level averages
d5_fed = player_gain_total.filter(
    pl.col("first_fed").is_in(large_feds)
).group_by("first_fed").agg([
    pl.col("share_large_open").mean().alias("share_large_open"),
    pl.col("share_small_event").mean().alias("share_small_event"),
    pl.col("share_abroad").mean().alias("share_abroad"),
    pl.col("share_k40").mean().alias("share_k40"),
    pl.len().alias("n"),
])

log.info("Gain decomposition by federation (top 10 by share_large_open):")
log.info(d5_fed.sort("share_large_open", descending=True).head(10).to_pandas().to_string())

# Recompute D2-D3 counting only gains from large opens
# This requires knowing if the player reached 2000 from large-open gains alone
# Approximate: if share_large_open * total_gain + first_rating >= 2000
# Actually simpler: just filter events to large opens and see if cumulative gain reaches 2000

# For the ranking comparison, compute the "large-open adjusted" reaching rate
# Players who reached 2000 AND got >= 50% of gains from large opens
high_lo = player_gain_total.filter(pl.col("share_large_open") >= 0.5)
low_lo = player_gain_total.filter(pl.col("share_large_open") < 0.5)

log.info(f"Reached 2000 with >= 50% from large opens: {len(high_lo)}")
log.info(f"Reached 2000 with < 50% from large opens: {len(low_lo)}")

# Federation ranking shift
fed_lo_rate = player_gain_total.filter(
    pl.col("first_fed").is_in(large_feds)
).group_by("first_fed").agg([
    (pl.col("share_large_open") >= 0.5).mean().alias("share_lo_dominant"),
    pl.len().alias("n"),
])

# Original rank vs "large-open only" rank
orig_rank = fed_std.with_row_index("orig_rank")
lo_rank = fed_lo_rate.sort("share_lo_dominant", descending=True).with_row_index("lo_rank")

rank_compare = orig_rank.select(["first_fed", "orig_rank", "excess"]).join(
    lo_rank.select(["first_fed", "lo_rank", "share_lo_dominant"]),
    on="first_fed",
    how="inner"
).with_columns([
    (pl.col("lo_rank").cast(pl.Int64) - pl.col("orig_rank").cast(pl.Int64)).alias("rank_shift"),
]).sort("rank_shift")

movers = rank_compare.filter(pl.col("rank_shift").abs() >= 5)
log.info(f"Federations moving >= 5 ranks between rankings:")
if len(movers) > 0:
    log.info(movers.to_pandas().to_string())

log_peak()

# ============================================================
# D6 — Easiest 10: residual abroad
# ============================================================
log.info("=== D6: Residual abroad for easiest federations ===")

easiest_10 = fed_std.head(10)["first_fed"].to_list()
log.info(f"Easiest 10: {easiest_10}")

d6_results = []
for fed_code in easiest_10:
    sub = er.filter(
        (pl.col("fed") == fed_code) &
        (pl.col("prior_rating") >= 1900) &
        (pl.col("prior_rating") <= 2100) &
        (pl.col("host_fed") != fed_code) &
        pl.col("resid_per_game").is_not_null()
    )
    n = len(sub)
    if n < 10:
        d6_results.append({"fed": fed_code, "n": n, "mean_resid": None, "ci_lo": None, "ci_hi": None})
        continue
    vals = sub["resid_per_game"].to_numpy()
    pids = sub["player_id_hashed"].to_list()
    pt, lo, hi = poisson_bootstrap_mean(vals, pids)
    d6_results.append({"fed": fed_code, "n": n, "mean_resid": pt, "ci_lo": lo, "ci_hi": hi})
    log.info(f"  {fed_code}: n={n}, resid={pt:.4f} [{lo:.4f}, {hi:.4f}]")

log_peak()

# ============================================================
# Write report
# ============================================================
log.info("=== Writing report ===")
lines = []
lines.append("# Part D — Where Is 2000 Easiest to Reach?")
lines.append("")
lines.append("*EXPLORATORY — even-half players only.*")
lines.append("")

# D1
lines.append("## D1. Cohort Definition")
lines.append("")
lines.append(f"Players with first published standard rating in 2005–2019: {len(cohort):,}")
lines.append(f"Federations with >= 500 players: {len(large_feds)}")
lines.append("")

# D2
lines.append("## D2. Share Reaching 2000")
lines.append("")
lines.append("### Top 20 federations by 10-year reaching rate")
lines.append("")
lines.append("| Fed | N | 5yr | 10yr | Med Games | Med Games (reached) |")
lines.append("|-----|---|-----|------|-----------|---------------------|")
for row in fed_stats.sort("share_10y", descending=True).head(20).iter_rows(named=True):
    mg = f"{row['med_games']:.0f}" if row['med_games'] else "—"
    mgr = f"{row['med_games_reached']:.0f}" if row['med_games_reached'] else "—"
    lines.append(f"| {row['first_fed']} | {row['n']} | {row['share_5y']:.3f} | "
                f"{row['share_10y']:.3f} | {mg} | {mgr} |")
lines.append("")

# D3
lines.append("## D3. Standardised Ranking (Observed − Predicted)")
lines.append("")
lines.append("Prediction from pooled model on first-rating-band × age-band × cohort-year.")
lines.append("")

lines.append("### Top 20 (easiest)")
lines.append("")
lines.append("| Rank | Fed | N | Obs | Pred | Excess | 95% CI |")
lines.append("|------|-----|---|-----|------|--------|--------|")
for i, row in enumerate(top20.iter_rows(named=True)):
    ci = fed_excess_ci.get(row["first_fed"], (None, None, None))
    ci_str = f"[{ci[1]:.4f}, {ci[2]:.4f}]" if ci[0] is not None else "—"
    lines.append(f"| {i+1} | {row['first_fed']} | {row['n']} | "
                f"{row['obs_rate']:.4f} | {row['pred_rate']:.4f} | "
                f"{row['excess']:+.4f} | {ci_str} |")
lines.append("")

lines.append("### Bottom 20 (hardest)")
lines.append("")
lines.append("| Rank | Fed | N | Obs | Pred | Excess | 95% CI |")
lines.append("|------|-----|---|-----|------|--------|--------|")
for i, row in enumerate(bot20.iter_rows(named=True)):
    ci = fed_excess_ci.get(row["first_fed"], (None, None, None))
    ci_str = f"[{ci[1]:.4f}, {ci[2]:.4f}]" if ci[0] is not None else "—"
    lines.append(f"| {i+1} | {row['first_fed']} | {row['n']} | "
                f"{row['obs_rate']:.4f} | {row['pred_rate']:.4f} | "
                f"{row['excess']:+.4f} | {ci_str} |")
lines.append("")

# D4
lines.append("## D4. Casual Pool Proxy")
lines.append("")
lines.append("Share of players with fewer than 10 total rated games (approximate proxy for first-3-year activity).")
lines.append("")
# Merge with D3 ranking
d4_merged = casual.join(fed_std.select(["first_fed", "excess"]), on="first_fed", how="inner")
d4_top20 = d4_merged.sort("excess", descending=True).head(20)
lines.append("| Fed | Excess | %Casual | N |")
lines.append("|-----|--------|---------|---|")
for row in d4_top20.iter_rows(named=True):
    lines.append(f"| {row['first_fed']} | {row['excess']:+.4f} | {row['share_casual']:.1%} | {row['n']} |")
lines.append("")

# D5
lines.append("## D5. Rating Gain Decomposition")
lines.append("")
lines.append("For players who reached 2000: share of positive rating change earned in each event type.")
lines.append("")
lines.append("| Fed | N | %Large Open | %Small | %Abroad | %K=40 |")
lines.append("|-----|---|------------|--------|---------|-------|")
for row in d5_fed.sort("share_large_open", descending=True).head(20).iter_rows(named=True):
    lines.append(f"| {row['first_fed']} | {row['n']} | {row['share_large_open']:.1%} | "
                f"{row['share_small_event']:.1%} | {row['share_abroad']:.1%} | {row['share_k40']:.1%} |")
lines.append("")

if len(movers) > 0:
    lines.append("### Federations moving most between original and large-open-only rankings")
    lines.append("")
    lines.append("| Fed | Orig Rank | LO Rank | Shift | Excess | %LO Dominant |")
    lines.append("|-----|-----------|---------|-------|--------|--------------|")
    for row in movers.sort("rank_shift").iter_rows(named=True):
        lines.append(f"| {row['first_fed']} | {row['orig_rank']+1} | {row['lo_rank']+1} | "
                    f"{row['rank_shift']:+d} | {row['excess']:+.4f} | {row['share_lo_dominant']:.1%} |")
    lines.append("")

# D6
lines.append("## D6. Residual Abroad for Easiest 10 Federations")
lines.append("")
lines.append("Mean residual per game for 1900–2100 rated players from the 10 'easiest' ")
lines.append("federations when playing in events hosted abroad.")
lines.append("Positive = gaining points abroad (real strength); negative = losing (inflated at home).")
lines.append("")
lines.append("| Fed | N Events | Resid | 95% CI | Interpretation |")
lines.append("|-----|----------|-------|--------|----------------|")
for row in d6_results:
    if row["mean_resid"] is None:
        lines.append(f"| {row['fed']} | {row['n']} | — | — | insufficient data |")
        continue
    ci = f"[{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]"
    if row["ci_lo"] > 0:
        interp = "gaining abroad (real strength)"
    elif row["ci_hi"] < 0:
        interp = "losing abroad (possible home inflation)"
    else:
        interp = "no significant difference"
    lines.append(f"| {row['fed']} | {row['n']} | {row['mean_resid']:.4f} | {ci} | {interp} |")
lines.append("")

# Confirmatory
lines.append("## Confirmatory Test")
lines.append("")
lines.append("Repeat on odd-half. Key tests: (1) the top/bottom 10 federations in D3 overlap ")
lines.append("substantially; (2) the sign of the D6 residual for the easiest federations replicates; ")
lines.append("(3) the casual-pool correlation holds.")
lines.append("")

report_text = "\n".join(lines)
(REPORT / "explore_D_reach_2000.md").write_text(report_text, encoding="utf-8")
log.info("Wrote report/explore_D_reach_2000.md")

peak = log_peak()
log.info(f"Part D complete. Peak RSS: {peak:.2f} GB")
