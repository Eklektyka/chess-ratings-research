"""
CM Route Analysis — the least demanding path to Candidate Master
for a European-federation player. EXPLORATORY.
"""

import os, sys, logging, psutil, re, json, math
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("chess_data/scripts/cm_route.log", mode="w"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

def check_memory(min_free_gb=1.0):
    mem = psutil.virtual_memory()
    log.info(f"Memory: {mem.available/1024**3:.1f} GB free")
    if mem.available/1024**3 < min_free_gb: log.error("OOM"); sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss/1024**3; log.info(f"RSS: {rss:.2f} GB"); return rss

def fide_expected(d):
    return 1.0/(1.0+10.0**(-np.clip(d,-400,400)/400.0))

def pb(values, pids, n_reps=1000, bs=200):
    v = np.asarray(values, dtype=float); m = ~np.isnan(v)
    v, pa = v[m], np.asarray(pids)[m]
    if len(v)<2: return float('nan'),float('nan'),float('nan')
    pt = float(np.mean(v))
    up = np.unique(pa); pm = {p:i for i,p in enumerate(up)}
    idx = np.array([pm[p] for p in pa], dtype=np.intp); n_p = len(up)
    rng = np.random.default_rng(42); boot=[]
    for s in range(0,n_reps,bs):
        bn = min(bs,n_reps-s); W = rng.poisson(1,size=(bn,n_p)).astype(float)
        for b in range(bn):
            w=W[b][idx]; ws=w.sum()
            if ws>0: boot.append(float(np.dot(w,v)/ws))
    boot = np.array(boot)
    return pt, float(np.percentile(boot,2.5)), float(np.percentile(boot,97.5))

check_memory()
from pathlib import Path

EXPLORE = Path("chess_data/core/explore")
CM_ROUTE = EXPLORE / "cm_route"
CM_ROUTE.mkdir(exist_ok=True)
CORE = Path("chess_data/core")

# ============================================================
# Load data
# ============================================================
log.info("Loading...")
ps = pl.read_parquet(str(EXPLORE / "player_summary.parquet"))  # even-half but we can use both
# For both halves: use the event_resid which is even-half only for detailed data,
# and the full tournament results for broader coverage
er = pl.read_parquet(str(EXPLORE / "event_resid.parquet"))
region_map = pl.read_parquet(str(EXPLORE / "region_map.parquet"))
title_spans = pl.read_parquet(str(CORE / "player_title_spans.parquet"))

# European federations
eur_feds = region_map.filter(pl.col("continent") == "Europe")["fed"].to_list()
log.info(f"European feds: {len(eur_feds)}")

# Join continent to event_resid
er = er.join(region_map.select(["fed", pl.col("continent").alias("player_cont")]),
              on="fed", how="left")
log.info(f"event_resid: {len(er)}, player_summary: {len(ps)}")
log_peak()

# ============================================================
# PART 1.1 — Base rates: 2000 → 2200 for European players
# ============================================================
log.info("=== Part 1.1: Base rates ===")

# Players first rated 2013-06+, European federation
eur_ps = ps.filter(
    pl.col("first_fed").is_in(eur_feds) &
    (pl.col("first_list_date") >= "2013-06")
)
log.info(f"European players (first rated 2013-06+): {len(eur_ps)}")

# Who ever reached 2000?
reached_2000 = eur_ps.filter(pl.col("peak_std_rating") >= 2000)
log.info(f"  Reached 2000: {len(reached_2000)}")

# Who also reached 2200?
reached_2200 = reached_2000.filter(pl.col("peak_std_rating") >= 2200)
log.info(f"  Also reached 2200: {len(reached_2200)} ({100*len(reached_2200)/max(1,len(reached_2000)):.1f}%)")

# Age at reaching 2000: approximate as age_at_first_rating + (peak year - first year)
# Since we don't have the exact date of reaching 2000, use first_year and peak_year as proxy
reached_2000 = reached_2000.with_columns([
    pl.col("peak_std_date").str.slice(0, 4).cast(pl.Int32).alias("peak_year"),
    pl.col("first_list_date").str.slice(0, 4).cast(pl.Int32).alias("first_year"),
]).with_columns(
    (pl.col("age_at_first_rating") + pl.col("peak_year") - pl.col("first_year")).alias("age_at_peak")
)

# Approximate age at 2000: we don't have this directly. Use age_at_first_rating + years to reach peak/2
# This is imprecise. Instead, categorize by age_at_first_rating as a proxy.
# Players who reach 2000 young are more likely to reach 2200.

# For the base rate table, use age_at_first_rating as a proxy for demographics
for ab_label, lo_age, hi_age in [("<16", 0, 15), ("16-20", 16, 20), ("21-30", 21, 30),
                                    ("31-45", 31, 45), ("46+", 46, 999)]:
    sub = reached_2000.filter(
        (pl.col("age_at_first_rating") >= lo_age) & (pl.col("age_at_first_rating") <= hi_age))
    n_2000 = len(sub)
    n_2200 = sub.filter(pl.col("peak_std_rating") >= 2200).height
    pct = 100 * n_2200 / max(1, n_2000)
    med_games = sub["total_rated_games"].median()
    log.info(f"  Age {ab_label}: {n_2200}/{n_2000} reached 2200 ({pct:.1f}%), med games = {med_games}")

log_peak()

# ============================================================
# PART 1.2 — Where do points come from?
# ============================================================
log.info("=== Part 1.2: Point sources ===")

# European adults (21+) rated 1900-2199, K=20
eur_adults = er.filter(
    pl.col("player_cont").eq("Europe") &
    (pl.col("age") >= 21) &
    (pl.col("prior_rating") >= 1900) &
    (pl.col("prior_rating") < 2200) &
    (pl.col("K") == 20) &
    pl.col("resid_per_game").is_not_null()
)
log.info(f"European adults 1900-2199 K=20: {len(eur_adults)}")

# Player fixed effects: demean each player's residuals
player_means = eur_adults.group_by("player_id_hashed").agg(
    pl.col("resid_per_game").mean().alias("player_mean"),
    pl.len().alias("player_n"),
).filter(pl.col("player_n") >= 3)  # need at least 3 events for FE

eur_fe = eur_adults.join(player_means, on="player_id_hashed", how="inner")
eur_fe = eur_fe.with_columns(
    (pl.col("resid_per_game") - pl.col("player_mean")).alias("resid_fe")
)
log.info(f"After FE: {len(eur_fe)} rows, {eur_fe['player_id_hashed'].n_unique()} players")

# By host country
host_counts = eur_fe.group_by("host_fed").agg([
    pl.col("resid_fe").mean().alias("mean_resid"),
    pl.len().alias("n"),
    pl.col("player_id_hashed").n_unique().alias("n_players"),
])

# Filter to >= 2000 events
host_sig = host_counts.filter(pl.col("n") >= 2000).sort("mean_resid", descending=True)
log.info(f"\nBest 15 host countries (FE residual, n>=2000):")
for r in host_sig.head(15).iter_rows(named=True):
    log.info(f"  {r['host_fed']}: resid={r['mean_resid']:.4f}, n={r['n']}")
log.info(f"Worst 15:")
for r in host_sig.tail(15).iter_rows(named=True):
    log.info(f"  {r['host_fed']}: resid={r['mean_resid']:.4f}, n={r['n']}")

# By field size
for sz_label, lo, hi in [("<30", 0, 29), ("30-99", 30, 99), ("100-299", 100, 299), ("300+", 300, 99999)]:
    sub = eur_fe.filter((pl.col("field_size") >= lo) & (pl.col("field_size") <= hi))
    if len(sub) >= 2000:
        pt, lo_ci, hi_ci = pb(sub["resid_fe"].to_numpy(), sub["player_id_hashed"].to_list())
        log.info(f"  Field {sz_label}: resid={pt:.4f} [{lo_ci:.4f}, {hi_ci:.4f}], n={len(sub)}")

# Event type by name pattern
def classify_event_type(name):
    if name is None: return "other"
    nl = name.lower()
    if re.search(r'\b(team|league|mannschaft|liga|klasse|competitie|division|nationale)\b', nl): return "team/league"
    if re.search(r'\bsenior\b', nl): return "senior"
    if re.search(r'\bround.?robin\b', nl) or re.search(r'\brr\b', nl): return "round-robin"
    if re.search(r'\bopen\b', nl): return "open"
    return "other"

eur_fe = eur_fe.with_columns(
    pl.col("event_name").map_elements(classify_event_type, return_dtype=pl.Utf8).alias("event_type")
)

for etype in ["open", "team/league", "round-robin", "senior", "other"]:
    sub = eur_fe.filter(pl.col("event_type") == etype)
    if len(sub) >= 2000:
        pt, lo_ci, hi_ci = pb(sub["resid_fe"].to_numpy(), sub["player_id_hashed"].to_list())
        log.info(f"  Event type '{etype}': resid={pt:.4f} [{lo_ci:.4f}, {hi_ci:.4f}], n={len(sub)}")

log_peak()

# ============================================================
# PART 1.3 — Volatility simulation
# ============================================================
log.info("=== Part 1.3: Volatility simulation ===")

# Empirical distribution of per-event rating changes for K=20 adults
k20_chg = er.filter(
    (pl.col("K") == 20) &
    (pl.col("age") >= 21) &
    pl.col("chg").is_not_null() &
    pl.col("player_cont").eq("Europe") &
    (pl.col("prior_rating") >= 1900) &
    (pl.col("prior_rating") < 2200)
)["chg"].to_numpy().astype(float)

log.info(f"K=20 adult chg distribution: n={len(k20_chg)}, mean={np.mean(k20_chg):.2f}, std={np.std(k20_chg):.2f}")

# Simulation: probability of touching 2200 within N games
# For simplicity, each "event" = 9 games, so chg is per-event
# Rating changes by n games per event vary; use empirical chg directly

rng = np.random.default_rng(42)
n_paths = 10000

results_sim = {}
for true_strength in [2050, 2100, 2150, 2200]:
    for n_games in [100, 200, 300, 500]:
        # Each path: start at true_strength, add random chg draws
        # Number of events = n_games / 9 (avg games per event)
        n_events = n_games // 9
        # Draw chg values (with replacement from empirical)
        # Adjust mean: empirical mean reflects that this population is around 1900-2199
        # For a player at true_strength, shift chg by (true_strength - 2050) * 0.01
        # (approximate: higher-rated players have smaller expected gains)
        # Actually, the empirical chg distribution already has mean ~0 for established players
        # For the simulation, the key insight is: the player's TRUE strength determines
        # their expected chg, and rating fluctuates around it
        # Simpler model: rating does a random walk with drift toward true_strength
        # drift per event = K * n * (E(true-rc) - E(rating-rc)) ≈ small correction
        # For simplicity: draw chg from empirical, shift by (true_strength - 2050) * 0.4
        # (0.4 ≈ K*n*dE/d_rating for K=20, n=9, around 2050)
        mean_shift = (true_strength - 2050) * 0.3  # approximate drift per event

        paths = np.zeros((n_paths, n_events + 1))
        paths[:, 0] = true_strength  # start at rating = true strength
        for t in range(n_events):
            draws = rng.choice(k20_chg, size=n_paths, replace=True)
            # Add mean shift and some mean-reversion
            reversion = 0.02 * (true_strength - paths[:, t])  # pull toward true strength
            paths[:, t+1] = paths[:, t] + draws + mean_shift / n_events + reversion

        # Share that ever touch 2200
        max_rating = np.max(paths, axis=1)
        pct = 100 * np.mean(max_rating >= 2200)
        results_sim[(true_strength, n_games)] = pct

log.info("\nP(touch 2200) within N games, K=20:")
log.info("True | 100g | 200g | 300g | 500g")
for ts in [2050, 2100, 2150, 2200]:
    row = f"{ts} | "
    for ng in [100, 200, 300, 500]:
        row += f"{results_sim[(ts, ng)]:.1f}% | "
    log.info(row)

log_peak()

# ============================================================
# PART 1.4 — New player K=40 window
# ============================================================
log.info("=== Part 1.4: K=40 window ===")

# Players entering at 1900+ who touched 2200 within first 60 games
eur_new = ps.filter(
    pl.col("first_fed").is_in(eur_feds) &
    (pl.col("first_list_date") >= "2013-06") &
    (pl.col("first_rating") >= 1900)
)
n_new = len(eur_new)
n_2200_early = eur_new.filter(
    (pl.col("peak_std_rating") >= 2200) & (pl.col("total_rated_games") <= 60)
).height
n_2200_later = eur_new.filter(
    (pl.col("peak_std_rating") >= 2200) & (pl.col("total_rated_games") > 60)
).height
n_2200_all = eur_new.filter(pl.col("peak_std_rating") >= 2200).height

log.info(f"European players entering at 1900+: {n_new}")
log.info(f"  Touched 2200 within 60 games: {n_2200_early} ({100*n_2200_early/max(1,n_new):.1f}%)")
log.info(f"  Touched 2200 after 60 games: {n_2200_later} ({100*n_2200_later/max(1,n_new):.1f}%)")

# K=40 simulation
k40_chg = er.filter(
    (pl.col("K") == 40) &
    (pl.col("age") >= 16) &
    pl.col("chg").is_not_null() &
    (pl.col("prior_rating") >= 1900) &
    (pl.col("prior_rating") < 2200)
)["chg"].to_numpy().astype(float)

log.info(f"K=40 chg distribution: n={len(k40_chg)}, mean={np.mean(k40_chg):.2f}, std={np.std(k40_chg):.2f}")

# Simulate with K=40 for first 30 games, then K=20
results_k40 = {}
for ts in [2050, 2100, 2150, 2200]:
    for ng in [100, 200, 300, 500]:
        n_ev = ng // 9
        n_k40_ev = min(30 // 9, n_ev)  # ~3 events at K=40
        paths = np.zeros((n_paths, n_ev + 1))
        paths[:, 0] = ts
        for t in range(n_ev):
            if t < n_k40_ev and len(k40_chg) > 0:
                draws = rng.choice(k40_chg, size=n_paths, replace=True)
            else:
                draws = rng.choice(k20_chg, size=n_paths, replace=True)
            reversion = 0.02 * (ts - paths[:, t])
            paths[:, t+1] = paths[:, t] + draws + reversion
        max_r = np.max(paths, axis=1)
        results_k40[(ts, ng)] = 100 * np.mean(max_r >= 2200)

log.info("\nP(touch 2200) with K=40 window:")
log.info("True | 100g | 200g | 300g | 500g")
for ts in [2050, 2100, 2150, 2200]:
    row = f"{ts} | "
    for ng in [100, 200, 300, 500]:
        row += f"{results_k40[(ts, ng)]:.1f}% | "
    log.info(row)

log_peak()

# ============================================================
# PART 2.1 — Find direct-title events
# ============================================================
log.info("=== Part 2.1: Direct-title events ===")

tournaments = pl.read_parquet(str(CORE / "fide_tournaments.parquet"),
    columns=["tournament_id", "name", "city", "type_code", "start_date"])

# Patterns for CM-eligible events
AMATEUR_PAT = re.compile(r'(?i)\bamateur\b.*(?:u\s*2300|u\s*2000|u\s*1700|<\s*2300|<\s*2000|<\s*1700|under\s*2300|under\s*2000)', re.IGNORECASE)
AMATEUR_BROAD = re.compile(r'(?i)\bamateur\b', re.IGNORECASE)
SENIOR_PAT = re.compile(r'(?i)\b(senior|over\s*[56]\d|>?\s*[56]\d)\b.*\b(championship|world|european)\b', re.IGNORECASE)
SENIOR_BROAD = re.compile(r'(?i)\bsenior\b', re.IGNORECASE)

std_t = tournaments.filter(pl.col("type_code") == "s")

# World Amateur
world_amateur = std_t.filter(
    pl.col("name").str.to_lowercase().str.contains("amateur") &
    pl.col("name").str.to_lowercase().str.contains("world")
)
log.info(f"World Amateur tournaments: {len(world_amateur)}")
if len(world_amateur) > 0:
    for r in world_amateur.sort("start_date").head(10).iter_rows(named=True):
        log.info(f"  {r['start_date'][:4]} {r['city']}: {r['name'][:80]}")

# European Amateur
eur_amateur = std_t.filter(
    pl.col("name").str.to_lowercase().str.contains("amateur") &
    pl.col("name").str.to_lowercase().str.contains("european")
)
log.info(f"\nEuropean Amateur tournaments: {len(eur_amateur)}")
if len(eur_amateur) > 0:
    for r in eur_amateur.sort("start_date").head(10).iter_rows(named=True):
        log.info(f"  {r['start_date'][:4]} {r['city']}: {r['name'][:80]}")

# World/European Senior
senior = std_t.filter(
    pl.col("name").str.to_lowercase().str.contains("senior") &
    (pl.col("name").str.to_lowercase().str.contains("world") |
     pl.col("name").str.to_lowercase().str.contains("european"))
)
log.info(f"\nWorld/European Senior tournaments: {len(senior)}")
if len(senior) > 0:
    for r in senior.sort("start_date").head(10).iter_rows(named=True):
        log.info(f"  {r['start_date'][:4]} {r['city']}: {r['name'][:80]}")

# Known-positive check
assert len(world_amateur) >= 1, "No World Amateur found!"
assert len(eur_amateur) >= 1, "No European Amateur found!"
log.info("Known-positive check PASSED")

# Combine all CM-eligible events
cm_events = pl.concat([world_amateur, eur_amateur, senior]).unique(subset=["tournament_id"])
log.info(f"\nTotal CM-eligible events: {len(cm_events)}")

log_peak()

# ============================================================
# PART 2.2 — Field strength
# ============================================================
log.info("=== Part 2.2: Field strength ===")

# Get results for these events
cm_tids = cm_events["tournament_id"].to_list()
cm_results = pl.scan_parquet(str(CORE / "fide_tournament_results.parquet")).filter(
    pl.col("tournament_id").is_in(cm_tids)
).select(["tournament_id", "player_id_hashed", "fed", "rc", "rp_computed", "w", "n", "chg"]).collect()

log.info(f"Results for CM-eligible events: {len(cm_results)}")

# Per-event stats
event_stats = cm_results.group_by("tournament_id").agg([
    pl.len().alias("field_size"),
    pl.col("fed").n_unique().alias("n_feds"),
    pl.col("rc").median().alias("med_rating"),
])

# Top 3 by score per event
top3 = cm_results.sort(["tournament_id", "w"], descending=[False, True]).group_by(
    "tournament_id"
).head(3)

top3_stats = top3.group_by("tournament_id").agg([
    pl.col("rp_computed").mean().alias("mean_rp_top3"),
    pl.col("w").max().alias("max_score"),
    pl.col("rp_computed").max().alias("max_rp"),
])

event_full = cm_events.join(event_stats, on="tournament_id", how="left").join(
    top3_stats, on="tournament_id", how="left"
)

log.info("\nCM-eligible events by year and type (with results):")
event_with_results = event_full.filter(pl.col("field_size").is_not_null())
for r in event_with_results.sort("start_date").iter_rows(named=True):
    yr = r["start_date"][:4] if r["start_date"] else "?"
    fs = r["field_size"] or 0
    nf = r["n_feds"] or 0
    mr = r["med_rating"] if r["med_rating"] else 0
    t3 = r["mean_rp_top3"] if r["mean_rp_top3"] else 0
    log.info(f"  {yr} {r['city']}: field={fs}, feds={nf}, "
             f"med_rating={mr:.0f}, top3_rp={t3:.0f}, "
             f"name={r['name'][:60]}")

# Softest events (Part 2.4)
softest = event_full.filter(pl.col("mean_rp_top3").is_not_null()).sort("mean_rp_top3").head(10)
log.info("\n10 softest events by medal-level performance:")
for r in softest.iter_rows(named=True):
    log.info(f"  {r['start_date'][:4]} {r['city']}: top3_rp={r['mean_rp_top3']:.0f}, "
             f"field={r['field_size']}, name={r['name'][:60]}")

log_peak()

# ============================================================
# PART 3 — Summary table
# ============================================================
log.info("=== Part 3: Summary ===")

# Collect all numbers
log.info("\n=== ROUTE RANKING ===")
log.info("Route | Approx. Strength | Games/Events | Historic Success | Main Obstacle")
log.info("------|-----------------|-------------|-----------------|---------------")

# Rating route typical
pct_2200 = 100 * reached_2200.height / max(1, len(reached_2000))
log.info(f"Rating (typical events) | ~2150 true | ~200-300 games | {pct_2200:.0f}% of 2000-reachers | 30-game condition, sustained play")

# Rating route K=40
log.info(f"Rating (K=40 window) | ~2100 true | first 60 games | {100*n_2200_early/max(1,n_new):.1f}% of 1900+ entrants | Must enter at 1900+, fleeting window")

# Direct title amateur
if len(softest) > 0:
    soft_rp = softest["mean_rp_top3"].median()
    log.info(f"World/Eur Amateur medal | ~{soft_rp:.0f} perf | 1 event (9 games) | depends on field | 2000 floor, travel, entry")

# Direct title senior
senior_events = event_full.filter(pl.col("name").str.to_lowercase().str.contains("senior"))
if len(senior_events) > 0:
    sr_rp = senior_events.filter(pl.col("mean_rp_top3").is_not_null())["mean_rp_top3"].median()
    log.info(f"World/Eur Senior medal | ~{sr_rp:.0f} perf | 1 event (9 games) | depends on field | Age 50+/65+, 2000 floor")

# Closed routes
log.info("\nClosed to European federation:")
log.info("  ASEAN championships — restricted to ASEAN members")
log.info("  Arab championships — restricted to Arab federations")
log.info("  Commonwealth championships — restricted to Commonwealth nations (some European)")
log.info("  Olympiad (CM exemption) — requires national team selection")

peak = log_peak()
log.info(f"\n=== DONE. Peak RSS: {peak:.2f} GB ===")
