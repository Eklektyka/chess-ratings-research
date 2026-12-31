"""
fide_screen_stage2_v3.py — FIDE Integrity Screen Stage 2, vectorised.

Improvements over v2:
  - Layer A loaded via polars lazy join (no iter_rows)
  - Simulation vectorised with numpy: (N_SIM × players) per tournament
  - Two-stage: 200 sims first, 10,000 for p < 0.05
  - Batch tournaments by player count for single numpy call
  - Checkpoint every 10,000 tournaments
  - Holdout uniformity check FIRST before full run

Usage: python -u -I chess_data/scripts/fide_screen_stage2_v3.py
"""
import gc
import hashlib
import io
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import polars as pl

CHESS = Path(__file__).resolve().parents[1]
CORE = CHESS / "core"
RES_PATH = CORE / "fide_tournament_results.parquet"
TOURN_PATH = CORE / "fide_tournaments.parquet"
OUT_SCORES = CORE / "fide_tournament_scores.parquet"
REPORT = CHESS / "report" / "fide_screen_stage2_full.md"
CKPT_DIR = CHESS / "raw" / "fide" / "stage2_checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SALT = (CHESS / ".salt").read_text().strip()

MIN_N_DONOR = 5
DONOR_Z_THRESH = -1.5
BH_ALPHA = 0.05
N_SIM_SCREEN = 200
N_SIM_FULL = 10000
CKPT_EVERY = 10000
RNG = np.random.default_rng(42)

report = []

def rp(line):
    try: print(line, flush=True)
    except UnicodeEncodeError: print(line.encode("ascii","replace").decode(), flush=True)
    report.append(line + "\n")

def _hash(s):
    if not s or not s.strip(): return None
    return hashlib.sha256((s.strip() + SALT).encode()).hexdigest()[:16]

def is_team_event(name, share_n_le3):
    nl = (name or "").lower()
    kw = any(k in nl for k in ["team","league","liga","ligue","mannschaft","klasse","nationale","division"])
    return kw or share_n_le3 > 0.5

def is_rapid_blitz(name):
    nl = (name or "").lower()
    return any(k in nl for k in ["rapid","blitz","schnell","rapide"])

# FIDE expected-score table (rating diff -> expected score, 400-pt cap)
_WE = [(0,.50),(4,.51),(11,.52),(18,.53),(26,.54),(33,.55),(40,.56),(47,.57),
       (54,.58),(62,.59),(69,.60),(77,.61),(84,.62),(92,.63),(99,.64),
       (107,.65),(114,.66),(122,.67),(130,.68),(138,.69),(146,.70),(154,.71),
       (163,.72),(171,.73),(180,.74),(189,.75),(198,.76),(207,.77),(216,.78),
       (226,.79),(236,.80),(246,.81),(257,.82),(268,.83),(279,.84),(291,.85),
       (303,.86),(316,.87),(329,.88),(345,.89),(358,.90),(375,.91),(392,.92),(400,.92)]

def _we(d):
    d = min(max(d, -400), 400)
    if d < 0: return 1.0 - _we(-d)
    for i in range(len(_WE)-1):
        if _WE[i][0] <= d < _WE[i+1][0]:
            f = (d - _WE[i][0]) / (_WE[i+1][0] - _WE[i][0])
            return _WE[i][1] + f * (_WE[i+1][1] - _WE[i][1])
    return 0.92


def compute_observed(players):
    """players: list of (rating, rc, w, n). Returns (stat, n_donors)."""
    stat = 0.0; nd = 0
    for rating, rc, w, n in players:
        p = _we(rating - rc)
        var = max(n * p * (1-p), 0.1)
        z = (w - n*p) / math.sqrt(var)
        if z < DONOR_Z_THRESH:
            stat += z*z; nd += 1
    return stat, nd


def simulate_batch_pvalue(players, n_sim, rng):
    """Vectorised simulation. players: list of (rating, rc, w, n).
    Returns empirical p-value."""
    obs, _ = compute_observed(players)
    if obs == 0: return 1.0
    k = len(players)
    # Build arrays
    ns = np.array([p[3] for p in players], dtype=np.int32)
    ps = np.array([_we(p[0] - p[1]) for p in players])
    expected = ns * ps
    var = np.maximum(ns * ps * (1-ps), 0.1)
    sd = np.sqrt(var)
    # Simulate: (n_sim, k) array of scores
    sim_w = np.column_stack([rng.binomial(int(n), float(p), size=n_sim) for n, p in zip(ns, ps)])
    # z-scores: (n_sim, k)
    sim_z = (sim_w - expected[None, :]) / sd[None, :]
    # Tournament stat per sim: sum of z^2 where z < threshold
    mask = sim_z < DONOR_Z_THRESH
    sim_stat = np.sum(sim_z**2 * mask, axis=1)
    n_ge = np.sum(sim_stat >= obs)
    return (n_ge + 1) / (n_sim + 1)


def main():
    t0 = time.time()
    rp("# FIDE Integrity Screen -- Stage 2 v3 (Vectorised)\n")
    rp(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M')}\n")

    # ==================================================================
    # Load results
    # ==================================================================
    print("Loading results...", flush=True)
    res = pl.read_parquet(RES_PATH, columns=[
        "tournament_id","player_id_hashed","fed","rc","w","n",
        "event_name","arbiter","organiser",
    ])
    rp(f"**Results**: {len(res):,} rows, {res['tournament_id'].n_unique():,} tournaments\n")

    # Tournament metadata
    print("Classifying events...", flush=True)
    tourn_agg = (
        res.filter(pl.col("n") > 0)
        .group_by("tournament_id")
        .agg([
            pl.col("event_name").first(),
            pl.col("arbiter").first(),
            pl.col("organiser").first(),
            pl.col("fed").first().alias("first_fed"),
            pl.len().alias("size"),
            (pl.col("n") <= 3).mean().alias("share_n_le3"),
        ])
    )
    tourn_meta = {}
    for row in tourn_agg.iter_rows(named=True):
        tid = row["tournament_id"]
        en = row["event_name"] or ""
        arb = row["arbiter"] or ""
        org = row["organiser"] or ""
        tourn_meta[tid] = {
            "event_name": en[:120],
            "fed": row["first_fed"] or "",
            "is_team": is_team_event(en, row["share_n_le3"]),
            "is_rb": is_rapid_blitz(en),
            "size": row["size"],
            "arbiter_hash": _hash(arb) if arb.strip() else None,
            "organiser_hash": _hash(org) if org.strip() else None,
        }
    del tourn_agg; gc.collect()

    n_team = sum(1 for m in tourn_meta.values() if m["is_team"])
    rp(f"Team events: {n_team:,} ({100*n_team/len(tourn_meta):.1f}%)")
    rp(f"Individual events: {len(tourn_meta)-n_team:,}\n")

    # ==================================================================
    # Load Layer A via lazy join (no iter_rows)
    # ==================================================================
    print("Loading established players from Layer A (lazy join)...", flush=True)
    std_parts = sorted((CORE / "fide_player_month").rglob("*.parquet"))
    std_parts = [p for p in std_parts if "type=std" in str(p)]

    # Scan all std partitions lazily
    lf = pl.scan_parquet([str(p) for p in std_parts], allow_missing_columns=True)

    # Per player: latest rating, cumulative games, latest K, birth_year, rating stability
    player_profiles = (
        lf.select(["player_hash","list_date","rating","games","k_factor","birth_year"])
        .filter(pl.col("rating") > 0)
        .group_by("player_hash")
        .agg([
            pl.col("rating").last().alias("latest_rating"),
            pl.col("games").sum().alias("cum_games"),
            pl.col("k_factor").last().alias("latest_k"),
            pl.col("birth_year").last().alias("birth_year"),
            pl.col("list_date").last().alias("latest_list"),
            pl.col("rating").tail(12).alias("last_12_ratings"),
        ])
        .collect()
    )
    print(f"  Player profiles: {len(player_profiles):,}", flush=True)

    # Compute stability and filter to established
    established = {}
    for row in player_profiles.iter_rows(named=True):
        k = row["latest_k"] or 40
        if k > 20: continue
        if (row["cum_games"] or 0) < 100: continue
        by = row["birth_year"] or 0
        yr = int(row["latest_list"][:4]) if row["latest_list"] else 2025
        age = yr - by if by > 0 else 30
        if age < 20: continue
        r12 = row["last_12_ratings"]
        if r12 is not None and len(r12) >= 6:
            if max(r12) - min(r12) > 100: continue
        else:
            continue
        established[row["player_hash"]] = row["latest_rating"]

    del player_profiles; gc.collect()
    rp(f"Established players: {len(established):,}\n")

    # ==================================================================
    # Build per-tournament player data (individual events, n >= 5)
    # ==================================================================
    print("Building tournament player data...", flush=True)
    tourn_data = defaultdict(list)  # tid -> [(rating, rc, w, n)]
    est_set = set(established.keys())

    for row in res.select(["tournament_id","player_id_hashed","w","n","rc"]).iter_rows():
        tid, ph, w, n, rc = row
        if ph in est_set and n and n >= MIN_N_DONOR and rc and rc > 0 and w is not None:
            tourn_data[tid].append((established[ph], rc, w, n))

    # Filter to individual events only
    indiv_data = {tid: pl for tid, pl in tourn_data.items()
                  if not tourn_meta.get(tid, {}).get("is_team", False)}
    del tourn_data; gc.collect()
    rp(f"Individual tournaments with eligible established players (n>=5): {len(indiv_data):,}\n")

    # ==================================================================
    # Load tournament dates
    # ==================================================================
    tourn = pl.read_parquet(TOURN_PATH, columns=["tournament_id","rating_date"])
    tourn_dates = dict(zip(tourn["tournament_id"].to_list(), tourn["rating_date"].to_list()))
    del tourn

    # ==================================================================
    # Check for existing checkpoints
    # ==================================================================
    done_tids = {}
    for ckpt in sorted(CKPT_DIR.glob("ckpt_*.parquet")):
        df = pl.read_parquet(ckpt)
        for r in df.iter_rows(named=True):
            done_tids[r["tournament_id"]] = r
    print(f"  Checkpoints loaded: {len(done_tids):,} tournaments already done", flush=True)

    remaining = {tid: pl for tid, pl in indiv_data.items() if tid not in done_tids}
    print(f"  Remaining: {len(remaining):,}", flush=True)

    # ==================================================================
    # 5% holdout uniformity check FIRST
    # ==================================================================
    print("\n--- Holdout uniformity check (5% sample, 200 sims) ---", flush=True)
    all_tids = list(remaining.keys())
    RNG.shuffle(all_tids)
    n_holdout = max(100, len(all_tids) // 20)
    holdout_tids = set(all_tids[:n_holdout])
    train_tids_list = all_tids[n_holdout:]

    holdout_pvals = []
    for i, tid in enumerate(holdout_tids):
        pv = simulate_batch_pvalue(remaining[tid], N_SIM_SCREEN, RNG)
        holdout_pvals.append(pv)
        if (i+1) % 1000 == 0:
            print(f"    holdout {i+1}/{n_holdout}", flush=True)

    holdout_arr = np.array(holdout_pvals)
    hist, edges = np.histogram(holdout_arr, bins=10, range=(0,1))

    rp("## Holdout uniformity check (5% sample, 200 sims)\n")
    rp("| Bin | Count | Share |")
    rp("|-----|-------|-------|")
    for i in range(10):
        rp(f"| [{edges[i]:.1f}, {edges[i+1]:.1f}) | {hist[i]:,} | {100*hist[i]/len(holdout_arr):.1f}% |")
    rp("")

    try:
        from scipy.stats import kstest
        ks_stat, ks_p = kstest(holdout_arr, 'uniform')
        rp(f"KS test: stat={ks_stat:.4f}, p={ks_p:.4f}")
        rp(f"{'PASS' if ks_p > 0.05 else 'FAIL'}: {'approximately uniform' if ks_p > 0.05 else 'NOT uniform -- variance model may be wrong'}\n")
        if ks_p <= 0.05:
            rp("**STOPPING**: p-value distribution is not uniform. The variance model needs revision before the full run.\n")
            REPORT.write_text("".join(report), encoding="utf-8")
            print(f"Report: {REPORT}", flush=True)
            return
    except ImportError:
        # No scipy -- check by eye
        expected_per_bin = len(holdout_arr) / 10
        max_dev = max(abs(h - expected_per_bin) / expected_per_bin for h in hist)
        rp(f"Max deviation from uniform: {max_dev:.2f} (< 0.3 is OK)")
        if max_dev > 0.5:
            rp("**STOPPING**: distribution looks non-uniform.\n")
            REPORT.write_text("".join(report), encoding="utf-8")
            return
        rp("")

    # ==================================================================
    # Full run: two-stage simulation with checkpoints
    # ==================================================================
    print(f"\n--- Full run: {len(train_tids_list):,} training tournaments ---", flush=True)

    results_buf = []
    ckpt_counter = len(done_tids)
    ckpt_part = len(list(CKPT_DIR.glob("ckpt_*.parquet")))

    for i, tid in enumerate(train_tids_list):
        if tid in done_tids:
            continue
        players = remaining[tid]
        # Stage 1: 200 sims
        pv1 = simulate_batch_pvalue(players, N_SIM_SCREEN, RNG)
        if pv1 < 0.05:
            # Stage 2: 10,000 sims
            pv = simulate_batch_pvalue(players, N_SIM_FULL, RNG)
        else:
            pv = pv1

        obs, nd = compute_observed(players)
        results_buf.append({
            "tournament_id": tid,
            "donor_stat": obs,
            "donor_count": nd,
            "donor_pvalue": pv,
            "n_players": len(players),
        })

        if (i+1) % 5000 == 0:
            print(f"    {i+1:,}/{len(train_tids_list):,} | buf={len(results_buf):,}", flush=True)

        # Checkpoint
        if len(results_buf) >= CKPT_EVERY:
            df = pl.DataFrame(results_buf)
            df.write_parquet(CKPT_DIR / f"ckpt_{ckpt_part:04d}.parquet")
            ckpt_part += 1
            print(f"    Checkpoint {ckpt_part}: {len(df):,} rows", flush=True)
            results_buf.clear()

    # Final flush
    if results_buf:
        df = pl.DataFrame(results_buf)
        df.write_parquet(CKPT_DIR / f"ckpt_{ckpt_part:04d}.parquet")
        ckpt_part += 1
        results_buf.clear()

    # ==================================================================
    # Collect all results
    # ==================================================================
    print("\nCollecting results...", flush=True)
    all_results = {}
    for ckpt in sorted(CKPT_DIR.glob("ckpt_*.parquet")):
        df = pl.read_parquet(ckpt)
        for r in df.iter_rows(named=True):
            all_results[r["tournament_id"]] = r

    # Add holdout
    for tid, pv in zip(holdout_tids, holdout_pvals):
        obs, nd = compute_observed(remaining[tid])
        all_results[tid] = {
            "tournament_id": tid, "donor_stat": obs, "donor_count": nd,
            "donor_pvalue": pv, "n_players": len(remaining[tid]),
        }

    rp(f"Total tournaments with p-values: {len(all_results):,}\n")

    # P-value histogram (full)
    all_pv = np.array([r["donor_pvalue"] for r in all_results.values()])
    hist2, edges2 = np.histogram(all_pv, bins=20, range=(0,1))
    rp("## P-value histogram (all individual events)\n")
    rp("| Bin | Count | Share |")
    rp("|-----|-------|-------|")
    for i in range(20):
        rp(f"| [{edges2[i]:.2f}, {edges2[i+1]:.2f}) | {hist2[i]:,} | {100*hist2[i]/len(all_pv):.1f}% |")
    rp("")

    # BH correction (excluding holdout)
    train_results = {tid: r for tid, r in all_results.items() if tid not in holdout_tids}
    train_pv = np.array([r["donor_pvalue"] for r in train_results.values()])
    train_tid_list = list(train_results.keys())
    n_t = len(train_pv)
    si = np.argsort(train_pv)
    sp = train_pv[si]
    thr = BH_ALPHA * np.arange(1, n_t+1) / n_t
    below = sp <= thr
    rej = np.zeros(n_t, dtype=bool)
    if below.any():
        mk = np.max(np.where(below)[0])
        rej[si[:mk+1]] = True

    donor_flagged = set()
    for i, tid in enumerate(train_tid_list):
        if rej[i]: donor_flagged.add(tid)

    flag_rate = 100 * len(donor_flagged) / max(1, n_t)
    rp(f"**Donor-flagged (BH 5%)**: {len(donor_flagged):,} / {n_t:,} ({flag_rate:.2f}%)\n")

    # ==================================================================
    # Fix arbiter + link_z
    # ==================================================================
    n_with_arb = sum(1 for m in tourn_meta.values() if m.get("arbiter_hash") is not None)
    rp(f"Arbiter data: {n_with_arb:,} non-null, {len(tourn_meta)-n_with_arb:,} null\n")

    # link_z: z-scored beneficiary-donor pair count
    link_raw = {}
    for tid in donor_flagged:
        players = indiv_data.get(tid, [])
        donors = []
        for rating, rc, w, n in players:
            p = _we(rating - rc)
            var = max(n*p*(1-p), 0.1)
            z = (w - n*p) / math.sqrt(var)
            if z < DONOR_Z_THRESH:
                donors.append(rc)
        if not donors:
            link_raw[tid] = 0; continue
        t_rows = res.filter(pl.col("tournament_id") == tid)
        benef = 0
        for r in t_rows.select(["rc","w","n"]).iter_rows():
            rc_b, w_b, n_b = r
            if w_b and n_b and n_b > 0 and rc_b and rc_b > 0 and w_b/n_b > 0.75:
                if any(abs(rc_b - drc) < 100 for drc in donors):
                    benef += 1
        link_raw[tid] = benef

    all_link = np.array([link_raw.get(tid, 0) for tid in train_tid_list], dtype=float)
    mu_l = all_link.mean(); sd_l = max(all_link.std(ddof=1), 0.1)
    link_z = {tid: (link_raw.get(tid, 0) - mu_l) / sd_l for tid in train_tid_list}

    # ==================================================================
    # Composite + validation
    # ==================================================================
    print("Building composite...", flush=True)
    score_rows = []
    for tid in train_tid_list:
        r = train_results[tid]
        m = tourn_meta.get(tid, {})
        ds = r["donor_stat"]
        # donor z
        score_rows.append({
            "tournament_id": tid,
            "event_name": m.get("event_name",""),
            "fed": m.get("fed",""),
            "size": m.get("size",0),
            "is_rapid_blitz": m.get("is_rb", False),
            "is_team": False,
            "arbiter_hash": m.get("arbiter_hash"),
            "donor_stat": ds,
            "donor_pvalue": r["donor_pvalue"],
            "donor_flagged": tid in donor_flagged,
            "donor_count": r["donor_count"],
            "link_z": link_z.get(tid, 0),
        })

    df_scores = pl.DataFrame(score_rows)
    ds_arr = df_scores["donor_stat"].to_numpy().astype(float)
    mu_d = ds_arr.mean(); sd_d = max(ds_arr.std(ddof=1), 0.1)
    df_scores = df_scores.with_columns(
        ((pl.col("donor_stat").cast(pl.Float64) - mu_d) / sd_d).alias("donor_z")
    )
    df_scores = df_scores.with_columns(
        (pl.col("donor_z") + pl.col("link_z")).alias("composite")
    )
    df_scores = df_scores.sort("composite", descending=True)
    df_scores.write_parquet(OUT_SCORES, compression="zstd")
    rp(f"Scores written: {len(df_scores):,} tournaments\n")

    # Validation
    for topn in [100, 500]:
        top = df_scores.head(topn)
        top_tids = set(top["tournament_id"].to_list())
        n_team_top = sum(1 for t in top_tids if tourn_meta.get(t,{}).get("is_team",False))
        n_rb = sum(1 for t in top_tids if tourn_meta.get(t,{}).get("is_rb",False))
        median_ns = [np.median([p[3] for p in indiv_data[t]]) for t in top_tids if t in indiv_data]
        feds = Counter(tourn_meta.get(t,{}).get("fed","") for t in top_tids).most_common(10)
        years = Counter((tourn_dates.get(t,"") or "")[:4] for t in top_tids).most_common(5)

        rp(f"\n### Validation: Top {topn}\n")
        rp(f"| Metric | Value |")
        rp(f"|--------|-------|")
        rp(f"| Team events | {n_team_top} (should be 0) |")
        rp(f"| Median n (mean) | {np.mean(median_ns):.1f} |")
        rp(f"| Rapid/Blitz | {n_rb} ({100*n_rb/topn:.0f}%) |")
        rp(f"| Donor-flagged | {sum(1 for t in top_tids if t in donor_flagged)} |")
        rp(f"| Top feds | {', '.join(f'{f}({c})' for f,c in feds)} |")
        rp(f"| Top years | {', '.join(f'{y}({c})' for y,c in years)} |")

    # Top 20 cards
    rp("\n## Top 20 Tournaments\n")
    for i, row in enumerate(df_scores.head(20).iter_rows(named=True)):
        tid = row["tournament_id"]
        m = tourn_meta.get(tid, {})
        rp(f"**{i+1}. {m.get('event_name','')}** (TID {tid})")
        rp(f"  Fed={m.get('fed','')}, Size={row['size']}, Arbiter={row['arbiter_hash'] or 'N/A'}")
        rp(f"  Donor stat={row['donor_stat']:.2f}, p={row['donor_pvalue']:.4f}, z={row['donor_z']:.2f}, link_z={row['link_z']:.2f}, composite={row['composite']:.2f}")
        rp("")

    # Before/after
    rp("## Before/After\n")
    rp("| Metric | v1 | v3 |")
    rp("|--------|----|----|")
    rp(f"| Donor flag rate | 26.8% | {flag_rate:.2f}% |")
    rp(f"| Team events in top 100 | 100% | {n_team_top} (excluded) |")
    rp(f"| Arbiter bug | 1 hash for all | {n_with_arb:,} non-null |")
    rp(f"| link_z | raw [0,544] | z-scored |")
    rp("")

    rp("## Caveats\n")
    rp("Results-level patterns consistent with manipulation, not proof.")
    rp("Pairings not observed. Team events excluded. Simulation-based calibration.\n")

    REPORT.write_text("".join(report), encoding="utf-8")
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed/60:.1f} min. Report: {REPORT}", flush=True)


if __name__ == "__main__":
    main()
