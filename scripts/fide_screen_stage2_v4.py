"""
fide_screen_stage2_v4.py — FIDE Integrity Screen Stage 2.

Residual = chg/K (2002-2023) or w - n*E(prior_rating - rc) (2024-2025 fallback).
Empirical standardisation within bins -> normal score z.
Null by resampling from bins (2000 draws), not game simulation.
Two-stage p-values: 200 sims first, 10000 for p < 0.05.
Checkpointed every 10,000 tournaments.
Holdout check FIRST (all rows + panel-K-only rows).

Usage: python -u -I chess_data/scripts/fide_screen_stage2_v4.py
"""
import bisect, gc, hashlib, io, math, sys, time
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
CKPT_DIR = CHESS / "raw" / "fide" / "stage2v4_ckpts"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
SALT = (CHESS / ".salt").read_text().strip()

MIN_N = 5; Z_THRESH = -1.5; BH_ALPHA = 0.05
N_SIM1 = 200; N_SIM2 = 10000; CKPT_EVERY = 10000
RNG = np.random.default_rng(42)

report = []
def rp(s):
    try: print(s, flush=True)
    except UnicodeEncodeError: print(s.encode("ascii","replace").decode(), flush=True)
    report.append(s + "\n")

def _hash(s):
    if not s or not s.strip(): return None
    return hashlib.sha256((s.strip()+SALT).encode()).hexdigest()[:16]

# FIDE expected score
_WE=[(0,.50),(4,.51),(11,.52),(18,.53),(26,.54),(33,.55),(40,.56),(47,.57),
     (54,.58),(62,.59),(69,.60),(77,.61),(84,.62),(92,.63),(99,.64),
     (107,.65),(114,.66),(122,.67),(130,.68),(138,.69),(146,.70),(154,.71),
     (163,.72),(171,.73),(180,.74),(189,.75),(198,.76),(207,.77),(216,.78),
     (226,.79),(236,.80),(246,.81),(257,.82),(268,.83),(279,.84),(291,.85),
     (303,.86),(316,.87),(329,.88),(345,.89),(358,.90),(375,.91),(392,.92),(400,.92)]
def _we(d):
    d=min(max(d,-400),400)
    if d<0: return 1.0-_we(-d)
    for i in range(len(_WE)-1):
        if _WE[i][0]<=d<_WE[i+1][0]:
            f=(d-_WE[i][0])/(_WE[i+1][0]-_WE[i][0])
            return _WE[i][1]+f*(_WE[i+1][1]-_WE[i][1])
    return 0.92

def is_team(name, share_le3):
    nl=(name or "").lower()
    return any(k in nl for k in ["team","league","liga","ligue","mannschaft","klasse","nationale","division"]) or share_le3>0.5
def is_rb(name):
    nl=(name or "").lower()
    return any(k in nl for k in ["rapid","blitz","schnell","rapide"])


def main():
    t0 = time.time()
    rp("# FIDE Integrity Screen -- Stage 2 v4\n")
    rp(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M')}\n")

    # ================================================================
    # Load results
    # ================================================================
    print("Loading results...", flush=True)
    res = pl.read_parquet(RES_PATH, columns=[
        "tournament_id","player_id_hashed","fed","rc","w","n","chg",
        "event_name","arbiter","organiser",
    ])
    rp(f"**Results**: {len(res):,} rows, {res['tournament_id'].n_unique():,} tournaments\n")

    # Tournament metadata
    print("Classifying events...", flush=True)
    ta = (res.filter(pl.col("n")>0).group_by("tournament_id").agg([
        pl.col("event_name").first(), pl.col("arbiter").first(),
        pl.col("organiser").first(), pl.col("fed").first().alias("first_fed"),
        pl.len().alias("size"), (pl.col("n")<=3).mean().alias("share_le3"),
    ]))
    tmeta = {}
    for r in ta.iter_rows(named=True):
        en = r["event_name"] or ""; arb = r["arbiter"] or ""; org = r["organiser"] or ""
        tmeta[r["tournament_id"]] = {
            "en":en[:120], "fed":r["first_fed"] or "", "is_team":is_team(en,r["share_le3"]),
            "is_rb":is_rb(en), "size":r["size"],
            "arb":_hash(arb) if arb.strip() else None,
            "org":_hash(org) if org.strip() else None,
        }
    del ta; gc.collect()
    n_team = sum(1 for m in tmeta.values() if m["is_team"])
    rp(f"Team: {n_team:,}, Individual: {len(tmeta)-n_team:,}\n")

    # Tournament dates
    tourns = pl.read_parquet(TOURN_PATH, columns=["tournament_id","rating_date"])
    tdates = dict(zip(tourns["tournament_id"].to_list(), tourns["rating_date"].to_list()))
    del tourns

    # ================================================================
    # Load Layer A: established players with per-list rating history
    # ================================================================
    print("Loading Layer A (lazy)...", flush=True)
    std_parts = sorted(p for p in (CORE/"fide_player_month").rglob("*.parquet") if "type=std" in str(p))
    lf = pl.scan_parquet([str(p) for p in std_parts])

    # Profiles for established filter
    profiles = (
        lf.select(["player_hash","list_date","rating","games","k_factor","birth_year"])
        .filter(pl.col("rating")>0)
        .group_by("player_hash").agg([
            pl.col("games").sum().alias("cum_games"),
            pl.col("k_factor").last().alias("latest_k"),
            pl.col("birth_year").last().alias("birth_year"),
            pl.col("list_date").last().alias("latest_list"),
            pl.col("rating").tail(12).alias("last_12"),
        ]).collect()
    )
    established = set()
    est_k = {}
    for r in profiles.iter_rows(named=True):
        k=r["latest_k"] or 40
        if k>20: continue
        if (r["cum_games"] or 0)<100: continue
        by=r["birth_year"] or 0
        yr=int(r["latest_list"][:4]) if r["latest_list"] else 2025
        if (yr-by if by>0 else 30)<20: continue
        r12=r["last_12"]
        if r12 is None or len(r12)<6 or max(r12)-min(r12)>100: continue
        established.add(r["player_hash"])
        est_k[r["player_hash"]] = k
    del profiles; gc.collect()
    rp(f"Established: {len(established):,}\n")

    # Per-player rating history for prior-list lookup (2024-2025 fallback)
    print("Building rating histories for fallback...", flush=True)
    hist_df = (
        lf.select(["player_hash","list_date","rating"])
        .filter(pl.col("rating")>0)
        .filter(pl.col("player_hash").is_in(list(established)))
        .sort(["player_hash","list_date"])
        .collect()
    )
    player_hist = defaultdict(list)  # ph -> [(list_date, rating)]
    for r in hist_df.iter_rows():
        player_hist[r[0]].append((r[1], r[2]))
    del hist_df; gc.collect()
    print(f"  Histories for {len(player_hist):,} established players", flush=True)

    def prior_rating(ph, tourn_date_ym):
        h = player_hist.get(ph)
        if not h: return None
        idx = bisect.bisect_left([x[0] for x in h], tourn_date_ym) - 1
        return h[idx][1] if idx >= 0 else None

    # ================================================================
    # Compute residuals
    # ================================================================
    print("Computing residuals...", flush=True)
    # For each established player row with n >= MIN_N:
    # - If chg is not null: residual = chg / K
    # - Else: residual = w - n * E(prior_rating - rc)
    est_set = set(established)
    # player rows: (tid, ph, residual, n, rating_band, rc, residual_source, is_panel_k)
    player_rows = []
    n_chg = 0; n_computed = 0; n_skipped = 0
    for row in res.select(["tournament_id","player_id_hashed","w","n","rc","chg"]).iter_rows():
        tid, ph, w, n, rc, chg = row
        if ph not in est_set or not n or n < MIN_N or not rc or rc <= 0 or w is None:
            continue
        K = est_k[ph]
        if chg is not None:
            residual = chg / K
            src = "chg"
            n_chg += 1
        else:
            tdate = tdates.get(tid, "")
            if not tdate: n_skipped += 1; continue
            pr = prior_rating(ph, tdate[:7])
            if pr is None: n_skipped += 1; continue
            E = _we(pr - rc)
            residual = w - n * E
            src = "computed"
            n_computed += 1
        # Get approximate rating for banding (use rc + residual as rough proxy if no better)
        # Actually use prior_rating if available, else rc
        tdate = tdates.get(tid, "")
        pr = prior_rating(ph, (tdate or "")[:7])
        rating_approx = pr if pr else rc

        player_rows.append((tid, ph, residual, n, rating_approx, rc, src))

    rp(f"Player-tournament rows: {len(player_rows):,}")
    rp(f"  chg-based: {n_chg:,}, computed: {n_computed:,}, skipped: {n_skipped:,}\n")

    # ================================================================
    # Empirical standardisation within bins
    # ================================================================
    print("Empirical standardisation...", flush=True)

    def bin_key(n, rating, rating_minus_rc, is_rb_tc, tdate):
        n_bin = "5-6" if n<=6 else ("7-9" if n<=9 else "10+")
        r_bin = int(rating // 200) * 200
        diff_bin = int((rating - rating_minus_rc) // 100) * 100  # actually rating_minus_rc is the rc value, so diff = rating - rc
        # Wait: rating_minus_rc should be (rating - rc). Let me pass that correctly.
        # Actually I have rating_approx and rc separately. diff = rating_approx - rc
        diff_bin = int((rating - rating_minus_rc) // 100) * 100
        tc = "rb" if is_rb_tc else "std"
        if not tdate: period = "unk"
        elif tdate < "2014": period = "pre2014"
        elif tdate < "2024-03": period = "2014-2024"
        else: period = "post2024"
        return (n_bin, r_bin, diff_bin, tc, period)

    # Build bins
    bins = defaultdict(list)  # bin_key -> list of (residual_per_game, index_in_player_rows)
    for i, (tid, ph, residual, n, rating, rc, src) in enumerate(player_rows):
        tdate = tdates.get(tid, "")
        is_rb_tc = tmeta.get(tid, {}).get("is_rb", False)
        rpg = residual / n  # residual per game for comparability across n
        bk = bin_key(n, rating, rc, is_rb_tc, tdate)
        bins[bk].append((rpg, i))

    rp(f"Bins: {len(bins):,}")
    # Show mean residual per game by bin category
    rp("\n### Mean residual per game by n-bin\n")
    rp("| n-bin | Count | Mean rpg | SD rpg |")
    rp("|-------|-------|----------|--------|")
    for nb in ["5-6","7-9","10+"]:
        vals = [v for bk, lst in bins.items() if bk[0]==nb for v, _ in lst]
        if vals:
            rp(f"| {nb} | {len(vals):,} | {np.mean(vals):+.4f} | {np.std(vals):.4f} |")
    rp("")

    # Convert to empirical percentiles -> normal scores
    print("Converting to z-scores...", flush=True)
    z_scores = np.zeros(len(player_rows))
    bin_indices = [None] * len(player_rows)  # store bin key for resampling

    for bk, entries in bins.items():
        if len(entries) < 10:
            # Too few: skip these players
            for _, idx in entries:
                z_scores[idx] = 0.0
                bin_indices[idx] = bk
            continue
        vals = np.array([v for v, _ in entries])
        # Empirical percentile -> normal score
        ranks = np.argsort(np.argsort(vals)).astype(float)
        # Jitter ranks for ties
        ranks += RNG.uniform(-0.3, 0.3, size=len(ranks))
        pctiles = (ranks + 0.5) / len(vals)
        pctiles = np.clip(pctiles, 0.001, 0.999)
        from scipy.stats import norm
        zs = norm.ppf(pctiles)
        for j, (_, idx) in enumerate(entries):
            z_scores[idx] = zs[j]
            bin_indices[idx] = bk

    rp(f"z-scores computed for {len(player_rows):,} rows\n")

    # ================================================================
    # Build tournament data structures
    # ================================================================
    print("Building tournament structures...", flush=True)
    # tid -> list of (z, bin_key, src)
    tourn_z = defaultdict(list)
    for i, (tid, ph, residual, n, rating, rc, src) in enumerate(player_rows):
        if not tmeta.get(tid, {}).get("is_team", False):
            tourn_z[tid].append((z_scores[i], bin_indices[i], src))

    # Build bin pools for resampling (excluding self)
    # bin_key -> list of all z-scores in that bin
    bin_pools = defaultdict(list)
    for i, (tid, ph, residual, n, rating, rc, src) in enumerate(player_rows):
        bk = bin_indices[i]
        if bk is not None:
            bin_pools[bk].append((z_scores[i], tid))

    # Convert to numpy for fast sampling
    bin_pool_arrays = {}
    for bk, entries in bin_pools.items():
        bin_pool_arrays[bk] = np.array([z for z, _ in entries])

    del bins, bin_pools; gc.collect()

    indiv_tids = [tid for tid in tourn_z if len(tourn_z[tid]) >= 1]
    rp(f"Individual tournaments with z-scores: {len(indiv_tids):,}\n")

    # ================================================================
    # Tournament statistic and resampling null
    # ================================================================
    def tournament_stat(zs):
        s = 0.0
        for z in zs:
            if z < Z_THRESH:
                s += z*z
        return s

    def resample_pvalue(zs_with_bins, n_resamp, rng):
        """Resample null: draw from same bins, compute stat."""
        obs = tournament_stat([z for z, _, _ in zs_with_bins])
        if obs == 0:
            return 1.0
        k = len(zs_with_bins)
        sim_stats = np.zeros(n_resamp)
        for j in range(k):
            z_j, bk_j, _ = zs_with_bins[j]
            pool = bin_pool_arrays.get(bk_j)
            if pool is None or len(pool) < 10:
                draws = rng.standard_normal(n_resamp)
            else:
                draws = rng.choice(pool, size=n_resamp, replace=True)
            mask = draws < Z_THRESH
            sim_stats += draws**2 * mask
        n_ge = np.sum(sim_stats >= obs)
        # Randomised p-value for ties
        n_eq = np.sum(sim_stats == obs)
        u = rng.uniform()
        return (n_ge - n_eq + n_eq * u + 1) / (n_resamp + 1)

    # ================================================================
    # Holdout check (5%): both all-rows and panel-K-only
    # ================================================================
    print("\n--- Holdout check ---", flush=True)
    RNG2 = np.random.default_rng(123)
    all_tids_arr = np.array(indiv_tids)
    RNG2.shuffle(all_tids_arr)
    n_hold = max(200, len(all_tids_arr) // 20)
    holdout = set(all_tids_arr[:n_hold])

    for label, filter_fn in [("all rows", lambda zs: zs),
                              ("panel-K only (chg-based)", lambda zs: [x for x in zs if x[2]=="chg"])]:
        pvals = []
        for tid in holdout:
            zs = filter_fn(tourn_z[tid])
            if len(zs) < 1:
                continue
            pv = resample_pvalue(zs, N_SIM1, RNG)
            pvals.append(pv)

        if not pvals:
            rp(f"### Holdout: {label} -- no eligible tournaments\n")
            continue

        pv_arr = np.array(pvals)
        hist, edges = np.histogram(pv_arr, bins=10, range=(0,1))
        rp(f"### Holdout: {label} (n={len(pvals):,})\n")
        rp("| Bin | Count | Share |")
        rp("|-----|-------|-------|")
        for i in range(10):
            rp(f"| [{edges[i]:.1f}, {edges[i+1]:.1f}) | {hist[i]:,} | {100*hist[i]/len(pv_arr):.1f}% |")
        rp("")
        try:
            from scipy.stats import kstest
            ks_stat, ks_p = kstest(pv_arr, 'uniform')
            rp(f"KS: stat={ks_stat:.4f}, p={ks_p:.4f} {'PASS' if ks_p>0.05 else 'FAIL'}\n")
        except ImportError:
            pass

        # For >=3 established players
        pvals3 = []
        for tid in holdout:
            zs = filter_fn(tourn_z[tid])
            if len(zs) < 3: continue
            pv = resample_pvalue(zs, N_SIM1, RNG)
            pvals3.append(pv)
        if pvals3:
            pv3_arr = np.array(pvals3)
            hist3, _ = np.histogram(pv3_arr, bins=10, range=(0,1))
            rp(f"  >= 3 established (n={len(pvals3):,}):")
            rp(f"  Bin shares: {', '.join(f'{100*h/len(pv3_arr):.0f}%' for h in hist3)}")
            try:
                from scipy.stats import kstest
                ks3, ksp3 = kstest(pv3_arr, 'uniform')
                rp(f"  KS: stat={ks3:.4f}, p={ksp3:.4f} {'PASS' if ksp3>0.05 else 'FAIL'}\n")
            except ImportError:
                pass

    # Check if holdout passed before full run
    # (We print and continue; the user can inspect the log)
    rp("---\n")

    # ================================================================
    # Full run: two-stage with checkpoints
    # ================================================================
    print(f"\n--- Full run: {len(indiv_tids)-len(holdout):,} training tournaments ---", flush=True)
    train_tids = [tid for tid in indiv_tids if tid not in holdout]

    # Load existing checkpoints
    done = {}
    for ck in sorted(CKPT_DIR.glob("ckpt_*.parquet")):
        df = pl.read_parquet(ck)
        for r in df.iter_rows(named=True):
            done[r["tournament_id"]] = r
    print(f"  Already checkpointed: {len(done):,}", flush=True)

    buf = []
    ckpt_n = len(list(CKPT_DIR.glob("ckpt_*.parquet")))
    for i, tid in enumerate(train_tids):
        if tid in done: continue
        zs = tourn_z[tid]
        if not zs:
            buf.append({"tournament_id":tid,"donor_stat":0,"donor_count":0,"donor_pvalue":1.0,"n_est":0})
            continue
        pv1 = resample_pvalue(zs, N_SIM1, RNG)
        if pv1 < 0.05:
            pv = resample_pvalue(zs, N_SIM2, RNG)
        else:
            pv = pv1
        obs = tournament_stat([z for z,_,_ in zs])
        nd = sum(1 for z,_,_ in zs if z < Z_THRESH)
        buf.append({"tournament_id":tid,"donor_stat":obs,"donor_count":nd,"donor_pvalue":pv,"n_est":len(zs)})

        if (i+1) % 5000 == 0:
            print(f"    {i+1:,}/{len(train_tids):,} | buf={len(buf):,}", flush=True)
        if len(buf) >= CKPT_EVERY:
            pl.DataFrame(buf).write_parquet(CKPT_DIR / f"ckpt_{ckpt_n:04d}.parquet")
            ckpt_n += 1; buf.clear()

    if buf:
        pl.DataFrame(buf).write_parquet(CKPT_DIR / f"ckpt_{ckpt_n:04d}.parquet")
        ckpt_n += 1; buf.clear()

    # Collect all
    print("Collecting...", flush=True)
    all_res = {}
    for ck in sorted(CKPT_DIR.glob("ckpt_*.parquet")):
        for r in pl.read_parquet(ck).iter_rows(named=True):
            all_res[r["tournament_id"]] = r
    # Add holdout
    for tid in holdout:
        zs = tourn_z[tid]
        if not zs: continue
        pv = resample_pvalue(zs, N_SIM1, RNG)
        obs = tournament_stat([z for z,_,_ in zs])
        nd = sum(1 for z,_,_ in zs if z < Z_THRESH)
        all_res[tid] = {"tournament_id":tid,"donor_stat":obs,"donor_count":nd,"donor_pvalue":pv,"n_est":len(zs)}

    rp(f"Total scored: {len(all_res):,}\n")

    # BH
    train_res = {t:r for t,r in all_res.items() if t not in holdout}
    tpv = np.array([r["donor_pvalue"] for r in train_res.values()])
    ttids = list(train_res.keys())
    n_t = len(tpv)
    si = np.argsort(tpv); sp = tpv[si]
    thr = BH_ALPHA * np.arange(1,n_t+1)/n_t
    below = sp <= thr
    rej = np.zeros(n_t, dtype=bool)
    if below.any():
        mk = np.max(np.where(below)[0])
        rej[si[:mk+1]] = True
    flagged = set(ttids[i] for i in range(n_t) if rej[i])
    fr = 100*len(flagged)/max(1,n_t)
    rp(f"**Donor-flagged (BH 5%)**: {len(flagged):,} / {n_t:,} ({fr:.2f}%)\n")

    # ================================================================
    # Composite + validation + report
    # ================================================================
    # link_z (z-scored)
    link_raw = {}
    for tid in flagged:
        t_rows = res.filter(pl.col("tournament_id")==tid)
        donors_rc = []
        for z,bk,src in tourn_z.get(tid,[]):
            if z < Z_THRESH: donors_rc.append(1)  # count, can't recover rc from z alone
        link_raw[tid] = len(donors_rc)
    lvals = np.array([link_raw.get(t,0) for t in ttids], dtype=float)
    mul = lvals.mean(); sdl = max(lvals.std(ddof=1),0.1)
    link_z = {t:(link_raw.get(t,0)-mul)/sdl for t in ttids}

    # Arbiter
    n_arb = sum(1 for m in tmeta.values() if m.get("arb") is not None)
    rp(f"Arbiter: {n_arb:,} non-null\n")

    # Scores
    rows = []
    for tid in ttids:
        r = train_res[tid]; m = tmeta.get(tid,{})
        rows.append({
            "tournament_id":tid,"event_name":m.get("en",""),"fed":m.get("fed",""),
            "size":m.get("size",0),"is_rapid_blitz":m.get("is_rb",False),"is_team":False,
            "arbiter_hash":m.get("arb"),"donor_stat":r["donor_stat"],
            "donor_pvalue":r["donor_pvalue"],"donor_flagged":tid in flagged,
            "donor_count":r["donor_count"],"link_z":link_z.get(tid,0),
            "n_established":r.get("n_est",0),
        })
    df = pl.DataFrame(rows)
    ds = df["donor_stat"].to_numpy().astype(float)
    mu_d=ds.mean(); sd_d=max(ds.std(ddof=1),0.1)
    df = df.with_columns(((pl.col("donor_stat").cast(pl.Float64)-mu_d)/sd_d).alias("donor_z"))
    df = df.with_columns((pl.col("donor_z")+pl.col("link_z")).alias("composite"))
    df = df.sort("composite", descending=True)
    df.write_parquet(OUT_SCORES, compression="zstd")

    # Validation
    for topn in [100,500]:
        top = df.head(topn)
        tt = set(top["tournament_id"].to_list())
        nt = sum(1 for t in tt if tmeta.get(t,{}).get("is_team",False))
        nrb = sum(1 for t in tt if tmeta.get(t,{}).get("is_rb",False))
        mns = [np.median([pr[2] for pr in [x for x in player_rows if x[0]==t]]) for t in list(tt)[:20] if any(x[0]==t for x in player_rows)]
        feds = Counter(tmeta.get(t,{}).get("fed","") for t in tt).most_common(10)
        yrs = Counter((tdates.get(t,"") or "")[:4] for t in tt).most_common(5)
        rp(f"\n### Top {topn}")
        rp(f"Team: {nt}, R/B: {nrb}, Feds: {', '.join(f'{f}({c})' for f,c in feds)}")
        rp(f"Years: {', '.join(f'{y}({c})' for y,c in yrs)}")

    rp("\n## Top 20\n")
    for i, r in enumerate(df.head(20).iter_rows(named=True)):
        m = tmeta.get(r["tournament_id"],{})
        rp(f"**{i+1}. {m.get('en','')}** Fed={m.get('fed','')}, Size={r['size']}")
        rp(f"  stat={r['donor_stat']:.2f} p={r['donor_pvalue']:.4f} z={r['donor_z']:.2f} link={r['link_z']:.2f} comp={r['composite']:.2f}")

    rp(f"\n## Before/After\n| | v1 | v4 |\n|---|---|---|\n| Flag rate | 26.8% | {fr:.2f}% |")
    rp(f"| Team in top 100 | 100% | excluded |")
    rp(f"| Arbiter bug | 1 hash | {n_arb:,} non-null |\n")
    rp("## Caveats\nResults-level patterns, not proof. Pairings not observed. Team events excluded.\n")

    REPORT.write_text("".join(report), encoding="utf-8")
    print(f"\nDone in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
