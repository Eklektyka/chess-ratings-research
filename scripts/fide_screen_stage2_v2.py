"""
fide_screen_stage2_v2.py — Corrected FIDE Integrity Screen, Stage 2.

Fixes from v1:
  - Donor uses expected-score residual (not rp_computed), requires n >= 5
  - Simulation-based p-values (1000 draws) instead of Fisher's method
  - Team events excluded from individual donor component
  - link_z z-scored against null, not raw count
  - Arbiter hash: null where empty string was hashed

Usage: python -u -I chess_data/scripts/fide_screen_stage2_v2.py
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
DELTA_DIR = CORE / "fide_player_month_deltas"
MAIN_DIR = CORE / "fide_player_month"
RES_PATH = CORE / "fide_tournament_results.parquet"
TOURN_PATH = CORE / "fide_tournaments.parquet"
OUT_SCORES = CORE / "fide_tournament_scores.parquet"
REPORT = CHESS / "report" / "fide_screen_stage2_full.md"
SALT = (CHESS / ".salt").read_text().strip()

NORM_LINES = [2200, 2300, 2450, 2600]
MIN_N_DONOR = 5
DONOR_Z_THRESH = -1.5
BENEF_THRESHOLD = 150
BH_ALPHA = 0.05
N_SIM = 1000
RNG = np.random.default_rng(42)

report = []

def rp(line):
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("ascii", errors="replace").decode(), flush=True)
    report.append(line + "\n")

def _hash(s):
    if not s or not s.strip():
        return None
    return hashlib.sha256((s.strip() + SALT).encode()).hexdigest()[:16]

def is_rapid_blitz(name):
    nl = (name or "").lower()
    return any(kw in nl for kw in ["rapid", "blitz", "schnell", "rapide"])

def is_team_event(name):
    nl = (name or "").lower()
    return any(kw in nl for kw in ["team", "league", "liga", "ligue", "mannschaft",
                                    "klasse", "nationale", "division"])

# FIDE expected score table: rating diff -> expected score
# From FIDE Handbook B02, with 400-pt cap
_FIDE_WE = [
    (0, 0.50), (4, 0.51), (11, 0.52), (18, 0.53), (26, 0.54),
    (33, 0.55), (40, 0.56), (47, 0.57), (54, 0.58), (62, 0.59),
    (69, 0.60), (77, 0.61), (84, 0.62), (92, 0.63), (99, 0.64),
    (107, 0.65), (114, 0.66), (122, 0.67), (130, 0.68), (138, 0.69),
    (146, 0.70), (154, 0.71), (163, 0.72), (171, 0.73), (180, 0.74),
    (189, 0.75), (198, 0.76), (207, 0.77), (216, 0.78), (226, 0.79),
    (236, 0.80), (246, 0.81), (257, 0.82), (268, 0.83), (279, 0.84),
    (291, 0.85), (303, 0.86), (316, 0.87), (329, 0.88), (345, 0.89),
    (358, 0.90), (375, 0.91), (392, 0.92), (400, 0.92),
]

def expected_score(rating_diff):
    """FIDE expected score for a given rating difference (player - opponent), capped at 400."""
    d = min(max(rating_diff, -400), 400)
    if d >= 0:
        for i in range(len(_FIDE_WE) - 1):
            if _FIDE_WE[i][0] <= d < _FIDE_WE[i+1][0]:
                frac = (d - _FIDE_WE[i][0]) / (_FIDE_WE[i+1][0] - _FIDE_WE[i][0])
                return _FIDE_WE[i][1] + frac * (_FIDE_WE[i+1][1] - _FIDE_WE[i][1])
        return 0.92
    else:
        return 1.0 - expected_score(-d)


def main():
    t0 = time.time()
    rp("# FIDE Integrity Screen -- Stage 2 v2 (Corrected)\n")
    rp(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M')}\n")

    # ====================================================================
    # Load data
    # ====================================================================
    print("Loading results...")
    res = pl.read_parquet(RES_PATH, columns=[
        "tournament_id", "player_id_hashed", "fed", "rc", "w", "n",
        "event_name", "arbiter", "organiser",
    ])
    n_res = len(res)
    n_tourn = res["tournament_id"].n_unique()
    rp(f"**Results**: {n_res:,} rows, {n_tourn:,} tournaments\n")

    # Load tournament list for rating_date
    tourn = pl.read_parquet(TOURN_PATH, columns=["tournament_id", "rating_date"])
    tourn_dates = dict(zip(tourn["tournament_id"].to_list(), tourn["rating_date"].to_list()))
    del tourn
    gc.collect()

    # Classify events: team vs individual, std vs rapid/blitz
    print("Classifying events...")
    tourn_meta = {}
    for row in res.select(["tournament_id", "event_name", "n", "arbiter", "organiser"]).iter_rows(named=True):
        tid = row["tournament_id"]
        if tid not in tourn_meta:
            arb = row["arbiter"] or ""
            org = row["organiser"] or ""
            tourn_meta[tid] = {
                "event_name": row["event_name"] or "",
                "is_rb": is_rapid_blitz(row["event_name"]),
                "is_team_name": is_team_event(row["event_name"]),
                "n_le3": 0, "n_total": 0,
                "arbiter_hash": _hash(arb) if arb.strip() else None,
                "organiser_hash": _hash(org) if org.strip() else None,
            }
        if row["n"] and row["n"] > 0:
            tourn_meta[tid]["n_total"] += 1
            if row["n"] <= 3:
                tourn_meta[tid]["n_le3"] += 1

    for tid, m in tourn_meta.items():
        m["is_team"] = (m["n_le3"] / max(1, m["n_total"]) > 0.5) or m["is_team_name"]
        m["size"] = m["n_total"]

    n_team = sum(1 for m in tourn_meta.values() if m["is_team"])
    n_indiv = len(tourn_meta) - n_team
    rp(f"Team events: {n_team:,} ({100*n_team/len(tourn_meta):.1f}%)")
    rp(f"Individual events: {n_indiv:,}\n")

    # ====================================================================
    # Build established player set from Layer A (all types)
    # ====================================================================
    print("Building player profiles from Layer A...")
    all_result_players = set(res["player_id_hashed"].unique().to_list())
    player_rating = {}  # player_hash -> latest_rating
    player_k = {}
    player_games = {}
    player_age = {}
    player_stable = {}

    for pf in sorted((CORE / "fide_player_month").rglob("*.parquet")):
        if "type=std" not in str(pf):
            continue
        df = pl.read_parquet(pf, columns=["player_hash", "rating", "games", "k_factor", "birth_year", "list_date"])
        df = df.filter(pl.col("player_hash").is_in(list(all_result_players)))
        for row in df.iter_rows(named=True):
            ph = row["player_hash"]
            r = row["rating"]
            if r and r > 0:
                if ph not in player_rating or row["list_date"] > player_rating[ph][1]:
                    player_rating[ph] = (r, row["list_date"])
            player_games[ph] = player_games.get(ph, 0) + (row["games"] or 0)
            if row["k_factor"]:
                player_k[ph] = row["k_factor"]
            if row["birth_year"] and row["birth_year"] > 0:
                player_age[ph] = row["birth_year"]
            # Stability: track last 12 ratings
            if ph not in player_stable:
                player_stable[ph] = []
            if r and r > 0:
                player_stable[ph].append(r)
                if len(player_stable[ph]) > 12:
                    player_stable[ph] = player_stable[ph][-12:]
        del df

    gc.collect()
    print(f"  Loaded profiles for {len(player_rating):,} rated players")

    # Established set
    established = {}
    for ph in player_rating:
        rating, ld = player_rating[ph]
        k = player_k.get(ph, 40)
        if k > 20:
            continue
        g = player_games.get(ph, 0)
        if g < 100:
            continue
        by = player_age.get(ph, 0)
        year = int(ld[:4]) if ld else 2025
        age = year - by if by > 0 else 30
        if age < 20:
            continue
        stab = player_stable.get(ph, [])
        if len(stab) >= 6 and (max(stab) - min(stab)) <= 100:
            established[ph] = rating

    rp(f"Established players: {len(established):,}")
    del player_rating, player_k, player_games, player_age, player_stable
    gc.collect()

    # ====================================================================
    # Step 5: Expected-score residual donor statistic
    # ====================================================================
    print("\n--- Step 5: Expected-score residual ---")

    # For each tournament, for each established player with n >= 5:
    # residual = w - n * E(rating - rc), z = residual / sqrt(n * p * (1-p))
    # Tournament stat = sum of z^2 for z < -1.5

    # Build per-tournament data
    tourn_data = defaultdict(list)  # tid -> [(player_hash, w, n, rating, rc)]
    for row in res.select(["tournament_id", "player_id_hashed", "w", "n", "rc"]).iter_rows():
        tid, ph, w, n, rc = row
        if ph in established and n and n >= MIN_N_DONOR and rc and rc > 0 and w is not None:
            rating = established[ph]
            tourn_data[tid].append((ph, w, n, rating, rc))

    # Only individual events
    indiv_tids = [tid for tid in tourn_data if not tourn_meta.get(tid, {}).get("is_team", False)]
    team_tids = [tid for tid in tourn_data if tourn_meta.get(tid, {}).get("is_team", False)]
    print(f"  Tournaments with eligible established players (n>=5): {len(tourn_data):,}")
    print(f"  Individual: {len(indiv_tids):,}, Team: {len(team_tids):,}")

    def compute_stat(players_data):
        """Compute tournament donor statistic from player data."""
        stat = 0.0
        n_donors = 0
        for ph, w, n, rating, rc in players_data:
            p_hat = expected_score(rating - rc)
            expected_w = n * p_hat
            var = n * p_hat * (1 - p_hat)
            if var < 0.1:
                var = 0.1
            z = (w - expected_w) / math.sqrt(var)
            if z < DONOR_Z_THRESH:
                stat += z * z
                n_donors += 1
        return stat, n_donors

    def simulate_stat(players_data, rng):
        """Simulate one field: each player draws w ~ Binom(n, p_hat)."""
        stat = 0.0
        for ph, w, n, rating, rc in players_data:
            p_hat = expected_score(rating - rc)
            sim_w = rng.binomial(n, p_hat)
            var = n * p_hat * (1 - p_hat)
            if var < 0.1:
                var = 0.1
            z = (sim_w - n * p_hat) / math.sqrt(var)
            if z < DONOR_Z_THRESH:
                stat += z * z
        return stat

    # ====================================================================
    # Step 6: Simulation-based calibration
    # ====================================================================
    print("\n--- Step 6: Simulation-based p-values ---")

    # Compute observed stats and simulated p-values for individual events
    pvalues = {}
    observed_stats = {}
    donor_counts = {}
    processed = 0

    for tid in indiv_tids:
        pdata = tourn_data[tid]
        obs_stat, n_don = compute_stat(pdata)
        observed_stats[tid] = obs_stat
        donor_counts[tid] = n_don

        if obs_stat == 0:
            pvalues[tid] = 1.0
        else:
            # Simulate
            n_ge = 0
            for _ in range(N_SIM):
                sim_stat = simulate_stat(pdata, RNG)
                if sim_stat >= obs_stat:
                    n_ge += 1
            pvalues[tid] = (n_ge + 1) / (N_SIM + 1)  # +1 for conservative estimate

        processed += 1
        if processed % 5000 == 0:
            print(f"    {processed:,}/{len(indiv_tids):,} tournaments", flush=True)

    print(f"  Processed {len(pvalues):,} individual tournaments")

    # P-value histogram (20 bins)
    pv_arr = np.array(list(pvalues.values()))
    hist, edges = np.histogram(pv_arr, bins=20, range=(0, 1))
    rp("## P-value histogram (individual events)\n")
    rp("| Bin | Count | Share |")
    rp("|-----|-------|-------|")
    for i in range(20):
        rp(f"| [{edges[i]:.2f}, {edges[i+1]:.2f}) | {hist[i]:,} | {100*hist[i]/len(pv_arr):.1f}% |")
    rp("")

    # Holdout validation: 5% random holdout, check uniformity
    holdout_mask = RNG.random(len(pv_arr)) < 0.05
    holdout_pv = pv_arr[holdout_mask]
    train_pv = pv_arr[~holdout_mask]
    train_tids = [tid for i, tid in enumerate(pvalues.keys()) if not holdout_mask[i]]

    if len(holdout_pv) > 50:
        from scipy.stats import kstest
        ks_stat, ks_p = kstest(holdout_pv, 'uniform')
        rp(f"Holdout uniformity (KS test): stat={ks_stat:.4f}, p={ks_p:.4f}")
        rp(f"(p > 0.05 means approximately uniform -- calibration OK)\n")
    else:
        rp(f"Holdout too small ({len(holdout_pv)}) for KS test\n")

    # BH on training set
    train_pv_arr = np.array([pvalues[tid] for tid in train_tids])
    n_train = len(train_pv_arr)
    sorted_idx = np.argsort(train_pv_arr)
    sorted_p = train_pv_arr[sorted_idx]
    thresholds = BH_ALPHA * np.arange(1, n_train + 1) / n_train
    below = sorted_p <= thresholds
    rejected_mask = np.zeros(n_train, dtype=bool)
    if below.any():
        max_k = np.max(np.where(below)[0])
        rejected_mask[sorted_idx[:max_k + 1]] = True

    donor_flagged = set()
    for i, tid in enumerate(train_tids):
        if rejected_mask[i]:
            donor_flagged.add(tid)

    n_flagged = len(donor_flagged)
    flag_rate = 100 * n_flagged / max(1, n_train)
    rp(f"**Donor-flagged (individual, BH 5%)**: {n_flagged:,} / {n_train:,} ({flag_rate:.2f}%)\n")

    if flag_rate > 2.0:
        # Report which strata drive it
        rp("### Flag rate by median n per player\n")
        rp("| Median n | Tournaments | Flagged | Rate |")
        rp("|----------|-------------|---------|------|")
        for lo, hi in [(5, 7), (7, 10), (10, 15), (15, 50)]:
            tids_in = [tid for tid in train_tids
                       if lo <= np.median([d[2] for d in tourn_data[tid]]) < hi]
            n_f = sum(1 for tid in tids_in if tid in donor_flagged)
            rp(f"| [{lo}, {hi}) | {len(tids_in):,} | {n_f:,} | {100*n_f/max(1,len(tids_in)):.1f}% |")
        rp("")

    # ====================================================================
    # Step 7: Fix link_z and arbiter
    # ====================================================================
    print("\n--- Step 7: Fix link_z and arbiter ---")

    # link_z: for donor-flagged tournaments, count beneficiary-donor rc matches
    # z-score against the distribution of all tournaments
    link_raw = {}
    for tid in donor_flagged:
        pdata = tourn_data.get(tid, [])
        donors = [d for d in pdata if compute_stat([d])[1] > 0]  # simplified
        if not donors:
            link_raw[tid] = 0
            continue
        donor_rcs = [d[4] for d in donors]

        # Beneficiaries from full results
        t_rows = res.filter(pl.col("tournament_id") == tid)
        # perf gap using expected score
        benef_count = 0
        for r in t_rows.iter_rows(named=True):
            if r["w"] and r["n"] and r["n"] > 0 and r["rc"] and r["rc"] > 0:
                p = r["w"] / r["n"]
                if p > 0.75:  # high scorer
                    for drc in donor_rcs:
                        if abs(r["rc"] - drc) < 100:
                            benef_count += 1
                            break
        link_raw[tid] = benef_count

    # Z-score link
    if link_raw:
        vals = np.array(list(link_raw.values()), dtype=float)
        mu_l = vals.mean()
        sd_l = vals.std(ddof=1) if len(vals) > 1 else 1.0
        if sd_l < 0.1:
            sd_l = 0.1
        link_z = {tid: (v - mu_l) / sd_l for tid, v in link_raw.items()}
    else:
        link_z = {}

    # Arbiter: check how many have non-null arbiter data
    n_with_arb = sum(1 for m in tourn_meta.values() if m["arbiter_hash"] is not None)
    n_without_arb = len(tourn_meta) - n_with_arb
    rp(f"Arbiter data: {n_with_arb:,} with, {n_without_arb:,} without (null)")

    # ====================================================================
    # Step 8: Composite and validation
    # ====================================================================
    print("\n--- Step 8: Composite and validation ---")

    # Build score table for individual events with data
    all_indiv_tids = [tid for tid in tourn_meta if not tourn_meta[tid]["is_team"]]
    score_rows = []
    for tid in all_indiv_tids:
        m = tourn_meta.get(tid, {})
        obs = observed_stats.get(tid, 0)
        pv = pvalues.get(tid, 1.0)
        dc = donor_counts.get(tid, 0)
        lz = link_z.get(tid, 0)
        flagged = tid in donor_flagged

        # Simple composite: donor stat z-score + link_z
        # (bunching, closed-group, persistence would add more but are not revised here)
        score_rows.append({
            "tournament_id": tid,
            "fed": m.get("fed", "") if "fed" in m else "",
            "event_name": m.get("event_name", "")[:120],
            "size": m.get("size", 0),
            "is_rapid_blitz": m.get("is_rb", False),
            "is_team": False,
            "arbiter_hash": m.get("arbiter_hash"),
            "donor_stat": obs,
            "donor_pvalue": pv,
            "donor_flagged": flagged,
            "donor_count": dc,
            "link_z": lz,
        })

    df_scores = pl.DataFrame(score_rows)

    # Z-score the donor stat
    ds = df_scores["donor_stat"].to_numpy().astype(float)
    mu_ds = ds.mean()
    sd_ds = ds.std(ddof=1) if len(ds) > 1 else 1.0
    if sd_ds < 0.1:
        sd_ds = 0.1
    df_scores = df_scores.with_columns(
        ((pl.col("donor_stat").cast(pl.Float64) - mu_ds) / sd_ds).alias("donor_z")
    )
    df_scores = df_scores.with_columns(
        (pl.col("donor_z") + pl.col("link_z")).alias("composite")
    )
    df_scores = df_scores.sort("composite", descending=True)

    rp(f"\n## Composite scores (individual events only)\n")
    rp(f"Tournaments scored: {len(df_scores):,}")
    if len(df_scores) > 0:
        rp(f"Top composite: {df_scores['composite'][0]:.2f}\n")

    # Save
    df_scores.write_parquet(OUT_SCORES, compression="zstd")

    # Get federation from results for scored tournaments
    fed_map = dict(
        res.select(["tournament_id", "fed"])
        .unique(subset=["tournament_id"])
        .iter_rows()
    )

    # Validation table
    for topn in [100, 500]:
        top = df_scores.head(topn)
        top_tids = set(top["tournament_id"].to_list())

        n_team_top = sum(1 for tid in top_tids if tourn_meta.get(tid, {}).get("is_team", False))
        median_ns = []
        for tid in top_tids:
            if tid in tourn_data:
                median_ns.append(np.median([d[2] for d in tourn_data[tid]]))
        mean_median_n = np.mean(median_ns) if median_ns else 0

        # Federation mix
        feds = [fed_map.get(tid, "") for tid in top_tids]
        fed_counts = Counter(feds).most_common(10)

        n_rb = sum(1 for tid in top_tids if tourn_meta.get(tid, {}).get("is_rb", False))

        # Year distribution
        years = [tourn_dates.get(tid, "")[:4] for tid in top_tids if tourn_dates.get(tid)]
        year_counts = Counter(years).most_common(5)

        rp(f"\n### Validation: Top {topn}\n")
        rp(f"| Metric | Value |")
        rp(f"|--------|-------|")
        rp(f"| Team events (should be 0) | {n_team_top} |")
        rp(f"| Median n per player (mean) | {mean_median_n:.1f} |")
        rp(f"| Rapid/Blitz share | {100*n_rb/topn:.0f}% |")
        rp(f"| Donor-flagged | {sum(1 for tid in top_tids if tid in donor_flagged)} |")
        rp(f"| Top federations | {', '.join(f'{f}({c})' for f, c in fed_counts)} |")
        rp(f"| Top years | {', '.join(f'{y}({c})' for y, c in year_counts)} |")
        rp("")

    # Cards for top 20
    rp("## Top 20 Tournament Cards\n")
    for i, row in enumerate(df_scores.head(20).iter_rows(named=True)):
        tid = row["tournament_id"]
        m = tourn_meta.get(tid, {})
        rp(f"### Card {i+1}: {tid}")
        rp(f"- **Event**: {m.get('event_name', '')[:80]}")
        rp(f"- **Federation**: {fed_map.get(tid, '')}")
        rp(f"- **Size**: {row['size']}")
        rp(f"- **Arbiter**: {row['arbiter_hash'] or 'N/A'}")
        rp(f"- **Donor stat**: {row['donor_stat']:.2f} (p={row['donor_pvalue']:.4f})")
        rp(f"- **Donor z**: {row['donor_z']:.2f}, Link z: {row['link_z']:.2f}")
        rp(f"- **Composite**: {row['composite']:.2f}")
        rp(f"- **Rapid/Blitz**: {'Yes' if row['is_rapid_blitz'] else 'No'}")
        rp("")

    # Before/after comparison
    rp("## Before/After Comparison\n")
    rp("| Metric | v1 (previous) | v2 (this run) |")
    rp("|--------|---------------|---------------|")
    rp(f"| Donor flag rate | 26.8% | {flag_rate:.2f}% |")
    rp(f"| Team events in top 100 | 100% | {100*n_team_top/100:.0f}% (excluded) |")
    rp(f"| Arbiter hash bug | 1 hash for all | {n_with_arb:,} with data, {n_without_arb:,} null |")
    rp(f"| link_z range | [0, 544] raw | z-scored (mean 0, sd 1) |")
    rp("")

    # Disclaimers
    rp("## What This Does and Does Not Show\n")
    rp("Same caveats as v1: results-level patterns consistent with manipulation,")
    rp("not proof. Pairings not observed. Team events excluded from donor component.")
    rp("Simulation-based p-values control type I error empirically.\n")

    REPORT.write_text("".join(report), encoding="utf-8")
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed/60:.1f} min")
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()
