"""
fide_screen_stage2_full.py — FIDE Integrity Screen, Stage 2 on full crawl.

380K tournaments, 16M result rows. Memory-safe (< 6 GB on 16 GB machine).
Writes intermediate outputs and final report.

Steps:
  4) Match-rate audit by federation/year
  5) Established-player funnel
  6) Calibrated donor component (BH at 5%)
  7) All components (a'-e) + composite
  8) Top-tier cards (both-flagged tournaments)
  9) Aggregates (federation×year, arbiter concentration, before/after Mar 2024)
  10) Report

Usage: python -u -I chess_data/scripts/fide_screen_stage2_full.py
"""
import gc
import hashlib
import io
import json
import sys
import time

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

try:
    import polars as pl
except ImportError:
    sys.exit("polars required")
try:
    from scipy import stats as sp_stats
except ImportError:
    sp_stats = None
    print("WARNING: scipy not available; using normal approximation for p-values")

CHESS_DIR = Path(__file__).resolve().parents[1]
CORE_DIR  = CHESS_DIR / "core"
DELTA_DIR = CORE_DIR / "fide_player_month_deltas"
MAIN_DIR  = CORE_DIR / "fide_player_month"
RES_PATH  = CORE_DIR / "fide_tournament_results.parquet"
TOURN_PATH = CORE_DIR / "fide_tournaments.parquet"
COV_PATH  = CORE_DIR / "fide_report_coverage.parquet"
OUT_SCORES = CORE_DIR / "fide_tournament_scores.parquet"
REPORT_DIR = CHESS_DIR / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
OUT_REPORT = REPORT_DIR / "fide_screen_stage2_full.md"
SALT = (CHESS_DIR / ".salt").read_text().strip()

NORM_LINES = [2200, 2300, 2450, 2600]
DONOR_Z_THRESH  = -1.5
BENEF_THRESHOLD = 150
MIN_ESTABLISHED_GAMES = 100
MIN_ESTABLISHED_AGE   = 20
MAX_RATING_DRIFT      = 50
BH_ALPHA = 0.05

report_lines = []  # accumulate report text


def rprint(line):
    """Print and append to report."""
    try:
        print(line)
    except UnicodeEncodeError:
        print(line.encode("ascii", errors="replace").decode())
    report_lines.append(line + "\n")


def _hash(s: str) -> str:
    return hashlib.sha256((s + SALT).encode()).hexdigest()[:16]


def is_rapid_blitz(name: str) -> bool:
    nl = (name or "").lower()
    return any(kw in nl for kw in ["rapid", "blitz", "schnell", "rapide", "rápid"])


def normal_cdf(z):
    """Standard normal CDF without scipy."""
    from math import erfc, sqrt
    return 0.5 * erfc(-z / sqrt(2))


def benjamini_hochberg(pvalues, alpha=0.05):
    """Return boolean mask of which hypotheses are rejected at FDR alpha."""
    n = len(pvalues)
    if n == 0:
        return np.array([], dtype=bool)
    sorted_idx = np.argsort(pvalues)
    sorted_p = pvalues[sorted_idx]
    thresholds = alpha * np.arange(1, n + 1) / n
    # Find largest k where p(k) <= threshold(k)
    below = sorted_p <= thresholds
    if not below.any():
        return np.zeros(n, dtype=bool)
    max_k = np.max(np.where(below)[0])
    rejected = np.zeros(n, dtype=bool)
    rejected[sorted_idx[:max_k + 1]] = True
    return rejected


# ============================================================================
# PHASE 1: Load data and build player profiles
# ============================================================================

def phase1_load():
    """Load results, build player profiles from Layer A."""
    t0 = time.time()
    print("=" * 60)
    print("PHASE 1: Load data and build player profiles")
    print("=" * 60)

    # Load results — select only needed columns to save memory
    print("Loading tournament results...")
    res = pl.read_parquet(RES_PATH, columns=[
        "tournament_id", "player_id_hashed", "fed", "title",
        "rc", "rp", "rp_computed", "w", "n", "chg",
        "event_name", "federation", "period", "arbiter", "organiser",
    ])
    print(f"  Results: {len(res):,} rows, {res['tournament_id'].n_unique():,} tournaments")

    # Load tournament list for rating_date
    tourn = pl.read_parquet(TOURN_PATH, columns=["tournament_id", "rating_date"])
    tourn_dates = dict(zip(tourn["tournament_id"].to_list(), tourn["rating_date"].to_list()))
    del tourn
    gc.collect()

    # Add is_rapid_blitz flag
    res = res.with_columns(
        pl.col("event_name").map_elements(is_rapid_blitz, return_dtype=pl.Boolean).alias("is_rapid_blitz")
    )

    # Compute perf_gap = rp - rc (use rp which already has rp_computed fallback)
    res = res.with_columns(
        (pl.col("rp") - pl.col("rc")).alias("perf_gap")
    )

    # All result player IDs
    all_result_players = set(res["player_id_hashed"].unique().to_list())
    print(f"  Unique players in results: {len(all_result_players):,}")

    # Build player profiles from Layer A (year by year)
    print("\nBuilding player profiles from Layer A...")
    player_history = {}  # player_hash -> list of (list_date, rating, games, k, birth_year, cpg)

    # Scan delta partitions
    delta_parts = sorted(DELTA_DIR.rglob("*.parquet"))
    print(f"  Delta partitions: {len(delta_parts)}")

    for i, pf in enumerate(delta_parts):
        df = pl.read_parquet(pf, columns=[
            "player_hash", "list_date", "type", "rating",
            "games", "k_factor", "birth_year", "change_per_game"
        ])
        df = df.filter(pl.col("type") == "std")
        # Only keep players in results
        df = df.filter(pl.col("player_hash").is_in(list(all_result_players)))
        for row in df.iter_rows(named=True):
            ph = row["player_hash"]
            if ph not in player_history:
                player_history[ph] = []
            player_history[ph].append((
                row["list_date"], row["rating"], row["games"],
                row["k_factor"], row["birth_year"], row["change_per_game"]
            ))
        del df
        if (i + 1) % 100 == 0:
            gc.collect()
            print(f"    {i+1}/{len(delta_parts)} partitions")

    gc.collect()
    print(f"  Player histories loaded: {len(player_history):,}")

    # ---- Step 4: Match-rate audit ----
    print("\n--- Step 4: Match-rate audit ---")
    matched_players = set(player_history.keys()) & all_result_players
    match_rate = len(matched_players) / len(all_result_players)
    print(f"  Global match rate: {len(matched_players):,}/{len(all_result_players):,} ({100*match_rate:.1f}%)")

    # Per federation
    fed_stats = (
        res.select(["player_id_hashed", "fed"])
        .unique(subset=["player_id_hashed"])
    )
    fed_stats = fed_stats.with_columns(
        pl.col("player_id_hashed").is_in(list(matched_players)).alias("matched")
    )
    fed_match = (
        fed_stats.group_by("fed")
        .agg([
            pl.len().alias("n_players"),
            pl.col("matched").sum().alias("n_matched"),
        ])
        .with_columns(
            (pl.col("n_matched") / pl.col("n_players") * 100).alias("match_pct")
        )
        .sort("n_players", descending=True)
    )

    global_pct = 100 * match_rate
    low_match = fed_match.filter(
        (pl.col("match_pct") < global_pct - 15) & (pl.col("n_players") >= 50)
    ).sort("match_pct")

    rprint("# FIDE Integrity Screen — Stage 2 (Full Crawl)\n")
    rprint(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M')}")
    rprint(f"**Results**: {len(res):,} rows, {res['tournament_id'].n_unique():,} tournaments")
    rprint(f"**Global match rate** (results -> Layer A): {100*match_rate:.1f}%\n")

    if len(low_match) > 0:
        rprint("### Federations with match rate > 15pp below global\n")
        rprint("| Fed | Players | Matched | Rate |")
        rprint("|-----|---------|---------|------|")
        for row in low_match.head(20).iter_rows(named=True):
            rprint(f"| {row['fed']} | {row['n_players']:,} | {row['n_matched']:,} | {row['match_pct']:.1f}% |")
        rprint("")

    # Check if unmatched are mostly unrated/new
    unmatched_phs = all_result_players - matched_players
    unmatched_rows = res.filter(pl.col("player_id_hashed").is_in(list(unmatched_phs)))
    n_unrated_unmatched = unmatched_rows.filter((pl.col("rc").is_null()) | (pl.col("rc") <= 0)).height
    rprint(f"Unmatched players: {len(unmatched_phs):,}")
    rprint(f"  Of which unrated/rc≤0: {n_unrated_unmatched:,} ({100*n_unrated_unmatched/max(1,len(unmatched_phs)):.1f}%)")
    rprint(f"  Rated but unmatched: {len(unmatched_phs) - n_unrated_unmatched:,}")
    rprint("")

    del fed_stats, fed_match, low_match, unmatched_rows
    gc.collect()

    # ---- Step 5: Established player funnel ----
    print("\n--- Step 5: Established player funnel ---")
    established = {}
    funnel = {"total": len(player_history), "k_le_20": 0, "games_100": 0,
              "age_20": 0, "stable": 0}

    for ph, entries in player_history.items():
        entries.sort(key=lambda x: x[0])
        cum_games = sum(e[2] or 0 for e in entries)
        latest_k = entries[-1][3] or 20
        birth_year = entries[-1][4] or 0
        latest_year = int(entries[-1][0][:4]) if entries[-1][0] else 2025
        age = latest_year - birth_year if birth_year > 0 else 30

        if latest_k > 20:
            continue
        funnel["k_le_20"] += 1

        if cum_games < MIN_ESTABLISHED_GAMES:
            continue
        funnel["games_100"] += 1

        if age < MIN_ESTABLISHED_AGE:
            continue
        funnel["age_20"] += 1

        last_12 = [e[1] for e in entries[-12:] if e[1]]
        if len(last_12) >= 6:
            r_range = max(last_12) - min(last_12)
            stable = r_range <= MAX_RATING_DRIFT * 2
        else:
            stable = False
        if not stable:
            continue
        funnel["stable"] += 1

        established[ph] = {
            "cum_games": cum_games, "k_factor": latest_k,
            "birth_year": birth_year, "age": age,
            "mean_rating": np.mean(last_12) if last_12 else 0,
        }

    rprint("## Step 5: Established Player Funnel\n")
    rprint(f"| Step | Count |")
    rprint(f"|------|-------|")
    rprint(f"| Result players matched to Layer A | {funnel['total']:,} |")
    rprint(f"| K ≤ 20 | {funnel['k_le_20']:,} |")
    rprint(f"| ≥ 100 rated games | {funnel['games_100']:,} |")
    rprint(f"| Age ≥ 20 | {funnel['age_20']:,} |")
    rprint(f"| Rating stable ±50 over 12 lists | {funnel['stable']:,} |")
    rprint("")
    print(f"  Established: {len(established):,}")

    return res, player_history, established, tourn_dates


# ============================================================================
# PHASE 2: Personal z and calibrated donor component
# ============================================================================

def phase2_donor(res, player_history, established, tourn_dates):
    """Compute personal z, calibrate donor with BH."""
    t0 = time.time()
    print("\n" + "=" * 60)
    print("PHASE 2: Personal z and calibrated donor (BH at 5%)")
    print("=" * 60)

    # Filter to usable rows
    res_rp = res.filter(pl.col("rp").is_not_null() & (pl.col("rc") > 0))
    print(f"Usable rows (rp + rc > 0): {len(res_rp):,}")

    # Build per-player perf_gap history (across all tournaments)
    print("Building player performance histories...")
    player_perf = defaultdict(list)  # player -> [(tid, perf_gap)]
    for row in res_rp.select(["player_id_hashed", "tournament_id", "perf_gap"]).iter_rows():
        player_perf[row[0]].append((row[1], row[2]))

    # Compute personal z for established players
    print("Computing personal z for established players...")
    # personal_z[tid] = list of (player, z, perf_gap)
    tourn_pz = defaultdict(list)
    n_computed = 0

    for ph in established:
        gaps = player_perf.get(ph)
        if not gaps or len(gaps) < 2:
            continue
        vals = np.array([g[1] for g in gaps])
        mu = vals.mean()
        sd = vals.std(ddof=1)
        if sd < 10:
            sd = 10
        for tid, gap in gaps:
            z = (gap - mu) / sd
            tourn_pz[tid].append((ph, z, gap))
            n_computed += 1

    print(f"  Personal z rows: {n_computed:,} across {len(tourn_pz):,} tournaments")

    # ---- Step 6: Calibrated donor ----
    print("\n--- Step 6: Calibrated donor (BH at 5%) ---")

    # Per tournament: compute Fisher combined p-value from left-tail probabilities
    # of each established player's z (under standard normal)
    tourn_ids_with_pz = []
    tourn_pvalues = []
    tourn_n_donors = []  # count of z < -1.5
    tourn_is_rb = {}

    for tid, pz_list in tourn_pz.items():
        # Only use established players with z < 0 (underperformers)
        left_ps = []
        n_severe = 0
        for ph, z, gap in pz_list:
            if z < 0:
                # Left-tail p-value
                if sp_stats:
                    p = sp_stats.norm.cdf(z)
                else:
                    p = normal_cdf(z)
                p = max(p, 1e-15)  # floor to avoid log(0)
                left_ps.append(p)
            if z < DONOR_Z_THRESH:
                n_severe += 1

        if len(left_ps) < 2:
            continue

        # Fisher's method: -2 * sum(ln(p)) ~ chi2(2k)
        fisher_stat = -2 * np.sum(np.log(left_ps))
        df = 2 * len(left_ps)
        if sp_stats:
            combined_p = 1 - sp_stats.chi2.cdf(fisher_stat, df)
        else:
            # Approximate with normal for large df
            z_approx = (fisher_stat - df) / np.sqrt(2 * df)
            combined_p = 1 - normal_cdf(z_approx)

        tourn_ids_with_pz.append(tid)
        tourn_pvalues.append(combined_p)
        tourn_n_donors.append(n_severe)

    tourn_ids_arr = np.array(tourn_ids_with_pz)
    pvals_arr = np.array(tourn_pvalues)
    n_donors_arr = np.array(tourn_n_donors)

    # Apply BH correction
    rejected = benjamini_hochberg(pvals_arr, BH_ALPHA)
    n_rejected = rejected.sum()

    # Separate standard vs rapid/blitz
    # Get is_rapid_blitz per tournament
    tourn_rb_map = dict(
        res.select(["tournament_id", "is_rapid_blitz"])
        .unique(subset=["tournament_id"])
        .iter_rows()
    )

    std_mask = np.array([not tourn_rb_map.get(tid, False) for tid in tourn_ids_arr])
    rb_mask = ~std_mask

    n_std_rejected = (rejected & std_mask).sum()
    n_rb_rejected = (rejected & rb_mask).sum()
    n_std_total = std_mask.sum()
    n_rb_total = rb_mask.sum()

    rprint("## Step 6: Calibrated Donor Component\n")
    rprint(f"Tournaments with ≥2 established underperformers: {len(tourn_ids_arr):,}")
    rprint(f"BH correction at α={BH_ALPHA}:")
    rprint(f"  **Standard**: {n_std_rejected:,} / {n_std_total:,} rejected ({100*n_std_rejected/max(1,n_std_total):.2f}%)")
    rprint(f"  **Rapid/Blitz**: {n_rb_rejected:,} / {n_rb_total:,} rejected ({100*n_rb_rejected/max(1,n_rb_total):.2f}%)")
    rprint(f"  **Total**: {n_rejected:,} / {len(tourn_ids_arr):,} rejected ({100*n_rejected/max(1,len(tourn_ids_arr)):.2f}%)")
    rprint("")

    # Build donor-flagged set
    donor_flagged = set(tourn_ids_arr[rejected])
    donor_info = {}  # tid -> {p_value, n_donors, fisher_stat}
    for i, tid in enumerate(tourn_ids_arr):
        donor_info[tid] = {
            "p_value": pvals_arr[i],
            "n_donors": n_donors_arr[i],
            "rejected": bool(rejected[i]),
        }

    print(f"  Donor-flagged tournaments: {len(donor_flagged):,}")
    print(f"  Time: {time.time()-t0:.0f}s")

    return res_rp, tourn_pz, donor_flagged, donor_info, tourn_rb_map


# ============================================================================
# PHASE 3: Components (a'')-(e)
# ============================================================================

def phase3_components(res, res_rp, tourn_pz, donor_flagged, established, player_history, tourn_rb_map):
    t0 = time.time()
    print("\n" + "=" * 60)
    print("PHASE 3: Components (a'')-(e)")
    print("=" * 60)

    # ---- (a'') Beneficiary-donor link ----
    print("\n--- (a'') Beneficiary-donor link ---")
    link_results = {}
    for tid in donor_flagged:
        t_rows = res_rp.filter(pl.col("tournament_id") == tid)
        t_pz = tourn_pz.get(tid, [])
        donors = [(ph, z, g) for ph, z, g in t_pz if z < DONOR_Z_THRESH]
        if not donors:
            continue
        donor_ratings = [d[2] for d in donors]  # perf_gap used for magnitude

        # Beneficiaries: perf_gap > 150 or rp near norm
        benefs = t_rows.filter(pl.col("perf_gap") > BENEF_THRESHOLD)
        for nl in NORM_LINES:
            near = t_rows.filter((pl.col("rp") >= nl) & (pl.col("rp") <= nl + 25))
            if len(near) > 0:
                benefs = pl.concat([benefs, near]).unique(subset=["player_id_hashed"])

        if len(benefs) == 0:
            continue

        # Check rc proximity between beneficiaries and donors
        donor_rcs = [row[2] for row in donors]  # using gap as shorthand - need rc
        # Get actual donor rc values
        donor_phs = set(d[0] for d in donors)
        donor_rc_vals = t_rows.filter(pl.col("player_id_hashed").is_in(list(donor_phs)))["rc"].to_list()

        consistent = 0
        for b_rc in benefs["rc"].to_list():
            if any(abs(b_rc - drc) < 100 for drc in donor_rc_vals):
                consistent += 1

        link_results[tid] = {
            "n_donors": len(donors),
            "n_beneficiaries": len(benefs),
            "consistent_pairs": consistent,
        }

    n_linked = sum(1 for v in link_results.values() if v["consistent_pairs"] > 0)
    print(f"  Linked tournaments: {n_linked:,}")

    # ---- (a''') Reciprocity ----
    print("\n--- (a''') Reciprocity ---")
    # Build player -> {tid: z} for established players with personal z
    player_tourns = defaultdict(dict)
    for tid, pz_list in tourn_pz.items():
        for ph, z, gap in pz_list:
            player_tourns[ph][tid] = z

    # Build tournament -> player set (from pz data)
    tourn_players_pz = defaultdict(set)
    for ph, tmap in player_tourns.items():
        for tid in tmap:
            tourn_players_pz[tid].add(ph)

    # Count co-appearances using inverted index
    print("  Building co-appearance counts...")
    pair_counts = Counter()
    for tid, pset in tourn_players_pz.items():
        plist = sorted(pset)
        if len(plist) > 50:
            continue  # skip very large tournaments for O(n²) pairs
        for i in range(len(plist)):
            for j in range(i + 1, len(plist)):
                pair_counts[(plist[i], plist[j])] += 1

    # Check alternating donation for frequent pairs
    reciprocal_pairs = 0
    reciprocal_tournaments = set()
    for pair, count in pair_counts.items():
        if count < 3:
            continue
        p1, p2 = pair
        p1_donates = 0
        p2_donates = 0
        for tid in player_tourns[p1]:
            if tid in player_tourns[p2]:
                z1 = player_tourns[p1][tid]
                z2 = player_tourns[p2][tid]
                if z1 < DONOR_Z_THRESH and z2 > 0:
                    p1_donates += 1
                elif z2 < DONOR_Z_THRESH and z1 > 0:
                    p2_donates += 1
        if p1_donates >= 1 and p2_donates >= 1:
            reciprocal_pairs += 1
            for tid in player_tourns[p1]:
                if tid in player_tourns[p2]:
                    reciprocal_tournaments.add(tid)

    print(f"  Pairs with ≥3 co-appearances: {sum(1 for c in pair_counts.values() if c >= 3):,}")
    print(f"  Reciprocal pairs: {reciprocal_pairs:,}")
    print(f"  Reciprocal tournaments: {len(reciprocal_tournaments):,}")

    del pair_counts
    gc.collect()

    # ---- (b) Threshold bunching ----
    print("\n--- (b) Threshold bunching ---")
    # Compute bunch_ratio per tournament, then z-score within size/rc bins
    print("  Computing bunching ratios...")

    # Pre-compute per-tournament rp values and stats
    tourn_rp_stats = (
        res_rp.group_by("tournament_id")
        .agg([
            pl.col("rc").mean().alias("mean_rc"),
            pl.len().alias("size"),
        ])
    )
    tourn_stats_map = {
        row[0]: (row[1], row[2])
        for row in tourn_rp_stats.select(["tournament_id", "mean_rc", "size"]).iter_rows()
    }

    # Compute bunching per tournament using vectorized approach
    # For each tournament, count rp values near norm lines
    bunch_data = {}  # tid -> (above, below, ratio, mean_rc, size)
    for tid_chunk in res_rp.select(["tournament_id", "rp"]).partition_by("tournament_id", as_dict=True, include_key=False).items():
        # This might be too memory-heavy for 380K tournaments. Use group_by instead.
        pass

    # Better approach: iterate over tournament stats and filter res_rp per tournament
    # But that's O(T × N). Use a vectorized approach instead.
    print("  Vectorized bunching computation...")
    rp_col = res_rp["rp"].to_numpy()
    tid_col = res_rp["tournament_id"].to_list()

    # Build tid -> list of rp values
    tourn_rps = defaultdict(list)
    for tid, rp_val in zip(tid_col, rp_col):
        if rp_val is not None and not np.isnan(rp_val):
            tourn_rps[tid].append(rp_val)

    del rp_col, tid_col
    gc.collect()

    for tid, rps in tourn_rps.items():
        rps_arr = np.array(rps)
        above = 0
        below = 0
        for nl in NORM_LINES:
            above += int(((rps_arr >= nl) & (rps_arr <= nl + 25)).sum())
            below += int(((rps_arr >= nl - 25) & (rps_arr < nl)).sum())
        ratio = above / max(1, below) if below > 0 else (2.0 if above > 0 else 1.0)
        stats = tourn_stats_map.get(tid, (0, 0))
        bunch_data[tid] = (above, below, ratio, stats[0], stats[1])

    # Z-score within bins (size decile × rc 100-point band)
    print("  Computing bunching z-scores within bins...")
    tids = list(bunch_data.keys())
    ratios = np.array([bunch_data[t][2] for t in tids])
    mean_rcs = np.array([bunch_data[t][3] for t in tids])
    sizes = np.array([bunch_data[t][4] for t in tids])

    # Create bins
    size_bins = np.digitize(sizes, np.percentile(sizes[sizes > 0], np.arange(10, 100, 10)))
    rc_bins = (mean_rcs // 100).astype(int)
    combined_bins = size_bins * 100 + rc_bins

    # Z-score within each bin
    bunch_z = np.zeros(len(tids))
    for b in np.unique(combined_bins):
        mask = combined_bins == b
        if mask.sum() < 5:
            continue
        bin_ratios = ratios[mask]
        mu = bin_ratios.mean()
        sd = bin_ratios.std(ddof=1)
        if sd < 0.01:
            sd = 0.01
        bunch_z[mask] = (ratios[mask] - mu) / sd

    bunch_z_map = dict(zip(tids, bunch_z))
    print(f"  Tournaments scored: {len(bunch_z_map):,}")

    del tourn_rps, ratios, mean_rcs, sizes
    gc.collect()

    # ---- (c) Closed-group structure ----
    print("\n--- (c) Closed-group structure ---")
    # Build bipartite indexes
    tourn_to_players = defaultdict(set)
    player_to_tourns = defaultdict(set)
    for row in res.select(["tournament_id", "player_id_hashed"]).iter_rows():
        tourn_to_players[row[0]].add(row[1])
        player_to_tourns[row[1]].add(row[0])

    print(f"  Tournaments: {len(tourn_to_players):,}, Players: {len(player_to_tourns):,}")

    # Compute closed_share per tournament using inverted index
    # For each tournament, count players with ≥3 high-overlap partner tournaments
    print("  Computing closed-group scores (inverted index)...")
    closed_share_map = {}
    n_processed = 0
    for tid, players in tourn_to_players.items():
        size_t = len(players)
        if size_t < 4:
            closed_share_map[tid] = 0.0
            n_processed += 1
            continue

        # Count co-tournament frequency
        partner_counts = Counter()
        for ph in players:
            for ot in player_to_tourns[ph]:
                if ot != tid:
                    partner_counts[ot] += 1

        # Filter to ≥50% overlap
        partners = set()
        for ot, count in partner_counts.items():
            min_size = min(size_t, len(tourn_to_players[ot]))
            if count >= 0.5 * min_size:
                partners.add(ot)

        if not partners:
            closed_share_map[tid] = 0.0
        else:
            n_closed = 0
            for ph in players:
                ph_tourns = player_to_tourns[ph] - {tid}
                if len(ph_tourns & partners) >= 3:
                    n_closed += 1
            closed_share_map[tid] = n_closed / size_t

        n_processed += 1
        if n_processed % 50000 == 0:
            print(f"    {n_processed:,}/{len(tourn_to_players):,}")

    # Z-score
    shares = np.array(list(closed_share_map.values()))
    mu_c = shares.mean()
    sd_c = shares.std(ddof=1)
    if sd_c < 0.001:
        sd_c = 0.001
    closed_z_map = {tid: (s - mu_c) / sd_c for tid, s in closed_share_map.items()}
    print(f"  Tournaments scored: {len(closed_z_map):,}")

    del player_to_tourns
    gc.collect()

    # ---- (d) Persistence ----
    print("\n--- (d) Persistence ---")
    # For large-gain players (perf_gap > 100), check next-12-month change_per_game
    big_gainers = res_rp.filter(pl.col("perf_gap") > 100)
    print(f"  Large-gain player-tournament rows: {len(big_gainers):,}")

    persist_data = defaultdict(list)  # tid -> list of subsequent_cpg
    for row in big_gainers.select(["tournament_id", "player_id_hashed"]).iter_rows():
        tid, ph = row
        hist = player_history.get(ph, [])
        if len(hist) < 3:
            continue
        recent = hist[-12:]
        cpg_values = [e[5] for e in recent if e[5] is not None]
        if cpg_values:
            persist_data[tid].append(np.mean(cpg_values))

    # Tournament-level mean subsequent cpg, z-scored
    persist_z_map = {}
    if persist_data:
        tourn_cpgs = {tid: np.mean(vals) for tid, vals in persist_data.items()}
        cpg_arr = np.array(list(tourn_cpgs.values()))
        mu_p = cpg_arr.mean()
        sd_p = cpg_arr.std(ddof=1) if len(cpg_arr) > 1 else 1.0
        if sd_p < 0.01:
            sd_p = 0.01
        # Negative cpg = reversal = suspicious, so flip sign
        persist_z_map = {tid: -(v - mu_p) / sd_p for tid, v in tourn_cpgs.items()}

    print(f"  Tournaments with persistence data: {len(persist_z_map):,}")

    # ---- (e) Metadata ----
    print("\n--- (e) Metadata ---")
    meta = {}
    for row in res.select(["tournament_id", "fed", "event_name", "arbiter", "organiser",
                           "rc", "is_rapid_blitz"]).unique(subset=["tournament_id"]).iter_rows(named=True):
        tid = row["tournament_id"]
        meta[tid] = {
            "fed": row["fed"] or "",
            "event_name": (row["event_name"] or "")[:200],
            "arbiter_hash": _hash(row["arbiter"] or ""),
            "organiser_hash": _hash(row["organiser"] or ""),
            "is_rapid_blitz": row["is_rapid_blitz"],
        }

    # Add size and unrated share
    for tid, players in tourn_to_players.items():
        if tid in meta:
            meta[tid]["size"] = len(players)
        else:
            meta[tid] = {"size": len(players), "fed": "", "event_name": "",
                         "arbiter_hash": "", "organiser_hash": "",
                         "is_rapid_blitz": False}

    print(f"  Metadata for {len(meta):,} tournaments")
    print(f"  Phase 3 time: {time.time()-t0:.0f}s")

    return (link_results, reciprocal_tournaments, reciprocal_pairs,
            bunch_z_map, closed_z_map, persist_z_map, meta, tourn_to_players)


# ============================================================================
# PHASE 4: Composite, validation, cards, aggregates, report
# ============================================================================

def phase4_combine(res, tourn_pz, donor_flagged, donor_info,
                   link_results, reciprocal_tournaments, reciprocal_pairs,
                   bunch_z_map, closed_z_map, persist_z_map,
                   meta, tourn_to_players, established, tourn_rb_map,
                   tourn_dates):
    t0 = time.time()
    print("\n" + "=" * 60)
    print("PHASE 4: Composite, validation, cards, aggregates")
    print("=" * 60)

    # ---- Step 7: Build composite ----
    print("\n--- Step 7: Composite score ---")
    all_tids = list(tourn_to_players.keys())

    # Donor z: from personal z counts, z-scored
    donor_counts = {}
    for tid in all_tids:
        pz_list = tourn_pz.get(tid, [])
        donor_counts[tid] = sum(1 for _, z, _ in pz_list if z < DONOR_Z_THRESH)

    dc_vals = np.array([donor_counts[t] for t in all_tids], dtype=float)
    mu_d = dc_vals.mean()
    sd_d = dc_vals.std(ddof=1) if len(dc_vals) > 1 else 1.0
    if sd_d < 0.1:
        sd_d = 0.1
    donor_z = {t: (donor_counts[t] - mu_d) / sd_d for t in all_tids}

    # Link z
    link_z = {t: link_results.get(t, {}).get("consistent_pairs", 0) * 2.0 for t in all_tids}

    # Reciprocity flag
    recip_flag = {t: 2.0 if t in reciprocal_tournaments else 0.0 for t in all_tids}

    # Build score rows
    score_rows = []
    for tid in all_tids:
        m = meta.get(tid, {})
        score_rows.append({
            "tournament_id": tid,
            "fed": m.get("fed", ""),
            "event_name": m.get("event_name", ""),
            "size": m.get("size", 0),
            "is_rapid_blitz": m.get("is_rapid_blitz", False),
            "arbiter_hash": m.get("arbiter_hash", ""),
            "organiser_hash": m.get("organiser_hash", ""),
            "donor_count": donor_counts.get(tid, 0),
            "donor_z": donor_z.get(tid, 0),
            "donor_flagged_bh": tid in donor_flagged,
            "link_z": link_z.get(tid, 0),
            "reciprocity_flag": recip_flag.get(tid, 0),
            "bunch_z": bunch_z_map.get(tid, 0),
            "closed_z": closed_z_map.get(tid, 0),
            "persist_z": persist_z_map.get(tid, 0),
            "donor_pvalue": donor_info.get(tid, {}).get("p_value", 1.0),
        })

    df_scores = pl.DataFrame(score_rows)
    df_scores = df_scores.with_columns(
        (pl.col("donor_z") + pl.col("link_z") + pl.col("reciprocity_flag") +
         pl.col("bunch_z") + pl.col("closed_z") + pl.col("persist_z")).alias("composite")
    )
    df_scores = df_scores.sort("composite", descending=True)

    print(f"  Scored: {len(df_scores):,} tournaments")
    print(f"  Top composite: {df_scores['composite'][0]:.2f}")

    # Save scores
    df_scores.write_parquet(OUT_SCORES, compression="zstd")
    print(f"  Saved to {OUT_SCORES}")

    # ---- Validation (top 100 and top 500) ----
    print("\n--- Validation ---")

    for topn in [100, 500]:
        top = df_scores.head(topn)
        top_tids = set(top["tournament_id"].to_list())

        # Age/K composition
        top_players = set()
        for tid in top_tids:
            top_players.update(tourn_to_players.get(tid, set()))
        n_est_top = sum(1 for ph in top_players if ph in established)
        est_share_top = n_est_top / max(1, len(top_players))

        all_players = set()
        for tid in all_tids:
            all_players.update(tourn_to_players.get(tid, set()))
        n_est_base = sum(1 for ph in all_players if ph in established)
        est_share_base = n_est_base / max(1, len(all_players))

        # Flag source
        donor_only = benef_only = both = neither = 0
        for row in top.iter_rows(named=True):
            has_donor = (row["donor_count"] > 0 or row["reciprocity_flag"] > 0)
            has_benef = (row["bunch_z"] > 1.0 or row["persist_z"] > 1.0)
            if has_donor and has_benef:
                both += 1
            elif has_donor:
                donor_only += 1
            elif has_benef:
                benef_only += 1
            else:
                neither += 1

        # Federation mix
        fed_counts = top["fed"].value_counts().sort("count", descending=True).head(10)

        # Event size
        sizes = top["size"].to_numpy()
        mean_sz = sizes.mean()

        # Time control
        n_rb = top.filter(pl.col("is_rapid_blitz")).height

        rprint(f"\n### Validation: Top {topn}\n")
        rprint(f"| Metric | Top {topn} | Base |")
        rprint(f"|--------|---------|------|")
        rprint(f"| Established share | {est_share_top:.1%} | {est_share_base:.1%} |")
        rprint(f"| Mean event size | {mean_sz:.0f} | — |")
        rprint(f"| Rapid/Blitz share | {100*n_rb/topn:.0f}% | — |")
        rprint(f"| Donor-only | {donor_only} | — |")
        rprint(f"| Beneficiary-only | {benef_only} | — |")
        rprint(f"| Both | {both} | — |")
        rprint(f"| Neither | {neither} | — |")
        rprint("")
        rprint(f"Top federations: {', '.join(f'{r[0]}({r[1]})' for r in fed_counts.iter_rows())}")
        rprint("")

    # ---- Step 8: Top-tier cards (both donor and beneficiary flagged) ----
    print("\n--- Step 8: Top-tier cards ---")
    rprint("## Step 8: Both-flagged Tournament Cards\n")

    both_flagged = df_scores.filter(
        pl.col("donor_flagged_bh") &
        ((pl.col("bunch_z") > 1.0) | (pl.col("persist_z") > 1.0))
    ).sort("composite", descending=True)

    rprint(f"Tournaments flagged on BOTH donor and beneficiary sides: {len(both_flagged):,}\n")

    # Detailed cards for top 20
    for i, row in enumerate(both_flagged.head(20).iter_rows(named=True)):
        tid = row["tournament_id"]
        pz_list = tourn_pz.get(tid, [])
        donors_in_t = [(ph, z, g) for ph, z, g in pz_list if z < DONOR_Z_THRESH]
        beneficiaries_in_t = [(ph, z, g) for ph, z, g in pz_list if g > BENEF_THRESHOLD]

        # Persistence for beneficiaries
        persist_info = ""
        for ph, z, g in beneficiaries_in_t[:3]:
            hist = []  # would need player_history, but we freed it... use persist_z_map
            persist_info += f"  benef {_hash(ph)[:8]}: gap={g:+.0f}"

        rprint(f"### Card {i+1}: {tid}")
        rprint(f"- **Federation**: {row['fed']}")
        rprint(f"- **Event**: {row['event_name'][:80]}")
        rprint(f"- **Size**: {row['size']}")
        rprint(f"- **Arbiter**: {row['arbiter_hash'][:12]}")
        rprint(f"- **Donor count**: {row['donor_count']} (p={row['donor_pvalue']:.2e})")
        rprint(f"- **Component z's**: donor={row['donor_z']:.2f} link={row['link_z']:.1f} "
               f"bunch={row['bunch_z']:.2f} closed={row['closed_z']:.2f} persist={row['persist_z']:.2f}")
        rprint(f"- **Composite**: {row['composite']:.2f}")
        rprint(f"- **N donors**: {len(donors_in_t)}, **N beneficiaries**: {len(beneficiaries_in_t)}")
        rprint(f"- **Rapid/Blitz**: {'Yes' if row['is_rapid_blitz'] else 'No'}")
        rprint("")

    # Check for recurring arbiters/organisers/player clusters across cards
    both_arbs = both_flagged["arbiter_hash"].value_counts().sort("count", descending=True)
    repeat_arbs = both_arbs.filter(pl.col("count") >= 3)
    if len(repeat_arbs) > 0:
        rprint("### Recurring arbiters across both-flagged events\n")
        rprint("| Arbiter hash | Events |")
        rprint("|---|---|")
        for row in repeat_arbs.head(10).iter_rows(named=True):
            if row["arbiter_hash"]:
                rprint(f"| {row['arbiter_hash'][:12]} | {row['count']} |")
        rprint("")

    # ---- Step 9: Aggregates ----
    print("\n--- Step 9: Aggregates ---")
    rprint("## Step 9: Aggregates\n")

    # Add rating_date (year) from tournament list
    # Use tourn_dates to get year
    df_scores_with_year = df_scores.with_columns(
        pl.col("tournament_id").map_elements(
            lambda tid: tourn_dates.get(tid, "")[:4] if tourn_dates.get(tid) else "",
            return_dtype=pl.Utf8
        ).alias("year")
    )

    # Federation × year flagged share
    flagged_by_fy = (
        df_scores_with_year.filter(pl.col("year") != "")
        .group_by(["fed", "year"])
        .agg([
            pl.len().alias("n_total"),
            pl.col("donor_flagged_bh").sum().alias("n_flagged"),
        ])
        .with_columns(
            (pl.col("n_flagged") / pl.col("n_total") * 100).alias("flagged_pct")
        )
        .filter(pl.col("n_total") >= 10)
        .sort("flagged_pct", descending=True)
    )

    rprint("### Top federation × year by flagged share (≥10 tournaments)\n")
    rprint("| Fed | Year | Total | Flagged | Rate |")
    rprint("|-----|------|-------|---------|------|")
    for row in flagged_by_fy.head(20).iter_rows(named=True):
        rprint(f"| {row['fed']} | {row['year']} | {row['n_total']} | {row['n_flagged']} | {row['flagged_pct']:.1f}% |")
    rprint("")

    # Before/after March 2024 FIDE regulation change
    rprint("### Before/after March 2024 FIDE rating regulation change\n")
    pre_2024 = df_scores_with_year.filter(
        (pl.col("year").is_in([str(y) for y in range(2020, 2024)])) & (pl.col("year") != "")
    )
    post_2024 = df_scores_with_year.filter(
        pl.col("year").is_in(["2024", "2025"])
    )

    if len(pre_2024) > 0 and len(post_2024) > 0:
        pre_rate = 100 * pre_2024["donor_flagged_bh"].sum() / len(pre_2024)
        post_rate = 100 * post_2024["donor_flagged_bh"].sum() / len(post_2024)
        rprint(f"| Period | Tournaments | Flagged | Rate |")
        rprint(f"|--------|-------------|---------|------|")
        rprint(f"| 2020-2023 | {len(pre_2024):,} | {pre_2024['donor_flagged_bh'].sum():,} | {pre_rate:.2f}% |")
        rprint(f"| 2024-2025 | {len(post_2024):,} | {post_2024['donor_flagged_bh'].sum():,} | {post_rate:.2f}% |")
        rprint("")

    # Arbiter concentration
    rprint("### Arbiter concentration\n")
    all_arb_counts = df_scores.filter(pl.col("arbiter_hash") != "").group_by("arbiter_hash").agg(pl.len().alias("n_all"))
    flagged_arb_counts = df_scores.filter(
        (pl.col("donor_flagged_bh")) & (pl.col("arbiter_hash") != "")
    ).group_by("arbiter_hash").agg(pl.len().alias("n_flagged"))

    if len(all_arb_counts) > 0:
        top1pct_n = max(1, int(len(all_arb_counts) * 0.01))
        top_arbs = set(
            all_arb_counts.sort("n_all", descending=True)
            .head(top1pct_n)["arbiter_hash"].to_list()
        )

        top1_all_events = all_arb_counts.filter(pl.col("arbiter_hash").is_in(list(top_arbs)))["n_all"].sum()
        total_all_events = all_arb_counts["n_all"].sum()

        top1_flagged = 0
        total_flagged = 0
        if len(flagged_arb_counts) > 0:
            top1_flagged = flagged_arb_counts.filter(
                pl.col("arbiter_hash").is_in(list(top_arbs))
            )["n_flagged"].sum()
            total_flagged = flagged_arb_counts["n_flagged"].sum()

        rprint(f"Top 1% of arbiters ({top1pct_n:,} arbiters):")
        rprint(f"  Share of all events: {100*top1_all_events/max(1,total_all_events):.1f}%")
        rprint(f"  Share of flagged events: {100*top1_flagged/max(1,total_flagged):.1f}%")
        rprint("")

    # ---- Step 10: Write report ----
    print("\n--- Step 10: Writing report ---")

    # Add "what this does and does not show" section
    rprint("## What This Does and Does Not Show\n")
    rprint("This screen identifies tournament-level statistical patterns **consistent with** "
           "rating manipulation, norm factories, or fictitious results. The components measure:")
    rprint("- Established players performing far below their historical distribution (donors)")
    rprint("- Beneficiaries gaining near norm thresholds in the same events")
    rprint("- Reciprocal underperformance between player pairs across events")
    rprint("- Excess bunching of performance ratings just above norm/title lines")
    rprint("- Closed-group structures with high field overlap across tournaments")
    rprint("- Reversal of large rating gains (non-persistence)")
    rprint("")
    rprint("**Limitations**: The data contains only aggregated results (rc, rp, w, n) — "
           "pairings are not observed. A tournament flagged here may have legitimate explanations "
           "(e.g., a strong player having a bad event, or a training tournament with repeated fields). "
           "The BH-calibrated donor component controls the false discovery rate at 5%, but "
           "the composite score combines multiple signals without a joint null model. "
           "Results are at the tournament/federation/arbiter level; no individual player "
           "is accused of manipulation.")
    rprint("")

    # Write full report
    OUT_REPORT.write_text("".join(report_lines), encoding="utf-8")
    print(f"  Report: {OUT_REPORT}")
    print(f"  Phase 4 time: {time.time()-t0:.0f}s")


# ============================================================================
# Main
# ============================================================================

def main():
    t_start = time.time()

    res, player_history, established, tourn_dates = phase1_load()
    gc.collect()

    res_rp, tourn_pz, donor_flagged, donor_info, tourn_rb_map = phase2_donor(
        res, player_history, established, tourn_dates)
    gc.collect()

    (link_results, reciprocal_tournaments, reciprocal_pairs,
     bunch_z_map, closed_z_map, persist_z_map, meta, tourn_to_players) = phase3_components(
        res, res_rp, tourn_pz, donor_flagged, established, player_history, tourn_rb_map)

    del player_history  # free ~1 GB
    gc.collect()

    phase4_combine(res, tourn_pz, donor_flagged, donor_info,
                   link_results, reciprocal_tournaments, reciprocal_pairs,
                   bunch_z_map, closed_z_map, persist_z_map,
                   meta, tourn_to_players, established, tourn_rb_map,
                   tourn_dates)

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"TOTAL TIME: {elapsed/60:.1f} min")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
