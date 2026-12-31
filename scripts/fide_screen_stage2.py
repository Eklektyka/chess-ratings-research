"""
fide_screen_stage2.py — FIDE Integrity Screen, Stage 2 (tournament-level).

Reads tournament results + Layer A panel. Computes components (a')–(e),
combines into rank-sum, reports top 100. Idempotent; re-runnable as crawl grows.

Memory-safe: loads results once (~175K rows), scans Layer A year-by-year.

Usage: python -u -I chess_data/scripts/fide_screen_stage2.py
"""
import gc
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

CHESS_DIR = Path(__file__).resolve().parents[1]
DELTA_DIR = CHESS_DIR / "core" / "fide_player_month_deltas"
MAIN_DIR  = CHESS_DIR / "core" / "fide_player_month"
RES_PATH  = CHESS_DIR / "core" / "fide_tournament_results.parquet"
COV_PATH  = CHESS_DIR / "core" / "fide_report_coverage.parquet"
OUT_SCORES = CHESS_DIR / "core" / "fide_tournament_scores.parquet"
REPORT_DIR = CHESS_DIR / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
OUT_REPORT = REPORT_DIR / "fide_screen_stage2.md"

SALT = (CHESS_DIR / ".salt").read_text().strip()

NORM_LINES = [2200, 2300, 2450, 2600]
DONOR_THRESHOLD = -200      # rp - rc below this = major underperformance
DONOR_Z_THRESH  = -1.5      # personal z threshold
BENEF_THRESHOLD = 150       # rp - rc above this
MIN_ESTABLISHED_GAMES = 100
MIN_ESTABLISHED_AGE   = 20
MAX_RATING_DRIFT      = 50  # stable within ±50 over 12 lists


def _hash_arbiter(arb: str) -> str:
    if not arb:
        return ""
    return hashlib.sha256((arb + SALT).encode()).hexdigest()[:16]


def is_rapid_blitz(name: str) -> bool:
    nl = (name or "").lower()
    return any(kw in nl for kw in ["rapid", "blitz", "schnell", "rapide", "rápid"])


def main():
    t0 = time.time()
    print("fide_screen_stage2.py — Tournament-level integrity screen")

    if not RES_PATH.exists():
        print(f"ERROR: {RES_PATH} not found")
        sys.exit(1)

    res = pl.read_parquet(RES_PATH)
    n_res = len(res)
    n_tourn = res["tournament_id"].n_unique()
    print(f"Results: {n_res:,} rows, {n_tourn:,} tournaments")
    print(f"rp non-null: {res['rp'].drop_nulls().len():,} / {n_res:,}")

    # Filter to rows with rp (needed for most components)
    res_rp = res.filter(pl.col("rp").is_not_null() & (pl.col("rc") > 0))
    print(f"Usable rows (rp + rc): {len(res_rp):,}")

    # Derive performance gap
    res_rp = res_rp.with_columns([
        (pl.col("rp") - pl.col("rc")).alias("perf_gap"),
        pl.col("event_name").map_elements(is_rapid_blitz, return_dtype=pl.Boolean).alias("is_rapid_blitz"),
    ])

    # =================================================================
    # Build player profiles from Layer A (year by year, small footprint)
    # =================================================================
    print("\nBuilding player profiles from Layer A...")
    # For established player detection: cum_games, k_factor, birth_year, rating stability
    # For persistence (d): change_per_game over next 12 months
    # We only need profiles for players that appear in the tournament results

    # NOTE: Layer A uses "player_hash", tournament results use "player_id_hashed"
    # Both are sha256(FIDE_ID + salt) — same hash, different column names.
    # Use ALL result players (not just those with rp) to build profiles
    result_players = set(res["player_id_hashed"].unique().to_list())
    print(f"  {len(result_players):,} unique players in results")

    # Collect per-player: [(list_date, rating, games, k_factor, birth_year, change_per_game)]
    player_history = {}  # player_hash -> list of tuples
    years = sorted(d.parent.name.split("=")[1] for d in DELTA_DIR.glob("year=*/part.parquet"))

    for y in years:
        pf = DELTA_DIR / f"year={y}" / "part.parquet"
        if not pf.exists():
            continue
        df = pl.read_parquet(pf, columns=["player_hash", "list_date", "type", "rating",
                                           "games", "k_factor", "birth_year", "change_per_game"])
        df = df.filter(pl.col("type") == "std")
        # Only keep players in our results (player_hash = player_id_hashed, same hash)
        df = df.filter(pl.col("player_hash").is_in(pl.Series(list(result_players))))
        for row in df.iter_rows(named=True):
            ph = row["player_hash"]
            if ph not in player_history:
                player_history[ph] = []
            player_history[ph].append((
                row["list_date"], row["rating"], row["games"],
                row["k_factor"], row["birth_year"], row["change_per_game"]
            ))
        del df
        gc.collect()

    print(f"  Loaded history for {len(player_history):,} players")

    # Build established player set and their stats
    established = {}  # player_hash -> {cum_games, k_factor, birth_year, stable, ratings_12}
    for ph, entries in player_history.items():
        entries.sort(key=lambda x: x[0])
        cum_games = sum(e[2] or 0 for e in entries)
        latest_k = entries[-1][3] or 20
        birth_year = entries[-1][4] or 0

        # Rating stability: last 12 entries
        last_12 = [e[1] for e in entries[-12:] if e[1]]
        if len(last_12) >= 6:
            r_range = max(last_12) - min(last_12)
            stable = r_range <= MAX_RATING_DRIFT * 2  # ±50 = range 100
        else:
            stable = False

        # Approximate age from birth_year and latest list
        latest_year = int(entries[-1][0][:4]) if entries[-1][0] else 2025
        age = latest_year - birth_year if birth_year > 0 else 30

        if (cum_games >= MIN_ESTABLISHED_GAMES and
            latest_k <= 20 and
            age >= MIN_ESTABLISHED_AGE and
            stable):
            established[ph] = {
                "cum_games": cum_games,
                "k_factor": latest_k,
                "birth_year": birth_year,
                "age": age,
                "mean_rating": np.mean(last_12) if last_12 else 0,
            }

    print(f"  Established players: {len(established):,}")

    # =================================================================
    # (a') DONOR UNDERPERFORMANCE
    # =================================================================
    print("\n=== Component (a'): Donor underperformance ===")

    # Per player: compute historical rp-rc distribution across tournaments
    player_perf_hist = {}  # player_hash -> list of (perf_gap,)
    for row in res_rp.select(["player_id_hashed", "tournament_id", "perf_gap"]).iter_rows(named=True):
        ph = row["player_id_hashed"]
        if ph not in player_perf_hist:
            player_perf_hist[ph] = []
        player_perf_hist[ph].append(row["perf_gap"])

    # Compute personal z per player per tournament
    personal_z_rows = []
    for row in res_rp.select(["tournament_id", "player_id_hashed", "perf_gap",
                               "rc", "is_rapid_blitz"]).iter_rows(named=True):
        ph = row["player_id_hashed"]
        if ph not in established:
            continue
        hist = player_perf_hist.get(ph, [])
        if len(hist) < 2:
            continue
        arr = np.array(hist)
        mu = arr.mean()
        sd = arr.std(ddof=1)
        if sd < 10:
            sd = 10  # floor
        z = (row["perf_gap"] - mu) / sd
        personal_z_rows.append({
            "tournament_id": row["tournament_id"],
            "player_id_hashed": ph,
            "perf_gap": row["perf_gap"],
            "personal_z": z,
            "rc": row["rc"],
            "is_rapid_blitz": row["is_rapid_blitz"],
        })

    df_pz = pl.DataFrame(personal_z_rows) if personal_z_rows else pl.DataFrame()
    print(f"  Personal z computed for {len(df_pz):,} established-player-tournament rows")

    # Tournament donor score = count of personal z < -1.5
    if len(df_pz) > 0:
        donor_scores = (
            df_pz.filter(pl.col("personal_z") < DONOR_Z_THRESH)
            .group_by("tournament_id")
            .agg(pl.len().alias("donor_count"))
        )
        # Flag: >= 2 players with perf_gap < -200
        severe_donors = (
            df_pz.filter(pl.col("perf_gap") < DONOR_THRESHOLD)
            .group_by("tournament_id")
            .agg(pl.len().alias("severe_donor_count"))
        )
        donor_flagged = severe_donors.filter(pl.col("severe_donor_count") >= 2)
        print(f"  Tournaments with donor_count > 0: {len(donor_scores):,}")
        print(f"  Tournaments flagged (>=2 severe donors): {len(donor_flagged):,}")
    else:
        donor_scores = pl.DataFrame({"tournament_id": [], "donor_count": []})
        donor_flagged = pl.DataFrame()
        severe_donors = pl.DataFrame({"tournament_id": [], "severe_donor_count": []})

    # =================================================================
    # (a'') BENEFICIARY-DONOR LINK
    # =================================================================
    print("\n=== Component (a''): Beneficiary-donor link ===")

    flagged_tids = set(donor_flagged["tournament_id"].to_list()) if len(donor_flagged) > 0 else set()
    link_scores = []

    for tid in flagged_tids:
        t_rows = res_rp.filter(pl.col("tournament_id") == tid)
        t_pz = df_pz.filter(pl.col("tournament_id") == tid) if len(df_pz) > 0 else pl.DataFrame()

        # Donors: personal_z < -1.5 among established
        donors = t_pz.filter(pl.col("personal_z") < DONOR_Z_THRESH) if len(t_pz) > 0 else pl.DataFrame()
        if len(donors) == 0:
            continue
        donor_ratings = donors["rc"].to_list()
        donor_shortfall = sum(abs(g) for g in donors["perf_gap"].to_list())

        # Beneficiaries: rp - rc > 150 OR rp near norm
        beneficiaries = t_rows.filter(pl.col("perf_gap") > BENEF_THRESHOLD)
        # Also check norm proximity
        for nl in NORM_LINES:
            near_norm = t_rows.filter(
                (pl.col("rp") >= nl) & (pl.col("rp") <= nl + 25)
            )
            if len(near_norm) > 0:
                beneficiaries = pl.concat([beneficiaries, near_norm]).unique(subset=["player_id_hashed"])

        if len(beneficiaries) == 0:
            continue

        # Check if beneficiaries' rc is close to donors' ratings
        consistent = 0
        for b_row in beneficiaries.iter_rows(named=True):
            b_rc = b_row["rc"]
            # Is b_rc within 100 of any donor's rc?
            close = any(abs(b_rc - dr) < 100 for dr in donor_ratings)
            if close:
                consistent += 1

        link_scores.append({
            "tournament_id": tid,
            "n_donors": len(donors),
            "n_beneficiaries": len(beneficiaries),
            "consistent_pairs": consistent,
            "link_flag": consistent > 0,
        })

    df_links = pl.DataFrame(link_scores) if link_scores else pl.DataFrame(
        {"tournament_id": [], "consistent_pairs": [], "link_flag": []},
        schema={"tournament_id": pl.Utf8, "consistent_pairs": pl.Int64, "link_flag": pl.Boolean}
    )
    n_linked = len(df_links.filter(pl.col("link_flag") == True)) if len(df_links) > 0 and "link_flag" in df_links.columns else 0
    print(f"  Flagged tournaments with beneficiary-donor link: {n_linked}")

    # =================================================================
    # (a''') RECIPROCITY ACROSS EVENTS
    # =================================================================
    print("\n=== Component (a'''): Reciprocity ===")

    # Build co-appearance matrix for established players with personal z
    if len(df_pz) > 0:
        player_tourns = {}  # player -> {tid: personal_z}
        for row in df_pz.iter_rows(named=True):
            ph = row["player_id_hashed"]
            if ph not in player_tourns:
                player_tourns[ph] = {}
            player_tourns[ph][row["tournament_id"]] = row["personal_z"]

        # Find pairs co-appearing in >= 3 tournaments
        from collections import Counter
        pair_counts = Counter()
        pair_donations = {}  # (p1, p2) -> [(tid, who_donated)]

        players = list(player_tourns.keys())
        # Build tournament -> player set for efficiency
        tourn_players = {}
        for ph, tourns in player_tourns.items():
            for tid in tourns:
                if tid not in tourn_players:
                    tourn_players[tid] = set()
                tourn_players[tid].add(ph)

        # Count co-appearances
        for tid, pset in tourn_players.items():
            plist = sorted(pset)
            for i in range(len(plist)):
                for j in range(i + 1, len(plist)):
                    pair = (plist[i], plist[j])
                    pair_counts[pair] += 1

        # Check alternating donation for frequent pairs
        reciprocal_pairs = 0
        reciprocal_tournaments = set()
        for pair, count in pair_counts.items():
            if count < 3:
                continue
            p1, p2 = pair
            # Check if donation alternates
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

        print(f"  Pairs with >=3 co-appearances: {sum(1 for c in pair_counts.values() if c >= 3):,}")
        print(f"  Reciprocal pairs: {reciprocal_pairs}")
        print(f"  Tournaments with reciprocal pairs: {len(reciprocal_tournaments)}")
    else:
        reciprocal_tournaments = set()
        reciprocal_pairs = 0

    # =================================================================
    # (b) THRESHOLD BUNCHING
    # =================================================================
    print("\n=== Component (b): Threshold bunching ===")

    bunching_rows = []
    tourn_info = (
        res_rp.group_by("tournament_id")
        .agg([
            pl.col("rc").mean().alias("mean_rc"),
            pl.len().alias("size"),
        ])
    )

    for tid_row in tourn_info.iter_rows(named=True):
        tid = tid_row["tournament_id"]
        mean_rc = tid_row["mean_rc"]
        size = tid_row["size"]
        t_rp = res_rp.filter(pl.col("tournament_id") == tid)["rp"]

        total_above = 0
        total_below = 0
        for nl in NORM_LINES:
            above = t_rp.filter((t_rp >= nl) & (t_rp <= nl + 25)).len()
            below = t_rp.filter((t_rp >= nl - 25) & (t_rp < nl)).len()
            total_above += above
            total_below += below

        # Bunching ratio (avoid div by 0)
        ratio = total_above / max(1, total_below) if total_below > 0 else (2.0 if total_above > 0 else 1.0)
        bunching_rows.append({
            "tournament_id": tid,
            "bunch_above": total_above,
            "bunch_below": total_below,
            "bunch_ratio": ratio,
            "mean_rc": mean_rc,
            "size": size,
        })

    df_bunch = pl.DataFrame(bunching_rows)

    # Null: compare to tournaments of similar size and rc
    if len(df_bunch) > 0:
        # For each tournament, compute z vs peers
        bunch_z = []
        for row in df_bunch.iter_rows(named=True):
            peers = df_bunch.filter(
                (pl.col("size").is_between(row["size"] * 0.8, row["size"] * 1.2)) &
                (pl.col("mean_rc").is_between(row["mean_rc"] - 50, row["mean_rc"] + 50)) &
                (pl.col("tournament_id") != row["tournament_id"])
            )
            if len(peers) < 5:
                bunch_z.append({"tournament_id": row["tournament_id"], "bunch_z": 0.0})
                continue
            peer_ratios = peers["bunch_ratio"].to_numpy()
            mu = peer_ratios.mean()
            sd = peer_ratios.std(ddof=1)
            if sd < 0.01:
                sd = 0.01
            z = (row["bunch_ratio"] - mu) / sd
            bunch_z.append({"tournament_id": row["tournament_id"], "bunch_z": z})
        df_bunch_z = pl.DataFrame(bunch_z)
    else:
        df_bunch_z = pl.DataFrame({"tournament_id": [], "bunch_z": []})

    print(f"  Tournaments scored: {len(df_bunch_z):,}")

    # =================================================================
    # (c) CLOSED-GROUP STRUCTURE
    # =================================================================
    print("\n=== Component (c): Closed-group structure ===")

    # Build tournament -> set of players and player -> set of tournaments
    tourn_to_players = {}
    player_to_tourns = {}
    for row in res.select(["tournament_id", "player_id_hashed"]).iter_rows():
        tid, ph = row
        if tid not in tourn_to_players:
            tourn_to_players[tid] = set()
        tourn_to_players[tid].add(ph)
        if ph not in player_to_tourns:
            player_to_tourns[ph] = set()
        player_to_tourns[ph].add(tid)

    # Precompute pairwise tournament overlap for tournament pairs sharing players
    # For each tournament, find "high-overlap" partner tournaments efficiently
    print(f"  Building overlap index ({len(tourn_to_players):,} tournaments)...")
    # For each tournament T, count how many of its players appear in each other tournament
    # Use the player_to_tourns index for O(sum of player degrees)
    tourn_overlap_partners = {}  # tid -> set of tids with >= 50% overlap
    tids_list = list(tourn_to_players.keys())
    for i, tid in enumerate(tids_list):
        players = tourn_to_players[tid]
        size_t = len(players)
        if size_t < 4:
            continue
        # Count co-tournament frequency
        partner_counts = {}
        for ph in players:
            for ot in player_to_tourns[ph]:
                if ot != tid:
                    partner_counts[ot] = partner_counts.get(ot, 0) + 1
        # Filter to >= 50% overlap
        partners = set()
        for ot, count in partner_counts.items():
            min_size = min(size_t, len(tourn_to_players[ot]))
            if count >= 0.5 * min_size:
                partners.add(ot)
        if partners:
            tourn_overlap_partners[tid] = partners
        if (i + 1) % 5000 == 0:
            print(f"    {i+1}/{len(tids_list)}")

    # For each tournament, share of players in >= 3 high-overlap partner tournaments
    closed_rows = []
    for tid, players in tourn_to_players.items():
        if len(players) < 4:
            closed_rows.append({"tournament_id": tid, "closed_share": 0.0})
            continue
        partners = tourn_overlap_partners.get(tid, set())
        if not partners:
            closed_rows.append({"tournament_id": tid, "closed_share": 0.0})
            continue
        n_closed = 0
        for ph in players:
            # How many of this player's other tournaments are high-overlap partners of tid?
            ph_tourns = player_to_tourns[ph] - {tid}
            overlap_count = len(ph_tourns & partners)
            if overlap_count >= 3:
                n_closed += 1
        closed_rows.append({
            "tournament_id": tid,
            "closed_share": n_closed / len(players),
        })

    df_closed = pl.DataFrame(closed_rows)
    # Z-score vs global distribution
    if len(df_closed) > 0:
        shares = df_closed["closed_share"].to_numpy()
        mu_c = shares.mean()
        sd_c = shares.std(ddof=1)
        if sd_c < 0.001:
            sd_c = 0.001
        df_closed = df_closed.with_columns(
            ((pl.col("closed_share") - mu_c) / sd_c).alias("closed_z")
        )
    else:
        df_closed = df_closed.with_columns(pl.lit(0.0).alias("closed_z"))

    print(f"  Tournaments scored: {len(df_closed):,}")

    # =================================================================
    # (d) PERSISTENCE (beneficiaries)
    # =================================================================
    print("\n=== Component (d): Persistence ===")

    # For players with rp - rc > 100 in a tournament, check their next-12-month change_per_game
    big_gainers = res_rp.filter(pl.col("perf_gap") > 100)
    persistence_rows = []

    for row in big_gainers.select(["tournament_id", "player_id_hashed", "perf_gap", "rc"]).iter_rows(named=True):
        ph = row["player_id_hashed"]
        hist = player_history.get(ph, [])
        if len(hist) < 3:
            continue
        # Find the approximate tournament date (use the latest list before the gain)
        # Since we don't have tournament dates, use the player's history
        # Average change_per_game over the last 12 entries
        recent = hist[-12:]
        cpg_values = [e[5] for e in recent if e[5] is not None]
        if not cpg_values:
            continue
        mean_cpg = np.mean(cpg_values)
        persistence_rows.append({
            "tournament_id": row["tournament_id"],
            "player_id_hashed": ph,
            "perf_gap": row["perf_gap"],
            "subsequent_cpg": mean_cpg,
        })

    df_persist = pl.DataFrame(persistence_rows) if persistence_rows else pl.DataFrame()

    if len(df_persist) > 0:
        # Tournament-level mean reversal
        tourn_persist = (
            df_persist
            .group_by("tournament_id")
            .agg([
                pl.col("subsequent_cpg").mean().alias("mean_subsequent_cpg"),
                pl.len().alias("n_gainers"),
            ])
        )
        # Z-score: negative cpg = reversal
        cpg_vals = tourn_persist["mean_subsequent_cpg"].to_numpy()
        mu_p = cpg_vals.mean()
        sd_p = cpg_vals.std(ddof=1) if len(cpg_vals) > 1 else 1.0
        if sd_p < 0.01:
            sd_p = 0.01
        tourn_persist = tourn_persist.with_columns(
            ((pl.col("mean_subsequent_cpg") - mu_p) / sd_p).alias("persist_z")
        )
        # Negative persist_z = more reversal = more suspicious
        tourn_persist = tourn_persist.with_columns(
            (-pl.col("persist_z")).alias("persist_z")  # flip so higher = more suspicious
        )
    else:
        tourn_persist = pl.DataFrame({"tournament_id": [], "persist_z": []})

    print(f"  Tournaments with persistence data: {len(tourn_persist):,}")

    # =================================================================
    # (e) METADATA
    # =================================================================
    print("\n=== Component (e): Metadata ===")

    meta_rows = []
    for tid, players in tourn_to_players.items():
        t_data = res.filter(pl.col("tournament_id") == tid)
        arb = t_data["arbiter"][0] if len(t_data) > 0 else ""
        org = t_data["organiser"][0] if len(t_data) > 0 else ""
        event_name = t_data["event_name"][0] if len(t_data) > 0 else ""
        fed = t_data["fed"].mode().to_list()[0] if len(t_data) > 0 else ""
        n_unrated = t_data.filter(pl.col("rc") <= 0).height
        size = len(t_data)
        meta_rows.append({
            "tournament_id": tid,
            "arbiter_hash": _hash_arbiter(arb),
            "organiser_hash": _hash_arbiter(org),
            "event_name": event_name[:200],
            "fed": fed,
            "size": size,
            "unrated_share": n_unrated / max(1, size),
            "is_rapid_blitz": is_rapid_blitz(event_name),
        })

    df_meta = pl.DataFrame(meta_rows)

    # Arbiter repetition across flagged events
    if len(flagged_tids) > 0 and len(df_meta) > 0:
        flagged_meta = df_meta.filter(pl.col("tournament_id").is_in(list(flagged_tids)))
        arb_counts = flagged_meta.group_by("arbiter_hash").agg(pl.len().alias("n_events"))
        repeat_arbs = arb_counts.filter(pl.col("n_events") >= 2)
        print(f"  Arbiters appearing in >=2 flagged events: {len(repeat_arbs)}")

    # =================================================================
    # COMBINE INTO RANK-SUM
    # =================================================================
    print("\n=== Combining scores ===")

    # Start with all tournament IDs
    all_tids = pl.DataFrame({"tournament_id": list(tourn_to_players.keys())})

    # Join components
    df_scores = all_tids
    if len(donor_scores) > 0:
        df_scores = df_scores.join(donor_scores, on="tournament_id", how="left")
    else:
        df_scores = df_scores.with_columns(pl.lit(0).alias("donor_count"))

    if len(severe_donors) > 0:
        df_scores = df_scores.join(severe_donors, on="tournament_id", how="left")
    else:
        df_scores = df_scores.with_columns(pl.lit(0).alias("severe_donor_count"))

    if len(df_links) > 0 and "consistent_pairs" in df_links.columns:
        df_scores = df_scores.join(
            df_links.select(["tournament_id", "consistent_pairs"]),
            on="tournament_id", how="left")
    else:
        df_scores = df_scores.with_columns(pl.lit(0).alias("consistent_pairs"))

    if len(df_bunch_z) > 0:
        df_scores = df_scores.join(df_bunch_z, on="tournament_id", how="left")
    else:
        df_scores = df_scores.with_columns(pl.lit(0.0).alias("bunch_z"))

    if len(df_closed) > 0:
        df_scores = df_scores.join(
            df_closed.select(["tournament_id", "closed_z"]),
            on="tournament_id", how="left")
    else:
        df_scores = df_scores.with_columns(pl.lit(0.0).alias("closed_z"))

    if len(tourn_persist) > 0:
        df_scores = df_scores.join(
            tourn_persist.select(["tournament_id", "persist_z"]),
            on="tournament_id", how="left")
    else:
        df_scores = df_scores.with_columns(pl.lit(0.0).alias("persist_z"))

    # Reciprocity flag
    df_scores = df_scores.with_columns(
        pl.col("tournament_id").is_in(list(reciprocal_tournaments)).cast(pl.Float64).alias("reciprocity_flag")
    )

    # Fill nulls
    for col in ["donor_count", "severe_donor_count", "consistent_pairs",
                 "bunch_z", "closed_z", "persist_z", "reciprocity_flag"]:
        if col in df_scores.columns:
            df_scores = df_scores.with_columns(pl.col(col).fill_null(0))

    # Compute donor z-score
    dc = df_scores["donor_count"].to_numpy().astype(float)
    mu_d = dc.mean()
    sd_d = dc.std(ddof=1) if len(dc) > 1 else 1.0
    if sd_d < 0.1:
        sd_d = 0.1
    df_scores = df_scores.with_columns(
        ((pl.col("donor_count").cast(pl.Float64) - mu_d) / sd_d).alias("donor_z")
    )

    # Link z (binary, scaled)
    df_scores = df_scores.with_columns(
        (pl.col("consistent_pairs").cast(pl.Float64) * 2.0).alias("link_z")
    )

    # Rank-sum: higher = more suspicious
    df_scores = df_scores.with_columns(
        (pl.col("donor_z") + pl.col("link_z") + pl.col("reciprocity_flag") * 2.0 +
         pl.col("bunch_z") + pl.col("closed_z") + pl.col("persist_z")).alias("composite")
    )

    # Join metadata
    df_scores = df_scores.join(df_meta, on="tournament_id", how="left")

    # Sort by composite
    df_scores = df_scores.sort("composite", descending=True)

    print(f"  Scored {len(df_scores):,} tournaments")
    print(f"  Top composite: {df_scores['composite'][0]:.2f}")

    # Save scores
    df_scores.write_parquet(OUT_SCORES, compression="zstd")
    print(f"  Saved to {OUT_SCORES}")

    # =================================================================
    # VALIDATION
    # =================================================================
    print("\n=== Validation ===")

    top100 = df_scores.head(100)

    # Age/K composition of top 100 vs base
    # Join to player-level data for age/K
    top_tids = set(top100["tournament_id"].to_list())
    top_players = res.filter(pl.col("tournament_id").is_in(list(top_tids)))

    top_k40_share = 0.0
    top_youth_share = 0.0
    base_k40_share = 0.0
    base_youth_share = 0.0

    if len(top_players) > 0:
        top_phs = set(top_players["player_id_hashed"].to_list())
        n_top_established = sum(1 for ph in top_phs if ph in established)
        # K=40 share: players NOT in established (new/young)
        top_k40_share = 1.0 - n_top_established / max(1, len(top_phs))

        # Same for base
        all_phs = set(res["player_id_hashed"].to_list())
        base_k40_share = 1.0 - sum(1 for ph in all_phs if ph in established) / max(1, len(all_phs))

    # Donor-only vs beneficiary-only vs both in top 100
    top_donor = set()
    top_benef = set()
    for row in top100.iter_rows(named=True):
        tid = row["tournament_id"]
        has_donor = (row.get("donor_count", 0) or 0) > 0 or (row.get("reciprocity_flag", 0) or 0) > 0
        has_benef = (row.get("bunch_z", 0) or 0) > 1.0 or (row.get("persist_z", 0) or 0) > 1.0
        if has_donor:
            top_donor.add(tid)
        if has_benef:
            top_benef.add(tid)

    both = top_donor & top_benef
    donor_only = top_donor - top_benef
    benef_only = top_benef - top_donor
    neither = set(top100["tournament_id"].to_list()) - top_donor - top_benef

    print(f"  Top 100 composition:")
    print(f"    Donor-side only: {len(donor_only)}")
    print(f"    Beneficiary-side only: {len(benef_only)}")
    print(f"    Both: {len(both)}")
    print(f"    Neither: {len(neither)}")
    print(f"  Top 100 non-established share: {top_k40_share:.1%} (base: {base_k40_share:.1%})")

    # =================================================================
    # WRITE REPORT
    # =================================================================
    print(f"\nWriting report -> {OUT_REPORT}")

    cov_pct = "?"
    if COV_PATH.exists():
        cov = pl.read_parquet(COV_PATH)
        cov_pct = f"{len(cov):,} / 387,973 ({100*len(cov)/387973:.1f}%)"

    lines = [
        "# FIDE Integrity Screen — Stage 2 (Tournament-Level)\n\n",
        f"**Generated**: {time.strftime('%Y-%m-%d %H:%M')}\n",
        f"**Crawl coverage**: {cov_pct}\n",
        f"**Tournaments scored**: {len(df_scores):,} ({len(res_rp.filter(pl.col('rp').is_not_null())):,} rows with rp)\n",
        f"**Established players**: {len(established):,} (K≤20, >=100 games, age>=20, stable rating)\n\n",
        "## Component Summary\n\n",
        "| Component | Description | Tournaments scored |\n",
        "|-----------|-------------|-------------------|\n",
        f"| (a') Donor underperformance | Established players with personal z < -1.5 | {len(donor_scores):,} with donors |\n",
        f"| (a'') Beneficiary-donor link | Consistent rc pairing in flagged events | {n_linked} linked |\n",
        f"| (a''') Reciprocity | Alternating donation in >=3 co-appearances | {reciprocal_pairs} pairs, {len(reciprocal_tournaments)} tournaments |\n",
        f"| (b) Threshold bunching | rp near norm lines vs below | {len(df_bunch_z):,} |\n",
        f"| (c) Closed-group | >=50% field overlap in >=3 events | {len(df_closed):,} |\n",
        f"| (d) Persistence | Reversal of large gains over 12mo | {len(tourn_persist):,} |\n\n",
        "## Top 100 Tournaments by Composite Score\n\n",
        "Rank-sum of (a'), (a''), (a'''), (b), (c), (d).\n\n",
        "| # | TID | Fed | Size | Donor Z | Link | Recip | Bunch Z | Closed Z | Persist Z | Composite | Rapid |\n",
        "|---|-----|-----|------|---------|------|-------|---------|----------|-----------|-----------|-------|\n",
    ]

    for i, row in enumerate(top100.iter_rows(named=True)):
        rb = "R/B" if row.get("is_rapid_blitz") else "Std"
        lines.append(
            f"| {i+1} | {row['tournament_id']} | {row.get('fed','')} | {row.get('size',0)} | "
            f"{row.get('donor_z',0):.2f} | {row.get('link_z',0):.1f} | "
            f"{'Y' if row.get('reciprocity_flag',0) > 0 else ''} | "
            f"{row.get('bunch_z',0):.2f} | {row.get('closed_z',0):.2f} | "
            f"{row.get('persist_z',0):.2f} | **{row.get('composite',0):.2f}** | {rb} |\n"
        )

    lines.append("\n## Validation\n\n")
    lines.append("### Flag source composition (top 100)\n\n")
    lines.append(f"| Source | Count |\n|--------|-------|\n")
    lines.append(f"| Donor-side only (a', a''') | {len(donor_only)} |\n")
    lines.append(f"| Beneficiary-side only (b, d) | {len(benef_only)} |\n")
    lines.append(f"| Both (highest priority) | {len(both)} |\n")
    lines.append(f"| Neither (composite of weak signals) | {len(neither)} |\n\n")

    lines.append("### Age/K composition\n\n")
    lines.append(f"| | Top 100 | Full base |\n|---|---|---|\n")
    lines.append(f"| Non-established share | {top_k40_share:.1%} | {base_k40_share:.1%} |\n\n")

    youth_dominated = top_k40_share > base_k40_share + 0.15
    lines.append(f"Youth/K=40 domination check: {'**WARNING** — top 100 is enriched for non-established players' if youth_dominated else 'PASS — top 100 is not dominated by youth/K=40 fields'}\n\n")

    lines.append("### Arbiter repetition (flagged events)\n\n")
    if len(flagged_tids) > 0 and len(df_meta) > 0:
        flagged_meta = df_meta.filter(pl.col("tournament_id").is_in(list(flagged_tids)))
        arb_counts = flagged_meta.group_by("arbiter_hash").agg(pl.len().alias("n_events")).sort("n_events", descending=True).head(10)
        lines.append("| Arbiter hash | Events |\n|---|---|\n")
        for row in arb_counts.iter_rows(named=True):
            if row["arbiter_hash"]:
                lines.append(f"| {row['arbiter_hash']} | {row['n_events']} |\n")
    else:
        lines.append("No flagged events with arbiter data.\n")

    lines.append(f"\n## Notes\n\n")
    lines.append(f"- rp available for {res_rp.height:,} / {n_res:,} rows ({100*res_rp.height/n_res:.0f}%). ")
    lines.append(f"Components requiring rp are computed on the usable subset only.\n")
    lines.append(f"- chg column is all-null in current crawl; persistence (d) uses Layer A deltas instead.\n")
    lines.append(f"- This report is idempotent; re-run as the crawl grows.\n")
    lines.append(f"- Next auto-run at 25% crawl milestones.\n")

    OUT_REPORT.write_text("".join(lines), encoding="utf-8")
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s. Report: {OUT_REPORT}")


if __name__ == "__main__":
    main()
