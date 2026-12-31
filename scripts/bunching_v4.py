"""
bunching_v4.py — Robustness checks and donor test for norm-threshold bunching.

Reuses v3 functions (dp_vec, w_req_vec, bootstrap_K, etc.) via import.
Steps:
  1) Per-line K within RR and Swiss separately (8 lines)
  2) Off-line placebo / sawtooth test
  3) 2700 diagnosis
  4) Period x format (RR only)
  5) Donor test (chg of titled players in made-it vs missed events)

Usage: python -u -I chess_data/scripts/bunching_v4.py
"""
import io, sys, time, math, traceback
from pathlib import Path

# Save raw FDs before v3 import (which wraps stdout and may close the buffer)
if sys.platform == "win32":
    import os as _os
    _stdout_fd = _os.dup(1)
    _stderr_fd = _os.dup(2)

import numpy as np
import polars as pl

# --- Import v3 utilities ------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bunching_v3 import (
    dp_vec, w_req_vec, compute_K_from_counts, compute_K_batch,
    bootstrap_K, is_treated_mask, gap_bin_index, check_mem, peak_mem_mb,
    REAL_LINES, PLACEBO_LINES, ALL_LINES, GAP_LEVELS, N_GAPS,
    IDX_M1, IDX_M05, IDX_0, IDX_P05, _DP_P, _DP_D,
    N_BOOT, BOOT_BATCH,
)

# Restore stdout/stderr from saved FDs
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(io.FileIO(_stdout_fd, 'w'), encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(io.FileIO(_stderr_fd, 'w'), encoding="utf-8", errors="replace")

RNG = np.random.default_rng(99)   # different seed from v3

CHESS = Path(__file__).resolve().parents[1]
CORE = CHESS / "core"
BASE_PATH = CORE / "fide_bunching_base.parquet"
BASE_V2   = CORE / "fide_bunching_base_v2.parquet"
RES_PATH  = CORE / "fide_tournament_results.parquet"
REPORT    = CHESS / "report" / "fide_bunching_v4.md"

rpt = []
def rp(s):
    try: print(s, flush=True)
    except UnicodeEncodeError: print(s.encode("ascii","replace").decode(), flush=True)
    rpt.append(s + "\n")

def fail(msg):
    rp(f"\n**FAIL**: {msg}\n")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("".join(rpt), encoding="utf-8")
    sys.exit(1)


def bootstrap_scalar(tourn_vals, tourn_weights_base=None, n_boot=N_BOOT, batch_size=BOOT_BATCH):
    """Poisson bootstrap for a weighted mean.
    tourn_vals: (n_tourns,) float — value per tournament (e.g. mean chg).
    tourn_weights_base: (n_tourns,) float — base weights (e.g. n titled players).
    Returns (point, ci_lo, ci_hi, se).
    """
    if tourn_weights_base is None:
        tourn_weights_base = np.ones(len(tourn_vals), dtype=np.float64)
    valid = np.isfinite(tourn_vals) & (tourn_weights_base > 0)
    vals = tourn_vals[valid]
    wts = tourn_weights_base[valid]
    if len(vals) < 5:
        return np.nan, np.nan, np.nan, np.nan
    point = np.average(vals, weights=wts)
    boots = []
    for start in range(0, n_boot, batch_size):
        bs = min(batch_size, n_boot - start)
        pw = RNG.poisson(1, size=(bs, len(vals))).astype(np.float64)
        total_w = (pw * wts[None, :]).sum(axis=1)
        total_wv = (pw * wts[None, :] * vals[None, :]).sum(axis=1)
        total_w = np.where(total_w > 0, total_w, np.nan)
        boots.append(total_wv / total_w)
    boot_arr = np.concatenate(boots)
    ci_lo = np.nanpercentile(boot_arr, 2.5)
    ci_hi = np.nanpercentile(boot_arr, 97.5)
    se = np.nanstd(boot_arr)
    return point, ci_lo, ci_hi, se


def compute_K_at_offset(tourn_counts_full, center_gap):
    """Compute K centred at a different gap than 0.
    K_offset = log c(center) - log c(center-0.5)
               - 0.5*[(log c(center-0.5) - log c(center-1)) + (log c(center+0.5) - log c(center))]
    tourn_counts_full: (n_tourns, N_GAPS)
    """
    def idx_for(g):
        matches = np.where(np.isclose(GAP_LEVELS, g))[0]
        return int(matches[0]) if len(matches) > 0 else -1
    i0 = idx_for(center_gap)
    im05 = idx_for(center_gap - 0.5)
    im1 = idx_for(center_gap - 1.0)
    ip05 = idx_for(center_gap + 0.5)
    if any(i < 0 or i >= N_GAPS for i in [i0, im05, im1, ip05]):
        return np.nan, np.nan, np.nan
    total = tourn_counts_full.sum(axis=0)
    c0, cm05, cm1, cp05 = total[i0], total[im05], total[im1], total[ip05]
    if any(c <= 0 for c in [c0, cm05, cm1, cp05]):
        return np.nan, np.nan, np.nan
    K_pt = (np.log(c0) - np.log(cm05)
            - 0.5 * ((np.log(cm05) - np.log(cm1)) + (np.log(cp05) - np.log(c0))))
    # Bootstrap
    boot_Ks = []
    for start in range(0, N_BOOT, BOOT_BATCH):
        bs = min(BOOT_BATCH, N_BOOT - start)
        weights = RNG.poisson(1, size=(bs, tourn_counts_full.shape[0])).astype(np.float32)
        wc = weights @ tourn_counts_full
        lc0 = np.log(np.where(wc[:, i0] > 0, wc[:, i0], np.nan))
        lcm05 = np.log(np.where(wc[:, im05] > 0, wc[:, im05], np.nan))
        lcm1 = np.log(np.where(wc[:, im1] > 0, wc[:, im1], np.nan))
        lcp05 = np.log(np.where(wc[:, ip05] > 0, wc[:, ip05], np.nan))
        boot_Ks.append(lc0 - lcm05 - 0.5 * ((lcm05 - lcm1) + (lcp05 - lc0)))
    barr = np.concatenate(boot_Ks)
    ci_lo = np.nanpercentile(barr, 2.5)
    ci_hi = np.nanpercentile(barr, 97.5)
    return K_pt, ci_lo, ci_hi


def main():
    t0 = time.time()
    free = check_mem("start")
    if free < 4:
        print(f"ABORT: only {free:.1f} GB free", file=sys.stderr, flush=True)
        sys.exit(1)
    REPORT.parent.mkdir(parents=True, exist_ok=True)

    rp("# FIDE Bunching v4 — Robustness & Donor Test\n")
    rp(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M')}\n")

    # ==================================================================
    # STEP 0: Build base_v2 with chg column
    # ==================================================================
    print("STEP 0: Build base_v2 with chg...", flush=True)
    if not BASE_V2.exists():
        base = pl.read_parquet(BASE_PATH)
        chg_df = (
            pl.scan_parquet(RES_PATH)
            .select(["tournament_id", "player_id_hashed", "chg"])
            .collect()
        )
        base_v2 = base.join(
            chg_df,
            on=["tournament_id", "player_id_hashed"],
            how="left"
        )
        base_v2.write_parquet(BASE_V2, compression="zstd")
        del chg_df, base
        rp(f"Built {BASE_V2.name}: {BASE_V2.stat().st_size/1e6:.1f} MB")
    else:
        rp(f"Reusing {BASE_V2.name}: {BASE_V2.stat().st_size/1e6:.1f} MB")
    check_mem("after base_v2")

    # ==================================================================
    # Load data
    # ==================================================================
    print("Loading base_v2...", flush=True)
    base = pl.read_parquet(BASE_V2,
        columns=["tournament_id","player_id_hashed","title","rc","w","n",
                 "format","start_year","field_size","chg"])
    rp(f"**Base**: {len(base):,} rows, {base['tournament_id'].n_unique():,} tournaments\n")

    rc_arr = base["rc"].to_numpy().astype(np.float64)
    w_arr = base["w"].to_numpy().astype(np.float64)
    n_arr = base["n"].to_numpy().astype(np.int32)
    title_raw = base["title"].cast(pl.Utf8).fill_null("").to_list()
    title_lower = np.array([t.lower().strip() for t in title_raw])
    fmt_np = np.array(base["format"].fill_null("swiss").to_list())
    year_arr = base["start_year"].to_numpy().astype(np.int32)
    field_arr = base["field_size"].to_numpy().astype(np.int32)
    chg_arr = base["chg"].to_numpy().astype(np.float64)  # NaN where null
    phash_arr = np.array(base["player_id_hashed"].to_list())

    tid_arr = base["tournament_id"].to_numpy()
    unique_tids, tid_ints = np.unique(tid_arr, return_inverse=True)
    n_tourns = len(unique_tids)

    # Mean rc per tournament for step 3
    tourn_mean_rc = np.full(n_tourns, np.nan, dtype=np.float64)
    np.add.at(tourn_mean_rc, tid_ints, rc_arr)
    tourn_count = np.zeros(n_tourns, dtype=np.float64)
    np.add.at(tourn_count, tid_ints, 1.0)
    tourn_mean_rc /= np.where(tourn_count > 0, tourn_count, 1)

    del base
    check_mem("after load")

    # ==================================================================
    # Precompute per-line gap data for RR and Swiss
    # ==================================================================
    print("Precomputing gaps...", flush=True)

    is_rr = fmt_np == "rr"

    line_data = {}
    for lbl, L in ALL_LINES.items():
        print(f"  {lbl} ({L})...", flush=True)
        treated = is_treated_mask(title_lower, lbl)
        w_reqs = w_req_vec(rc_arr, n_arr, L)
        gap_raw = w_arr - w_reqs
        valid = (
            treated &
            ~np.isnan(w_reqs) &
            (w_reqs >= 0) & (w_reqs <= n_arr) &
            (gap_raw >= -3.0) & (gap_raw <= 3.0)
        )
        gap = gap_raw[valid]
        gap_idx = gap_bin_index(gap)
        bin_valid = gap_idx >= 0
        gap_idx = gap_idx[bin_valid]
        tid_v = tid_ints[valid][bin_valid]
        rr_v = is_rr[valid][bin_valid]
        year_v = year_arr[valid][bin_valid]
        n_v = n_arr[valid][bin_valid]
        wreq_v = w_reqs[valid][bin_valid]

        # Build tournament x gap matrices for RR and Swiss
        mat_rr = np.zeros((n_tourns, N_GAPS), dtype=np.float32)
        mat_sw = np.zeros((n_tourns, N_GAPS), dtype=np.float32)
        np.add.at(mat_rr, (tid_v[rr_v], gap_idx[rr_v]), 1)
        np.add.at(mat_sw, (tid_v[~rr_v], gap_idx[~rr_v]), 1)

        # Period x RR matrices
        period = np.zeros(len(year_v), dtype=np.int8)
        period[year_v >= 2014] = 1
        period[year_v >= 2024] = 2
        mat_rr_period = {}
        for p in range(3):
            m = rr_v & (period == p)
            mat = np.zeros((n_tourns, N_GAPS), dtype=np.float32)
            np.add.at(mat, (tid_v[m], gap_idx[m]), 1)
            mat_rr_period[p] = mat

        line_data[lbl] = {
            "L": L,
            "mat_rr": mat_rr,
            "mat_sw": mat_sw,
            "mat_rr_period": mat_rr_period,
            "tid_v": tid_v,
            "gap_idx": gap_idx,
            "rr_v": rr_v,
            "year_v": year_v,
            "n_v": n_v,
            "wreq_v": wreq_v,
            "period": period,
        }

    check_mem("after gap precompute")

    # ==================================================================
    # STEP 1: Per-line K within RR and Swiss
    # ==================================================================
    print("STEP 1: Per-line K by format...", flush=True)
    rp("## Step 1: Per-Line K by Format\n")
    rp("| Line | L | Format | K | 95% CI | c(-1) | c(-0.5) | c(0) | c(+0.5) |")
    rp("|------|---|--------|---|--------|-------|---------|------|---------|")

    for lbl in list(REAL_LINES.keys()) + list(PLACEBO_LINES.keys()):
        ld = line_data[lbl]
        for fmt_name, mat in [("RR", ld["mat_rr"]), ("Swiss", ld["mat_sw"])]:
            total = mat.sum(axis=0)
            if total[IDX_0] < 10 or total[IDX_M05] < 10:
                rp(f"| {lbl} | {ld['L']} | {fmt_name} | — | (too few) | | | | |")
                continue
            try:
                K_pt, ci_lo, ci_hi, _ = bootstrap_K(mat)
            except ValueError as e:
                fail(str(e))
            rp(f"| {lbl} | {ld['L']} | {fmt_name} | {K_pt:+.4f} | "
               f"[{ci_lo:+.4f}, {ci_hi:+.4f}] | "
               f"{int(total[IDX_M1]):,} | {int(total[IDX_M05]):,} | "
               f"{int(total[IDX_0]):,} | {int(total[IDX_P05]):,} |")
    rp("")

    # ==================================================================
    # STEP 2: Off-line placebo (sawtooth test)
    # ==================================================================
    print("STEP 2: Sawtooth test...", flush=True)
    rp("## Step 2: Off-Line Placebo (Sawtooth Test)\n")
    rp("K computed at different center gaps for real lines in round-robins.\n")
    rp("| Line | Center gap | K | 95% CI |")
    rp("|------|-----------|---|--------|")

    sawtooth_significant = False
    for lbl in REAL_LINES.keys():
        ld = line_data[lbl]
        for cg in [-1.0, -0.5, 0.0, 0.5, 1.0]:
            K_pt, ci_lo, ci_hi = compute_K_at_offset(ld["mat_rr"], cg)
            sig = ""
            if not np.isnan(K_pt) and not np.isnan(ci_lo):
                if ci_lo > 0 or ci_hi < 0:
                    if cg != 0.0:
                        sawtooth_significant = True
                        sig = " *"
            rp(f"| {lbl} | {cg:+.1f} | {K_pt:+.4f} | [{ci_lo:+.4f}, {ci_hi:+.4f}]{sig} |")
    rp("")
    if sawtooth_significant:
        rp("**WARNING**: K is significantly non-zero at off-line gaps — possible sawtooth artefact.\n")
    else:
        rp("**PASS**: K is not significantly non-zero at any off-line gap in round-robins.\n")

    # w_req integer vs half split
    rp("### K at gap=0 by w_req type and n parity (RR only)\n")
    rp("| Line | Split | K | c(0) | c(-0.5) |")
    rp("|------|-------|---|------|---------|")
    for lbl in REAL_LINES.keys():
        ld = line_data[lbl]
        rr_mask = ld["rr_v"]
        wreq_v = ld["wreq_v"]
        gap_idx = ld["gap_idx"]
        tid_v = ld["tid_v"]
        n_v = ld["n_v"]

        # w_req integer vs half
        wreq_is_int = np.isclose(wreq_v % 1, 0.0)
        for split_name, split_mask in [("w_req=int", wreq_is_int & rr_mask),
                                        ("w_req=half", ~wreq_is_int & rr_mask)]:
            mat = np.zeros((n_tourns, N_GAPS), dtype=np.float32)
            np.add.at(mat, (tid_v[split_mask], gap_idx[split_mask]), 1)
            total = mat.sum(axis=0)
            if total[IDX_0] < 10 or total[IDX_M05] < 10:
                rp(f"| {lbl} | {split_name} | — | {int(total[IDX_0])} | {int(total[IDX_M05])} |")
                continue
            K_pt = compute_K_from_counts(total)
            rp(f"| {lbl} | {split_name} | {K_pt:+.4f} | {int(total[IDX_0]):,} | {int(total[IDX_M05]):,} |")

        # n odd vs even
        n_is_odd = n_v % 2 == 1
        for split_name, split_mask in [("n=odd", n_is_odd & rr_mask),
                                        ("n=even", ~n_is_odd & rr_mask)]:
            mat = np.zeros((n_tourns, N_GAPS), dtype=np.float32)
            np.add.at(mat, (tid_v[split_mask], gap_idx[split_mask]), 1)
            total = mat.sum(axis=0)
            if total[IDX_0] < 10 or total[IDX_M05] < 10:
                rp(f"| {lbl} | {split_name} | — | {int(total[IDX_0])} | {int(total[IDX_M05])} |")
                continue
            K_pt = compute_K_from_counts(total)
            rp(f"| {lbl} | {split_name} | {K_pt:+.4f} | {int(total[IDX_0]):,} | {int(total[IDX_M05]):,} |")
    rp("")

    # ==================================================================
    # STEP 3: 2700 diagnosis
    # ==================================================================
    print("STEP 3: 2700 diagnosis...", flush=True)
    rp("## Step 3: 2700 Placebo Diagnosis\n")

    ld_2700 = line_data["P2700"]
    tid_v = ld_2700["tid_v"]
    gap_idx = ld_2700["gap_idx"]
    wreq_v = ld_2700["wreq_v"]
    n_v = ld_2700["n_v"]

    # Split by tournament mean rc
    tourn_rc_for_row = tourn_mean_rc[tid_v]
    high_rc = tourn_rc_for_row >= 2650
    low_rc = ~high_rc

    for split_name, split_mask in [("rc < 2650", low_rc), ("rc >= 2650", high_rc)]:
        mat = np.zeros((n_tourns, N_GAPS), dtype=np.float32)
        np.add.at(mat, (tid_v[split_mask], gap_idx[split_mask]), 1)
        total = mat.sum(axis=0)
        n_perf = int(split_mask.sum())
        if total[IDX_0] < 5 or total[IDX_M05] < 5:
            rp(f"**{split_name}**: {n_perf:,} performances, too few for K")
            continue
        try:
            K_pt, ci_lo, ci_hi, _ = bootstrap_K(mat)
        except ValueError as e:
            K_pt = compute_K_from_counts(total)
            ci_lo = ci_hi = np.nan

        # Share where gap=0 is a 50% score
        at_gap0 = (gap_idx == IDX_0) & split_mask
        if at_gap0.sum() > 0:
            wreq_at0 = wreq_v[at_gap0]
            n_at0 = n_v[at_gap0]
            pct_50 = 100 * np.isclose(wreq_at0, n_at0 / 2.0).mean()
            pct_int = 100 * np.isclose(wreq_at0 % 1, 0.0).mean()
        else:
            pct_50 = pct_int = 0.0

        rp(f"**{split_name}**: {n_perf:,} performances, K = {K_pt:+.4f} "
           f"[{ci_lo:+.4f}, {ci_hi:+.4f}]")
        rp(f"  c(0) = {int(total[IDX_0]):,}, c(-0.5) = {int(total[IDX_M05]):,}")
        rp(f"  At gap=0: {pct_50:.1f}% have w_req = n/2 (50% score), "
           f"{pct_int:.1f}% have w_req integer")
    rp("")

    # ==================================================================
    # STEP 4: Period x format (RR only)
    # ==================================================================
    print("STEP 4: Period x RR...", flush=True)
    rp("## Step 4: Period x Round-Robin\n")
    rp("Real-minus-placebo K for round-robins only, by period.\n")

    real_labels = list(REAL_LINES.keys())
    placebo_labels = list(PLACEBO_LINES.keys())
    period_names = {0: "Pre-Jul 2014", 1: "Jul 2014 - Feb 2024", 2: "Mar 2024+"}

    period_diffs = {}  # period -> (diff_point, boot_arr)

    rp("| Period | N (RR treated) | mean K(real) | mean K(placebo) | Diff | 95% CI |")
    rp("|--------|----------------|-------------|-----------------|------|--------|")

    for p_code in range(3):
        K_real_p = []
        K_plac_p = []
        boot_real_p = []
        boot_plac_p = []
        n_perf = 0

        for lbl in real_labels + placebo_labels:
            ld = line_data[lbl]
            mat = ld["mat_rr_period"][p_code]
            total = mat.sum(axis=0)
            if total[IDX_0] < 10 or total[IDX_M05] < 10:
                continue
            try:
                K_pt, ci_lo, ci_hi, barr = bootstrap_K(mat)
            except ValueError as e:
                fail(str(e))
            if lbl in real_labels:
                K_real_p.append(K_pt)
                boot_real_p.append(barr)
                n_perf += int(total.sum())
            else:
                K_plac_p.append(K_pt)
                boot_plac_p.append(barr)

        if len(K_real_p) > 0 and len(K_plac_p) > 0:
            kr = np.mean(K_real_p)
            kp = np.mean(K_plac_p)
            diff_p = kr - kp
            real_b = np.column_stack(boot_real_p)
            plac_b = np.column_stack(boot_plac_p)
            diff_b = np.nanmean(real_b, axis=1) - np.nanmean(plac_b, axis=1)
            ci_lo_p = np.nanpercentile(diff_b, 2.5)
            ci_hi_p = np.nanpercentile(diff_b, 97.5)
            period_diffs[p_code] = (diff_p, diff_b)
            rp(f"| {period_names[p_code]} | {n_perf:,} | {kr:+.4f} | {kp:+.4f} | "
               f"{diff_p:+.4f} | [{ci_lo_p:+.4f}, {ci_hi_p:+.4f}] |")
        else:
            rp(f"| {period_names[p_code]} | {n_perf:,} | — | — | — | (insufficient) |")
    rp("")

    # Test period 0 vs period 2 difference
    if 0 in period_diffs and 2 in period_diffs:
        d0_pt, d0_boot = period_diffs[0]
        d2_pt, d2_boot = period_diffs[2]
        decline = d0_pt - d2_pt
        decline_boot = d0_boot - d2_boot
        decline_ci_lo = np.nanpercentile(decline_boot, 2.5)
        decline_ci_hi = np.nanpercentile(decline_boot, 97.5)
        rp(f"**Period decline (pre-2014 minus Mar 2024+)**: {decline:+.4f}, "
           f"CI [{decline_ci_lo:+.4f}, {decline_ci_hi:+.4f}]")
        if decline_ci_lo > 0:
            rp("**Significant decline**: the RR bunching signal was stronger pre-2014.\n")
        else:
            rp("**No significant decline**: cannot confirm the signal weakened.\n")
    rp("")

    # ==================================================================
    # STEP 5: Donor test
    # ==================================================================
    print("STEP 5: Donor test...", flush=True)
    rp("## Step 5: Donor Test (H2)\n")
    rp("For each RR tournament with a treated player at gap {-1,-0.5,0,+0.5}:")
    rp("compare mean chg of titled players in 'made it' (gap 0/+0.5) vs 'missed' (gap -0.5/-1) events.\n")

    # For each test line, we need:
    # - For each RR tournament, find treated players at gap {-1, -0.5, 0, +0.5}
    # - Classify tournament as "made it" (any treated at 0 or +0.5) or "missed" (all at -0.5 or -1)
    # - Compute mean chg of titled (control) players in that tournament
    # - Compare with bootstrap CI

    test_lines = {"IM": 2450, "GM": 2600}
    placebo_test_lines = {"P2350": 2350, "P2550": 2550}

    def is_titled(title_arr, line_label):
        """Return mask: True = already holds the title or higher."""
        return ~is_treated_mask(title_arr, line_label)

    for test_group_name, test_group in [("Real (IM/GM)", test_lines),
                                         ("Placebo (P2350/P2550)", placebo_test_lines)]:
        rp(f"### {test_group_name}\n")
        rp("| Line | Made-it events | Missed events | Mean chg (made) | Mean chg (missed) | Diff | 95% CI |")
        rp("|------|---------------|---------------|-----------------|-------------------|------|--------|")

        for lbl, L in test_group.items():
            # Compute w_req and gaps for ALL players (not just treated)
            w_reqs_all = w_req_vec(rc_arr, n_arr, L)
            gap_all = w_arr - w_reqs_all
            valid_all = (
                ~np.isnan(w_reqs_all) &
                (w_reqs_all >= 0) & (w_reqs_all <= n_arr) &
                (gap_all >= -3.0) & (gap_all <= 3.0)
            )

            treated_mask = is_treated_mask(title_lower, lbl)
            titled_mask = is_titled(title_lower, lbl)

            # Find treated players in RR at gap {-1, -0.5, 0, +0.5}
            target_gaps = {-1.0, -0.5, 0.0, 0.5}
            treated_at_target = (
                valid_all & treated_mask & is_rr &
                np.isin(np.round(gap_all * 2) / 2, list(target_gaps))
            )

            # For each such treated player, classify their tournament
            # Get unique tournaments with treated players at target gaps
            treated_tids = tid_ints[treated_at_target]
            treated_gaps = np.round(gap_all[treated_at_target] * 2) / 2

            # Per tournament: made_it if any treated at 0 or +0.5
            tourn_made = np.zeros(n_tourns, dtype=bool)
            tourn_missed = np.zeros(n_tourns, dtype=bool)
            tourn_has_treated = np.zeros(n_tourns, dtype=bool)

            made_mask = np.isin(treated_gaps, [0.0, 0.5])
            missed_mask = np.isin(treated_gaps, [-1.0, -0.5])

            tourn_has_treated[np.unique(treated_tids)] = True
            if made_mask.sum() > 0:
                tourn_made[np.unique(treated_tids[made_mask])] = True
            if missed_mask.sum() > 0:
                tourn_missed[np.unique(treated_tids[missed_mask])] = True

            # Exclude tournaments with both made and missed (ambiguous)
            tourn_made_only = tourn_made & ~tourn_missed & tourn_has_treated
            tourn_missed_only = tourn_missed & ~tourn_made & tourn_has_treated

            # For titled players in these tournaments, compute mean chg
            titled_in_rr = valid_all & titled_mask & is_rr & np.isfinite(chg_arr)

            # Per-tournament mean chg of titled players
            tourn_chg_sum = np.zeros(n_tourns, dtype=np.float64)
            tourn_chg_cnt = np.zeros(n_tourns, dtype=np.float64)
            np.add.at(tourn_chg_sum, tid_ints[titled_in_rr], chg_arr[titled_in_rr])
            np.add.at(tourn_chg_cnt, tid_ints[titled_in_rr], 1.0)
            tourn_mean_chg = np.where(tourn_chg_cnt > 0,
                                       tourn_chg_sum / tourn_chg_cnt, np.nan)

            # Get values for made-it and missed tournaments
            made_tourns = np.where(tourn_made_only & (tourn_chg_cnt > 0))[0]
            missed_tourns = np.where(tourn_missed_only & (tourn_chg_cnt > 0))[0]

            n_made = len(made_tourns)
            n_missed = len(missed_tourns)

            if n_made < 5 or n_missed < 5:
                rp(f"| {lbl} | {n_made} | {n_missed} | — | — | — | (too few) |")
                continue

            # IPW reweighting: match "missed" to "made" distribution over (field_size, rc_band)
            # Compute strata
            rc_band_50 = (np.floor(tourn_mean_rc / 50) * 50).astype(np.int32)
            fs_arr_tourn = np.zeros(n_tourns, dtype=np.int32)
            # field_size per tournament: use first occurrence
            for i in range(len(tid_ints)):
                if fs_arr_tourn[tid_ints[i]] == 0:
                    fs_arr_tourn[tid_ints[i]] = field_arr[i]

            # Strata keys
            def strata_key(t):
                return (fs_arr_tourn[t], rc_band_50[t])

            # Count made in each stratum
            from collections import Counter
            made_strata = Counter(strata_key(t) for t in made_tourns)
            missed_strata = Counter(strata_key(t) for t in missed_tourns)

            # IPW weights for missed: w_missed[stratum] = made_count[stratum] / missed_count[stratum]
            missed_weights = np.ones(n_missed, dtype=np.float64)
            for i, t in enumerate(missed_tourns):
                sk = strata_key(t)
                if sk in made_strata and sk in missed_strata:
                    missed_weights[i] = made_strata[sk] / missed_strata[sk]
                else:
                    missed_weights[i] = 0.0  # no match

            made_chg = tourn_mean_chg[made_tourns]
            missed_chg = tourn_mean_chg[missed_tourns]

            # Point estimates
            mean_made = np.nanmean(made_chg)
            valid_missed = missed_weights > 0
            if valid_missed.sum() > 0:
                mean_missed = np.average(missed_chg[valid_missed],
                                          weights=missed_weights[valid_missed])
            else:
                mean_missed = np.nanmean(missed_chg)

            diff_chg = mean_made - mean_missed

            # Bootstrap the difference
            # Combine into single tournament-level arrays
            all_tourns_donor = np.concatenate([made_tourns, missed_tourns])
            all_chg = np.concatenate([made_chg, missed_chg])
            all_group = np.array([1]*n_made + [0]*n_missed)  # 1=made, 0=missed
            all_ipw = np.concatenate([np.ones(n_made), missed_weights])

            boot_diffs = []
            for start in range(0, N_BOOT, BOOT_BATCH):
                bs = min(BOOT_BATCH, N_BOOT - start)
                pw = RNG.poisson(1, size=(bs, len(all_tourns_donor))).astype(np.float64)
                # Weighted mean for made group
                made_mask_b = all_group == 1
                missed_mask_b = all_group == 0
                # Made: simple weighted mean
                w_made = pw[:, made_mask_b]
                chg_made = all_chg[made_mask_b]
                sum_w_made = w_made.sum(axis=1)
                sum_wchg_made = (w_made * chg_made[None, :]).sum(axis=1)
                mean_made_b = np.where(sum_w_made > 0, sum_wchg_made / sum_w_made, np.nan)
                # Missed: IPW weighted mean
                w_missed_b = pw[:, missed_mask_b] * all_ipw[missed_mask_b][None, :]
                chg_missed = all_chg[missed_mask_b]
                sum_w_missed = w_missed_b.sum(axis=1)
                sum_wchg_missed = (w_missed_b * chg_missed[None, :]).sum(axis=1)
                mean_missed_b = np.where(sum_w_missed > 0, sum_wchg_missed / sum_w_missed, np.nan)
                boot_diffs.append(mean_made_b - mean_missed_b)

            boot_arr = np.concatenate(boot_diffs)
            ci_lo = np.nanpercentile(boot_arr, 2.5)
            ci_hi = np.nanpercentile(boot_arr, 97.5)

            rp(f"| {lbl} | {n_made:,} | {n_missed:,} | {mean_made:+.1f} | "
               f"{mean_missed:+.1f} | {diff_chg:+.1f} | [{ci_lo:+.1f}, {ci_hi:+.1f}] |")

        rp("")

    # ==================================================================
    # VERDICTS
    # ==================================================================
    print("Writing verdicts...", flush=True)
    rp("## Verdicts\n")
    rp(f"- **Sawtooth (Step 2)**: {'FAIL — artefact detected' if sawtooth_significant else 'PASS — no off-line curvature'}")
    rp(f"- **2700 explained (Step 3)**: see breakdown above")
    rp(f"- **Period decline in RR (Step 4)**: see CI above")
    rp(f"- **Donor test H2 (Step 5)**: see CIs above")
    rp("")

    rp("## What Remains Untestable\n")
    rp("Without round-by-round crosstables (individual game results within a tournament),")
    rp("the following cannot be distinguished from manipulation using aggregate (w, n, rc) data:\n")
    rp("1. **Honest-play draws**: A player who has already secured a norm in earlier rounds")
    rp("   can legally agree to quick draws in remaining games, concentrating mass at gap = 0")
    rp("   without any arranged result. This is indistinguishable from a player who needed")
    rp("   exactly that score and received donated points.")
    rp("2. **Draw timing**: Whether draws were taken in the opening (suspicious) or after")
    rp("   genuine play (normal) cannot be assessed from w alone.")
    rp("3. **Game-level donor identification**: Which specific opponent underperformed in")
    rp("   which specific game, and whether the underperformance was one-sided (donor lost")
    rp("   a won position) or mutual (both agreed to a quick draw).")
    rp("4. **Effort withdrawal vs collusion**: A titled player having a bad tournament")
    rp("   (low chg) in an event where an untitled player makes a norm could reflect")
    rp("   reduced effort, bad form, or deliberate loss — these are observationally equivalent.")
    rp("5. **Multi-round norm requirements**: FIDE norms require not just a performance rating")
    rp("   but also minimum games against titled opponents and opponents from different")
    rp("   federations. These constraints are not testable from the available columns.\n")

    peak = peak_mem_mb()
    elapsed = time.time() - t0
    rp(f"**Peak memory**: ~{max(peak, 0):.0f} MB | **Runtime**: {elapsed/60:.1f} min")

    REPORT.write_text("".join(rpt), encoding="utf-8")
    print(f"\nDone in {elapsed/60:.1f} min. Report: {REPORT}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        rp(f"\n**CRASH**: {e}\n{traceback.format_exc()}")
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text("".join(rpt), encoding="utf-8")
        sys.exit(1)
