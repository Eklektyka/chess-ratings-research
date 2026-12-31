"""
bunching_v3.py — Norm-threshold bunching: curvature statistic K.

K(L) = log c(0) - log c(-0.5) - 0.5*[(log c(-0.5) - log c(-1)) + (log c(+0.5) - log c(0))]
     = 1.5*log c(0) - 1.5*log c(-0.5) + 0.5*log c(-1) - 0.5*log c(+0.5)

H1: mean K(real lines) - mean K(placebo lines) > 0.
Decision rule: if CI includes 0, close as null.

Usage: python -u -I chess_data/scripts/bunching_v3.py
"""
import io, sys, time, math, traceback, os
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import polars as pl

CHESS = Path(__file__).resolve().parents[1]
CORE = CHESS / "core"
BASE_PATH = CORE / "fide_bunching_base.parquet"
REPORT = CHESS / "report" / "fide_bunching_v3.md"

REAL_LINES = {"IM": 2450, "GM": 2600, "WIM": 2250, "WGM": 2400}
PLACEBO_LINES = {"P2350": 2350, "P2500": 2500, "P2550": 2550, "P2700": 2700}
ALL_LINES = {**REAL_LINES, **PLACEBO_LINES}

N_BOOT = 2000
BOOT_BATCH = 200
RNG = np.random.default_rng(42)

# Gap bins we report (-3 to +3 in 0.5 steps = 13 bins)
GAP_LEVELS = np.arange(-3.0, 3.5, 0.5)  # 13 values
N_GAPS = len(GAP_LEVELS)

# Indices of the 4 gaps used in K
IDX_M1 = int(np.where(np.isclose(GAP_LEVELS, -1.0))[0][0])   # gap = -1
IDX_M05 = int(np.where(np.isclose(GAP_LEVELS, -0.5))[0][0])  # gap = -0.5
IDX_0 = int(np.where(np.isclose(GAP_LEVELS, 0.0))[0][0])     # gap = 0
IDX_P05 = int(np.where(np.isclose(GAP_LEVELS, 0.5))[0][0])   # gap = +0.5

# FIDE dp table
_DP = [(1.00,800),(0.99,677),(0.98,589),(0.97,538),(0.96,501),(0.95,470),(0.94,444),
       (0.93,422),(0.92,401),(0.91,383),(0.90,366),(0.89,351),(0.88,336),(0.87,322),
       (0.86,309),(0.85,296),(0.84,284),(0.83,273),(0.82,262),(0.81,251),(0.80,240),
       (0.79,230),(0.78,220),(0.77,211),(0.76,202),(0.75,193),(0.74,184),(0.73,175),
       (0.72,166),(0.71,158),(0.70,149),(0.69,141),(0.68,133),(0.67,125),(0.66,117),
       (0.65,110),(0.64,102),(0.63,95),(0.62,87),(0.61,80),(0.60,72),(0.59,65),
       (0.58,57),(0.57,50),(0.56,43),(0.55,36),(0.54,29),(0.53,21),(0.52,14),
       (0.51,7),(0.50,0),(0.49,-7),(0.48,-14),(0.47,-21),(0.46,-29),(0.45,-36),
       (0.44,-43),(0.43,-50),(0.42,-57),(0.41,-65),(0.40,-72),(0.39,-80),(0.38,-87),
       (0.37,-95),(0.36,-102),(0.35,-110),(0.34,-117),(0.33,-125),(0.32,-133),
       (0.31,-141),(0.30,-149),(0.29,-158),(0.28,-166),(0.27,-175),(0.26,-184),
       (0.25,-193),(0.24,-202),(0.23,-211),(0.22,-220),(0.21,-230),(0.20,-240),
       (0.19,-251),(0.18,-262),(0.17,-273),(0.16,-284),(0.15,-296),(0.14,-309),
       (0.13,-322),(0.12,-336),(0.11,-351),(0.10,-366),(0.09,-383),(0.08,-401),
       (0.07,-422),(0.06,-444),(0.05,-470),(0.04,-501),(0.03,-538),(0.02,-589),
       (0.01,-677),(0.00,-800)]
_DP_P = np.array([p for p,d in _DP])
_DP_D = np.array([d for p,d in _DP])

def dp_vec(p_arr):
    """Vectorised dp lookup: array of score fractions -> array of rating diffs."""
    p = np.clip(p_arr, 0.0, 1.0)
    return np.interp(p, _DP_P[::-1], _DP_D[::-1])


def w_req_vec(rc, n, L):
    """Vectorised w_req: smallest w (half-point steps) with rc + dp(w/n) >= L.
    Returns float array; NaN where impossible."""
    needed = L - rc
    out = np.full(len(rc), np.nan, dtype=np.float64)

    # Impossible: need dp > 800
    possible = needed <= 800
    # Trivial: need dp <= -800 -> w_req = 0
    trivial = needed <= -800
    out[trivial & possible] = 0.0

    # Normal cases: binary search via vectorised dp
    mask = possible & ~trivial
    if mask.sum() == 0:
        return out

    rc_m = rc[mask]
    n_m = n[mask].astype(np.float64)
    needed_m = needed[mask]

    # For each row, w_req is the smallest half-point w with dp(w/n) >= needed_dp
    # We can vectorise: for w_half in 0..2n, check dp(w_half/(2*n_m)) >= needed_m
    # But rows have different n, so let's do it row-by-row with numpy ops
    # Actually, max n is ~30 so max 2n+1 = 61 iterations. Let's just loop over w_half.
    max_n = int(n_m.max())
    found = np.zeros(mask.sum(), dtype=bool)
    result = np.full(mask.sum(), np.nan)

    for w_half in range(0, 2 * max_n + 1):
        w = w_half / 2.0
        # Only check rows not yet found and where w <= n
        check = ~found & (w <= n_m)
        if check.sum() == 0:
            continue
        p = w / n_m[check]
        d = dp_vec(p)
        hits = d >= needed_m[check]
        idx = np.where(check)[0][hits]
        result[idx] = w
        found[idx] = True

    out[mask] = result
    return out


rpt = []
def rp(s):
    try:
        print(s, flush=True)
    except UnicodeEncodeError:
        print(s.encode("ascii", "replace").decode(), flush=True)
    rpt.append(s + "\n")


def fail(msg):
    rp(f"\n**FAIL**: {msg}\n")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("".join(rpt), encoding="utf-8")
    sys.exit(1)


def check_mem(label=""):
    try:
        import ctypes
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        s = MS(dwLength=ctypes.sizeof(MS))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        free_gb = s.ullAvailPhys / (1024 ** 3)
        if label:
            print(f"  [{label}] free={free_gb:.1f}GB", flush=True)
        return free_gb
    except Exception:
        return 99.0


def peak_mem_mb():
    try:
        import ctypes
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC(cb=ctypes.sizeof(PMC))
        h = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), ctypes.sizeof(pmc))
        return pmc.PeakWorkingSetSize / (1024 * 1024)
    except Exception:
        return -1


def compute_K_from_counts(c):
    """Compute K from a 1-D array of counts indexed by GAP_LEVELS.
    c must have shape (N_GAPS,). Returns K (scalar) or NaN if any needed bin is 0."""
    c0 = c[IDX_0]
    cm05 = c[IDX_M05]
    cm1 = c[IDX_M1]
    cp05 = c[IDX_P05]
    if c0 <= 0 or cm05 <= 0 or cm1 <= 0 or cp05 <= 0:
        return np.nan
    return (np.log(c0) - np.log(cm05)
            - 0.5 * ((np.log(cm05) - np.log(cm1)) + (np.log(cp05) - np.log(c0))))


def compute_K_batch(counts_2d):
    """Compute K for a batch. counts_2d shape (B, N_GAPS). Returns (B,) array."""
    c0 = counts_2d[:, IDX_0]
    cm05 = counts_2d[:, IDX_M05]
    cm1 = counts_2d[:, IDX_M1]
    cp05 = counts_2d[:, IDX_P05]
    # Replace zeros with NaN to avoid log(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        lc0 = np.log(np.where(c0 > 0, c0, np.nan))
        lcm05 = np.log(np.where(cm05 > 0, cm05, np.nan))
        lcm1 = np.log(np.where(cm1 > 0, cm1, np.nan))
        lcp05 = np.log(np.where(cp05 > 0, cp05, np.nan))
    return lc0 - lcm05 - 0.5 * ((lcm05 - lcm1) + (lcp05 - lc0))


def bootstrap_K(tourn_counts, n_boot=N_BOOT, batch_size=BOOT_BATCH):
    """Poisson bootstrap for K.
    tourn_counts: (n_tourns, N_GAPS) — counts per tournament per gap bin.
    Returns: (point_estimate, ci_lo, ci_hi, boot_array)
    """
    # Point estimate: weights = 1
    total = tourn_counts.sum(axis=0)
    K_point = compute_K_from_counts(total)

    boot_Ks = []
    for start in range(0, n_boot, batch_size):
        bs = min(batch_size, n_boot - start)
        # Poisson(1) weights: (bs, n_tourns)
        weights = RNG.poisson(1, size=(bs, tourn_counts.shape[0])).astype(np.float32)
        # Weighted counts: (bs, N_GAPS)
        wc = weights @ tourn_counts
        K_b = compute_K_batch(wc)
        boot_Ks.append(K_b)

    boot_arr = np.concatenate(boot_Ks)
    valid = ~np.isnan(boot_arr)
    if valid.sum() < n_boot * 0.5:
        return K_point, np.nan, np.nan, boot_arr

    ci_lo = np.nanpercentile(boot_arr, 2.5)
    ci_hi = np.nanpercentile(boot_arr, 97.5)
    boot_se = np.nanstd(boot_arr)
    boot_median = np.nanmedian(boot_arr)

    # Hard check: median within 0.1 SE of point estimate and CI contains point
    if boot_se > 0 and not np.isnan(K_point):
        if abs(boot_median - K_point) > 0.1 * boot_se:
            raise ValueError(
                f"Bootstrap check FAIL: median={boot_median:.6f}, point={K_point:.6f}, "
                f"SE={boot_se:.6f}, |diff|/SE={abs(boot_median - K_point)/boot_se:.3f}"
            )
        if K_point < ci_lo or K_point > ci_hi:
            raise ValueError(
                f"Bootstrap check FAIL: point={K_point:.6f} outside CI [{ci_lo:.6f}, {ci_hi:.6f}]"
            )

    return K_point, ci_lo, ci_hi, boot_arr


def is_treated_mask(title_lower, line_label):
    """Return boolean mask: True = treated (does not hold the relevant title)."""
    if line_label == "IM":
        return ~np.isin(title_lower, ["g", "m"])
    elif line_label == "GM":
        return title_lower != "g"
    elif line_label == "WIM":
        return ~np.isin(title_lower, ["g", "m", "f", "wg", "wm"])
    elif line_label == "WGM":
        return ~np.isin(title_lower, ["g", "m", "wg"])
    else:
        # Placebo: nearest real line
        val = PLACEBO_LINES.get(line_label, 0)
        if val <= 2350:
            return is_treated_mask(title_lower, "WIM")
        elif val <= 2500:
            return is_treated_mask(title_lower, "IM")
        elif val <= 2550:
            return is_treated_mask(title_lower, "IM")
        else:
            return is_treated_mask(title_lower, "GM")


def gap_bin_index(gap):
    """Map gap values to indices into GAP_LEVELS. Returns int array; -1 for out of range."""
    idx = np.round((gap - GAP_LEVELS[0]) / 0.5).astype(int)
    idx[(idx < 0) | (idx >= N_GAPS)] = -1
    return idx


def main():
    t0 = time.time()
    free = check_mem("start")
    if free < 4:
        print(f"ABORT: only {free:.1f} GB free", file=sys.stderr, flush=True)
        sys.exit(1)

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    rp("# FIDE Bunching v3 — Curvature Statistic K\n")
    rp(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M')}")
    rp(f"**Statistic**: K(L) = log c(0) - log c(-0.5) - 0.5*[(log c(-0.5) - log c(-1)) + (log c(+0.5) - log c(0))]")
    rp(f"**H1**: mean K(real) - mean K(placebo) > 0\n")

    # ================================================================
    # STEP 1: Load base table (column selection only)
    # ================================================================
    print("STEP 1: Load base table...", flush=True)
    base = pl.read_parquet(
        BASE_PATH,
        columns=["tournament_id", "title", "rc", "w", "n", "format", "start_year"]
    )
    rp(f"**Base**: {len(base):,} rows, {base['tournament_id'].n_unique():,} tournaments\n")

    # Extract numpy arrays
    rc_arr = base["rc"].to_numpy().astype(np.float64)
    w_arr = base["w"].to_numpy().astype(np.float64)
    n_arr = base["n"].to_numpy().astype(np.int32)
    title_raw = base["title"].cast(pl.Utf8).fill_null("").to_list()
    title_lower = np.array([t.lower().strip() for t in title_raw])
    fmt_arr = base["format"].fill_null("swiss").to_list()
    fmt_np = np.array(fmt_arr)
    year_arr = base["start_year"].to_numpy().astype(np.int32)

    # Tournament int mapping
    tid_arr = base["tournament_id"].to_numpy()
    unique_tids, tid_ints = np.unique(tid_arr, return_inverse=True)
    n_tourns = len(unique_tids)

    del base
    check_mem("after load")

    # ================================================================
    # STEP 2: For each line, compute gaps and build tournament count matrices
    # ================================================================
    print("STEP 2: Compute gaps and aggregate...", flush=True)

    # Store per-line data: tournament count matrices and metadata
    line_data = {}

    for lbl, L in ALL_LINES.items():
        print(f"  {lbl} ({L})...", flush=True)

        treated = is_treated_mask(title_lower, lbl)

        # Compute w_req vectorised
        w_reqs = w_req_vec(rc_arr, n_arr, L)

        # Valid: treated, w_req not NaN, line reachable, gap in [-3, +3]
        gap_raw = w_arr - w_reqs
        valid = (
            treated &
            ~np.isnan(w_reqs) &
            (w_reqs >= 0) &
            (w_reqs <= n_arr) &
            (gap_raw >= -3.0) &
            (gap_raw <= 3.0)
        )

        gap = gap_raw[valid]
        gap_idx = gap_bin_index(gap)
        # Filter out any that don't map to a valid bin
        bin_valid = gap_idx >= 0
        gap_idx = gap_idx[bin_valid]
        tid_v = tid_ints[valid][bin_valid]
        n_v = n_arr[valid][bin_valid]
        rc_v = rc_arr[valid][bin_valid]
        fmt_v = fmt_np[valid][bin_valid]
        year_v = year_arr[valid][bin_valid]

        # n strata: 0=9, 1=10-11, 2=12+
        n_strat = np.zeros(len(n_v), dtype=np.int8)
        n_strat[(n_v >= 10) & (n_v <= 11)] = 1
        n_strat[n_v >= 12] = 2

        # rc band: floor((rc - L) / 100) * 100
        rc_band = (np.floor((rc_v - L) / 100) * 100).astype(np.int32)

        # Period: 0 = pre-Jul14, 1 = Jul14-Feb24, 2 = Mar24+
        period = np.zeros(len(year_v), dtype=np.int8)
        period[year_v >= 2014] = 1
        period[year_v >= 2024] = 2

        # Format: 0 = rr, 1 = swiss
        fmt_code = np.where(fmt_v == "rr", 0, 1).astype(np.int8)

        # Build tournament × gap count matrix (pooled treated)
        tourn_gap = np.zeros((n_tourns, N_GAPS), dtype=np.float32)
        np.add.at(tourn_gap, (tid_v, gap_idx), 1)

        # Also build stratified matrices
        # n strata
        tourn_gap_n = {}
        for ns in range(3):
            m = n_strat == ns
            mat = np.zeros((n_tourns, N_GAPS), dtype=np.float32)
            np.add.at(mat, (tid_v[m], gap_idx[m]), 1)
            tourn_gap_n[ns] = mat

        # rc band strata (only the most populated bands)
        unique_rc_bands = np.unique(rc_band)
        tourn_gap_rc = {}
        for rb in unique_rc_bands:
            m = rc_band == rb
            if m.sum() < 50:  # skip tiny bands
                continue
            mat = np.zeros((n_tourns, N_GAPS), dtype=np.float32)
            np.add.at(mat, (tid_v[m], gap_idx[m]), 1)
            tourn_gap_rc[rb] = mat

        # Period strata
        tourn_gap_period = {}
        for p in range(3):
            m = period == p
            mat = np.zeros((n_tourns, N_GAPS), dtype=np.float32)
            np.add.at(mat, (tid_v[m], gap_idx[m]), 1)
            tourn_gap_period[p] = mat

        # Format strata
        tourn_gap_fmt = {}
        for f in range(2):
            m = fmt_code == f
            mat = np.zeros((n_tourns, N_GAPS), dtype=np.float32)
            np.add.at(mat, (tid_v[m], gap_idx[m]), 1)
            tourn_gap_fmt[f] = mat

        line_data[lbl] = {
            "L": L,
            "n_treated": int(len(gap_idx)),
            "tourn_gap": tourn_gap,
            "tourn_gap_n": tourn_gap_n,
            "tourn_gap_rc": tourn_gap_rc,
            "tourn_gap_period": tourn_gap_period,
            "tourn_gap_fmt": tourn_gap_fmt,
        }

    check_mem("after aggregation")

    # ================================================================
    # STEP 3: Full gap tables for all 8 lines
    # ================================================================
    print("STEP 3: Gap tables...", flush=True)
    rp("## 1. Treated Gap Distribution (counts)\n")

    for lbl in list(REAL_LINES.keys()) + list(PLACEBO_LINES.keys()):
        ld = line_data[lbl]
        total = ld["tourn_gap"].sum(axis=0)
        tot_all = total.sum()
        rp(f"### {lbl} ({ld['L']}) — {ld['n_treated']:,} treated performances\n")
        rp("| Gap | Count | Share |")
        rp("|-----|-------|-------|")
        for i, g in enumerate(GAP_LEVELS):
            c = total[i]
            sh = 100 * c / max(1, tot_all)
            rp(f"| {g:+.1f} | {int(c):,} | {sh:.2f}% |")
        rp("")

    # ================================================================
    # STEP 4: K for each line (pooled) with bootstrap CI
    # ================================================================
    print("STEP 4: Compute K with bootstrap...", flush=True)
    rp("## 2. Curvature Statistic K — Pooled\n")
    rp("| Line | L | K | 95% CI | c(-1) | c(-0.5) | c(0) | c(+0.5) |")
    rp("|------|---|---|--------|-------|---------|------|---------|")

    K_results = {}
    boot_arrays = {}

    for lbl in list(REAL_LINES.keys()) + list(PLACEBO_LINES.keys()):
        ld = line_data[lbl]
        try:
            K_pt, ci_lo, ci_hi, boot_arr = bootstrap_K(ld["tourn_gap"])
        except ValueError as e:
            fail(str(e))

        total = ld["tourn_gap"].sum(axis=0)
        K_results[lbl] = {"K": K_pt, "ci": (ci_lo, ci_hi)}
        boot_arrays[lbl] = boot_arr

        rp(f"| {lbl} | {ld['L']} | {K_pt:+.4f} | [{ci_lo:+.4f}, {ci_hi:+.4f}] | "
           f"{int(total[IDX_M1]):,} | {int(total[IDX_M05]):,} | "
           f"{int(total[IDX_0]):,} | {int(total[IDX_P05]):,} |")

    rp("")

    # ================================================================
    # STEP 5: K stratified by n and rc band
    # ================================================================
    print("STEP 5: Stratified K...", flush=True)
    rp("## 3. K Stratified by Number of Games\n")
    n_labels = {0: "n=9", 1: "n=10-11", 2: "n=12+"}
    rp("| Line | L | Stratum | K | 95% CI |")
    rp("|------|---|---------|---|--------|")

    for lbl in list(REAL_LINES.keys()) + list(PLACEBO_LINES.keys()):
        ld = line_data[lbl]
        for ns in range(3):
            mat = ld["tourn_gap_n"][ns]
            total = mat.sum(axis=0)
            if total[IDX_0] < 10 or total[IDX_M05] < 10:
                rp(f"| {lbl} | {ld['L']} | {n_labels[ns]} | — | (too few) |")
                continue
            try:
                K_pt, ci_lo, ci_hi, _ = bootstrap_K(mat)
                rp(f"| {lbl} | {ld['L']} | {n_labels[ns]} | {K_pt:+.4f} | [{ci_lo:+.4f}, {ci_hi:+.4f}] |")
            except ValueError as e:
                fail(str(e))

    rp("")

    rp("## 4. K Stratified by Rating Distance to Line (rc band)\n")
    rp("| Line | L | rc band | K | c(0) | c(-0.5) |")
    rp("|------|---|---------|---|------|---------|")

    for lbl in ["IM", "GM"]:  # only the two main lines for brevity
        ld = line_data[lbl]
        for rb in sorted(ld["tourn_gap_rc"].keys()):
            mat = ld["tourn_gap_rc"][rb]
            total = mat.sum(axis=0)
            if total[IDX_0] < 10 or total[IDX_M05] < 10:
                continue
            K_pt = compute_K_from_counts(total)
            rp(f"| {lbl} | {ld['L']} | [{rb:+d}, {rb+100:+d}) | {K_pt:+.4f} | "
               f"{int(total[IDX_0]):,} | {int(total[IDX_M05]):,} |")

    rp("")

    # ================================================================
    # STEP 6: Real minus placebo difference with CI
    # ================================================================
    print("STEP 6: Real vs placebo...", flush=True)
    rp("## 5. Real Minus Placebo Difference\n")

    # Overall: mean K(real) - mean K(placebo)
    # For bootstrap: compute the difference per replication
    real_labels = list(REAL_LINES.keys())
    placebo_labels = list(PLACEBO_LINES.keys())

    def compute_diff_overall():
        """Compute point estimate and bootstrap CI for mean(K_real) - mean(K_placebo)."""
        K_real = np.mean([K_results[l]["K"] for l in real_labels])
        K_plac = np.mean([K_results[l]["K"] for l in placebo_labels])
        diff_point = K_real - K_plac

        # Bootstrap: need per-replication K for each line, then average
        real_boots = np.column_stack([boot_arrays[l] for l in real_labels])  # (N_BOOT, 4)
        plac_boots = np.column_stack([boot_arrays[l] for l in placebo_labels])  # (N_BOOT, 4)
        diff_boot = np.nanmean(real_boots, axis=1) - np.nanmean(plac_boots, axis=1)
        ci_lo = np.nanpercentile(diff_boot, 2.5)
        ci_hi = np.nanpercentile(diff_boot, 97.5)
        se = np.nanstd(diff_boot)
        return diff_point, ci_lo, ci_hi, se, diff_boot

    diff_pt, diff_lo, diff_hi, diff_se, diff_boot = compute_diff_overall()
    rp(f"**Overall**: mean K(real) - mean K(placebo) = {diff_pt:+.4f}, "
       f"CI [{diff_lo:+.4f}, {diff_hi:+.4f}]")
    sig = "SIGNIFICANT" if (diff_lo > 0 or diff_hi < 0) else "NOT SIGNIFICANT (CI includes 0)"
    rp(f"**Verdict**: {sig}\n")

    # By format (rr vs swiss)
    rp("### By format\n")
    rp("| Format | mean K(real) | mean K(placebo) | Diff | 95% CI |")
    rp("|--------|-------------|-----------------|------|--------|")

    fmt_names = {0: "Round-robin", 1: "Swiss/other"}
    for f_code in range(2):
        # Recompute K for each line restricted to this format
        K_real_f = []
        K_plac_f = []
        boot_real_f = []
        boot_plac_f = []

        for lbl in real_labels + placebo_labels:
            ld = line_data[lbl]
            mat = ld["tourn_gap_fmt"][f_code]
            total = mat.sum(axis=0)
            if total[IDX_0] < 10 or total[IDX_M05] < 10:
                continue
            try:
                K_pt, ci_lo, ci_hi, barr = bootstrap_K(mat)
            except ValueError as e:
                fail(str(e))

            if lbl in real_labels:
                K_real_f.append(K_pt)
                boot_real_f.append(barr)
            else:
                K_plac_f.append(K_pt)
                boot_plac_f.append(barr)

        if len(K_real_f) > 0 and len(K_plac_f) > 0:
            kr = np.mean(K_real_f)
            kp = np.mean(K_plac_f)
            diff_f = kr - kp
            real_b = np.column_stack(boot_real_f)
            plac_b = np.column_stack(boot_plac_f)
            diff_b = np.nanmean(real_b, axis=1) - np.nanmean(plac_b, axis=1)
            ci_lo_f = np.nanpercentile(diff_b, 2.5)
            ci_hi_f = np.nanpercentile(diff_b, 97.5)
            rp(f"| {fmt_names[f_code]} | {kr:+.4f} | {kp:+.4f} | {diff_f:+.4f} | [{ci_lo_f:+.4f}, {ci_hi_f:+.4f}] |")
        else:
            rp(f"| {fmt_names[f_code]} | — | — | — | (insufficient data) |")

    rp("")

    # By period
    rp("### By period\n")
    rp("| Period | mean K(real) | mean K(placebo) | Diff | 95% CI |")
    rp("|--------|-------------|-----------------|------|--------|")

    period_names = {0: "Pre-Jul 2014", 1: "Jul 2014 - Feb 2024", 2: "Mar 2024+"}
    for p_code in range(3):
        K_real_p = []
        K_plac_p = []
        boot_real_p = []
        boot_plac_p = []

        for lbl in real_labels + placebo_labels:
            ld = line_data[lbl]
            mat = ld["tourn_gap_period"][p_code]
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
            rp(f"| {period_names[p_code]} | {kr:+.4f} | {kp:+.4f} | {diff_p:+.4f} | [{ci_lo_p:+.4f}, {ci_hi_p:+.4f}] |")
        else:
            rp(f"| {period_names[p_code]} | — | — | — | (insufficient data) |")

    rp("")

    # ================================================================
    # STEP 7: Power statement
    # ================================================================
    print("STEP 7: Power...", flush=True)
    rp("## 6. Power\n")

    # The test statistic is diff = mean(K_real) - mean(K_placebo).
    # Under H0, diff ~ N(0, SE^2). For 80% power at alpha=0.05 (one-sided):
    # need diff >= z_0.05 * SE + z_0.20 * SE = (1.645 + 0.842) * SE = 2.487 * SE
    # But what does this translate to in terms of excess at gap=0?
    #
    # K = log c(0) - log c(-0.5) - 0.5*[log c(-0.5) - log c(-1) + log c(+0.5) - log c(0)]
    # If we add delta excess counts to c(0): c(0) -> c(0)*(1+delta)
    # Then K increases by approximately log(1+delta) * 1.5
    # (because K = 1.5*log c(0) - 1.5*log c(-0.5) + 0.5*log c(-1) - 0.5*log c(+0.5))
    #
    # For the real-minus-placebo difference, only the real lines' K changes.
    # Diff increases by ~1.5 * log(1+delta) / 4 (averaged over 4 real lines)
    # = 0.375 * log(1+delta)
    #
    # For 80% power: 0.375 * log(1+delta) = 2.487 * SE
    # log(1+delta) = 2.487 * SE / 0.375
    # delta = exp(2.487 * SE / 0.375) - 1

    z_alpha = 1.645
    z_beta = 0.842
    detectable_diff = (z_alpha + z_beta) * diff_se
    detectable_log_delta = detectable_diff / 0.375
    detectable_pct = (np.exp(detectable_log_delta) - 1) * 100

    rp(f"Bootstrap SE of (mean K_real - mean K_placebo): {diff_se:.4f}")
    rp(f"Minimum detectable difference (80% power, one-sided 5%): {detectable_diff:+.4f}")
    rp(f"This corresponds to a {detectable_pct:.1f}% excess at gap = 0 across all real lines")
    rp(f"(i.e., {detectable_pct:.1f}% more treated performances landing exactly at the norm")
    rp(f"threshold than the local slope predicts).\n")

    # Also express as absolute count
    # Mean c(0) across real lines
    mean_c0 = np.mean([line_data[l]["tourn_gap"].sum(axis=0)[IDX_0] for l in real_labels])
    rp(f"Mean c(0) across real lines: {mean_c0:,.0f}")
    rp(f"Detectable excess: ~{mean_c0 * detectable_pct / 100:,.0f} additional performances at gap=0\n")

    # ================================================================
    # STEP 8: Verdict and summary
    # ================================================================
    print("STEP 8: Summary...", flush=True)
    peak = peak_mem_mb()
    elapsed = time.time() - t0

    rp("## 7. Verdict\n")

    ci_includes_zero = diff_lo <= 0 <= diff_hi
    if ci_includes_zero:
        rp("**The 95% CI for (mean K_real - mean K_placebo) includes zero.**")
        rp("**Per the registered decision rule, the bunching approach is CLOSED AS A NULL.**")
        rp("There is no statistically significant evidence that treated players finish")
        rp("'just above' real norm lines more often than at placebo lines.\n")
    else:
        if diff_lo > 0:
            rp("**The 95% CI for (mean K_real - mean K_placebo) is entirely above zero.**")
            rp("**H1 is supported: treated players show excess bunching at real norm lines.**\n")
        else:
            rp("**The 95% CI for (mean K_real - mean K_placebo) is entirely below zero.**")
            rp("**This is the opposite of H1 — placebo lines show MORE curvature.**\n")

    rp("## 8. Summary\n")
    rp(f"| Item | Value |")
    rp(f"|------|-------|")
    rp(f"| Base table | {BASE_PATH.stat().st_size / 1e6:.1f} MB |")
    real_k_str = ', '.join(f'{K_results[l]["K"]:+.4f}' for l in real_labels)
    plac_k_str = ', '.join(f'{K_results[l]["K"]:+.4f}' for l in placebo_labels)
    rp(f"| Real lines K | {real_k_str} |")
    rp(f"| Placebo lines K | {plac_k_str} |")
    rp(f"| mean K(real) - mean K(placebo) | {diff_pt:+.4f} CI [{diff_lo:+.4f}, {diff_hi:+.4f}] |")
    rp(f"| H1 verdict | {'PASS' if not ci_includes_zero and diff_lo > 0 else 'NULL / CLOSED'} |")
    rp(f"| Min detectable excess (80% power) | {detectable_pct:.1f}% of c(0) |")
    rp(f"| Peak memory | {peak:.0f} MB |")
    rp(f"| Runtime | {elapsed / 60:.1f} min |")
    rp("")

    rp("### 10-line summary\n")
    rp("1. Statistic K measures log-count curvature at the norm threshold for treated players only.")
    rp("2. K > 0 means excess mass at gap=0 relative to the local slope from gap=-1 to gap=+0.5.")
    rp("3. H1 tests whether mean K is higher at real norm lines (IM/GM/WIM/WGM) than at placebos.")
    rp("4. v2 failed due to a buggy bootstrap (CIs not containing point estimates) and an invalid control group.")
    rp("5. v3 uses the K curvature statistic on treated counts only, with a corrected Poisson bootstrap.")
    rp(f"6. Overall K(real)-K(placebo) = {diff_pt:+.4f}, CI [{diff_lo:+.4f}, {diff_hi:+.4f}].")
    rp(f"7. {'CI includes zero: H1 is a null.' if ci_includes_zero else 'CI excludes zero: H1 supported.'}")
    rp(f"8. The test can detect a {detectable_pct:.1f}% excess at gap=0 with 80% power.")
    rp(f"9. Peak memory: {peak:.0f} MB; runtime: {elapsed / 60:.1f} min.")
    rp("10. Per registered decision rule, bunching approach is " +
       ("CLOSED." if ci_includes_zero else "OPEN for follow-up."))

    REPORT.write_text("".join(rpt), encoding="utf-8")
    print(f"\nDone in {elapsed / 60:.1f} min. Peak memory: {peak:.0f} MB", flush=True)
    print(f"Report: {REPORT}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        # Write partial report
        rp(f"\n**CRASH**: {e}\n")
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text("".join(rpt), encoding="utf-8")
        sys.exit(1)
