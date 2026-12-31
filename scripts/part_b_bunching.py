"""
part_b_bunching.py — Part B: Norm-threshold bunching analysis.

Lazy scan of results, selects only needed columns, filters to standard n>=9.
No Layer A, no dicts, target < 2 GB.

Usage: python -u -I chess_data/scripts/part_b_bunching.py
"""
import io, sys, time, math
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
REPORT = CHESS / "report" / "fide_screen_v5.md"

MIN_N = 9; WINDOW = 30; N_BOOT = 1000
NORM_LINES = {"IM": 2450, "GM": 2600, "WIM": 2250, "WGM": 2400}
PLACEBO_LINES = {"P2350": 2350, "P2500": 2500, "P2550": 2550, "P2700": 2700}
TITLE_BLOCKS = {
    "IM": {"g", "m"}, "GM": {"g"},
    "WIM": {"g", "m", "f", "wg", "wm"}, "WGM": {"g", "m", "wg"},
}
RNG = np.random.default_rng(42)

rpt = []
def rp(s):
    try: print(s, flush=True)
    except UnicodeEncodeError: print(s.encode("ascii", "replace").decode(), flush=True)
    rpt.append(s + "\n")


def check_memory():
    """Abort if less than 7 GB free."""
    try:
        import psutil
        free = psutil.virtual_memory().available / (1024**3)
        print(f"Free memory: {free:.1f} GB", flush=True)
        if free < 4:
            print(f"ABORT: only {free:.1f} GB free (need >= 4 GB)", flush=True, file=sys.stderr)
            sys.exit(1)
    except ImportError:
        # No psutil; check via OS
        try:
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX(dwLength=ctypes.sizeof(MEMORYSTATUSEX))
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            free = stat.ullAvailPhys / (1024**3)
            print(f"Free memory: {free:.1f} GB", flush=True)
            if free < 4:
                print(f"ABORT: only {free:.1f} GB free", flush=True, file=sys.stderr)
                sys.exit(1)
        except Exception:
            print("WARNING: cannot check memory", flush=True)


def bunching_analysis(rp_vals, tids, line, label):
    """Excess mass above line vs below, polynomial counterfactual, bootstrap CIs."""
    diffs = rp_vals - line
    bin_edges = np.arange(-150, 160, 10)
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    hist_counts, _ = np.histogram(diffs, bins=bin_edges)

    # Fit degree-4 polynomial excluding [-30, +30]
    fit_mask = (centers < -WINDOW) | (centers >= WINDOW)
    if fit_mask.sum() < 5:
        return None
    x_fit = centers[fit_mask]
    y_fit = hist_counts[fit_mask].astype(float)
    try:
        coeffs = np.polyfit(x_fit, y_fit, 4)
        poly = np.polyval(coeffs, centers)
    except Exception:
        return None

    above = (centers >= 0) & (centers < WINDOW)
    below = (centers >= -WINDOW) & (centers < 0)
    excess = float(hist_counts[above].sum() - poly[above].sum())
    missing = float(poly[below].sum() - hist_counts[below].sum())

    # Bootstrap CIs clustered by tournament (fast: integer-index grouping)
    unique_tids = np.unique(tids)
    tid_to_idx = {t: i for i, t in enumerate(unique_tids)}
    tid_ints = np.array([tid_to_idx[t] for t in tids])
    # Pre-group: for each unique tid, store indices into diffs array
    groups = [[] for _ in range(len(unique_tids))]
    for row_i, g in enumerate(tid_ints):
        groups[g].append(row_i)
    # Convert to arrays for fast concat
    group_arrs = [np.array(g, dtype=np.intp) for g in groups]
    n_unique = len(unique_tids)

    boot_ex = []
    boot_mi = []
    for _ in range(N_BOOT):
        sampled = RNG.integers(0, n_unique, size=n_unique)
        idx = np.concatenate([group_arrs[s] for s in sampled])
        bd = diffs[idx]
        bh, _ = np.histogram(bd, bins=bin_edges)
        byf = bh[fit_mask].astype(float)
        try:
            bc = np.polyfit(x_fit, byf, 4)
            bp = np.polyval(bc, centers)
        except Exception:
            continue
        boot_ex.append(float(bh[above].sum() - bp[above].sum()))
        boot_mi.append(float(bp[below].sum() - bh[below].sum()))

    ci_ex = (np.percentile(boot_ex, 2.5), np.percentile(boot_ex, 97.5)) if boot_ex else (0.0, 0.0)
    ci_mi = (np.percentile(boot_mi, 2.5), np.percentile(boot_mi, 97.5)) if boot_mi else (0.0, 0.0)

    return {"label": label, "line": line, "n": len(diffs),
            "excess": excess, "ci_ex": ci_ex,
            "missing": missing, "ci_mi": ci_mi}


def main():
    t0 = time.time()
    check_memory()

    rp("# FIDE Integrity Screen v5 -- Part B: Norm-Threshold Bunching\n")
    rp(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M')}\n")

    # ==================================================================
    # Lazy load: only needed columns, filter to standard n>=9
    # ==================================================================
    print("Lazy scan and collect...", flush=True)
    df = (
        pl.scan_parquet(RES_PATH)
        .select(["tournament_id", "player_id_hashed", "rp_computed", "n", "title",
                 "event_name", "fed"])
        .filter(
            (pl.col("n") >= MIN_N) &
            pl.col("rp_computed").is_not_null() &
            ~pl.col("event_name").str.to_lowercase().str.contains("rapid|blitz|schnell|rapide")
        )
        .collect()
    )
    rp(f"Norm-eligible rows (standard, n>={MIN_N}): {len(df):,}")
    rp(f"Unique tournaments: {df['tournament_id'].n_unique():,}\n")

    # Tournament dates + sizes
    tourns = pl.read_parquet(TOURN_PATH, columns=["tournament_id", "rating_date"])
    tdates = dict(zip(tourns["tournament_id"].to_list(), tourns["rating_date"].to_list()))
    del tourns

    sizes = df.group_by("tournament_id").agg(pl.len().alias("field_size"))
    size_map = dict(zip(sizes["tournament_id"].to_list(), sizes["field_size"].to_list()))
    del sizes

    # Add date column
    df = df.with_columns(
        pl.col("tournament_id").map_elements(
            lambda t: (tdates.get(t, "") or "")[:10], return_dtype=pl.Utf8
        ).alias("start_date")
    )

    # Numpy arrays for fast analysis
    rp_vals = df["rp_computed"].to_numpy()
    titles = df["title"].to_list()
    tids = df["tournament_id"].to_numpy()
    feds = df["fed"].to_list()
    dates = df["start_date"].to_list()
    field_sizes = np.array([size_map.get(t, 0) for t in tids])

    # Round-robin (<=12) vs Swiss (>12)
    rr_mask = field_sizes <= 12
    swiss_mask = field_sizes > 12

    mem_mb = df.estimated_size("mb")
    rp(f"DataFrame size: {mem_mb:.0f} MB\n")
    del df

    # ==================================================================
    # Main bunching: real lines + placebo
    # ==================================================================
    rp("## Bunching: Real vs Placebo Lines\n")
    rp("| Line | Label | N | Excess [0,+30] | 95% CI | Missing [-30,0) | 95% CI | Sig |")
    rp("|------|-------|---|----------------|--------|-----------------|--------|-----|")

    all_results = {}
    for lbl, line in list(NORM_LINES.items()) + list(PLACEBO_LINES.items()):
        print(f"  {lbl} ({line})...", flush=True)
        # Title eligibility for real lines
        if lbl in TITLE_BLOCKS:
            blocked = TITLE_BLOCKS[lbl]
            tmask = np.array([(t or "").lower() not in blocked for t in titles])
        else:
            tmask = np.ones(len(rp_vals), dtype=bool)
        near = tmask & (np.abs(rp_vals - line) <= 150)
        if near.sum() < 100:
            rp(f"| {line} | {lbl} | {near.sum()} | — | — | — | — | skip |")
            continue
        r = bunching_analysis(rp_vals[near], tids[near], line, lbl)
        if r is None:
            rp(f"| {line} | {lbl} | {near.sum()} | — | — | — | — | fit fail |")
            continue
        all_results[lbl] = r
        sig = "YES" if r["ci_ex"][0] > 0 else "no"
        rp(f"| {line} | {lbl} | {r['n']:,} | {r['excess']:+.0f} | "
           f"[{r['ci_ex'][0]:+.0f}, {r['ci_ex'][1]:+.0f}] | "
           f"{r['missing']:+.0f} | [{r['ci_mi'][0]:+.0f}, {r['ci_mi'][1]:+.0f}] | {sig} |")

    rp("")

    # Placebo check
    placebo_pass = True
    for lbl in PLACEBO_LINES:
        r = all_results.get(lbl)
        if r and r["ci_ex"][0] > 0:
            placebo_pass = False
            break
    rp(f"**Placebo test**: {'PASS (no significant excess at non-norm lines)' if placebo_pass else 'FAIL (significant excess at a placebo line)'}\n")

    # H1 check
    h1_pass = False
    for lbl in NORM_LINES:
        r = all_results.get(lbl)
        if r and r["ci_ex"][0] > 0:
            h1_pass = True
            break
    rp(f"**H1 (excess at norm lines)**: {'PASS' if h1_pass else 'FAIL'}\n")

    # ==================================================================
    # Heterogeneity: round-robin vs Swiss
    # ==================================================================
    rp("## Heterogeneity: Round-Robin vs Swiss\n")
    rp("| Line | Format | N | Excess | 95% CI | Sig |")
    rp("|------|--------|---|--------|--------|-----|")
    for lbl, line in NORM_LINES.items():
        blocked = TITLE_BLOCKS.get(lbl, set())
        tmask = np.array([(t or "").lower() not in blocked for t in titles])
        for fmt, fmask in [("RR<=12", rr_mask), ("Swiss>12", swiss_mask)]:
            m = tmask & fmask & (np.abs(rp_vals - line) <= 150)
            if m.sum() < 50: continue
            r = bunching_analysis(rp_vals[m], tids[m], line, f"{lbl}_{fmt}")
            if r:
                sig = "YES" if r["ci_ex"][0] > 0 else "no"
                rp(f"| {line} | {fmt} | {r['n']:,} | {r['excess']:+.0f} | "
                   f"[{r['ci_ex'][0]:+.0f}, {r['ci_ex'][1]:+.0f}] | {sig} |")
    rp("")

    # ==================================================================
    # Heterogeneity: before/after March 2024
    # ==================================================================
    rp("## Heterogeneity: Before/After March 2024\n")
    rp("| Line | Period | N | Excess | 95% CI | Sig |")
    rp("|------|--------|---|--------|--------|-----|")
    dates_arr = np.array(dates)
    for lbl, line in NORM_LINES.items():
        blocked = TITLE_BLOCKS.get(lbl, set())
        tmask = np.array([(t or "").lower() not in blocked for t in titles])
        for pname, pmask in [("pre-2024", dates_arr < "2024-03"), ("post-2024", dates_arr >= "2024-03")]:
            m = tmask & pmask & (np.abs(rp_vals - line) <= 150)
            if m.sum() < 50: continue
            r = bunching_analysis(rp_vals[m], tids[m], line, f"{lbl}_{pname}")
            if r:
                sig = "YES" if r["ci_ex"][0] > 0 else "no"
                rp(f"| {line} | {pname} | {r['n']:,} | {r['excess']:+.0f} | "
                   f"[{r['ci_ex'][0]:+.0f}, {r['ci_ex'][1]:+.0f}] | {sig} |")
    rp("")

    # ==================================================================
    # Heterogeneity: top 10 federations
    # ==================================================================
    rp("## Heterogeneity: Top Federations (IM line 2450)\n")
    rp("| Fed | N | Excess | 95% CI | Sig |")
    rp("|-----|---|--------|--------|-----|")
    line = 2450
    blocked = TITLE_BLOCKS["IM"]
    tmask = np.array([(t or "").lower() not in blocked for t in titles])
    feds_arr = np.array(feds)
    fed_counts = Counter(feds_arr[tmask & (np.abs(rp_vals - line) <= 150)])
    top_feds = [f for f, _ in fed_counts.most_common(15) if f]
    for fed in top_feds:
        m = tmask & (feds_arr == fed) & (np.abs(rp_vals - line) <= 150)
        if m.sum() < 30: continue
        r = bunching_analysis(rp_vals[m], tids[m], line, f"IM_{fed}")
        if r:
            sig = "YES" if r["ci_ex"][0] > 0 else "no"
            rp(f"| {fed} | {r['n']:,} | {r['excess']:+.0f} | "
               f"[{r['ci_ex'][0]:+.0f}, {r['ci_ex'][1]:+.0f}] | {sig} |")
    rp("")

    # ==================================================================
    # Summary
    # ==================================================================
    rp("## Summary\n")
    rp(f"- **H1 (bunching at norm lines)**: {'PASS' if h1_pass else 'FAIL'}")
    rp(f"- **Placebo (no bunching at non-norm lines)**: {'PASS' if placebo_pass else 'FAIL'}")
    rp(f"- Donor-bunching link (step 5): deferred to feature-table build")
    rp(f"- Parts A, C, D: deferred to separate scripts\n")

    REPORT.write_text("".join(rpt), encoding="utf-8")
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s. Report: {REPORT}", flush=True)


if __name__ == "__main__":
    from collections import Counter
    main()
