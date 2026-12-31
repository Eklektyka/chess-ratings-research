"""
rebuild_results_full.py — Merge all crawler result partitions, dedup,
compute rp_computed, write core/fide_tournament_results.parquet.

Memory-safe: polars lazy scan + streaming collect for dedup,
then rp_computed in vectorised chunks.

Usage: python -u -I chess_data/scripts/rebuild_results_full.py
"""
import gc
import sys
import time
from pathlib import Path

try:
    import polars as pl
except ImportError:
    sys.exit("polars required")

CHESS_DIR = Path(__file__).resolve().parents[1]
PARTS_DIR = CHESS_DIR / "raw" / "fide" / "results_partitions"
CORE_DIR  = CHESS_DIR / "core"
OUT       = CORE_DIR / "fide_tournament_results.parquet"

# FIDE dp table (B02): maps score percentage → rating difference
_DP = [
    (1.00, 800), (0.99, 677), (0.98, 589), (0.97, 538), (0.96, 501),
    (0.95, 470), (0.94, 444), (0.93, 422), (0.92, 401), (0.91, 383),
    (0.90, 366), (0.89, 351), (0.88, 336), (0.87, 322), (0.86, 309),
    (0.85, 296), (0.84, 284), (0.83, 273), (0.82, 262), (0.81, 251),
    (0.80, 240), (0.79, 230), (0.78, 220), (0.77, 211), (0.76, 202),
    (0.75, 193), (0.74, 184), (0.73, 175), (0.72, 166), (0.71, 158),
    (0.70, 149), (0.69, 141), (0.68, 133), (0.67, 125), (0.66, 117),
    (0.65, 110), (0.64, 102), (0.63, 95),  (0.62, 87),  (0.61, 80),
    (0.60, 72),  (0.59, 65),  (0.58, 57),  (0.57, 50),  (0.56, 43),
    (0.55, 36),  (0.54, 29),  (0.53, 21),  (0.52, 14),  (0.51, 7),
    (0.50, 0),
    (0.49, -7),  (0.48, -14), (0.47, -21), (0.46, -29), (0.45, -36),
    (0.44, -43), (0.43, -50), (0.42, -57), (0.41, -65), (0.40, -72),
    (0.39, -80), (0.38, -87), (0.37, -95), (0.36, -102),(0.35, -110),
    (0.34, -117),(0.33, -125),(0.32, -133),(0.31, -141),(0.30, -149),
    (0.29, -158),(0.28, -166),(0.27, -175),(0.26, -184),(0.25, -193),
    (0.24, -202),(0.23, -211),(0.22, -220),(0.21, -230),(0.20, -240),
    (0.19, -251),(0.18, -262),(0.17, -273),(0.16, -284),(0.15, -296),
    (0.14, -309),(0.13, -322),(0.12, -336),(0.11, -351),(0.10, -366),
    (0.09, -383),(0.08, -401),(0.07, -422),(0.06, -444),(0.05, -470),
    (0.04, -501),(0.03, -538),(0.02, -589),(0.01, -677),(0.00, -800),
]

def dp_lookup(p: float) -> float:
    if p >= 1.0: return 800.0
    if p <= 0.0: return -800.0
    for i in range(len(_DP) - 1):
        p_hi, dp_hi = _DP[i]
        p_lo, dp_lo = _DP[i + 1]
        if p_lo <= p <= p_hi:
            frac = (p - p_lo) / (p_hi - p_lo) if p_hi != p_lo else 0.5
            return dp_lo + frac * (dp_hi - dp_lo)
    return 0.0


def main():
    t0 = time.time()
    parts = sorted(PARTS_DIR.glob("part_*.parquet"))
    print(f"Found {len(parts)} partitions")

    # Step 1: lazy scan all, dedup, collect streaming
    print("Scanning and deduplicating...")
    lf = pl.scan_parquet(
        [str(p) for p in parts],
        low_memory=True,
    )
    # Dedup: keep last occurrence (later partitions = re-crawled data)
    df = (
        lf
        .unique(subset=["tournament_id", "player_id_hashed"], keep="last")
        .collect(streaming=True)
    )
    print(f"  Deduped: {len(df):,} rows, {df['tournament_id'].n_unique():,} tournaments")
    gc.collect()

    # Step 2: compute rp_computed = rc + dp(w/n) for rows with n > 0 and rc > 0
    print("Computing rp_computed...")
    # Vectorised: compute p = w/n, then apply dp_lookup via map_elements on the p column
    p_col = (
        pl.when((pl.col("n") > 0) & pl.col("rc").is_not_null() & (pl.col("rc") > 0) & pl.col("w").is_not_null())
        .then(pl.col("w") / pl.col("n").cast(pl.Float64))
        .otherwise(None)
        .alias("_p")
    )
    df = df.with_columns(p_col)

    # Apply dp_lookup to _p, then rp_computed = rc + dp
    df = df.with_columns(
        pl.col("_p")
        .map_elements(lambda p: dp_lookup(p) if p is not None else None, return_dtype=pl.Float64)
        .alias("_dp")
    )
    df = df.with_columns(
        pl.when(pl.col("_dp").is_not_null())
        .then(pl.col("rc") + pl.col("_dp"))
        .otherwise(None)
        .alias("rp_computed")
    )
    # Fill rp from rp_computed where rp is null
    df = df.with_columns(
        pl.when(pl.col("rp").is_not_null())
        .then(pl.col("rp"))
        .otherwise(pl.col("rp_computed"))
        .alias("rp")
    )
    df = df.drop(["_p", "_dp"])

    # Stats
    n_with_n = df.filter(pl.col("n") > 0).height
    rp_comp_nn = df.filter((pl.col("n") > 0) & pl.col("rp_computed").is_not_null()).height
    print(f"  rp_computed coverage (n>0): {rp_comp_nn:,}/{n_with_n:,} ({100*rp_comp_nn/max(1,n_with_n):.1f}%)")
    print(f"  chg non-null: {df['chg'].drop_nulls().len():,}/{len(df):,}")
    print(f"  title non-empty: {df.filter(pl.col('title') != '').height:,}/{len(df):,}")

    # Write
    print(f"Writing to {OUT}...")
    df.write_parquet(OUT, compression="zstd")
    sz = OUT.stat().st_size / 1e6
    print(f"  {sz:.1f} MB")

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.0f}s")
    print(f"  Rows: {len(df):,}")
    print(f"  Tournaments: {df['tournament_id'].n_unique():,}")
    print(f"  Unique players: {df['player_id_hashed'].n_unique():,}")


if __name__ == "__main__":
    main()
