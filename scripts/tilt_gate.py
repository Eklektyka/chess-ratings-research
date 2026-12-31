"""
tilt_gate.py — Registered tilt gate on Lichess player-games data.

H1: Tilt exists — players perform worse after a loss than after a win/draw
     (session-level effect, measured as score delta).
H2: Player heterogeneity — SD of player-level tilt effects >= 0.03.

Both tested with event(session)-clustered CIs.

Reads: chess_data/core/lichess_player_games.parquet
Writes: chess_data/report/tilt_gate.md

Usage: python -u -I chess_data/scripts/tilt_gate.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

CHESS_DIR = Path(__file__).resolve().parents[1]
PG_PATH = CHESS_DIR / "core" / "lichess_player_games.parquet"
REPORT_DIR = CHESS_DIR / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
OUT = REPORT_DIR / "tilt_gate.md"


def clustered_se(effects: np.ndarray, cluster_ids: np.ndarray) -> float:
    """
    Cluster-robust standard error of mean(effects).
    Clusters are session_ids. Uses the HC1 (small-sample corrected) formula.
    """
    n = len(effects)
    if n == 0:
        return np.nan
    grand_mean = effects.mean()
    unique_clusters = np.unique(cluster_ids)
    G = len(unique_clusters)
    if G <= 1:
        return np.nan

    # cluster means
    cluster_sums = np.zeros(G)
    cluster_counts = np.zeros(G)
    cid_map = {c: i for i, c in enumerate(unique_clusters)}
    for i in range(n):
        idx = cid_map[cluster_ids[i]]
        cluster_sums[idx] += effects[i] - grand_mean
        cluster_counts[idx] += 1

    # cluster-level residual sums
    B = np.sum((cluster_sums) ** 2)
    # HC1 correction
    correction = G / (G - 1) * n / (n - 1)
    var_mean = correction * B / (n ** 2)
    return np.sqrt(var_mean)


def main():
    t0 = time.time()
    print("tilt_gate.py — Registered tilt gate")

    if not PG_PATH.exists():
        print(f"ERROR: {PG_PATH} not found. Run layer_c_lichess.py first.")
        sys.exit(1)

    print(f"Loading {PG_PATH}...")
    df = pl.read_parquet(PG_PATH)
    print(f"  {len(df):,} player-game rows")

    # Need session_id — should already be assigned
    if "session_id" not in df.columns:
        print("ERROR: session_id column missing")
        sys.exit(1)

    # Sort within player sessions
    df = df.sort(["player_hash", "tc_class", "session_id", "utc_datetime"])

    # Compute prior game result (within same player+session)
    df = df.with_columns([
        pl.col("result").shift(1).over(["player_hash", "tc_class", "session_id"]).alias("prev_result"),
    ])

    # Drop first game in each session (no prior)
    df_with_prior = df.filter(pl.col("prev_result").is_not_null())
    print(f"  {len(df_with_prior):,} rows with a prior game in the same session")

    # Expected score from rating difference (logistic model)
    df_with_prior = df_with_prior.with_columns(
        (1.0 / (1.0 + (10.0 ** ((pl.col("opponent_rating").cast(pl.Float64) - pl.col("rating").cast(pl.Float64)) / 400.0)))).alias("expected_score")
    )

    # Performance = actual - expected
    df_with_prior = df_with_prior.with_columns(
        (pl.col("result") - pl.col("expected_score")).alias("performance")
    )

    # Prior outcome categories
    df_with_prior = df_with_prior.with_columns(
        pl.when(pl.col("prev_result") == 0.0).then(pl.lit("loss"))
        .when(pl.col("prev_result") == 1.0).then(pl.lit("win"))
        .otherwise(pl.lit("draw"))
        .alias("prev_outcome")
    )

    # ---------------------------------------------------------------
    # H1: Tilt exists — mean performance after loss < after win
    # ---------------------------------------------------------------
    print("\n--- H1: Tilt exists ---")

    after_loss = df_with_prior.filter(pl.col("prev_outcome") == "loss")
    after_win  = df_with_prior.filter(pl.col("prev_outcome") == "win")

    perf_after_loss = after_loss["performance"].to_numpy()
    perf_after_win  = after_win["performance"].to_numpy()

    mean_after_loss = perf_after_loss.mean()
    mean_after_win  = perf_after_win.mean()
    tilt_effect = mean_after_loss - mean_after_win

    print(f"  Mean perf after loss: {mean_after_loss:.6f}  (N={len(perf_after_loss):,})")
    print(f"  Mean perf after win:  {mean_after_win:.6f}  (N={len(perf_after_win):,})")
    print(f"  Tilt effect (loss - win): {tilt_effect:.6f}")

    # Session-clustered CI for the tilt effect
    # Compute per-row tilt contribution: for each row, tilt = perf if after_loss, -perf if after_win
    # Then cluster by session
    df_h1 = df_with_prior.filter(pl.col("prev_outcome").is_in(["loss", "win"]))
    df_h1 = df_h1.with_columns(
        pl.when(pl.col("prev_outcome") == "loss")
        .then(pl.col("performance"))
        .otherwise(-pl.col("performance"))
        .alias("tilt_contrib")
    )

    tilt_vals = df_h1["tilt_contrib"].to_numpy()
    # Cluster key = player_hash + session_id (unique session per player)
    cluster_keys = (df_h1["player_hash"] + "_" + df_h1["session_id"].cast(pl.Utf8)).to_numpy()

    se_h1 = clustered_se(tilt_vals, cluster_keys)
    ci_lo = tilt_effect - 1.96 * se_h1
    ci_hi = tilt_effect + 1.96 * se_h1
    h1_pass = ci_hi < 0  # entire CI below zero means tilt exists

    print(f"  Session-clustered SE: {se_h1:.6f}")
    print(f"  95% CI: [{ci_lo:.6f}, {ci_hi:.6f}]")
    print(f"  H1 PASS: {h1_pass}  (CI entirely below 0)")

    # ---------------------------------------------------------------
    # H2: Player heterogeneity SD >= 0.03
    # ---------------------------------------------------------------
    print("\n--- H2: Player heterogeneity ---")

    # Per-player tilt effect (players with >= 10 post-loss AND >= 10 post-win games)
    player_stats = (
        df_with_prior
        .filter(pl.col("prev_outcome").is_in(["loss", "win"]))
        .group_by(["player_hash", "prev_outcome"])
        .agg([
            pl.col("performance").mean().alias("mp"),
            pl.col("performance").count().alias("n"),
        ])
        .pivot(on="prev_outcome", index="player_hash", values=["mp", "n"])
    )

    print(f"  Pivot columns: {player_stats.columns}")
    print(f"  {len(player_stats):,} players in pivot")

    player_stats = player_stats.filter(
        (pl.col("n_loss") >= 10) & (pl.col("n_win") >= 10)
    )

    player_stats = player_stats.with_columns(
        (pl.col("mp_loss") - pl.col("mp_win")).alias("player_tilt")
    )

    n_players = len(player_stats)
    player_tilts = player_stats["player_tilt"].to_numpy()
    sd_tilt = np.std(player_tilts, ddof=1)
    mean_tilt = np.mean(player_tilts)

    print(f"  Players with >= 10 games after loss AND win: {n_players:,}")
    print(f"  Mean player tilt: {mean_tilt:.6f}")
    print(f"  SD of player tilt: {sd_tilt:.6f}")

    h2_pass = sd_tilt >= 0.03

    # Session-clustered CI for SD
    # Bootstrap the SD with cluster resampling
    rng = np.random.default_rng(42)
    n_boot = 1000
    player_hashes = player_stats["player_hash"].to_numpy()
    boot_sds = []
    for _ in range(n_boot):
        idx = rng.choice(n_players, size=n_players, replace=True)
        boot_sds.append(np.std(player_tilts[idx], ddof=1))
    boot_sds = np.array(boot_sds)
    sd_ci_lo = np.percentile(boot_sds, 2.5)
    sd_ci_hi = np.percentile(boot_sds, 97.5)

    print(f"  Bootstrap 95% CI for SD: [{sd_ci_lo:.6f}, {sd_ci_hi:.6f}]")
    print(f"  H2 PASS: {h2_pass}  (SD >= 0.03)")

    # ---------------------------------------------------------------
    # Report
    # ---------------------------------------------------------------
    elapsed = time.time() - t0

    overall_pass = h1_pass and h2_pass
    verdict = "PASS" if overall_pass else "FAIL"

    report = f"""# Tilt Gate — Registered Hypothesis Tests

**Data**: `lichess_player_games.parquet` (month from Layer C)
**Generated**: {time.strftime('%Y-%m-%d %H:%M')}
**Runtime**: {elapsed:.0f}s

## H1: Tilt Exists

Players perform worse in the game immediately after a loss compared to after a win,
measured as actual score minus expected score (from rating-based logistic model).

| Metric | Value |
|--------|-------|
| Mean perf after loss | {mean_after_loss:.6f} |
| Mean perf after win | {mean_after_win:.6f} |
| Tilt effect (loss − win) | {tilt_effect:.6f} |
| N after loss | {len(perf_after_loss):,} |
| N after win | {len(perf_after_win):,} |
| Session-clustered SE | {se_h1:.6f} |
| 95% CI | [{ci_lo:.6f}, {ci_hi:.6f}] |
| **H1** | **{'PASS' if h1_pass else 'FAIL'}** (CI entirely {'below' if h1_pass else 'crosses'} 0) |

## H2: Player Heterogeneity

SD of individual player-level tilt effects (players with ≥10 games after each outcome).

| Metric | Value |
|--------|-------|
| N players | {n_players:,} |
| Mean player tilt | {mean_tilt:.6f} |
| SD of player tilt | {sd_tilt:.6f} |
| Bootstrap 95% CI for SD | [{sd_ci_lo:.6f}, {sd_ci_hi:.6f}] |
| Threshold | 0.03 |
| **H2** | **{'PASS' if h2_pass else 'FAIL'}** (SD {'≥' if h2_pass else '<'} 0.03) |

## Overall Verdict: **{verdict}**

### Notes
- Tilt measured within sessions (≤30 min gap between games).
- Expected score = 1/(1 + 10^((opp_rating − rating)/400)).
- Performance = actual − expected (positive = outperformance).
- CIs for H1 clustered at player×session level.
- CIs for H2 from player-level bootstrap (1,000 resamples).
"""

    OUT.write_text(report, encoding="utf-8")
    print(f"\n{'='*60}")
    print(f"OVERALL: {verdict}")
    print(f"Report: {OUT}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
