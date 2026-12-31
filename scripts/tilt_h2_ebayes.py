"""
tilt_h2_ebayes.py — Empirical Bayes recompute of tilt H2.

Players with >= 150 games in the month. Per player, estimate after-2-losses
effect on residual (actual − Elo-expected at session-start rating) and its
sampling variance. Shrink with empirical Bayes. Report shrunk SD, bootstrap
CI, and share of between-player variance that is sampling noise.

Updates report/tilt_gate.md with revised H2.

Usage: python -u -I chess_data/scripts/tilt_h2_ebayes.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

CHESS_DIR = Path(__file__).resolve().parents[1]
PG_PATH = CHESS_DIR / "core" / "lichess_player_games.parquet"
REPORT_PATH = CHESS_DIR / "report" / "tilt_gate.md"


def main():
    t0 = time.time()
    print("tilt_h2_ebayes.py — Empirical Bayes tilt heterogeneity")

    df = pl.read_parquet(PG_PATH)
    print(f"  {len(df):,} player-game rows")

    # Sort within sessions
    df = df.sort(["player_hash", "tc_class", "session_id", "utc_datetime"])

    # Session-start rating = first rating in the session
    df = df.with_columns(
        pl.col("rating").first().over(["player_hash", "tc_class", "session_id"])
        .alias("session_start_rating")
    )

    # Elo-expected at session-start rating
    df = df.with_columns(
        (1.0 / (1.0 + (10.0 ** ((pl.col("opponent_rating").cast(pl.Float64)
         - pl.col("session_start_rating").cast(pl.Float64)) / 400.0))))
        .alias("expected_score")
    )

    # Residual
    df = df.with_columns(
        (pl.col("result") - pl.col("expected_score")).alias("residual")
    )

    # Previous two results in session
    df = df.with_columns([
        pl.col("result").shift(1).over(["player_hash", "tc_class", "session_id"])
        .alias("prev1"),
        pl.col("result").shift(2).over(["player_hash", "tc_class", "session_id"])
        .alias("prev2"),
    ])

    # After-2-losses indicator: prev1 == 0 AND prev2 == 0
    df = df.with_columns(
        ((pl.col("prev1") == 0.0) & (pl.col("prev2") == 0.0)).alias("after_2_losses")
    )

    # Drop rows without 2 prior games
    df_valid = df.filter(pl.col("prev2").is_not_null())
    print(f"  {len(df_valid):,} rows with 2+ prior games in session")

    # Players with >= 150 games in the month
    player_counts = df.group_by("player_hash").agg(pl.len().alias("total_games"))
    active_players = player_counts.filter(pl.col("total_games") >= 150)["player_hash"]
    df_valid = df_valid.filter(pl.col("player_hash").is_in(active_players))
    print(f"  {df_valid['player_hash'].n_unique():,} players with >= 150 games")
    print(f"  {len(df_valid):,} eligible rows")

    # Per player: estimate tilt effect = E[residual | after_2_losses] - E[residual | not after_2_losses]
    # And its sampling variance
    player_stats = (
        df_valid
        .group_by(["player_hash", "after_2_losses"])
        .agg([
            pl.col("residual").mean().alias("mean_resid"),
            pl.col("residual").var().alias("var_resid"),
            pl.col("residual").count().alias("n"),
        ])
        .pivot(on="after_2_losses", index="player_hash",
               values=["mean_resid", "var_resid", "n"])
    )

    print(f"  Pivot columns: {player_stats.columns}")

    # Columns: mean_resid_true, mean_resid_false, var_resid_true, var_resid_false, n_true, n_false
    # Need at least some after_2_losses games
    cols = player_stats.columns
    # Find the right column names
    mr_true = [c for c in cols if "true" in c.lower() and "mean" in c.lower()][0]
    mr_false = [c for c in cols if "false" in c.lower() and "mean" in c.lower()][0]
    vr_true = [c for c in cols if "true" in c.lower() and "var" in c.lower()][0]
    vr_false = [c for c in cols if "false" in c.lower() and "var" in c.lower()][0]
    n_true = [c for c in cols if "true" in c.lower() and c.startswith("n")][0]
    n_false = [c for c in cols if "false" in c.lower() and c.startswith("n")][0]

    player_stats = player_stats.filter(
        pl.col(n_true).is_not_null() & (pl.col(n_true) >= 3) &
        pl.col(n_false).is_not_null() & (pl.col(n_false) >= 10)
    )
    n_players = len(player_stats)
    print(f"  {n_players:,} players with >= 3 after-2-losses and >= 10 other games")

    if n_players == 0:
        print("  No qualifying players. Exiting.")
        sys.exit(1)

    # Raw tilt effect per player
    player_stats = player_stats.with_columns(
        (pl.col(mr_true) - pl.col(mr_false)).alias("raw_tilt")
    )

    # Sampling variance of the tilt estimate per player
    # Var(mean_true - mean_false) = var_true/n_true + var_false/n_false
    player_stats = player_stats.with_columns(
        (pl.col(vr_true).fill_null(0.25) / pl.col(n_true).cast(pl.Float64) +
         pl.col(vr_false).fill_null(0.25) / pl.col(n_false).cast(pl.Float64))
        .alias("sampling_var")
    )

    raw_tilts = player_stats["raw_tilt"].to_numpy()
    sampling_vars = player_stats["sampling_var"].to_numpy()

    # Empirical Bayes shrinkage
    # Total variance = between-player + sampling
    # between-player = var(raw) - mean(sampling_var), floored at 0
    var_raw = np.var(raw_tilts, ddof=1)
    mean_sampling_var = np.mean(sampling_vars)
    tau2 = max(0.0, var_raw - mean_sampling_var)

    noise_share = mean_sampling_var / var_raw if var_raw > 0 else 1.0

    print(f"\n  var(raw tilt):        {var_raw:.8f}")
    print(f"  mean(sampling var):   {mean_sampling_var:.8f}")
    print(f"  tau^2 (between):      {tau2:.8f}")
    print(f"  noise share:          {noise_share:.4f} ({100*noise_share:.1f}%)")

    # Shrunk estimates: theta_i = tau2/(tau2 + s_i^2) * raw_i + s_i^2/(tau2 + s_i^2) * grand_mean
    grand_mean = np.mean(raw_tilts)
    shrinkage = tau2 / (tau2 + sampling_vars)
    shrunk_tilts = shrinkage * raw_tilts + (1 - shrinkage) * grand_mean

    shrunk_sd = np.std(shrunk_tilts, ddof=1)
    raw_sd = np.std(raw_tilts, ddof=1)
    tau = np.sqrt(tau2)

    print(f"\n  Grand mean tilt:      {grand_mean:.6f}")
    print(f"  Raw SD:               {raw_sd:.6f}")
    print(f"  Shrunk SD:            {shrunk_sd:.6f}")
    print(f"  tau (between-player): {tau:.6f}")

    # Bootstrap CI for shrunk SD (resample players)
    rng = np.random.default_rng(42)
    n_boot = 1000
    boot_sds = []
    for _ in range(n_boot):
        idx = rng.choice(n_players, size=n_players, replace=True)
        b_raw = raw_tilts[idx]
        b_sv = sampling_vars[idx]
        b_var_raw = np.var(b_raw, ddof=1)
        b_msv = np.mean(b_sv)
        b_tau2 = max(0.0, b_var_raw - b_msv)
        b_shrink = b_tau2 / (b_tau2 + b_sv)
        b_gm = np.mean(b_raw)
        b_shrunk = b_shrink * b_raw + (1 - b_shrink) * b_gm
        boot_sds.append(np.std(b_shrunk, ddof=1))

    boot_sds = np.array(boot_sds)
    ci_lo = np.percentile(boot_sds, 2.5)
    ci_hi = np.percentile(boot_sds, 97.5)

    h2_pass = ci_lo >= 0.03
    personalisation_supported = tau2 > 0 and noise_share < 0.9

    print(f"\n  Bootstrap 95% CI for shrunk SD: [{ci_lo:.6f}, {ci_hi:.6f}]")
    print(f"  H2 gate (shrunk SD >= 0.03):    {'PASS' if h2_pass else 'FAIL'}")
    print(f"  Personalisation supported:       {'Yes' if personalisation_supported else 'No'}")

    # Update report
    update_text = f"""

## H2 Revised: Empirical Bayes Shrinkage

Players with ≥150 games in the month. Tilt = mean residual after 2 consecutive
losses minus mean residual otherwise, where residual = actual − Elo-expected
at session-start rating.

| Metric | Value |
|--------|-------|
| Qualifying players (≥3 after-2-loss, ≥10 other) | {n_players:,} |
| Grand mean tilt | {grand_mean:.6f} |
| Raw SD of player tilt | {raw_sd:.6f} |
| Mean sampling variance | {mean_sampling_var:.8f} |
| Between-player variance (tau²) | {tau2:.8f} |
| tau (between-player SD) | {tau:.6f} |
| Noise share of raw variance | {100*noise_share:.1f}% |
| Shrunk SD | {shrunk_sd:.6f} |
| Bootstrap 95% CI for shrunk SD | [{ci_lo:.6f}, {ci_hi:.6f}] |
| **H2 (shrunk SD ≥ 0.03)** | **{'PASS' if h2_pass else 'FAIL'}** |

**Personalisation verdict**: {'Personalisation has support — between-player variance is real (tau² > 0, noise share ' + f'{100*noise_share:.0f}' + '%).' if personalisation_supported else 'No support for personalisation — most raw between-player variance is sampling noise (' + f'{100*noise_share:.0f}' + '%).'}

*H1 FAIL stands (tilt effect is positive, +0.0025, opposite to hypothesis).*
"""

    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        # Append after the original H2 section
        if "## H2 Revised" not in existing:
            existing += update_text
        else:
            # Replace existing revised section
            idx = existing.index("## H2 Revised")
            existing = existing[:idx] + update_text.strip() + "\n"
        REPORT_PATH.write_text(existing, encoding="utf-8")
        print(f"\n  Updated {REPORT_PATH}")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s.")


if __name__ == "__main__":
    main()
