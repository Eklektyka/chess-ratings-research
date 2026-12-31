# Tilt Gate — Registered Hypothesis Tests

**Data**: `lichess_player_games.parquet` (month from Layer C)
**Generated**: 2026-11-08 19:19
**Runtime**: 42s

## H1: Tilt Exists

Players perform worse in the game immediately after a loss compared to after a win,
measured as actual score minus expected score (from rating-based logistic model).

| Metric | Value |
|--------|-------|
| Mean perf after loss | 0.002223 |
| Mean perf after win | -0.000288 |
| Tilt effect (loss − win) | 0.002511 |
| N after loss | 2,386,795 |
| N after win | 2,604,260 |
| Session-clustered SE | 0.000205 |
| 95% CI | [0.002110, 0.002912] |
| **H1** | **FAIL** (CI entirely crosses 0) |

## H2: Player Heterogeneity

SD of individual player-level tilt effects (players with ≥10 games after each outcome).

| Metric | Value |
|--------|-------|
| N players | 34,078 |
| Mean player tilt | 0.008656 |
| SD of player tilt | 0.119159 |
| Bootstrap 95% CI for SD | [0.117901, 0.120350] |
| Threshold | 0.03 |
| **H2** | **PASS** (SD ≥ 0.03) |

## Overall Verdict: **FAIL**

### Notes
- Tilt measured within sessions (≤30 min gap between games).
- Expected score = 1/(1 + 10^((opp_rating − rating)/400)).
- Performance = actual − expected (positive = outperformance).
- CIs for H1 clustered at player×session level.
- CIs for H2 from player-level bootstrap (1,000 resamples).


## H2 Revised: Empirical Bayes Shrinkage

Players with ≥150 games in the month. Tilt = mean residual after 2 consecutive
losses minus mean residual otherwise, where residual = actual − Elo-expected
at session-start rating.

| Metric | Value |
|--------|-------|
| Qualifying players (≥3 after-2-loss, ≥10 other) | 15,084 |
| Grand mean tilt | -0.017669 |
| Raw SD of player tilt | 0.124031 |
| Mean sampling variance | 0.01429901 |
| Between-player variance (tau²) | 0.00108459 |
| tau (between-player SD) | 0.032933 |
| Noise share of raw variance | 92.9% |
| Shrunk SD | 0.013421 |
| Bootstrap 95% CI for shrunk SD | [0.008204, 0.018455] |
| **H2 (shrunk SD ≥ 0.03)** | **FAIL** |

**Personalisation verdict**: No support for personalisation — most raw between-player variance is sampling noise (93%).

*H1 FAIL stands (tilt effect is positive, +0.0025, opposite to hypothesis).*
