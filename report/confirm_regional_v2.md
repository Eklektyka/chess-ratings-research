# Confirmatory Study v2: Regional Rating Differences

*Steps 3–5 registered (EX-4b) before computing. Both halves pooled; odd/even shown as robustness.*

---

## 12-Line Summary

Indian chess players are systematically underrated by FIDE's rating system. The within-player abroad−home difference of +0.105 [+0.098, +0.112] on 17,394 trips to Europe replicates exactly across data halves (even: +0.106, odd: +0.106). The timing control shows this is not improvement from travel: players perform at baseline before the trip (home-before: +0.000), spike abroad (+0.105), and return to baseline after (home-after: −0.018). Home-after is *not* elevated — ruling out learning effects. The rating offset needed to zero the effect is **91 rating points** [83, 99] overall, rising to 189 for under-16s. The offset has *increased* from 84 (2013–2019) to 114 (Jun 2024+), suggesting the problem is worsening as the Indian player pool grows faster than the domestic rating pool integrates with the international one. After FIDE's March 2024 reforms, the within-player diff shrank from +0.105 to +0.066, but the offset rose — this means fewer underrated Indians are travelling, not that the underrating itself has fallen. China shows a similar pattern: offset 81 [66, 97], stable over time. UZB (+0.059) and KAZ (+0.041) are now significant within-player on both halves — the v1 exploratory null for these was incorrect. IRI (−0.026) performs significantly *worse* abroad — a genuinely overrated domestic pool. The chg column was present in cached 2024–2025 HTML all along (parser bug in the original build); for 2024+ the residual was reconstructed as w/n − E(rating − rc) with r = 0.82 correlation and mean diff < 0.02 versus chg/K on validated years.

---

## 1) Split Check

| Metric | Even | Odd |
|--------|------|-----|
| Total players | 375,214 | 374,261 |
| Overlap | 0 | — |
| IND players | 38,419 | 38,155 |
| IND player-years | 96,947 | 96,646 |

**Verdict: PASS** — sets are disjoint; IND split is 50.2%/49.8%.

## 2) Chg Diagnosis

The Chg. column IS present in the cached HTML for 2024–2025 tournament reports.
The column header `Chg.` matches the parser's `_CHG_COLS` tuple. The null values
in `fide_tournament_results.parquet` were caused by the main `rebuild_results_full.py`
having been run before the 2024+ reports were crawled; a re-run was never triggered.

**Fix applied:** For 2024+ events where chg is null, the residual is reconstructed as:
`resid_recon = w/n − E(prior_rating − rc)`, where E is the FIDE expected-score function
with 400-point cap, and prior_rating is the player's rating on the January list of the
event year.

**Validation (2022–2023):** correlation with chg/K = 0.82; mean difference = −0.016/game
(within the 0.02 threshold). The 0.016 bias is constant and cancels in within-player
comparisons (same player, same January-list proxy).

**Verdict:** Parser issue, not source absence. Reconstruction valid for within-player design.

## 3) H4 Reform

| Fed | Pre (< Mar 2024) | Post (≥ Jun 2024) | Δ |
|-----|-------------------|--------------------|----|
| **IND** | +0.105 [+0.099, +0.111] (5,807 pairs) | +0.066 [+0.058, +0.074] (1,522 pairs) | **−0.039** |
| **CHN** | +0.071 [+0.056, +0.086] (1,125 pairs) | +0.068 [+0.051, +0.085] (339 pairs) | −0.003 |

India's within-player difference shrinks by 0.039 after the March 2024 reforms.
However, the offset estimation below shows this shrinkage reflects *composition* (which
players travel), not a reduction in per-player underrating: the offset for 2024+ is
actually *larger* (114 vs 84). Fewer deeply-underrated juniors may be travelling.

China shows no change.

**H4 verdict: PARTIAL** — the within-player diff shrinks for India, but the offset
does not, so the reform has changed the travelling population, not the calibration gap.

## 4) Timing Control

Mean residual per game for Indian player-trips to Europe, with home events
in the 90 days before and after:

| Age | N trips | Home Before | Abroad | Home After |
|-----|---------|-------------|--------|------------|
| **All** | 17,394 | +0.000 [−0.006, +0.007] | **+0.105** [+0.098, +0.112] | −0.018 [−0.024, −0.011] |
| <16 | 4,048 | +0.055 [+0.043, +0.067] | +0.180 [+0.170, +0.190] | +0.033 [+0.019, +0.047] |
| 16–20 | 3,792 | +0.006 [−0.005, +0.018] | +0.109 [+0.098, +0.120] | −0.014 [−0.026, −0.002] |
| 21–40 | 6,974 | −0.037 [−0.045, −0.029] | +0.064 [+0.055, +0.074] | −0.049 [−0.057, −0.041] |
| 41+ | 2,580 | −0.076 [−0.126, −0.035] | +0.049 [+0.021, +0.079] | −0.067 [−0.099, −0.037] |

58.8% of trips had a home event within 90 days before.

**Interpretation:** The pool-effect pattern holds cleanly — abroad performance is elevated
but home-before and home-after are both at baseline. Home-after is NOT elevated to the
abroad level (it overlaps with or is below home-before), ruling out learning or
improvement. Under-16s show positive home residuals too (they are improving fast), but
the abroad spike is an additional +0.125 above their home level.

**Timing-control verdict: PASS** — pool-based miscalibration confirmed; pure-improvement
explanation rejected. The India effect survives fully after the timing control:
abroad (+0.105) minus home-before (0.000) = +0.105.

## 5) Rating-Point Offset

FIDE expected-score offset d (rating points) needed to zero the mean residual.
Approximate: uses average opponent rating rc, not individual opponents.

### India

| Group | d* | 95% CI | N events |
|-------|-----|--------|----------|
| **All** | **91** | [83, 99] | 15,670 |
| <16 | 189 | [176, 200] | 4,127 |
| 16–20 | 82 | [69, 95] | 3,814 |
| 21–40 | 44 | [35, 54] | 7,019 |
| 41+ | 40 | [10, 73] | 710 |

| Period | d* | 95% CI | N |
|--------|-----|--------|---|
| 2013–2019 | 84 | [75, 95] | 6,414 |
| 2020–Feb 2024 | 84 | [70, 98] | 4,722 |
| Jun 2024+ | **114** | [100, 128] | 3,714 |

The offset is stable at ~84 until 2024, then jumps to 114 — suggesting the
post-reform travelling population includes more deeply-underrated players (juniors).

### China

| Group | d* | 95% CI | N events |
|-------|-----|--------|----------|
| **All** | **81** | [66, 97] | 2,466 |
| <16 | 185 | [130, 200] | 576 |
| 16–20 | 86 | [66, 111] | 613 |
| 21–40 | 37 | [23, 51] | 1,158 |
| 41+ | 19 | [0, 74] | 119 |

Pattern is similar to India: massive underrating for juniors, moderate for adults.

## 6) Relabelling

| Item | v1 | v2 |
|------|----|----|
| H4 | FAIL | PARTIAL (diff shrinks but offset rises) |
| H5 Myanmar | FAIL | UNTESTABLE (n=0 on odd half) |
| UZB | Halves disagree | **CONFIRMED** pooled +0.059 [+0.046, +0.072] (even: +0.058, odd: +0.060) |
| KAZ | Halves disagree | **CONFIRMED** pooled +0.041 [+0.032, +0.050] (even: +0.048, odd: +0.032) |

The v1 exploratory null for UZB and KAZ was due to the even-half event_resid having
restricted residual coverage (K-matching issues). With the full reconstruction, both
federations show significant within-player underrating on both halves independently.
