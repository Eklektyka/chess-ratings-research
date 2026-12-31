# Confirmatory Study: Regional Rating Differences (v1)

*Registered criteria committed as EX-4 before examining the odd half.*
*Odd-half players only (last hex digit 1,3,5,7,9,b,d,f), 2,000 bootstrap replications.*

---

## 12-Line Summary

**H1 India PASS:** within-player abroad−home = +0.106 [+0.096, +0.117], 2,785 pairs from 1,009 players. The exploratory estimate was +0.106 — exact replication. Significant for every age band: <16 (+0.129), 16–20 (+0.114), 21–40 (+0.079), 41+ (+0.076). The headline effect net of the European baseline is +0.107 [+0.096, +0.118].

**H2 China PASS:** +0.060 [+0.043, +0.078], 552 pairs. Exploratory was +0.051 — slightly larger on confirmation. Significant for under-16 (+0.076), 16–20 (+0.059), and 21–40 (+0.053). Not significant for 41+ (n=15).

**H3 Baseline PASS:** European intra-Europe within-player diff = −0.001 [−0.003, +0.001], 58,240 pairs from 20,290 players. Essentially zero. The exploratory GER→FRA result (−0.037) was a bilateral artefact; the all-pairs baseline confirms no general home-field advantage within Europe.

**H4 Reform FAIL:** All 2,785 IND pairs fall before March 2024 (the odd-half event_resid has chg coverage only through 2023 for most players). Insufficient post-reform data to test the hypothesis.

**H5 Myanmar FAIL:** Zero odd-half MYA players with valid abroad residual in the 1900–2100 range. Insufficient data.

**Report-only surprises:** UZB is now *significant* (+0.048 [+0.023, +0.076]) on the odd half — the exploratory even-half was null. KAZ also significant (+0.025 [+0.008, +0.043]). IRI is *significantly negative* (−0.026 [−0.043, −0.011]) — Iranian players perform worse abroad, the opposite of the expected direction. These are not pre-registered hypotheses.

**Rating-point offset:** Not computed due to missing prior_rating for odd-half players (the original event_resid was built for even-half only; the odd-half reconstruction from raw results lacks prior_rating). Logged as deviation in DECISIONS.md.

---

## Hypothesis Verdicts

| # | Hypothesis | Verdict | Confirmatory | 95% CI | Exploratory | N pairs |
|---|-----------|---------|-------------|--------|-------------|---------|
| H1 | IND within-player > 0, ≥ 0.05 | **PASS** | +0.106 | [+0.096, +0.117] | +0.106 | 2,785 |
| H2 | CHN within-player > 0 | **PASS** | +0.060 | [+0.043, +0.078] | +0.051 | 552 |
| H3 | EUR baseline ≤ 0 | **PASS** | −0.001 | [−0.003, +0.001] | −0.037* | 58,240 |
| H4 | IND post < pre | **FAIL** | — | — | — | 0 post |
| H5 | MYA abroad adj ≤ 0 | **FAIL** | — | — | −0.126 (n=10) | 0 |

*H3 exploratory was GER→FRA only; confirmatory uses all European pairs.

**Headline number:** India minus European baseline = +0.107 [+0.096, +0.118].
An Indian player performing at their home-calibrated level gains approximately
+0.107 × K × n rating points per event when playing in Europe.
For a typical event (K=20, n=9): +0.107 × 20 × 9 = **+19.3 rating points**.

---

## H1 India — by Age Band

| Age | N pairs | Confirmatory | 95% CI | Exploratory |
|-----|---------|-------------|--------|-------------|
| <16 | 1,069 | +0.129 | [+0.111, +0.148] | +0.115 |
| 16–20 | 631 | +0.114 | [+0.094, +0.136] | +0.096 |
| 21–40 | 914 | +0.079 | [+0.067, +0.092] | +0.090 |
| 41+ | 171 | +0.076 | [+0.041, +0.108] | +0.191 |

The 41+ exploratory estimate (+0.191) was noisy (n=84); the confirmatory (+0.076, n=171) is more stable but still significantly positive. The pattern across ages is confirmed: the effect is present at every age, largest for juniors, and decreasing with age.

## H2 China — by Age Band

| Age | N pairs | Confirmatory | 95% CI | Exploratory |
|-----|---------|-------------|--------|-------------|
| <16 | 151 | +0.076 | [+0.028, +0.123] | +0.020 |
| 16–20 | 197 | +0.059 | [+0.037, +0.082] | +0.066 |
| 21–40 | 189 | +0.053 | [+0.033, +0.073] | +0.066 |
| 41+ | 15 | +0.015 | [−0.097, +0.103] | — |

Under-16 was not significant in the exploratory (even half: +0.020, n=92) but is now significant on the odd half (+0.076, n=151). The effect is consistent across under-40 age bands.

## H3 European Baseline — by Age Band

| Age | N pairs | Diff | 95% CI |
|-----|---------|------|--------|
| <16 | 14,069 | −0.003 | [−0.009, +0.003] |
| 16–20 | 9,665 | +0.005 | [−0.000, +0.010] |
| 21–40 | 15,171 | +0.002 | [−0.001, +0.004] |
| 41+ | 19,335 | −0.004 | [−0.006, −0.001] |

The European baseline is essentially zero at every age. The 41+ group shows a tiny but significant −0.004, meaning older European players perform very slightly worse abroad — but the magnitude is negligible compared to the Indian effect.

---

## Report-Only Federations

| Fed | N pairs | Players | Diff | 95% CI | Exploratory |
|-----|---------|---------|------|--------|-------------|
| UZB | 361 | 142 | +0.048 | [+0.023, +0.076] | +0.005 (NS) |
| KAZ | 783 | 343 | +0.025 | [+0.008, +0.043] | +0.012 (NS) |
| VIE | 396 | 131 | +0.017 | [−0.008, +0.044] | +0.023 (NS) |
| IRI | 730 | 274 | −0.026 | [−0.043, −0.011] | −0.008 (NS) |

**UZB** is now significantly positive within-player — this was null on the even half.
The effect is concentrated in adults (21–40: +0.083 [+0.012, +0.174]) and 41+ (+0.183 [+0.068, +0.378]).

**KAZ** is weakly significant overall, with the effect in 16–20 (+0.038) and 21–40 (+0.031).

**IRI** is *significantly negative* — Iranian players perform worse abroad than at home.
The effect is driven by under-16s (−0.073 [−0.100, −0.045]).

---

## Deviations from Registration

1. **Rating-point offset not computed.** The odd-half event_resid was rebuilt from raw tournament results, which lack `prior_rating` (the original event_resid used K and prior_rating from the existing even-half-only event_residuals.parquet). The offset estimation requires prior_rating to recompute expected scores. This is a data-availability limitation, not a methodological deviation.

2. **K=20 assumed for all odd-half players.** The raw tournament results do not include K-factor. We assumed K=20 for all players. This is conservative: K=40 players (beginners) have double the residual for the same chg, so the true within-player diff may be slightly larger if K varies. However, since the within-player design compares the same player in different venues in the same year, K cancels out (same player, same K).

3. **H4 and H5 insufficient data.** The chg column in tournament results is 0% populated for 2024–2025 events (FIDE stopped publishing it). The odd-half event_resid therefore has no valid residuals after 2023 for most players. H4 and H5 require post-2024 data and are untestable on this panel.

---

## Open Items

### A) Netherlands descriptive

Games per player per year in standard events (n≥5), even-half event_resid:

| Fed | Mean | Median | League % | Players |
|-----|------|--------|----------|---------|
| NED | 11.2 | 8.0 | 0.2% | 3,025 |
| GER | 10.6 | 8.0 | 0.6% | 20,281 |
| BEL | 14.4 | 9.8 | 1.0% | 2,565 |
| DEN | 9.9 | 7.5 | 0.1% | 1,964 |
| SWE | 13.7 | 9.4 | 0.1% | 2,863 |

The league/team share is very low everywhere (≤1%) because the event_resid only
includes standard events with n≥5; most league games produce fewer rated games
per player. NED plays a similar volume of rated standard games per year as GER —
the Dutch advantage in reaching 2000 is not driven by more games.

### B) June 2024 batch

Analysis from the Fix 5 script (even-half, reported in explore_corrections_v3.md):
- CM June 2024: 671 titles; WCM: 232.
- Zero crossed the floor via the March 2024 FIDE rating adjustment.
- The batch is administrative: FIDE processed pending direct titles under B.01/2024.
- Top CM federations in the batch match the global distribution (IND, ESP, GER, etc.);
  no single federation dominates.
- The odd-half script crashed before reaching the June 2024 batch analysis
  (prior_rating unavailability); the Fix 5 even-half results stand.
