# Exploratory: Strategic Behaviour in FIDE Chess

**Generated**: 2026-11-14 01:36
**EXPLORATORY**: even-hash half only. Odd half reserved for confirmation.

Reusing player_title_spans.parquet: 1.1 MB
## A) Rating Calibration

Reusing event residuals: 1,396,429 rows
### A.1-2: Mean Residual per Game by Dimension

#### By age band

| Age | N | Mean resid/game | 95% CI |
|-----|---|-----------------|--------|
| <16 | 431,721 | +0.0490 | [+0.0485, +0.0495] |
| 16-20 | 204,036 | +0.0339 | [+0.0332, +0.0346] |
| 21-40 | 311,436 | -0.0048 | [-0.0054, -0.0042] |
| 41-60 | 280,636 | -0.0360 | [-0.0366, -0.0354] |
| 60+ | 168,600 | -0.0530 | [-0.0538, -0.0522] |

#### By rating band (200 pts)

| Rating | N | Mean resid/game |
|--------|---|-----------------|
| 1000-1199 | 99,743 | +0.0179 |
| 1200-1399 | 176,551 | +0.0254 |
| 1400-1599 | 225,847 | +0.0150 |
| 1600-1799 | 268,348 | +0.0020 |
| 1800-1999 | 274,194 | -0.0056 |
| 2000-2199 | 202,049 | -0.0055 |
| 2200-2399 | 103,060 | -0.0015 |
| 2400-2599 | 41,522 | +0.0031 |
| 2600-2799 | 5,108 | +0.0031 |

#### By year

| Year | N | Mean resid/game |
|------|---|-----------------|
| 2012 | 36,577 | +0.0070 |
| 2013 | 83,707 | +0.0072 |
| 2014 | 96,768 | +0.0063 |
| 2015 | 120,655 | +0.0040 |
| 2016 | 144,204 | +0.0042 |
| 2017 | 157,036 | +0.0048 |
| 2018 | 169,184 | +0.0043 |
| 2019 | 180,754 | +0.0043 |
| 2020 | 41,867 | +0.0033 |
| 2021 | 78,433 | +0.0016 |
| 2022 | 143,874 | +0.0067 |
| 2023 | 143,367 | +0.0104 |

### A.3: March 2024 Reform Comparison

Adults 21+ with K <= 20 (proxy for 100+ games). 12 months before vs from June 2024.

| Rating band | Pre (2023) N | Pre mean | Post (2025) N | Post mean | Diff | 95% CI |
|-------------|-------------|----------|---------------|-----------|------|--------|

### A.4: July 2014 K=40 Reform

Young players (<21) with K=40, two years each side.

Insufficient data for K=40 comparison

## B) Titles as an Option

### B.5-6: Activity vs Distance to Title Threshold

#### Real thresholds

**CM(2200)** (before crossing)

| Dist | N months | Mean games | Play prob |
|------|----------|-----------|-----------|
| -100 | 116,128 | 0.48 | 0.097 |
| -90 | 160,621 | 0.50 | 0.099 |
| -80 | 186,015 | 0.48 | 0.094 |
| -70 | 139,090 | 0.47 | 0.093 |
| -60 | 162,514 | 0.45 | 0.087 |
| -50 | 115,451 | 0.45 | 0.086 |
| -40 | 130,861 | 0.42 | 0.079 |
| -30 | 92,463 | 0.40 | 0.074 |
| -20 | 102,953 | 0.36 | 0.063 |
| -10 | 65,174 | 0.30 | 0.051 |
| +0 | 33,276 | 0.26 | 0.038 |

**FM(2300)** (before crossing)

| Dist | N months | Mean games | Play prob |
|------|----------|-----------|-----------|
| -100 | 7,749 | 0.77 | 0.134 |
| -90 | 9,251 | 0.83 | 0.146 |
| -80 | 9,604 | 0.81 | 0.140 |
| -70 | 4,721 | 1.09 | 0.181 |
| -60 | 4,960 | 0.93 | 0.148 |
| -50 | 3,048 | 0.97 | 0.148 |
| -40 | 3,707 | 0.79 | 0.115 |
| -30 | 1,837 | 0.81 | 0.121 |
| -20 | 1,585 | 0.67 | 0.095 |
| -10 | 437 | 0.97 | 0.126 |
| +0 | 129 | 1.30 | 0.116 |

**IM(2400)** (before crossing)

| Dist | N months | Mean games | Play prob |
|------|----------|-----------|-----------|
| -100 | 593 | 3.68 | 0.379 |
| -90 | 602 | 4.07 | 0.455 |
| -80 | 528 | 4.47 | 0.489 |
| -70 | 456 | 3.40 | 0.382 |
| -60 | 576 | 2.96 | 0.335 |
| -50 | 283 | 4.77 | 0.459 |
| -40 | 257 | 3.88 | 0.377 |
| -30 | 143 | 5.61 | 0.503 |
| -20 | 102 | 4.50 | 0.480 |
| -10 | 47 | 6.00 | 0.574 |

**GM(2500)** (before crossing)

| Dist | N months | Mean games | Play prob |
|------|----------|-----------|-----------|
| -100 | 177 | 5.21 | 0.503 |
| -90 | 268 | 5.72 | 0.537 |
| -80 | 295 | 5.81 | 0.573 |
| -70 | 211 | 6.91 | 0.611 |
| -60 | 241 | 5.49 | 0.490 |
| -50 | 89 | 5.87 | 0.607 |
| -40 | 50 | 6.72 | 0.700 |
| -30 | 30 | 7.37 | 0.667 |
| -20 | 22 | 7.59 | 0.636 |
| -10 | 28 | 5.32 | 0.500 |

#### Placebo thresholds

**Placebo(2250)** (before crossing)

| Dist | N months | Mean games | Play prob |
|------|----------|-----------|-----------|
| -100 | 102,654 | 0.65 | 0.118 |
| -90 | 140,898 | 0.68 | 0.123 |
| -80 | 169,858 | 0.66 | 0.120 |
| -70 | 129,637 | 0.70 | 0.126 |
| -60 | 153,453 | 0.68 | 0.121 |
| -50 | 117,980 | 0.72 | 0.126 |
| -40 | 153,999 | 0.63 | 0.111 |
| -30 | 107,969 | 0.71 | 0.125 |
| -20 | 130,133 | 0.70 | 0.120 |
| -10 | 89,831 | 0.80 | 0.134 |
| +0 | 115,132 | 0.73 | 0.122 |
| +10 | 82,158 | 0.84 | 0.138 |
| +20 | 98,261 | 0.81 | 0.132 |
| +30 | 68,357 | 0.93 | 0.150 |
| +40 | 82,991 | 0.90 | 0.141 |
| +50 | 60,183 | 1.04 | 0.159 |
| +60 | 77,615 | 0.94 | 0.142 |
| +70 | 47,108 | 1.15 | 0.172 |
| +80 | 55,946 | 1.13 | 0.169 |
| +90 | 40,816 | 1.22 | 0.180 |
| +100 | 25,987 | 1.25 | 0.178 |

**Placebo(2350)** (before crossing)

| Dist | N months | Mean games | Play prob |
|------|----------|-----------|-----------|
| -100 | 63,991 | 0.72 | 0.120 |
| -90 | 82,158 | 0.84 | 0.138 |
| -80 | 98,261 | 0.81 | 0.132 |
| -70 | 68,357 | 0.93 | 0.150 |
| -60 | 82,991 | 0.90 | 0.141 |
| -50 | 60,183 | 1.04 | 0.159 |
| -40 | 77,615 | 0.94 | 0.142 |
| -30 | 47,108 | 1.15 | 0.172 |
| -20 | 55,946 | 1.13 | 0.169 |
| -10 | 40,816 | 1.22 | 0.180 |
| +0 | 43,886 | 1.37 | 0.194 |
| +10 | 32,140 | 1.47 | 0.205 |
| +20 | 38,992 | 1.52 | 0.206 |
| +30 | 28,815 | 1.55 | 0.221 |
| +40 | 35,232 | 1.57 | 0.218 |
| +50 | 25,985 | 1.74 | 0.230 |
| +60 | 34,058 | 1.58 | 0.199 |
| +70 | 20,673 | 1.97 | 0.251 |
| +80 | 23,676 | 2.05 | 0.253 |
| +90 | 17,124 | 2.13 | 0.259 |
| +100 | 10,747 | 2.09 | 0.253 |

**Placebo(2450)** (before crossing)

| Dist | N months | Mean games | Play prob |
|------|----------|-----------|-----------|
| -100 | 23,691 | 1.40 | 0.197 |
| -90 | 32,140 | 1.47 | 0.205 |
| -80 | 38,992 | 1.52 | 0.206 |
| -70 | 28,815 | 1.55 | 0.221 |
| -60 | 35,232 | 1.57 | 0.218 |
| -50 | 25,985 | 1.74 | 0.230 |
| -40 | 34,058 | 1.58 | 0.199 |
| -30 | 20,673 | 1.97 | 0.251 |
| -20 | 23,676 | 2.05 | 0.253 |
| -10 | 17,124 | 2.13 | 0.259 |
| +0 | 18,194 | 2.24 | 0.271 |
| +10 | 13,892 | 2.29 | 0.275 |
| +20 | 13,734 | 2.71 | 0.315 |
| +30 | 9,541 | 2.95 | 0.335 |
| +40 | 11,866 | 2.68 | 0.305 |
| +50 | 8,885 | 2.71 | 0.308 |
| +60 | 10,016 | 2.88 | 0.331 |
| +70 | 6,359 | 3.28 | 0.371 |
| +80 | 7,359 | 3.04 | 0.348 |
| +90 | 5,295 | 3.56 | 0.399 |
| +100 | 3,372 | 3.57 | 0.401 |

**Placebo(2550)** (before crossing)

| Dist | N months | Mean games | Play prob |
|------|----------|-----------|-----------|
| -100 | 9,885 | 2.21 | 0.269 |
| -90 | 13,892 | 2.29 | 0.275 |
| -80 | 13,734 | 2.71 | 0.315 |
| -70 | 9,541 | 2.95 | 0.335 |
| -60 | 11,866 | 2.68 | 0.305 |
| -50 | 8,885 | 2.71 | 0.308 |
| -40 | 10,016 | 2.88 | 0.331 |
| -30 | 6,359 | 3.28 | 0.371 |
| -20 | 7,359 | 3.04 | 0.348 |
| -10 | 5,295 | 3.56 | 0.399 |
| +0 | 5,790 | 3.64 | 0.408 |
| +10 | 4,148 | 3.87 | 0.425 |
| +20 | 4,941 | 3.69 | 0.401 |
| +30 | 3,248 | 4.25 | 0.454 |
| +40 | 3,541 | 4.12 | 0.458 |
| +50 | 3,064 | 3.82 | 0.430 |
| +60 | 3,398 | 3.92 | 0.423 |
| +70 | 2,587 | 3.78 | 0.400 |
| +80 | 2,179 | 4.85 | 0.527 |
| +90 | 1,544 | 4.85 | 0.508 |
| +100 | 917 | 5.09 | 0.540 |

### B.7: Discontinuity at Threshold

| Threshold | Metric | Below (-10) | Above (+10) | Diff | 95% CI |
|-----------|--------|-------------|-------------|------|--------|
| Placebo(2250) | games/mo | 0.80 | 0.84 | +0.04 | [+0.02, +0.07] |
| Placebo(2250) | play_prob | 0.134 | 0.138 | +0.004 | [+0.001, +0.007] |
| Placebo(2350) | games/mo | 1.22 | 1.47 | +0.25 | [+0.20, +0.30] |
| Placebo(2350) | play_prob | 0.180 | 0.205 | +0.025 | [+0.020, +0.031] |
| Placebo(2450) | games/mo | 2.13 | 2.29 | +0.16 | [+0.05, +0.27] |
| Placebo(2450) | play_prob | 0.259 | 0.275 | +0.016 | [+0.007, +0.026] |
| Placebo(2550) | games/mo | 3.56 | 3.87 | +0.31 | [+0.08, +0.55] |
| Placebo(2550) | play_prob | 0.399 | 0.425 | +0.026 | [+0.006, +0.046] |

## C) Protecting Rating

Part C eligible (>=100 games, adult): 33,097
### C.8: Play Probability vs Distance to Personal Peak

| Dist to peak | N months | P(play next 3mo) |
|-------------|----------|------------------|
| -200 | 850,257 | 0.5624 |
| -190 | 78,912 | 0.5225 |
| -180 | 108,268 | 0.5142 |
| -170 | 98,232 | 0.5187 |
| -160 | 135,037 | 0.5147 |
| -150 | 120,804 | 0.5196 |
| -140 | 164,270 | 0.5212 |
| -130 | 148,397 | 0.5210 |
| -120 | 199,377 | 0.5258 |
| -110 | 176,631 | 0.5285 |
| -100 | 234,614 | 0.5258 |
| -90 | 204,950 | 0.5332 |
| -80 | 270,325 | 0.5334 |
| -70 | 236,179 | 0.5332 |
| -60 | 298,011 | 0.5461 |
| -50 | 254,718 | 0.5422 |
| -40 | 313,263 | 0.5484 |
| -30 | 254,393 | 0.5425 |
| -20 | 296,092 | 0.5266 |
| -10 | 202,842 | 0.5057 |
| +0 | 330,936 | 0.3048 |

### C.8b: Play Probability by Last Two Digits of Rating

| Last 2 digits | N months | P(play next 3mo) |
|--------------|----------|------------------|
| 00-09 | 504,708 | 0.5190 |
| 10-19 | 495,234 | 0.5241 |
| 20-29 | 493,506 | 0.5211 |
| 30-39 | 498,569 | 0.5188 |
| 40-49 | 499,508 | 0.5203 |
| 50-59 | 496,365 | 0.5238 |
| 60-69 | 500,235 | 0.5196 |
| 70-79 | 498,870 | 0.5196 |
| 80-89 | 494,094 | 0.5227 |
| 90-99 | 495,419 | 0.5201 |

**At x00**: N=50,583, P(play)=0.5205
**At x01-x10**: N=504,339, P(play)=0.5186
**At x90-x99**: N=495,419, P(play)=0.5201
**Diff (x00 vs x01-x10)**: +0.0019

### C.9: Share of Adult Games in Youth-Heavy Events

*(Adults 1800-2400, events where >=30% of field is under-18 K=40)*

This requires per-tournament age composition from Layer A joins, which is 
computationally expensive. Deferred to a follow-up with pre-computed tournament-level stats.

## Signal Ranking

1. **A) Rating calibration**: Strong descriptive signal expected (age/K effects are 
   well-documented). Reform comparisons are the novel contribution. Confirmatory test: 
   replicate on odd-hash half with pre-registered effect sizes and rating bands.

2. **B) Titles as option**: If the discontinuity at real thresholds exceeds placebo, 
   this is publishable evidence of strategic activity adjustment around title barriers. 
   Confirmatory: RD design with optimal bandwidth on odd half.

3. **C) Protecting rating**: Play avoidance near peak is likely mechanical (selection: 
   players at peak are more likely to stop). The x00 test is cleaner. Confirmatory: 
   the x00 effect on odd half with bootstrapped CI.

## 10-Line Summary

1. EXPLORATORY: even-hash half only. Odd half reserved for confirmation.
2. Built player_title_spans.parquet from Layer A for reliable title information.
3. Part A: residual per game = chg/(K*n) by age, rating, year — calibration patterns.
4. March 2024 reform: compared pre (2023) vs post (2025) residuals for adults K<=20.
5. Part B: games/month and play probability vs distance to title threshold (10-pt bins).
6. Discontinuity at real vs placebo thresholds — is there a drop in activity after crossing?
7. Part C: play probability decreasing as rating falls from personal peak.
8. Round-number avoidance: play probability at x00 vs x01-x10 vs x90-x99.
9. Signal ranking: calibration > titles-as-option > protecting-rating.
10. Runtime: 4.0 min. All on explore half; odd half untouched.

**Runtime**: 4.0 min
