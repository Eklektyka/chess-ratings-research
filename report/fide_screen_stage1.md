# FIDE Integrity Screen — Stage 1 (Permutation Null)

**Generated**: 2026-11-08 20:20
**Data**: `core/fide_player_month_deltas/` type=std, 2012–2026
**Null model**: 99.5th percentile within (age_band × K × 100-pt rating band × year) strata

## Before/After Flag Counts

| | Fixed cutoffs (v1) | Stratum 99.5th pct (v2) |
|---|---|---|
| Total flags | 120,944 | 22,888 |

## Flag Summary

| Flag | Description | Count |
|------|-------------|-------|
| a | Gain rate > stratum 99.5th pct, ≥5 games | 14,853 |
| b | 12mo gain > stratum 99.5th pct + ≥50% collapse | 452 |
| c | First-list distance to threshold < stratum 0.5th pct, ≤40 games | 7,126 |
| d | K=40 30-game gain > stratum 99.5th pct | 457 |
| **Total** | | **22,888** |
| Unique flagged player-lists | | 22,758 |

## Gate

| Check | Value | Threshold | Result |
|-------|-------|-----------|--------|
| Flagged player-lists | 22,758 | < 2,000 | FAIL |
| Priority tournament IDs | 123,264 | < 1,000 | FAIL |
| **Overall** | | | **FAIL** |

## Top 30 Anomalous Federation-Years

| # | Fed | Year | Actual | Expected | Z | N players |
|---|-----|------|--------|----------|---|----------|
| 1 | IND | 2013 | 85 | 1.5 | 69.36 | 129,713 |
| 2 | ESP | 2013 | 93 | 2.6 | 56.03 | 166,422 |
| 3 | ITA | 2013 | 42 | 0.8 | 45.58 | 65,089 |
| 4 | FRA | 2013 | 68 | 2.1 | 45.19 | 142,648 |
| 5 | GER | 2013 | 100 | 5.7 | 39.55 | 203,735 |
| 6 | DEN | 2013 | 28 | 0.7 | 32.91 | 23,724 |
| 7 | RUS | 2013 | 113 | 12.8 | 27.97 | 194,134 |
| 8 | BRA | 2013 | 18 | 0.6 | 22.28 | 27,707 |
| 9 | CZE | 2013 | 23 | 1.4 | 18.52 | 56,122 |
| 10 | NED | 2013 | 24 | 1.6 | 17.69 | 29,464 |
| 11 | AUT | 2013 | 15 | 0.7 | 17.01 | 26,566 |
| 12 | POL | 2013 | 24 | 2.2 | 14.87 | 74,470 |
| 13 | UKR | 2013 | 32 | 3.7 | 14.80 | 31,658 |
| 14 | SWE | 2013 | 14 | 0.9 | 14.15 | 15,707 |
| 15 | ENG | 2013 | 15 | 1.2 | 12.85 | 22,573 |
| 16 | MYA | 2019 | 21 | 2.3 | 12.25 | 8,627 |
| 17 | CRO | 2013 | 13 | 1.1 | 11.52 | 24,763 |
| 18 | ARG | 2013 | 13 | 1.1 | 11.18 | 23,624 |
| 19 | ZAM | 2017 | 12 | 1.0 | 10.98 | 3,150 |
| 20 | SRB | 2013 | 18 | 2.1 | 10.85 | 39,981 |
| 21 | MYA | 2017 | 15 | 1.5 | 10.81 | 4,426 |
| 22 | EGY | 2014 | 18 | 2.2 | 10.70 | 9,373 |
| 23 | ROU | 2013 | 12 | 1.1 | 10.55 | 26,619 |
| 24 | HUN | 2013 | 16 | 1.9 | 10.32 | 55,411 |
| 25 | USA | 2013 | 19 | 3.0 | 9.25 | 37,763 |
| 26 | MYA | 2018 | 14 | 1.8 | 9.09 | 6,434 |
| 27 | ZAM | 2021 | 10 | 1.1 | 8.55 | 8,708 |
| 28 | CAN | 2013 | 7 | 0.6 | 8.51 | 8,768 |
| 29 | DEN | 2014 | 26 | 5.7 | 8.46 | 26,411 |
| 30 | INA | 2014 | 12 | 1.7 | 8.03 | 3,217 |

## Floor-Change Periods

| Fed | Year | Actual | Expected | Z | N |
|-----|------|--------|----------|---|---|
| GER | 2012 | 244 | 8.5 | 80.63 | 65,229 |
| FRA | 2012 | 127 | 2.5 | 79.39 | 44,205 |
| ESP | 2012 | 144 | 3.3 | 77.90 | 52,253 |
| IND | 2012 | 121 | 3.1 | 66.80 | 36,729 |
| RUS | 2012 | 238 | 17.4 | 52.93 | 61,684 |
| ITA | 2012 | 64 | 1.5 | 50.94 | 20,329 |
| CZE | 2012 | 65 | 1.7 | 48.57 | 17,651 |
| GRE | 2012 | 37 | 0.6 | 46.68 | 10,450 |
| POL | 2012 | 69 | 2.5 | 42.30 | 23,432 |
| SUI | 2012 | 33 | 0.7 | 39.70 | 6,245 |

## Gate FAIL — Top Strata Driving Flags

Priority queue NOT updated. Top strata:

| Age | K | Rating band | Year | Flags |
|-----|---|-------------|------|-------|
| <16 | 40 | 1400 | 2026 | 199 |
| <16 | 40 | 1500 | 2026 | 198 |
| <16 | 40 | 1500 | 2025 | 184 |
| <16 | 40 | 1400 | 2025 | 176 |
| <16 | 40 | 1500 | 2024 | 159 |
| <16 | 40 | 1600 | 2025 | 147 |
| <16 | 40 | 1400 | 2024 | 145 |
| <16 | 40 | 1600 | 2026 | 139 |
| <16 | 40 | 1600 | 2024 | 104 |
| 40+ | 15 | 2000 | 2012 | 102 |

## What Stage 2 Will Test

1. Round-robin events with implausible result patterns
2. Opponent recycling across tournaments
3. Norm-critical defaults or quick draws
4. Rating performance vs. opponent pool strength mismatch
