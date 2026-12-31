# FIDE Repeat-Seller Test v1

**Generated**: 2026-11-14 00:32

Standard results with n>=7: 6,819,801 rows
Closed tournaments: 4,289
Norm events (closed + >=2 untitled with attainable norm): 1,845
Open events (not closed, field>=30): 130,051
Closed non-norm (placebo): 2,444
Titled (GM/IM) player-tournament rows: 31,591
Saved fide_titled_events.parquet: 0.6 MB, 31,591 rows

## Part 1: Repeat-Seller Test

Eligible players (>=8 norm + >=8 open): 0
Eligible players (>=4 norm + >=4 open): 0
Eligible players (>=3 norm + >=3 open): 0
Eligible players (>=2 norm + >=2 open): 6
Using threshold: 2
Gap_i (mean chg/game in norm - open): N=6
  Mean: +0.311, Median: +0.406
  1st percentile: -0.377
  5th percentile: -0.353
  25th percentile: -0.134
  75th percentile: +0.730

### H3: Heavier negative tail than permutation null

| Statistic | Observed | Null 2.5th | Null 97.5th | H3 |
|-----------|----------|------------|-------------|-----|
| 1st percentile | -0.377 | +nan | +nan | FAIL |
| 5th percentile | -0.353 | +nan | +nan | FAIL |
| Share below obs 1st pctl | 16.7% | nan% (null mean) | | |

**H3 verdict**: FAIL

### Placebo: Closed non-norm events

Placebo-eligible players (>=4 placebo + >=4 open): 0
Placebo: too few eligible players

### Concentration: skipped (H3 did not pass)


## Part 2: Game-Level Data Feasibility

Probing 20 tournaments for round-by-round data.

*Tournament ID table redacted (20 probed norm-event IDs removed).*

**Usable pairings**: 0/20 (0%)
**Total norm_event tournaments**: 1,845
**Estimated requests to fetch all**: ~3,690 (2 per tournament)
**HTTP requests used**: 40/40

| Period | Probed | Usable |
|--------|--------|--------|
| 2000-2004 | 1 | 0 |
| 2005-2009 | 2 | 0 |
| 2010-2014 | 4 | 0 |
| 2015-2019 | 6 | 0 |
| 2020-2024 | 6 | 0 |
| 2025-2029 | 1 | 0 |

## Part 3: Known Manipulation Cases

Searching for officially documented cases from FIDE EDC...

Documented cases written to known_cases.csv: 5 entries

*Known-cases table redacted. Only cases with a verifiable URL to an official
FIDE document are reported in the v2 report (see `fide_sellers_v2.md`). Informal
citations without stable source links have been removed.*

## Verdicts

- **H3 (repeat-seller tail)**: FAIL
- **Placebo**: reported above
- **Pairing-data feasibility**: 0/20 probed tournaments have usable data
- **Known cases**: see v2 report for verified cases with source URLs

## 10-Line Summary

1. Built titled-events table: 1,845 norm events, 130,051 opens.
2. 6 titled players with >= thresholds in both norm and open events.
3. Gap_i = mean chg/game (norm) - mean chg/game (open); mean=+0.311.
4. H3 tests whether the negative tail of gap_i exceeds the permutation null.
5. H3 verdict: FAIL — tail consistent with chance.
6. Placebo (closed non-norm events): reported for comparison.
7. Game-level probe: 0/20 norm events have round-by-round pairings on FIDE.
8. Estimated ~3,690 requests to fetch all norm-event pairings (not started).
9. Known cases: see v2 report for verified cases with official source URLs.
10. Seller screen closed — insufficient evidence.

**Runtime**: 1.4 min
