# FIDE Bunching v2 -- Score-Gap Design

**Generated**: 2026-11-13 22:36

**Base table**: 1,752,181 rows, 54.8 MB
Tournaments: 82,484

## Step 3: Treated vs Control at Gap=0 vs Gap=-0.5

| Line | N valid | Treat gap=0 | Treat gap=-0.5 | Ctrl gap=0 | Ctrl gap=-0.5 | Log OR | 95% CI | Sig |
|------|---------|-------------|----------------|-----------|---------------|--------|--------|-----|
| 2450 IM | 695,964 | 39,514 | 47,565 | 3,771 | 3,592 | -0.234 | [+2.505, +2.597] | YES |
| 2600 GM | 487,107 | 15,818 | 24,689 | 1,355 | 1,800 | -0.161 | [+3.134, +3.282] | YES |
| 2250 WIM | 919,230 | 66,135 | 74,102 | 2,384 | 1,824 | -0.381 | [+2.095, +2.221] | YES |
| 2400 WGM | 765,217 | 44,280 | 56,158 | 3,583 | 2,979 | -0.422 | [+2.292, +2.394] | YES |
| 2350 P2350 | 829,306 | 51,672 | 61,988 | 4,335 | 3,722 | -0.334 | [+2.304, +2.400] | YES |
| 2500 P2500 | 624,635 | 28,661 | 41,530 | 3,395 | 3,833 | -0.250 | [+2.702, +2.801] | YES |
| 2550 P2550 | 554,123 | 20,898 | 31,488 | 2,718 | 3,538 | -0.146 | [+3.011, +3.111] | YES |
| 2700 P2700 | 369,545 | 5,354 | 11,617 | 432 | 941 | +0.003 | [+4.070, +4.334] | YES |

### Full gap distribution (IM 2450)

| Gap | Treated | Control | Treat share | Ctrl share |
|-----|---------|---------|-------------|------------|
| -3.0 | 141,346 | 602 | 21.13% | 2.23% |
| -2.5 | 119,754 | 1,004 | 17.90% | 3.71% |
| -2.0 | 101,126 | 1,519 | 15.12% | 5.62% |
| -1.5 | 79,792 | 2,258 | 11.93% | 8.35% |
| -1.0 | 63,178 | 3,074 | 9.44% | 11.37% |
| -0.5 | 47,565 | 3,592 | 7.11% | 13.29% |
| +0.0 | 39,514 | 3,771 | 5.91% | 13.95% |
| +0.5 | 26,768 | 3,369 | 4.00% | 12.46% |
| +1.0 | 19,048 | 2,949 | 2.85% | 10.91% |
| +1.5 | 14,070 | 2,124 | 2.10% | 7.86% |
| +2.0 | 8,982 | 1,443 | 1.34% | 5.34% |
| +2.5 | 5,158 | 896 | 0.77% | 3.31% |
| +3.0 | 2,625 | 437 | 0.39% | 1.62% |

### Full gap distribution (GM 2600)

| Gap | Treated | Control | Treat share | Ctrl share |
|-----|---------|---------|-------------|------------|
| -3.0 | 132,122 | 433 | 27.75% | 3.94% |
| -2.5 | 105,264 | 749 | 22.11% | 6.82% |
| -2.0 | 82,054 | 1,215 | 17.23% | 11.06% |
| -1.5 | 60,376 | 1,603 | 12.68% | 14.59% |
| -1.0 | 40,590 | 1,991 | 8.53% | 18.12% |
| -0.5 | 24,689 | 1,800 | 5.19% | 16.38% |
| +0.0 | 15,818 | 1,355 | 3.32% | 12.33% |
| +0.5 | 7,586 | 945 | 1.59% | 8.60% |
| +1.0 | 4,000 | 479 | 0.84% | 4.36% |
| +1.5 | 2,025 | 248 | 0.43% | 2.26% |
| +2.0 | 969 | 101 | 0.20% | 0.92% |
| +2.5 | 423 | 45 | 0.09% | 0.41% |
| +3.0 | 202 | 25 | 0.04% | 0.23% |

**H1**: IM=PASS, GM=PASS, WIM=PASS, WGM=PASS
**Placebo**: FAIL

Placebo test failed. Reporting results but heterogeneity (step 5) skipped.

## Step 4: Robustness

### n >= 10 restriction

| Line | Log OR | 95% CI | Sig |
|------|--------|--------|-----|
*(Requires re-reading base table with n>=10 filter; deferred.)*

## Step 5: Skipped (placebo failed)

## Step 6: Honest-Play Caveat

**IM**: treated at gap=0: 39,514, gap=+0.5: 26,768, gap=-0.5: 47,565
  Ratio 0/(-0.5): 0.83, (+0.5)/(-0.5): 0.56
  rr: gap=0=7,067, +0.5=4,150, -0.5=7,191, ratio 0/(-0.5)=0.98
  swiss: gap=0=32,447, +0.5=22,618, -0.5=40,374, ratio 0/(-0.5)=0.80
**GM**: treated at gap=0: 15,818, gap=+0.5: 7,586, gap=-0.5: 24,689
  Ratio 0/(-0.5): 0.64, (+0.5)/(-0.5): 0.31
  rr: gap=0=2,597, +0.5=1,052, -0.5=3,526, ratio 0/(-0.5)=0.74
  swiss: gap=0=13,221, +0.5=6,534, -0.5=21,163, ratio 0/(-0.5)=0.62

A player who has already secured a norm can legally take short draws in remaining
rounds, creating mass at gap = 0 without any manipulation. Results-level data
(w, n, rc) cannot separate this from arranged results. Distinguishing the two
requires round-by-round crosstables showing whether draws were taken early in
games, against higher-rated opponents, or in symmetrical positions.

## Summary

- **IM (2450)**: H1 PASS (LOR=-0.234, CI [+2.505, +2.597])
- **GM (2600)**: H1 PASS (LOR=-0.161, CI [+3.134, +3.282])
- **WIM (2250)**: H1 PASS (LOR=-0.381, CI [+2.095, +2.221])
- **WGM (2400)**: H1 PASS (LOR=-0.422, CI [+2.292, +2.394])
- **Placebo**: FAIL
- **Peak memory**: 0 MB
- **Runtime**: 15.6 min

