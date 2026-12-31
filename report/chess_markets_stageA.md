# Chess Prediction Markets — Stage A Report

**Generated**: 2026-11-12 11:04

## Step 11: Polymarket Titled Tuesday Verification

### Slug fetch results

| Slug | Found | Markets |
|------|-------|---------|
| titled-tuesday-2026-10-13-winner | Yes | 75 |
| titled-tuesday-2026-10-20-top8 | Yes | 66 |
| titled-tuesday-2026-09-15-winner | Yes | 75 |
| titled-tuesday-2026-11-10-winner | Yes | 75 |

### PM TT Summary

- Total TT events: 60
- Total child markets: 4095
- Date range: 2026-08 to 2026-11
- Events per month: {'2026-08': 16, '2026-09': 20, '2026-10': 16, '2026-11': 8}

## Step 12: Kalshi Trades Re-pull

Kalshi markets: 3,476
  KXTITLEDTUESDAY: 869
  KXTITLEDTUESTOP: 2607
Kalshi trades: 9,890
  Valid prices (0,1): 9,890
  Invalid prices: 0

### Trades and volume per month

| Month | Trades | Volume |
|-------|--------|--------|
| 2026-09 | 3,173 | $81,704 |
| 2026-10 | 4,239 | $130,352 |
| 2026-11 | 2,478 | $48,494 |

## Step 13: Cross-venue Match

PM TT event dates: 15
Kalshi TT event dates: 11
Matched dates: 0

### Match results

- Matched: 0
- Unmatched (Kalshi only): 0
- PM markets on matched dates: 0

## Step 14: Descriptive Analysis

### Coverage

| Venue | Total markets | Resolved | Resolved event dates |
|-------|---------------|----------|---------------------|
| Polymarket | 4095 | 0 | 0 |
| Kalshi | 3476 | 3072 | 10 |

### Calibration: last pre-event price vs outcome

**Kalshi** (last trade price vs outcome)

| Price bin | N | Realized freq | Calibration gap |
|-----------|---|---------------|-----------------|
| [0.0, 0.1) | 538 | 0.045 | +0.006 |
| [0.1, 0.2) | 212 | 0.137 | -0.005 |
| [0.2, 0.3) | 72 | 0.236 | -0.002 |
| [0.3, 0.4) | 16 | 0.500 | +0.176 |
| [0.4, 0.5) | 7 | 0.571 | +0.134 |
| [0.5, 0.6) | 9 | 0.444 | -0.074 |
| [0.6, 0.7) | 47 | 0.787 | +0.097 |
| [0.7, 0.8) | 15 | 0.867 | +0.087 |
| [0.8, 0.9) | 13 | 0.846 | +0.001 |
| [0.9, 1.0) | 8 | 1.000 | +0.030 |

PM calibration: insufficient data (no resolved markets with last_price).

### GATE: ≥ 40 resolved TT events with trade data

PM resolved event dates: 0
Kalshi resolved event dates: 10
Total: 10
**FAIL**

### Maker Concentration (Polymarket)

| Maker hash | Markets | Trades | Volume |
|-----------|---------|--------|--------|
| 86fd216a491c... | 212 | 2,248 | $333,092 |
| c0284e240bcf... | 88 | 375 | $153,598 |
| df936c0b326a... | 3 | 29 | $132,929 |
| 9cb1c446e29a... | 102 | 2,627 | $128,561 |
| f6e9b22d2d85... | 1 | 10 | $100,402 |
| ff89dfe18b92... | 3 | 28 | $97,617 |
| 24b413450b29... | 1 | 1 | $76,216 |
| 76498ce232ac... | 50 | 208 | $70,996 |
| 3ae148f71626... | 25 | 319 | $67,509 |
| d4cd54c68355... | 1 | 784 | $65,206 |

Maker HHI: mean=0.340, median=0.274
(HHI=1 means single maker; lower = more competitive)

### Liquidity Rewards Variation

PM TT markets with reward config: 3696
PM TT markets without reward config: 126
Reward-configured share: 97%
Reward rates DO vary across TT markets — rewards-identification paper may be feasible.

