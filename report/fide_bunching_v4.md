# FIDE Bunching v4 — Robustness & Donor Test

**Generated**: 2026-11-14 00:09

Built fide_bunching_base_v2.parquet: 58.1 MB
**Base**: 1,752,181 rows, 82,484 tournaments

## Step 1: Per-Line K by Format

| Line | L | Format | K | 95% CI | c(-1) | c(-0.5) | c(0) | c(+0.5) |
|------|---|--------|---|--------|-------|---------|------|---------|
| IM | 2450 | RR | +0.3554 | [+0.2998, +0.4080] | 9,114 | 7,227 | 7,106 | 4,256 |
| IM | 2450 | Swiss | +0.1071 | [+0.0826, +0.1307] | 54,107 | 40,410 | 32,507 | 22,733 |
| GM | 2600 | RR | +0.3931 | [+0.3079, +0.4761] | 5,856 | 3,529 | 2,617 | 1,088 |
| GM | 2600 | Swiss | +0.1293 | [+0.0944, +0.1644] | 34,737 | 21,172 | 13,240 | 6,560 |
| WIM | 2250 | RR | +0.0371 | [-0.0130, +0.0852] | 9,192 | 8,978 | 8,829 | 8,116 |
| WIM | 2250 | Swiss | +0.0298 | [+0.0120, +0.0476] | 76,044 | 65,999 | 58,657 | 50,296 |
| WGM | 2400 | RR | -0.1124 | [-0.1632, -0.0601] | 9,644 | 8,349 | 6,833 | 6,620 |
| WGM | 2400 | Swiss | -0.0206 | [-0.0416, +0.0021] | 61,012 | 47,960 | 37,675 | 30,817 |
| P2350 | 2350 | RR | +0.0315 | [-0.0185, +0.0795] | 9,872 | 8,534 | 7,551 | 6,421 |
| P2350 | 2350 | Swiss | +0.0294 | [+0.0098, +0.0486] | 66,015 | 53,696 | 44,551 | 35,551 |
| P2500 | 2500 | RR | -0.1779 | [-0.2378, -0.1170] | 8,032 | 7,257 | 4,475 | 2,688 |
| P2500 | 2500 | Swiss | +0.0092 | [-0.0162, +0.0353] | 47,318 | 34,308 | 24,248 | 16,400 |
| P2550 | 2550 | RR | -0.0584 | [-0.1275, +0.0130] | 7,887 | 4,741 | 2,978 | 2,197 |
| P2550 | 2550 | Swiss | +0.0350 | [+0.0054, +0.0643] | 40,691 | 26,767 | 17,953 | 11,447 |
| P2700 | 2700 | RR | +0.1241 | [-0.0072, +0.2576] | 3,544 | 1,747 | 946 | 439 |
| P2700 | 2700 | Swiss | +0.1650 | [+0.1075, +0.2237] | 21,372 | 9,872 | 4,407 | 1,367 |

## Step 2: Off-Line Placebo (Sawtooth Test)

K computed at different center gaps for real lines in round-robins.

| Line | Center gap | K | 95% CI |
|------|-----------|---|--------|
| IM | -1.0 | +0.0565 | [+0.0123, +0.1012] * |
| IM | -0.5 | -0.1650 | [-0.2146, -0.1158] * |
| IM | +0.0 | +0.3554 | [+0.3063, +0.4067] |
| IM | +0.5 | -0.3024 | [-0.3633, -0.2432] * |
| IM | +1.0 | -0.0421 | [-0.1158, +0.0387] |
| GM | -1.0 | -0.1148 | [-0.1685, -0.0580] * |
| GM | -0.5 | -0.1445 | [-0.2126, -0.0783] * |
| GM | +0.0 | +0.3931 | [+0.3066, +0.4786] |
| GM | +0.5 | -0.5375 | [-0.6569, -0.4204] * |
| GM | +1.0 | +0.2427 | [+0.0764, +0.4018] * |
| WIM | -1.0 | +0.0526 | [+0.0068, +0.0978] * |
| WIM | -0.5 | -0.0278 | [-0.0740, +0.0206] |
| WIM | +0.0 | +0.0371 | [-0.0106, +0.0832] |
| WIM | +0.5 | -0.0392 | [-0.0877, +0.0070] |
| WIM | +1.0 | +0.0201 | [-0.0287, +0.0713] |
| WGM | -1.0 | -0.0149 | [-0.0588, +0.0271] |
| WGM | -0.5 | +0.0113 | [-0.0365, +0.0591] |
| WGM | +0.0 | -0.1124 | [-0.1612, -0.0609] |
| WGM | +0.5 | +0.2448 | [+0.1893, +0.2990] * |
| WGM | +1.0 | -0.1452 | [-0.2011, -0.0883] * |

**WARNING**: K is significantly non-zero at off-line gaps — possible sawtooth artefact.

### K at gap=0 by w_req type and n parity (RR only)

| Line | Split | K | c(0) | c(-0.5) |
|------|-------|---|------|---------|
| IM | w_req=int | +0.4843 | 3,565 | 3,499 |
| IM | w_req=half | +0.2292 | 3,541 | 3,728 |
| IM | n=odd | +0.3542 | 6,304 | 6,397 |
| IM | n=even | +0.3654 | 802 | 830 |
| GM | w_req=int | +0.5122 | 1,448 | 1,971 |
| GM | w_req=half | +0.2531 | 1,169 | 1,558 |
| GM | n=odd | +0.4051 | 2,324 | 3,136 |
| GM | n=even | +0.2997 | 293 | 393 |
| WIM | w_req=int | +0.0824 | 4,697 | 4,719 |
| WIM | w_req=half | -0.0139 | 4,132 | 4,259 |
| WIM | n=odd | +0.0399 | 7,691 | 7,738 |
| WIM | n=even | +0.0270 | 1,138 | 1,240 |
| WGM | w_req=int | -0.0110 | 3,718 | 4,345 |
| WGM | w_req=half | -0.2266 | 3,115 | 4,004 |
| WGM | n=odd | -0.1193 | 6,010 | 7,355 |
| WGM | n=even | -0.0592 | 823 | 994 |

## Step 3: 2700 Placebo Diagnosis

**rc < 2650**: 359,627 performances, K = +0.1497 [+0.0963, +0.2043]
  c(0) = 5,353, c(-0.5) = 11,619
  At gap=0: 2.3% have w_req = n/2 (50% score), 60.5% have w_req integer
**rc >= 2650**: 0 performances, too few for K

## Step 4: Period x Round-Robin

Real-minus-placebo K for round-robins only, by period.

| Period | N (RR treated) | mean K(real) | mean K(placebo) | Diff | 95% CI |
|--------|----------------|-------------|-----------------|------|--------|
| Pre-Jul 2014 | 166,449 | +0.2040 | -0.0752 | +0.2791 | [+0.2038, +0.3556] |
| Jul 2014 - Feb 2024 | 132,312 | +0.1265 | -0.0089 | +0.1355 | [+0.0552, +0.2153] |
| Mar 2024+ | 31,703 | +0.1716 | +0.2117 | -0.0401 | [-0.2234, +0.1209] |

**Period decline (pre-2014 minus Mar 2024+)**: +0.3193, CI [+0.1435, +0.5141]
**Significant decline**: the RR bunching signal was stronger pre-2014.


## Step 5: Donor Test (H2)

For each RR tournament with a treated player at gap {-1,-0.5,0,+0.5}:
compare mean chg of titled players in 'made it' (gap 0/+0.5) vs 'missed' (gap -0.5/-1) events.

### Real (IM/GM)

| Line | Made-it events | Missed events | Mean chg (made) | Mean chg (missed) | Diff | 95% CI |
|------|---------------|---------------|-----------------|-------------------|------|--------|
| IM | 296 | 406 | +0.4 | +1.3 | -0.9 | [-2.0, +0.2] |
| GM | 102 | 186 | +0.3 | +0.5 | -0.2 | [-1.8, +1.3] |

### Placebo (P2350/P2550)

| Line | Made-it events | Missed events | Mean chg (made) | Mean chg (missed) | Diff | 95% CI |
|------|---------------|---------------|-----------------|-------------------|------|--------|
| P2350 | 270 | 591 | +0.6 | +2.4 | -1.8 | [-3.2, -0.3] |
| P2550 | 64 | 481 | +1.6 | +1.8 | -0.2 | [-2.1, +2.1] |

## Verdicts

- **Sawtooth (Step 2)**: FAIL — artefact detected
- **2700 explained (Step 3)**: see breakdown above
- **Period decline in RR (Step 4)**: see CI above
- **Donor test H2 (Step 5)**: see CIs above

## What Remains Untestable

Without round-by-round crosstables (individual game results within a tournament),
the following cannot be distinguished from manipulation using aggregate (w, n, rc) data:

1. **Honest-play draws**: A player who has already secured a norm in earlier rounds
   can legally agree to quick draws in remaining games, concentrating mass at gap = 0
   without any arranged result. This is indistinguishable from a player who needed
   exactly that score and received donated points.
2. **Draw timing**: Whether draws were taken in the opening (suspicious) or after
   genuine play (normal) cannot be assessed from w alone.
3. **Game-level donor identification**: Which specific opponent underperformed in
   which specific game, and whether the underperformance was one-sided (donor lost
   a won position) or mutual (both agreed to a quick draw).
4. **Effort withdrawal vs collusion**: A titled player having a bad tournament
   (low chg) in an event where an untitled player makes a norm could reflect
   reduced effort, bad form, or deliberate loss — these are observationally equivalent.
5. **Multi-round norm requirements**: FIDE norms require not just a performance rating
   but also minimum games against titled opponents and opponents from different
   federations. These constraints are not testable from the available columns.

**Peak memory**: ~1,400 MB (observed via Get-Process) | **Runtime**: 6.9 min
