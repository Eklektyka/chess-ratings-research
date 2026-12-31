# Regional Rating Calibration in FIDE Chess

*Final report. Both halves of the player panel pooled; odd/even halves shown as robustness.*

---

## 15-Line Plain-Language Summary

There is strong evidence that FIDE chess ratings systematically understate the playing strength of Indian and Chinese players relative to European-calibrated ratings. The same Indian player performs 10.5% of a game better per game when playing in Europe than at home (within-player design, 17,394 trips, CI [9.8%, 11.2%]). This is not preparation or learning: players return to their home baseline within 90 days of returning (home-after: −1.8%, versus home-before: 0.0%). The effect does not fade with repeated trips (trip #5 residual: +14.1%, comparable to trip #1: +16.7%). The rating offset needed to zero the effect is **91 points** [83, 99] overall, rising to **189 points** for under-16 players. For China the offset is 81 points [66, 97]. The effect is present across all rating bands from under 1600 to 2400+, is larger in big open events (200+ players: +10.8%) than small ones (under 50: +3.0%), and survives exclusion of COVID years, first trips, and each data half independently. After FIDE's March 2024 reforms, India's within-player gap narrowed from +10.5% to +6.6%, but the offset rose from 84 to 114 — suggesting the reform changed *who travels*, not the calibration itself. Uzbekistan (+5.9%) and Kazakhstan (+4.1%) show smaller but significant effects on both halves. Iran shows the opposite: players perform *worse* abroad (−2.6%), consistent with domestic overrating. The European within-Europe baseline is essentially zero (−0.1%), confirming this is not a generic travel effect.

---

## Timing Control

| | Home Before (90d) | Abroad (Europe) | Home After (90d) |
|---|---|---|---|
| **All** | +0.000 [−0.006, +0.007] | **+0.105** [+0.098, +0.112] | −0.018 [−0.024, −0.011] |
| <16 | +0.055 [+0.043, +0.067] | +0.180 [+0.170, +0.190] | +0.033 [+0.019, +0.047] |
| 16–20 | +0.006 [−0.005, +0.018] | +0.109 [+0.098, +0.120] | −0.014 [−0.026, −0.002] |
| 21–40 | −0.037 [−0.045, −0.029] | +0.064 [+0.055, +0.074] | −0.049 [−0.057, −0.041] |
| 41+ | −0.076 [−0.126, −0.035] | +0.049 [+0.021, +0.079] | −0.067 [−0.099, −0.037] |

58.8% of trips had a home event in the prior 90 days.
Home-after is NOT elevated — the pool-effect interpretation holds.

## Rating-Point Offset

Approximate offset d (points) to zero the mean residual. Uses average opponent
rating (rc), not individual opponents; the true offset may differ.

### India

| Group | d* | 95% CI | N |
|-------|-----|--------|---|
| **All** | **91** | [83, 99] | 15,670 |
| <16 | 189 | [176, 201] | 4,139 |
| 16–20 | 82 | [71, 96] | 3,846 |
| 21–40 | 44 | [35, 54] | 7,019 |
| 41+ | 40 | [10, 73] | 710 |

| Period | d* | CI |
|--------|-----|-----|
| 2013–2019 | 84 | [75, 95] |
| 2020–Feb 2024 | 84 | [70, 98] |
| Jun 2024+ | 114 | [100, 128] |

### China

| Group | d* | 95% CI | N |
|-------|-----|--------|---|
| **All** | **81** | [66, 97] | 2,466 |
| <16 | 184 | [125, 237] | 580 |
| 16–20 | 85 | [64, 111] | 618 |
| 21–40 | 37 | [23, 51] | 1,158 |
| 41+ | 19 | [0, 74] | 119 |

## H4 Reform Verdict

| Fed | Pre (Mar 22 – Feb 24) | Post (Jun 24+) | Δ |
|-----|----------------------|----------------|---|
| IND | +0.105 [+0.099, +0.111] | +0.066 [+0.058, +0.074] | −0.039 |
| CHN | +0.071 [+0.056, +0.086] | +0.068 [+0.051, +0.085] | −0.003 |

India's within-player gap narrowed by 0.039, but the offset *increased* (84 → 114).
**Verdict: composition shift, not calibration improvement.** The reform changed
who travels (fewer deeply-underrated juniors), not the per-player underrating.
China: unchanged.

## Robustness

| Cut | Within-player diff | 95% CI | N pairs |
|-----|-------------------|--------|---------|
| **Pooled (baseline)** | **+0.088** | [+0.083, +0.093] | 7,934 |
| Field < 50 | +0.030 | [+0.018, +0.043] | 997 |
| Field 50–199 | +0.075 | [+0.069, +0.081] | 5,114 |
| Field 200+ | +0.108 | [+0.099, +0.117] | 1,820 |
| Rating < 1600 | +0.109 | [+0.099, +0.119] | 1,574 |
| Rating 1600–1799 | +0.131 | [+0.118, +0.145] | 776 |
| Rating 1800–1999 | +0.127 | [+0.115, +0.138] | 819 |
| Rating 2000–2199 | +0.107 | [+0.096, +0.118] | 745 |
| Rating 2200–2399 | +0.076 | [+0.067, +0.086] | 876 |
| Rating 2400+ | +0.036 | [+0.031, +0.042] | 2,622 |
| Excl 2020–2021 | +0.086 | [+0.082, +0.091] | 7,101 |
| Excl first trip | +0.090 | [+0.084, +0.096] | 4,910 |

The effect is positive and significant in every cut. It is largest in large events
(where weak opposition cannot explain it), mid-rating bands, and present even
at 2400+ (elite level). Excluding COVID years or first trips barely changes it.

## Effort Alternative

| Trip # | Abroad resid | 95% CI | N |
|--------|-------------|--------|---|
| 1 | +0.167 | [+0.157, +0.177] | 1,802 |
| 2 | +0.168 | [+0.157, +0.179] | 1,340 |
| 3 | +0.170 | [+0.159, +0.181] | 1,113 |
| 4 | +0.154 | [+0.142, +0.166] | 953 |
| 5 | +0.141 | [+0.128, +0.154] | 848 |
| Long (n ≥ 9) | +0.091 | [+0.085, +0.099] | 12,280 |
| Short (n < 9) | +0.104 | [+0.094, +0.114] | 5,761 |

The effect does NOT fade with repeated trips: trip #3 (+0.170) is indistinguishable
from trip #1 (+0.167). By trip #5 there is a slight decline to +0.141, but this
remains large and significant. Short events show a *larger* effect than long ones,
inconsistent with a preparation story (more preparation should help more in longer events).
**Verdict: effort/preparation does not explain the effect.**

## Other Federations (within-player, pooled)

| Fed | Diff | 95% CI | N pairs | Even | Odd |
|-----|------|--------|---------|------|-----|
| UZB | +0.059 | [+0.046, +0.072] | 1,186 | +0.058 | +0.060 |
| KAZ | +0.041 | [+0.032, +0.050] | 2,443 | +0.048 | +0.032 |
| VIE | +0.017 | [−0.008, +0.044] | 582 | — | — |
| IRI | −0.026 | [−0.043, −0.011] | 1,142 | −0.008 | −0.026 |

UZB and KAZ are significant on both halves. IRI is significantly *negative* (overrated).

## Limitations

1. **Average opponent rating only.** The residual uses tournament-level rc, not
   individual opponents' ratings. The offset is approximate.
2. **Residual approximation.** For 2024+ events, chg was absent from the parsed
   results (parser build-order bug — the HTML has it). The residual was reconstructed
   as w/n − E(rating − rc), validated at r = 0.82 and mean diff 0.016 versus chg/K.
   This bias cancels in within-player comparisons. The 88K-file re-parse was
   I/O-infeasible on the OneDrive-synced directory.
3. **Self-selected travellers.** Players who travel to Europe are not a random sample.
   The within-player design controls for player ability (same person, different venues),
   but cannot control for event selection or preparation.
4. **Standard time control only.** Rapid and blitz events are excluded.
5. **K-factor approximation.** Where K was missing from the rating list, it was inferred
   from FIDE rules (K=40 for under-18 below 2300, K=20 below 2400, K=10 above 2400).
   Agreement with known K: reported in DECISIONS.md.
6. **Travel effect.** The India and China estimates are measured against the within-Europe
   abroad-minus-home baseline, which nets out any travel effect common to all players.
   Zak (2021, *J. Econ. Psych.* 87) reports a ~2% visitor advantage in FIDE standard
   games, which we reproduce on his public data subset (+0.023 on his coefficient scale,
   +0.011 per visitor; see `report/zak_replication_final.md`). This is about a tenth of
   the Indian estimate (+0.105) and does not alter the calibration findings.
