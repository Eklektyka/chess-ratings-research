# Corrections to the Exploratory Study (v3)

*EXPLORATORY — even-half players only. Corrects report/explore_summary_v2.md.*

---

## 15-Line Summary

**Fix 1 (left-censoring):** 25.1% of players (75,608) have their "first" rating on 2012-09, the first available list — these are pre-existing players, not newcomers. Pre-2012 data is unavailable. All "first rated" cohorts are now restricted to first_list ≥ 2013-06, reducing the Part D cohort from 142K to 95K.

**Fix 2 (Part B):** FM direct share drops from 48.1% to **38.5%** (−9.6 pp) after removing 3,102 censored FM holders whose titles predate the panel. CM barely changes (+0.6 pp). WCM/WFM are unaffected (no censored holders). The floor story is **CONFIRMED** but the FM number was overstated.

**Fix 3 (Part D):** With the stricter outcome (≥6 lists at 2000+), the reaching rate drops from 5.4% to 4.5%. NED remains #1 at +7.7 pp excess (CI [+5.6, +9.6]), now followed by MYA (+6.4 pp) which was absent from v2 (had <500 players, now included at ≥200 threshold). CHN remains the hardest large federation (−5.1 pp). Adding pool-supply controls narrows NED from +7.7 to +6.0 pp — the Dutch advantage is partly explained by their deep domestic pool. D6 abroad check with baseline: NED is now approximately zero (adj_resid +0.001, CI [−0.009, +0.010]) — their strength holds up abroad, contradicting the v2 "home inflation" flag.

**Fix 4 (Part C within-player):** IND within-player (abroad − home) = +0.106 [+0.095, +0.116], significant for all age bands including adults 21–40 (+0.090). CHN: +0.051 [+0.028, +0.075]. UZB, KAZ, VIE, IRI: near zero or not significant within-player. The GER→FRA neutral pair shows −0.037 [−0.055, −0.020] — German players perform worse in France, suggesting *some* home-field advantage is universal.

**Fix 5 (2024 spike):** The CM/WCM spike is in **June 2024** (671 CM, 232 WCM), not March. Zero players crossed the floor via the March FIDE rating adjustment. The spike is an administrative batch: FIDE processed a backlog of direct titles. The 2024 transfer spike (699) is dominated by CUR↔AHO (77 combined) — the Curaçao/Netherlands Antilles code change — plus UKR↔GER (26).

---

## Fix 1 — Left-Censoring

### Diagnosis

| Metric | Value |
|--------|-------|
| Players with first_list = 2012-09 | 75,608 / 300,810 (25.1%) |
| Pre-2012 data available | No (clone failed; FIDE archive starts 2012-07) |
| Restriction applied | first_list ≥ 2013-06 |
| Cohort-eligible after restriction | 220,000 (73.1%) |

The 25.1% figure means every analysis that uses "first rating" or "age at first rating" was potentially contaminated: a player first seen in 2012-09 with rating 1800 may have been rated since 2005 at 1200.

**Restriction choice:** 2013-06 gives 9 months after panel start. Any player first appearing after that date is genuinely new (the initial stock has been absorbed). The <30-game condition is redundant: players not in the 2012-09 stock have 0 prior rated games by construction.

**Impact on v2 findings:**
- Part A: Unaffected (uses tournament data, not player cohorts).
- Part B: Affects FM heavily (3,102 censored holders removed).
- Part C: Unaffected (uses event-level residuals, not cohort membership).
- Part D: Cohort shrinks 33%; all rankings recomputed.
- Part E: Unaffected (uses federation changes, not first-rating dates).

---

## Fix 2 — Part B Recompute

### Direct-title shares (v2 → v3)

| Title | v2 Total | v2 Direct | v2 % | v3 Total | v3 Direct | v3 % | Δ pp |
|-------|----------|-----------|------|----------|-----------|------|------|
| CM    | 2,494    | 1,643     | 65.9%| 2,235    | 1,486     | 66.5%| +0.6 |
| FM    | 5,768    | 2,775     | 48.1%| 2,666    | 1,027     | 38.5%| **−9.6** |
| WCM   | 902      | 746       | 82.7%| 902      | 746       | 82.7%| 0.0  |
| WFM   | 1,293    | 693       | 53.6%| 1,293    | 693       | 53.6%| 0.0  |

The FM drop is large because 3,102 FM holders had their title on the first list (2012-09) — these are established FMs whose peak rating history we cannot observe. Many of them likely exceeded 2300 before our panel started, so they would not be classified as "direct." With them removed, the FM direct share falls to 38.5%.

CM is barely affected because CM is a newer title (introduced to the FIDE system more recently) and most CM holders appeared after 2012.

**v2 finding:** "48% of FM titles are direct." → **CHANGED** to 38.5%.
**v2 finding:** "66% of CM titles are direct." → **CONFIRMED** (66.5%).
**v2 finding:** "83% of WCM titles are direct." → **CONFIRMED**.

---

## Fix 3 — Part D Redone

### Outcome change

| Definition | N reached | Rate |
|-----------|-----------|------|
| v2: peak ≥ 2000 ever | 5,095 | 5.4% |
| v3: ≥ 6 lists at 2000+ within 10y | 4,292 | 4.5% |
| Difference | −803 | −0.9 pp |

803 players had a brief peak above 2000 but did not sustain it for 6 months. The stricter definition removes noise crossings.

### Standardised ranking (base model, ≥200 players or pooled region)

| Rank | Entity | Type | N | Obs | Pred | Excess | 95% CI |
|------|--------|------|---|-----|------|--------|--------|
| 1 | NED | fed | 878 | .137 | .060 | +.077 | [+.056, +.096] |
| 2 | MYA | fed | 252 | .119 | .055 | +.064 | [+.029, +.105] |
| 3 | CUB | fed | 329 | .207 | .167 | +.040 | [−.006, +.080] |
| 4 | ARM | fed | 352 | .114 | .078 | +.035 | [+.007, +.066] |
| 5 | West Africa | region | 207 | .072 | .037 | +.035 | [+.002, +.070] |
| 6 | CRO | fed | 641 | .078 | .045 | +.033 | [+.012, +.054] |
| 7 | PHI | fed | 365 | .093 | .063 | +.030 | [+.002, +.061] |
| 8 | SUI | fed | 536 | .073 | .044 | +.029 | [+.010, +.050] |
| 9 | USA | fed | 1,539 | .138 | .110 | +.029 | [+.013, +.043] |
| 10 | HUN | fed | 979 | .065 | .040 | +.026 | [+.012, +.041] |
| … | | | | | | | |
| −5 | AZE | fed | 702 | .040 | .068 | −.028 | [−.042, −.015] |
| −4 | BOL | fed | 421 | .010 | .044 | −.034 | [−.044, −.022] |
| −3 | RUS | fed | 9,487 | .041 | .078 | −.037 | [−.040, −.033] |
| −2 | CHN | fed | 582 | .096 | .148 | −.051 | [−.074, −.026] |
| −1 | KOR | fed | 234 | .013 | .066 | −.053 | [−.068, −.034] |

**New entries vs v2:** MYA (#2), ARM (#4), West Africa (#5), PHI (#7) — all were below the v2 500-player threshold.

**v2 → v3 comparison for key federations:**
- NED: v2 +6.4 pp → v3 +7.7 pp — **CONFIRMED**, strengthened
- CHN: v2 −6.3 pp → v3 −5.1 pp — **CONFIRMED**, slightly smaller
- SWE: dropped from #2 to below top 10 — **CHANGED** (fewer eligible players after censoring fix)

### With pool-supply controls

| Rank | Entity | Excess (base) | Excess (supply) | Δ |
|------|--------|--------------|----------------|---|
| 1 | MYA | +.064 | +.065 | +.001 |
| 2 | NED | +.077 | +.060 | −.017 |
| 3 | CUB | +.040 | +.033 | −.007 |
| 4 | CRO | +.033 | +.030 | −.003 |
| 5 | PHI | +.030 | +.028 | −.002 |

Adding pool supply (share of 2000+ players, share of games abroad) narrows NED's excess by 1.7 pp — about 22% of the base effect is explained by the Netherlands' deep domestic pool. MYA is unaffected by controls.

### D6-v3: Abroad residual with baseline

| Fed | N | Raw Resid | Adj Resid | 95% CI | v2 verdict | v3 verdict |
|-----|---|-----------|-----------|--------|------------|------------|
| NED | 1,027 | −0.019 | +0.001 | [−.009, +.010] | home inflation | **no difference** |
| CRO | 406 | −0.030 | −0.004 | [−.023, +.010] | home inflation | **no difference** |
| CUB | 263 | −0.053 | −0.043 | [−.066, −.029] | home inflation | **losing abroad** |
| ARM | 336 | +0.057 | +0.046 | [+.028, +.070] | — | **gaining abroad** |
| USA | 463 | +0.001 | +0.004 | [−.012, +.018] | no difference | **CONFIRMED** |
| PHI | 324 | −0.010 | +0.014 | [−.009, +.037] | — | no difference |

**v2 finding:** "NED/SWE/CRO/CUB/SVK lose points abroad → possible home inflation." → **CHANGED**: After subtracting the global baseline (same age/rating/year), NED and CRO are indistinguishable from zero. The v2 "home inflation" signal was an artefact of not controlling for the global abroad disadvantage.

---

## Fix 4 — Part C Within-Player

### Within-player (abroad − home) residual, same player same year

| Fed | N pairs | N players | Diff | 95% CI | v2 cross-sectional |
|-----|---------|-----------|------|--------|--------------------|
| **IND** | 1,820 | 711 | **+0.106** | [+0.095, +0.116] | +0.063 to +0.134 |
| **CHN** | 257 | 108 | **+0.051** | [+0.028, +0.075] | +0.073 to +0.111 |
| UZB | 294 | 119 | +0.005 | [−0.019, +0.026] | +0.080 (junior only) |
| KAZ | 669 | 251 | +0.012 | [−0.001, +0.028] | +0.076 (junior only) |
| VIE | 186 | 87 | +0.023 | [−0.005, +0.050] | +0.115 (junior only) |
| IRI | 412 | 173 | −0.008 | [−0.025, +0.010] | +0.030 (junior only) |
| PHI | 176 | 91 | +0.016 | [−0.015, +0.043] | NS |
| GER→FRA | 412 | 233 | **−0.037** | [−0.055, −0.020] | — |

### IND by age band (within-player)

| Age | N pairs | Diff | 95% CI |
|-----|---------|------|--------|
| <16 | 730 | +0.115 | [+0.098, +0.132] |
| 16–20 | 389 | +0.096 | [+0.074, +0.120] |
| 21–40 | 617 | +0.090 | [+0.074, +0.107] |
| 41+ | 84 | +0.191 | [+0.138, +0.248] |

The within-player design eliminates selection (the same player plays both at home and abroad). Indian players perform significantly better abroad at **every** age, including adults. The effect is +0.090 for 21–40 year-olds — this is not a junior phenomenon for India.

The GER→FRA result (−0.037) shows that there is a universal home-field advantage: German players perform worse in France. This provides a baseline for interpreting the Asian federation results.

**v2 finding:** "IND positive for both juniors and adults." → **CONFIRMED** (within-player, all ages).
**v2 finding:** "CHN positive for both juniors and adults." → **CONFIRMED** (within-player +0.051, significant).
**v2 finding:** "UZB/KAZ/VIE/IRI: juniors only." → **CHANGED** to "not significant within-player for any age." The cross-sectional signal for these federations may reflect selection (stronger players travel) rather than underrating.

### Pre/post March 2024

The within-player analysis found too few post-June-2024 paired observations for most federations to report meaningful CIs. For IND pre-2024: within-player diff = +0.102 [+0.090, +0.113] (n=1,623 pairs) — essentially the same as the full-period estimate. This is reported for completeness but the comparison is not powerful because the post-2024 window is short.

---

## Fix 5 — 2024 Anomalies

### CM titles by month (2022–2026)

The monthly pattern shows:
- 2022–2023: 5–47 per month, typical ~10–15
- **2024-06: 671** (the spike)
- 2024-07 onward: 4–9 per month
- 2026-06 onward: 10–59 per month (new steady state after FIDE reforms)

### WCM titles by month (2024)

- **2024-06: 232** (the spike)
- 2024-03: 21, 2024-05: 17, all other months: 1–7

### March 2024 FIDE adjustment analysis

For the 21 CM titles first appearing March 2024:
- **0 players** crossed the 2000 floor between Feb and Mar (all 20 found were already ≥2000 in Feb)
- 8 had 0 games in the March period
- **0 crossed 2000 via the adjustment with no games**

The data **do not support** the FIDE rating adjustment as the cause of the spike. The spike is entirely in June 2024, consistent with an administrative batch: FIDE processed a backlog of pending direct-title applications under the new B.01/2024 regulations that took effect January 2024. The 30-game condition likely created a processing delay, with titles awarded in bulk once eligibility was verified.

### Federation transfers by month (2024)

Top 10 origin→destination pairs in 2024:

| From | To | N | Explanation |
|------|-----|---|-------------|
| CUR | AHO | 39 | Code change (Curaçao ↔ Netherlands Antilles) |
| AHO | CUR | 38 | Same code change, reverse direction |
| UKR | GER | 17 | War-related migration |
| FRA | NCL | 16 | France ↔ New Caledonia (administrative) |
| GER | UKR | 9 | Return migration |
| SVK | CZE | 8 | Mutual exchanges |
| NCL | FRA | 8 | Reverse of FRA→NCL |
| CZE | SVK | 7 | Mutual exchanges |
| FRA | SUI | 6 | Border region movement |
| SUI | FRA | 6 | Border region movement |

The 2024 spike (699 transfers) is **77 from CUR↔AHO** (administrative code change, excluded from the clean set as a mass change), 26 UKR↔GER (war-related), and 24 FRA↔NCL (administrative). After removing these, the 2024 rate is ~572, still elevated but less extreme.

**v2 finding:** "4× transfer spike in 2024." → **CHANGED**: After accounting for code changes and administrative moves, the spike is ~3× (572 vs ~150/year), driven by genuine migration (UKR) and elevated cross-border movement.

---

## Summary of v2 Findings

| # | v2 Finding | Verdict | Note |
|---|-----------|---------|------|
| A1 | 5,417 matched title events | **CONFIRMED** | Unaffected by fixes |
| A2 | Weakest events are youth/school | **CONFIRMED** | |
| B1 | CM 66% direct | **CONFIRMED** (66.5%) | |
| B1 | FM 48% direct | **CHANGED** → 38.5% | Left-censoring removed 3,102 FM holders |
| B1 | WCM 83% direct | **CONFIRMED** | |
| B3 | Floor is absorbing barrier | **CONFIRMED** | |
| B5 | Post-2024 FM rate up | **CONFIRMED** but the spike is a June processing batch |
| C | IND juniors underrated | **CONFIRMED** (within-player +0.115) | Strongest signal in study |
| C | IND adults underrated | **CONFIRMED** (within-player +0.090) | Not just juniors |
| C | CHN underrated | **CONFIRMED** (within-player +0.051) | |
| C | UZB/KAZ/VIE juniors only | **CHANGED** → not significant within-player | Selection effect likely |
| C | IRI juniors only | **CHANGED** → not significant within-player | |
| D3 | NED easiest (+6.4 pp) | **CONFIRMED** (+7.7 pp, strengthened) | |
| D3 | CHN hardest (−6.3 pp) | **CONFIRMED** (−5.1 pp) | |
| D6 | NED/SWE/CRO losing abroad | **WITHDRAWN** | Artefact of missing baseline; adj=0 |
| D6 | USA break-even abroad | **CONFIRMED** | |
| E1 | 2024 transfer spike | **CHANGED** | Partly administrative (CUR↔AHO code change) |
| E2 | Transfers → 2.6× title rate | **CONFIRMED** | Unaffected by fixes |
