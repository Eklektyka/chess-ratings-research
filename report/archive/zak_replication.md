# Replication and Decomposition of Zak (2021): The Performance Advantage of Traveling

Zak (2021, *Journal of Economic Psychology* 87) reported a ~2% per-game performance gain
for players competing outside their home country in FIDE standard games 2008–2015,
robust to player or country fixed effects. We replicate and decompose this finding.

---

## 10-Line Summary

Zak's pooled travel effect replicates as a tiny positive with player FE (+0.001 resid/game, 20× smaller than Zak's +0.02) but reverses sign for European players alone (−0.002, significantly negative). **Excluding six underrated-pool federations** (IND, CHN, UZB, KAZ, VIE, SRI) flips the pooled coefficient from +0.001 to −0.003 — a 430% drop. **Controlling for field composition** (share of underrated-pool players in each event) produces a similar collapse (994% drop). The decomposition shows that India alone accounts for a +0.031 abroad coefficient (the largest of any group), while Europe — 66% of all abroad events — shows −0.002. European players traveling to other continents lose −0.029 per game, contradicting an effort or motivation story: costly long-haul travel produces the worst results. The "travel advantage" in FIDE chess is not a psychological phenomenon; it is an artefact of rating miscalibration between national pools, primarily driven by Indian and Chinese players whose FIDE ratings understate their strength by 40–190 points (see `report/regional_calibration_final.md`).

---

## Hypotheses and Verdicts

| # | Hypothesis | Verdict | Estimate | CI |
|---|-----------|---------|----------|-----|
| **Z1** | Pooled abroad > 0 | **PASS** | +0.00103 | [+0.00045, +0.00162] |
| **Z2** | EUR-only CI includes 0 or < +0.005 | **PASS** | −0.00163 | [−0.00230, −0.00090] |
| **Z3** | Drops ≥50% excl. underrated-6 | **PASS** (430% drop) | −0.00340 | [−0.00399, −0.00279] |
| **Z4** | Drops ≥50% controlling composition | **PASS** (994% drop) | −0.00920 | [−0.01037, −0.00798] |

## Coverage

| Year | N events | chg coverage | K coverage |
|------|----------|-------------|------------|
| 2001–2012 | 18K–187K/yr | 100% | 70–88% |
| 2013–2023 | 243K–713K/yr | 59–100% | 72–79% |
| 2024–2025 | 835K–781K/yr | 0% (excluded) | 72–74% |

Zak's window (2008–2015) is fully available with 100% chg coverage.
After NaN filtering: 4,937,878 clean rows.

## Specifications Side by Side

| Window | No FE | Fed FE | Player FE | Zak (2021) |
|--------|-------|--------|-----------|------------|
| All years | −0.0097 [−.011, −.008] | −0.0105 [−.012, −.009] | **+0.0010** [+.000, +.002] | — |
| 2008–2015 | −0.0051 [−.007, −.004] | −0.0044 [−.006, −.003] | **−0.0019** [−.003, −.001] | +0.02 |
| 2013–2023 | −0.0027 [−.004, −.002] | −0.0028 [−.004, −.002] | **+0.0055** [+.005, +.006] | — |

**EUR only (player FE):**

| Window | Coef | CI |
|--------|------|-----|
| All years | −0.00163 | [−0.00230, −0.00090] |
| 2008–2015 | −0.00193 | [−0.00285, −0.00093] |
| 2013–2023 | −0.00014 | [−0.00083, +0.00061] |

European players show zero or negative abroad effects in every window.

## Decomposition by Federation Group (Player FE, All Years)

| Group | Abroad Coef | CI | Abroad Share |
|-------|------------|-----|-------------|
| **India** | **+0.03125** | [+0.028, +0.035] | 4.5% |
| **China** | +0.01049 | [+0.004, +0.018] | 1.0% |
| Other S/C Asia | +0.00691 | [+0.003, +0.010] | 4.6% |
| Middle East | −0.00321 | [−0.007, +0.001] | 3.2% |
| E/SE Asia | −0.00447 | [−0.007, −0.001] | 5.6% |
| **Europe** | **−0.00246** | [−0.003, −0.002] | **65.8%** |
| Americas | −0.01181 | [−0.014, −0.009] | 10.5% |
| Africa | −0.01494 | [−0.019, −0.011] | 3.3% |
| Oceania | −0.01638 | [−0.022, −0.011] | 0.7% |

India's +0.031 — the strongest positive — reflects the 91-point average underrating
documented in our calibration study, not a psychological travel effect.

## Distance Bands (European Players, Player FE)

| Distance | Mean FE Residual | N |
|----------|-----------------|---|
| Home (same fed) | +0.00018 | 3,044,157 |
| Intra-Europe | +0.00135 | 330,172 |
| **Other continent** | **−0.02866** | 34,063 |

Long-haul travel produces the *worst* results for Europeans — the opposite of what
a motivation/effort story predicts.

## European Players by Field U6 Share

| Field Share from IND/CHN/UZB/KAZ/VIE/SRI | Abroad Coef | N |
|------------------------------------------|------------|---|
| 0% | +0.0027 | 2,847,989 |
| 0–5% | +0.0076 | 426,301 |
| **5%+** | **−0.0063** | 136,524 |

In fields with many underrated-pool players, Europeans perform worse — consistent
with facing opponents whose ratings understate their strength.
