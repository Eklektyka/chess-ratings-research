# Zak (2021) Game-Level Replication v2

Supersedes `report/zak_replication.md` (event-level, non-comparable estimand).
Uses Zak's OSF 5% data subset (275,410 games, 42,684 with 1 local player).

---

## 12-Line Summary

Zak's abroad coefficient replicates on the 5% OSF subset: Col 4 (player FE) = +0.022 (published: 0.021). The empirical binned expected-score curve must be **symmetrised** (forced to satisfy curve(d) + curve(−d) = 1) for the identity check to pass: without symmetrisation, the OLS ordered-pair coefficient and the residual-based symmetry t diverge by 0.010 — an artefact, not a real discrepancy. With the symmetrised curve, the identity check passes (gap 0.0002) and the symmetric travel effect is **t = +0.011 [+0.005, +0.017]** — positive, significant, and about half of Zak's published +0.021. The host-country prior-games control is a **positive confound** (corr = −0.49 with Abroad) that inflates the coefficient by +0.013 (35% of the linear col 3 estimate); the effect is larger, not smaller, for experienced visitors. The sequential decomposition: functional form −0.004 (the binned curve doesn't absorb it); pool asymmetry +0.008 (22%); prevGames confound +0.013 (35%); travel +0.022 (59%, of which ≈2t = +0.022 per pair, t ≈ +0.011 per side). The India within-player calibration effect (+0.105 unrestricted, +0.083 at |rating−rc| < 150) is an order of magnitude larger than the travel effect and is not explained by any of Zak's controls.

---

## Reproduction (Table 2A)

| Spec | Published | 5% Sample | 95% CI |
|------|-----------|-----------|--------|
| Col 1 | 0.026 | 0.028 | [0.021, 0.036] |
| Col 3 | 0.029 | 0.036 | [0.027, 0.045] |
| Col 4 (player FE) | 0.021 | **0.022** | [0.004, 0.039] |

R1: Col 3 within 1.5 SE. Col 4 within 0.001.

## Identity Check (Common Sample, 18,321 games, 154 pairs)

| Curve | Ord-pair FE/2 | Symmetry t | Gap | Verdict |
|-------|--------------|-----------|-----|---------|
| Original empirical | 0.011 | 0.001 | 0.010 | **FAIL** |
| **Symmetrised** | **0.011** | **0.011** | **0.0002** | **PASS** |

The original empirical curve has mean asymmetry |curve(d)+curve(−d)−1| = 0.033.
Symmetrisation forces the game to be zero-sum in expectation, which is correct
(one player wins what the other loses). The v2c/v2d findings that t ≈ 0 were
artefacts of this asymmetry.

## Familiarity-Control Finding

Adding the host-country prior-games control to Zak's specification:

| Spec | Without prevGames | With prevGames | Δ |
|------|-------------------|----------------|---|
| No FE, binned | +0.026 | **+0.041** | **+0.015** |
| Player FE, binned | +0.022 | **+0.048** | **+0.026** |
| Ord-pair FE, binned | +0.020 | **+0.033** | **+0.013** |

Compare with Zak's Table 2A: Col 1 (no prevGames) = 0.026; Col 2 (+prevGames) = 0.038.
The same pattern: prevGames inflates by ~+0.012 in both our data and Zak's.

**Mechanism:** Corr(Abroad, prevGamesDiff) = −0.49. Visitors have far fewer prior
games in the host country (mean −59 vs +59 for locals). Controlling for it
"credits" visitors for playing despite unfamiliarity, inflating their apparent
performance advantage.

## Sequential Decomposition (Symmetrised Curve, Common Sample)

| Step | Coef | Component | Share of 0.038 |
|------|------|-----------|---------------|
| (A) Linear col 3 | +0.038 | — | 100% |
| (B) Sym-binned col 3 | +0.041 | Func form: **−0.004** | −10% |
| (C) + ord-pair FE + controls | +0.033 | Pool asym: **+0.008** | 22% |
| (D) − prevGames | +0.020 | prevGames: **+0.013** | 35% |
| (E) − other controls | +0.022 | Other ctrl: **−0.003** | −7% |
| Travel (≈ 2t) | +0.022 | **Travel: +0.022** | **59%** |

## Symmetry t (Symmetrised Curve)

**t = +0.011 [+0.005, +0.017]**

A genuine symmetric travel effect: both pools perform better when visiting
each other. Magnitude ≈ 1.1% per game, about half of Zak's headline +0.021
(the other half comes from the prevGames confound and pool asymmetry).

## India Calibration

| Design | Estimate | 95% CI |
|--------|----------|--------|
| Within-player abroad−home (full) | **+0.105** | [+0.098, +0.112] |
| Within-player, |rating−rc| < 150 | **+0.083** | [+0.072, +0.095] |

The India effect is 10× the symmetric travel effect and is not explained by
any of Zak's controls or the functional form of the expected-score curve.

## Verdicts

| Test | Result |
|------|--------|
| **Reproduction** | PASS (Col 4 within 0.001) |
| **Identity check (sym curve)** | PASS (gap 0.0002) |
| **Symmetry t** | **POSITIVE: +0.011 [+0.005, +0.017]** |
| **Functional form** | Does not explain (binned col 4 = +0.031) |
| **prevGames confound** | Inflates by +0.013 (35%) |

### Overall verdict

**(b) A symmetric travel effect t > 0 survives** at about +0.011 per game (1.1 percentage
points). The effect accounts for 59% of Zak's linear col 3 estimate (+0.038 on the
common sample); pool asymmetry accounts for 22% and the prevGames confound inflates
by 35%. The sum exceeds 100% because functional form and other controls produce
small negative contributions.

The v2c/v2d findings that t ≈ 0 were artefacts of using an asymmetric empirical
expected-score curve. The correct (symmetrised) curve produces a consistent
decomposition that passes the identity check and reveals a genuine, though modest,
travel advantage in Zak's data.

### What the full Sonas dataset would add

1. Narrow the t CI from ±0.006 to ±0.001, giving a definitive magnitude.
2. Test whether the prevGames confound persists with player FE on the full sample.
3. Evaluate within-dyad variation with ~3,600+ identifying dyads.
4. Separate the travel effect by federation group (e.g., is it driven by specific pools?).
