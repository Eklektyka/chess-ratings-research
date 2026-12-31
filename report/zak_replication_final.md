# Zak (2021) Replication — Final Report

Zak, U. (2021). The performance advantage of traveling. *Journal of Economic
Psychology* 87, 102431. Replication on Zak's OSF 5% data subset.

---

## Travel Effect

The symmetric travel effect — the average gain from visiting each other's country,
measured symmetrically across both pools — is:

**t = +0.011 [+0.005, +0.017] per game per visitor**

On Zak's coefficient scale (which randomises the focal player and roughly doubles the
per-visitor number): **2t = +0.023 [+0.010, +0.035]**, consistent with Zak's published
Col 4 estimate of +0.021 and his abstract's ~2%.

The colour-aware expected-score curve (empirical white-perspective scores by 25-point Elo
bins, fitted on a split half of local-vs-local games) passes the registered identity check
(ordered-pair FE coefficient / 2 = 0.011, symmetry t = 0.011, gap 0.0003 < 0.002).

| Scale | t | 95% CI |
|-------|---|--------|
| Per visitor (this report) | +0.011 | [+0.005, +0.017] |
| Zak coefficient (≈ 2t) | +0.023 | [+0.010, +0.035] |
| Zak published (col 4) | — | 0.021 |

## Reproduction (Table 2A)

| Spec | Published | 5% Sample | 95% CI |
|------|-----------|-----------|--------|
| Col 1 (Abroad + Elo) | 0.026 | 0.028 | [0.021, 0.036] |
| Col 2 (+controls incl. prevGames) | 0.038 | 0.036 | [0.027, 0.045] |
| Col 4 (player FE) | 0.021 | 0.022 | [0.004, 0.039] |

Col 4 reproduces within 0.001. Col 2 within 1.5 SE.

## Decomposition of Zak's Col 2 (+0.038, common sample)

| Component | Value | Share |
|-----------|-------|-------|
| Functional form (linear → binned) | −0.004 | −10% |
| Pool asymmetry (between fed pairs) | +0.008 | 22% |
| Controls (including host-country familiarity) | +0.010 | 27% |
| **Travel (≈ 2t)** | **+0.022** | **59%** |

## Period

Period differences were not detectable on the 5% subset:

| Period | t | 95% CI | N pairs |
|--------|---|--------|---------|
| 2008–2011 | +0.014 | [+0.005, +0.024] | 22 |
| 2012–2015 | +0.006 | [−0.007, +0.021] | 28 |

The CIs overlap. The full Sonas dataset would be needed to test for a time trend.

## Link to the Calibration Paper

The India within-player calibration effect is an order of magnitude larger than the
travel effect and is a completely separate phenomenon:

| Measure | Per-visitor scale |
|---------|-------------------|
| Symmetric travel effect t | +0.011 |
| India calibration (full) | **+0.105** |
| India calibration (|rating−rc| < 150) | **+0.083** |

The travel effect is real but small (~1% per game). The India effect is large (~10% per
game) and is driven by systematic rating miscalibration between national pools, not by
the psychology of travel.

## Verdict

| Test | Result |
|------|--------|
| Reproduction (Col 4) | +0.022 vs published +0.021 (within 0.001) |
| Identity check (colour-aware) | PASS (gap 0.0003) |
| Symmetric travel t | **+0.011 [+0.005, +0.017]** |
| 2t vs Zak's Col 4 | 0.023 vs 0.021 — consistent |

The travel effect replicates on Zak's public 5% subset: symmetric per-visitor effect
t = +0.011 [0.005, 0.017], equivalent to +0.023 on Zak's coefficient scale, consistent
with his ~2% headline and his fixed-effects estimates (Table 2A, columns 4–5: 0.021).
Period differences were not detectable on the subset.
