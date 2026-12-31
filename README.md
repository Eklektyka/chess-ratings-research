# Chess Ratings Research

FIDE rating calibration across federations, a replication of Zak (2021) on the
travel advantage, and several integrity screens — all using publicly available
FIDE data and Lichess games. The main finding is that Indian players' FIDE
ratings understate their playing strength by roughly 91 points [83, 99] overall
and 189 points [176, 201] for under-16s, confirmed on a held-out half of the
player panel with pre-registered criteria.

## Final Reports

- [`report/regional_calibration_final.md`](report/regional_calibration_final.md) — Regional rating calibration (India, China, others vs Europe). Confirmed.
- [`report/zak_replication_final.md`](report/zak_replication_final.md) — Zak (2021) travel-advantage replication. Confirmed.
- [`report/confirm_regional_v2.md`](report/confirm_regional_v2.md) — Confirmatory study (pooled, both halves).
- [`report/fide_bunching_v4.md`](report/fide_bunching_v4.md) — Norm-threshold bunching (closed: sawtooth artefact).
- [`report/fide_sellers_v2.md`](report/fide_sellers_v2.md) — Repeat-seller test (closed: insufficient data).
- [`report/fide_screen_stage2.md`](report/fide_screen_stage2.md) — Tournament-level integrity screen (closed: structural artefacts).
- [`report/tilt_gate.md`](report/tilt_gate.md) — Lichess tilt/stop-loss (null).
- [`report/cm_route_fun.md`](report/cm_route_fun.md) — CM route analysis (exploratory, for fun).

Superseded drafts are in [`report/archive/`](report/archive/) for transparency.

## Findings

All confirmed results come from the held-out odd-hash half of the player panel,
with criteria pre-registered in `REGISTERED_CRITERIA.md` before examining that half.

| Study | Status | Key result | Source |
|-------|--------|------------|--------|
| Regional calibration (India) | **CONFIRMED** | Within-player abroad − home: +0.105 [+0.098, +0.112] (odd half); offset 91 pts [83, 99] | `report/regional_calibration_final.md` lines 9, 17, 35 |
| Regional calibration (China) | **CONFIRMED** | Offset 81 pts [66, 97] (odd half) | `report/regional_calibration_final.md` line 51 |
| Regional calibration (EUR baseline) | **CONFIRMED** | −0.001 [−0.003, +0.001], effectively zero (odd half) | `report/regional_calibration_final.md` line 9 |
| Zak (2021) replication | **CONFIRMED** | Symmetric travel effect t = +0.011 [+0.005, +0.017]; 2t = +0.023 vs Zak's +0.021 (Zak's own OSF subset) | `report/zak_replication_final.md` lines 13, 16 |
| Norm-threshold bunching | **NULL / CLOSED** | Sawtooth artefact in K statistic; donor test null | `report/fide_bunching_v4.md` |
| Tilt / stop-loss (Lichess) | **NULL** | H1 FAIL (positive effect, opposite to hypothesis); H2 FAIL (92.9% of raw variance is sampling noise) | `report/tilt_gate.md` line 60 |
| Integrity screen (tournament-level) | **NULL / CLOSED** | Not feasible on aggregate data; top flags are national league artefacts, no individuals named | `report/fide_screen_stage2.md` |
| Repeat-seller test | **NULL / CLOSED** | H3 FAIL; 0 eligible players at ≥8 norm + ≥8 open threshold; norm-event classifier broken | `report/fide_sellers_v2.md` |
| Loss chasing (Lichess sessions) | **NOT RUN** | Data build started, blocked on Lichess .zst download (~30 GB); exploration and registration not completed. No numbers available. | — |
| CM route (for fun) | **EXPLORATORY** | Easiest path: World/European Amateur medal; K=40 window triples the probability | `report/cm_route_fun.md` |

**Status labels:**
- **CONFIRMED**: held-out half (odd player-hash), pre-registered criteria in `REGISTERED_CRITERIA.md`.
- **EXPLORATORY**: even-hash half only; not registered.
- **NULL / CLOSED**: tested and found null, or closed due to methodological infeasibility.
- **NOT RUN**: data pipeline started but analysis not completed.

## Data Sources

No data files are included in this repository. To rebuild:

1. **FIDE rating lists** (2012–2026): downloaded from `ratings.fide.com` ZIP archives.
   Script: `scripts/layer_a_fide_ratings.py`, then `scripts/layer_a_complete.py`.
2. **FIDE tournament reports** (~42K pages): polite crawl at 2.5 req/s from
   `ratings.fide.com`. Script: `scripts/fide_reports_crawl.py`, then
   `scripts/layer_b_fide_tournaments.py`.
3. **Lichess open database** (CC0): monthly PGN from `database.lichess.org`.
   Script: `scripts/layer_c_lichess.py`.
4. **Zak (2021) OSF data**: 5% public subset from [OSF RK539](https://osf.io/rk539/).
   Script: `scripts/zak_v2_game_level.py`.
5. **Polymarket / Kalshi chess markets**: public APIs.
   Script: `scripts/layer_d_chess_markets.py`.

**Script execution order**: Layer A → Layer B (slow crawl, ~44h) → Layer C → Layer D → exploratory scripts → confirmatory scripts.

## Methods

- **Even/odd held-out split**: players partitioned by last hex digit of
  `SHA-256(FIDE_ID + salt)`. Even digits = exploratory sample; odd = confirmatory.
  Salt is not included (`.salt` is gitignored).
- **Pre-registration**: hypotheses registered in `REGISTERED_CRITERIA.md` with
  thresholds and decision rules committed to git *before* examining the odd half.
- **Player-clustered bootstrap**: Poisson(1) weights per player, 2,000 replications
  in batches of 200. Point estimates computed with the same function at weights = 1.
- **Within-player design**: same player, same year, abroad vs home events. Controls
  for player ability; does not control for event self-selection.

## Repository Structure

```
scripts/            Analysis and data-pipeline scripts (Python)
report/             Final markdown reports with tables and verdicts
report/archive/     Superseded drafts (kept for transparency)
REGISTERED_CRITERIA.md   Pre-registered hypotheses and decision rules
DECISIONS.md        Decision log with dates and rationale
```

## License

MIT for code. No data is redistributed; each source retains its own terms.
See [LICENSE](LICENSE).
