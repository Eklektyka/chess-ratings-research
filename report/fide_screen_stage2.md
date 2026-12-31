# FIDE Integrity Screen — Stage 2 (Tournament-Level)

**Generated**: 2026-11-08 23:07
**Crawl coverage**: 41,708 / 387,973 (10.8%)
**Tournaments scored**: 21,676 (938,265 rows with rp)
**Established players**: 46,607 (K≤20, >=100 games, age>=20, stable rating)

## Component Summary

| Component | Description | Tournaments scored |
|-----------|-------------|-------------------|
| (a') Donor underperformance | Established players with personal z < -1.5 | 3,486 with donors |
| (a'') Beneficiary-donor link | Consistent rc pairing in flagged events | 1583 linked |
| (a''') Reciprocity | Alternating donation in >=3 co-appearances | 3362 pairs, 2387 tournaments |
| (b) Threshold bunching | rp near norm lines vs below | 21,676 |
| (c) Closed-group | >=50% field overlap in >=3 events | 21,676 |
| (d) Persistence | Reversal of large gains over 12mo | 20,812 |

## Top 100 Tournaments by Composite Score

Rank-sum of (a'), (a''), (a'''), (b), (c), (d).

*Table redacted: 100 tournament-level composite scores removed to avoid identifying
specific events as suspicious. The top-100 list was dominated by large national league
events (French Nationale, Dutch Klasse, Belgian Interclub) where established players
underperform because they face weaker club opponents — a structural artefact, not an
integrity signal. See the validation section below for aggregate composition.*

## Validation

### Flag source composition (top 100)

| Source | Count |
|--------|-------|
| Donor-side only (a', a''') | 89 |
| Beneficiary-side only (b, d) | 2 |
| Both (highest priority) | 9 |
| Neither (composite of weak signals) | 0 |

### Age/K composition

| | Top 100 | Full base |
|---|---|---|
| Non-established share | 64.3% | 85.5% |

Youth/K=40 domination check: PASS — top 100 is not dominated by youth/K=40 fields

### Arbiter repetition (flagged events)

| Arbiter hash | Events |
|---|---|

## Notes

- rp available for 938,265 / 938,265 rows (100%). Components requiring rp are computed on the usable subset only.
- chg column is all-null in current crawl; persistence (d) uses Layer A deltas instead.
- This report is idempotent; re-run as the crawl grows.
- Next auto-run at 25% crawl milestones.
