# Exploratory Study Summary v2 — Titles, Rating Floors, and Regional Differences

*EXPLORATORY — even-half of players only (last hex digit of player_hash even). The odd half is reserved for confirmatory testing.*

## 20-Line Summary

**Part A (Title Events):** 5,417 standard-time-control tournaments match 15 direct-title event categories from FIDE's regulations. Continental championships (1,593) and amateur events (926) dominate. The weakest 30 events by top-3 average rating are youth and school championships in Africa and Central Asia, with top-3 averages as low as 1,100. 720 CM and 969 FM titles first appeared within 12 months of participation in such an event.

**Part B (Rating Floor):** 66% of CM titles and 83% of WCM titles are "direct" (holder's peak within 12 months stays below the next title threshold). The floor acts as a hard absorbing barrier: near-floor direct holders (peak within 30 points of floor) stay above the floor for a mean of 7–12 lists but drift back down. Floor-crossing events are smaller (field 84 vs 92) with higher K=40 share and higher residuals (+0.034 vs +0.020/game). Post-2024, the FM direct rate rose from 47% to 56% and WFM from 51% to 67%, possibly reflecting the 30-game condition filtering some players out of the pipeline.

**Part C (Underrating):** Indian juniors (<16, 16–20) gain +40 to +70 rating points per 10 games in European events (CI excludes zero in every cell). Chinese juniors show a similar +20 to +60 effect. The effect is significant for adults in IND (all rating bands) but NOT for CHN, UZB, KAZ adults. IRI shows a significant junior effect only at 2200+. European players in Asian events show *negative* residuals (losing points), confirming asymmetry.

**Part D (Reaching 2000):** Netherlands leads the standardised ranking (+6.4 pp excess, CI [+4.7, +8.1]) — Dutch players reach 2000 at nearly double the predicted rate. Cuba has the highest raw rate (18.7%) but becomes 5th after adjusting for starting rating. China is the hardest federation (−6.3 pp): their players reach 2000 far less often than predicted, consistent with the Part C finding that their ratings are underestimated. For the 10 "easiest" federations, 1900–2100 players generally break even or gain points abroad, suggesting real strength rather than home inflation.

**Part E (Transfers):** 1,740 clean federation transfers over 2012–2026, with a massive 4× spike in 2024 (699 transfers). 8.3% of transferred players receive a CM/FM/WCM/WFM title within 5 years, vs 3.2% for non-transferred players (CI [6.8%, 9.8%]). Top destination federations for titled transfers include smaller European and Caribbean federations. The dominant flow is Europe→Europe (886).

## Ranking by Strength of Signal

| Rank | Part | Signal | Effect Size | Confidence |
|------|------|--------|-------------|------------|
| 1 | C (Underrating) | IND juniors underrated in Europe | +0.12–0.18 resid/game (~50 pts/10g) | Very strong (all CIs exclude 0) |
| 2 | D (Reaching 2000) | NED/SWE/CRO easiest; CHN/SRI hardest | ±3–6 pp excess rate | Strong (most CIs exclude 0) |
| 3 | B (Rating Floor) | Most CM/WCM titles are direct (66%/83%) | Floor-crossing events are weaker | Descriptive, robust |
| 4 | E (Transfers) | Transfers → 2.6× title rate | 8.3% vs 3.2% | Moderate (not matched on covariates) |
| 5 | A (Title Events) | Weakest events are youth/school in developing regions | Top-3 avg <1200 | Descriptive |

## Peak Memory by Script

| Script | Peak RSS |
|--------|----------|
| step0_shared_tables.py | 3.97 GB |
| part_a_title_events.py | 1.18 GB |
| part_b_rating_floor.py | 1.55 GB |
| part_c_underrating.py | 1.70 GB |
| part_d_reach_2000.py | 1.42 GB |
| part_e_transfers.py | 1.04 GB |

## Confirmatory Tests (Odd Half)

Each part report includes a specific confirmatory test. The strongest candidates for confirmation:
1. **C1:** IND junior residual in European events should be positive and similar magnitude on odd half.
2. **D3:** Netherlands should remain in the top 5 and China in the bottom 5 of the standardised ranking.
3. **B1:** Direct-title shares should replicate within ±5 percentage points per title type.
4. **E2:** Transfer → title rate should exceed the non-transfer rate on odd half as well.
