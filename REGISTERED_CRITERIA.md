# Registered Confirmatory Criteria — Regional Underrating (EX-4)

**Registered:** 2026-12-05, BEFORE any odd-half data is examined.
**Exploratory estimates:** report/explore_corrections_v3.md (even-half only).

### Zak (2021) Replication — Registered 2026-12-05 before computing

**Z1:** Pooled abroad coefficient > 0 (replicates Zak's ~2% per-game travel gain).
**Z2:** For European-federation players only, the abroad coefficient CI includes 0
  or lies below +0.005.
**Z3:** Pooled coefficient falls by ≥ 50% when IND, CHN, UZB, KAZ, VIE, SRI excluded.
**Z4:** Pooled coefficient falls by ≥ 50% when controlling for field composition
  (share of the field from those six federations).

### Zak (2021) Game-Level Replication v2 — Registered 2026-12-06 before computing

Supersedes the event-level Z1–Z4 above (which used a non-comparable estimand).
Uses Zak's OSF data subset and game-level design.

**R1:** On the OSF subset, re-implementation of Table 2A col 3 reproduces the
  published coefficient within 0.005 (or the report states why it cannot).
**R2:** The symmetric travel effect t (average of m_AB + m_BA over fed pairs)
  is below 0.005 with CI including 0, at game level (OSF) and event level (our data).
**R3:** Pairwise rating gaps d (m_AB − m_BA)/2 are positive for IND and CHN
  against European feds and correlate positively with offsets from
  report/regional_calibration_final.md.
**R4:** For games where both players' federations are European, the Abroad
  coefficient (Zak col 3 spec) has a CI including 0.

### Zak v2c — Empirical binned curve (registered 2026-12-06 before computing)

**Reference curve:** Empirical mean score by 25-point bins of Elo difference
(white perspective, capped ±800, colour included), fitted on a random half of
local-vs-local games, evaluated on the other half.

**Verdict rules:**
- Functional form explains the effect if binned-curve Col 4 estimate < 0.007
  with upper CI < 0.015.
- Otherwise: "reduced but not explained."
- Travel effect absent if binned-curve t has CI within ±0.005.

### Zak final reference numbers (tag: zak-final, for independent replication)

Colour-aware expected-score curve (empirical, white perspective, 25-pt bins,
±800 cap, fitted on random half of local-vs-local games, seed 123).

| Metric | Value |
|--------|-------|
| Ordered-pair FE, no controls, colour-aware curve | +0.022 [+0.011, +0.033] |
| Symmetry t (threshold 30, 64 pairs) | +0.011 [+0.005, +0.017] |
| Identity check gap | 0.0003 (PASS) |
| Symmetry t (threshold 100, 14 pairs) | +0.010 [+0.001, +0.020] |
| Symmetry t (threshold 50, 32 pairs) | +0.011 [+0.004, +0.018] |

### Zak v2d — Identity and control ladder (registered 2026-12-06 before computing)

**Identity check:** On the common sample (154 fed pairs, ≥30 games each direction),
ordered-pair FE with binned offset and NO controls: coefficient / 2 must equal
symmetry t within 0.002. If not, stop and report as a bug.

**Conditioning-artefact rule:** If the no-control ordered-pair coefficient is near
zero (CI includes 0) and the Abroad coefficient reappears only when the
host-country prior-games control is added, the residual is classified as a
conditioning artefact of that control. Otherwise it stands as unexplained.

### EX-4b amendments (registered 2026-12-05 before computing steps 3–5)

**Step 3 — H4 reform (now testable after chg reconstruction):**
India's within-player abroad−home difference in the 12 months before March 2024
versus the 12 months from June 2024. Same for China.
**H4 PASS** if: (pre − post) point estimate > 0 AND lower CI > 0.

**Step 4 — Timing control:**
For each Indian player-trip (event in Europe), take the same player's home
events in the 90 days before and 90 days after.
Report mean residual: home-before, abroad, home-after, with CIs.
**Register:** A pool-based rating miscalibration predicts abroad > home-before
AND abroad > home-after, with home-after close to home-before.
Pure improvement (learning from abroad) predicts home-after elevated toward
the abroad level.
**PASS** if: abroad CI excludes home-before AND home-after is not elevated
to abroad level (home-after overlaps with home-before).

**Step 5 — Rating-point offset:**
For IND and CHN players in European events. Fill prior_rating from last
published standard rating before event. Find d (0–200, step 5) that zeroes
mean residual using FIDE expected-score table. Bootstrap CI.
By age band and period (2013–2019, 2020–Feb 2024, Jun 2024+).
Approximate: only average opponent rating known.

---

## Definitions

- **Residual per game** = chg / (K × n), standard time control, n ≥ 5.
- **Abroad** = host federation ≠ player's federation.
  For H1–H3 "abroad" specifically means hosted in Europe.
- **Within-player difference** = mean(residual abroad) − mean(residual at home),
  same player, same calendar year, requiring ≥ 1 event of each type.
- **Odd half** = last hex digit of player_hash is odd (1,3,5,7,9,b,d,f).
- **Bootstrap** = player-clustered Poisson(1) weights, 2,000 replications
  in batches of 200, point estimate from the same function (unweighted mean).

## Hypotheses

### H1 — India within-player difference
- **Test:** within-player difference > 0, pooled over ages.
- **Threshold:** point estimate ≥ +0.05.
- **PASS** if: lower bound of 95% CI > 0 AND point estimate ≥ 0.05.
- **Also report:** by age band (<16, 16–20, 21–40, 41+).
- **Exploratory (even half):** +0.106 [+0.095, +0.116] (1,820 pairs).

### H2 — China within-player difference
- **Test:** within-player difference > 0.
- **PASS** if: lower bound of 95% CI > 0.
- **Exploratory (even half):** +0.051 [+0.028, +0.075] (257 pairs).

### H3 — European baseline ≤ 0
- **Test:** within-player difference for European players travelling
  within Europe (all pairs of European federations) is ≤ 0.
- **PASS** if: upper bound of 95% CI ≤ 0, OR point estimate ≤ 0.
- **Headline number:** India's difference (H1) minus this baseline.
- **Exploratory (even half):** GER→FRA = −0.037 [−0.055, −0.020].

### H4 — Reform effect on India
- **Pre-period:** events with start_date < 2024-03.
- **Post-period:** events with start_date ≥ 2024-06.
- **Test:** India's within-player difference post < pre.
- **PASS** if: (pre − post) > 0 AND lower CI > 0.
- **Exploratory:** pre = +0.102; post: insufficient data.

### H5 — Myanmar negative control
- **Test:** Myanmar players' mean residual abroad, minus age × rating × year
  baseline for all travellers, is ≤ 0.
- **PASS** if: upper bound of 95% CI ≤ 0.
- **Exploratory:** adj_resid = −0.126 (n=10, CI includes 0).

### Report-only (no pass/fail)
- UZB, KAZ, VIE, IRI within-player differences (expected null).

## Rating-Point Offset

For IND/CHN players in European events, find d (0–200, step 5) that zeroes
the mean residual: adjusted_expected = 1/(1 + 10^(−(prior_rating + d − rc)/400)),
adjusted_residual = (w/n) − adjusted_expected. Report d with bootstrap CI,
by age band and period (pre-March 2024, from June 2024).

**Caveat:** rc is average opponent rating, not individual opponents.

## Open Items (descriptive, both halves)

**A) Netherlands:** games/player/year, age at first rating, share in league/team
events (patterns: "competitie", "KNSB", "league", "mannschaft", "liga", "klasse"),
vs GER, BEL, DEN, SWE.

**B) June 2024 batch:** year of last rated game, year of qualifying event,
federations. Whether they are old conditional titles confirmed in bulk.

---
---

# FIDE Integrity Screen — Registered Criteria

## Stage 1: Descriptive (panel-only, no report data)

*(Completed; see report/fide_screen_stage1.md. Gate FAIL — flags driven by K=40 young players.)*

## Stage 2: Tournament-Level (report data from Layer B)

**Deliverable**: A ranked list of 100 tournaments with composite integrity scores and component z-values, plus a null for each component. Re-runnable as the crawl grows (idempotent). All outputs at tournament/federation/arbiter level; no player-level lists leave core/.

**Data**: `core/fide_tournament_results.parquet` (rc, rp, w, n, chg per player per tournament) joined to Layer A panel (`core/fide_player_month_deltas/`) for historical distributions.

### Component scores

#### (a') DONOR UNDERPERFORMANCE

For each tournament, identify "established" players:
- K ≤ 20 (from Layer A, matched by player_id_hashed + nearest list_date)
- ≥ 100 rated games cumulative (from Layer A)
- Age ≥ 20 (from birth_year)
- Rating stable within ±50 over the previous 12 monthly lists

For each established player in the tournament, compute `rp − rc` (tournament performance minus their rating). Compare to that player's own historical `rp − rating` distribution from other tournaments in the results table.

**Personal z** = (this_rp − this_rc − mean_historical) / sd_historical.

**Tournament donor score** = count of established players with personal z < −1.5.

**Statistic (v2, replacing rp-based personal z)**: Per established player per tournament:
- Require n >= 5 for the player to count (excludes team-match single-round artefacts).
- residual = w - sum_i E(player_rating - opponent_rc_i), using the FIDE expected-score table with 400-pt cap, times n games at the tournament's rc.
- variance = n * p_hat * (1 - p_hat), where p_hat = E(rating - rc).
- player_z = residual / sqrt(variance). Floor variance at 0.1 to avoid degenerate cases.
- Tournament statistic: sum of (player_z)^2 for all established players with player_z < -1.5.

**Calibration (v2)**: Simulation-based p-values.
- For each tournament, simulate 1,000 fields: each established player draws w ~ Binomial(n, p_hat), compute the same tournament statistic.
- p-value = share of simulations >= observed statistic.
- Validate: p-value histogram should be approximately uniform on a random 5% holdout.
- Apply Benjamini-Hochberg at 5% on the remaining 95%.
- Target: flagged share well under 2%.

**Team-event handling**: Tournaments where >50% of players have n <= 3 are classified as team events. Score them separately; exclude from the individual-event donor component.

Reported separately for standard vs rapid/blitz (inferred from event_name keywords).

#### (a'') BENEFICIARY–DONOR LINK

Within flagged tournaments (from a'):
- **Beneficiaries**: players with rp − rc > +150, or rp within [threshold, threshold + 25] of a norm line (2200, 2300, 2450, 2600).
- **Inference from rc**: if a beneficiary's rc is close to the donors' ratings (within 100 points), and the donors' shortfall (w below expected for their rating vs rc) is of similar magnitude to the beneficiary's excess, mark "consistent pairing".
- This is the **strongest single flag** — it implies the donor underperformance flowed to the beneficiary.

#### (a''') RECIPROCITY ACROSS EVENTS

For player pairs co-appearing in ≥ 3 tournaments in the data:
- Test whether large underperformance (personal z < −1.5) alternates between them across events (A donates in T1, B donates in T2).
- **Null**: random pairs with the same co-appearance count from a degree-preserving rewired bipartite graph (1,000 rewirings).

#### (b) THRESHOLD BUNCHING (v1, replaced by b-v2)

*(v1 polynomial counterfactual failed its placebo test: significant excess at 2350 and 2700.)*

#### (b-v2) NORM-THRESHOLD BUNCHING — score-gap design

**Hypotheses** (registered 2026-11-13 before computation):
- **H1**: Among norm-eligible performances (standard, n >= 9), players who do not yet hold
  the relevant title ("treated") show excess mass at gap = 0 (exactly meeting the required
  score) relative to gap = -0.5 (falling one half-point short), compared to players who
  already hold the title or higher ("control").
- **H0**: The treated/control log odds ratio at (gap=0 vs gap=-0.5) is zero.
- **Placebo**: The same statistic at non-norm lines (2350, 2500, 2550, 2700) is
  indistinguishable from zero. If any placebo line is significant, the test does not count.

**Running variable**: gap = w - w_req, where w_req is the smallest score (half-point steps)
such that rc + dp(w_req/n) >= L. Gap in [-3, +3] half points. Rows where the line is out
of reach (w_req > n or w_req <= n/2 - 2) are excluded.

**Treatment/control**:
- IM (2450): treated = no IM or GM title; control = has IM or GM.
- GM (2600): treated = no GM title; control = has GM.
- WIM (2250): treated = women without WIM/WGM/IM/GM; control = women with WIM or higher.
- WGM (2400): treated = women without WGM/IM/GM; control = women with WGM or higher.
- Placebo lines: treated/control split uses the nearest real line's title.

**Inference**: Poisson-bootstrap CI (2000 replications) on the log odds ratio, clustered
by tournament. Batched in groups of 200, computed on bin-count matrices (no row-level loops).

**Robustness**: n >= 9 vs n >= 10; control restricted to +-100 rating of treated median;
excluding last 12 months before title acquisition.

**Heterogeneity** (only if H1 passes and placebo passes): round-robin vs swiss, three
time periods (pre-July 2014, July 2014-Feb 2024, Mar 2024+), top 10 federations.

**Honest-play caveat**: A player who has already secured a norm may legally take draws,
creating mass at gap = 0. Results-level data cannot separate this from arranged results.
Round-by-round crosstables would be needed to distinguish.

#### (c) CLOSED-GROUP STRUCTURE

Build player–tournament bipartite graph for loaded periods. Project to player–player co-participation. Per tournament, compute share of players who co-appear in ≥ 3 other tournaments with ≥ 50% field overlap.

**Null**: degree-preserving rewired bipartite graph (100 rewirings).

#### (d) PERSISTENCE (beneficiaries only)

For players with large positive chg in tournament T (from results or imputed from rp − rc), their change_per_game over the next 12 months from the Layer A deltas panel. Legit gains persist; fabricated ones revert.

**Tournament-level**: mean subsequent reversal of its large-gain players.

**Null**: matched players from same (age band, K, rating band) stratum.

#### (e) METADATA

Per tournament:
- Arbiter and organiser repetition across flagged events (hash-level)
- Unrated-player share (players with rc = 0 or missing)
- Event size
- Rapid/blitz vs standard (from event_name keywords)

#### (b-v3) NORM-THRESHOLD BUNCHING — curvature statistic K (replaces b-v2)

**Registered 2026-11-13 before computation.**

**Why v2 failed**: (1) Poisson bootstrap was buggy — CIs did not contain the point
estimates (e.g. point −0.234, CI [+2.505, +2.597]); (2) titled players are not a
valid control because their own rating sits near the line, making the treatment/control
contrast confounded. The raw treated share falls smoothly through gap = 0 (IM: 7.11%
at −0.5, 5.91% at 0) with no visible bunching.

**Statistic**: For a line L, define c(g) = count of treated performances at gap g.

K(L) = log c(0) − log c(−0.5) − 0.5 × [(log c(−0.5) − log c(−1)) + (log c(+0.5) − log c(0))]

K > 0 means excess mass exactly at the norm line relative to what the local log-count
slope predicts ("curvature"). K = 0 means the count at gap = 0 lies on the line
connecting gap = −1 and gap = +0.5 (log scale).

**H1**: mean K over real lines (IM 2450, GM 2600, WIM 2250, WGM 2400) minus mean K
over placebo lines (2350, 2500, 2550, 2700) > 0, with a tournament-clustered
Poisson bootstrap CI.

**Decision rule**: if the CI for (mean K_real − mean K_placebo) includes zero, the
bunching approach is closed as a null.

**Treated definition** (same as v2):
- IM (2450): no IM or GM title at tournament time
- GM (2600): no GM title
- WIM (2250): women without WIM/WGM/IM/GM
- WGM (2400): women without WGM/IM/GM
- Placebo lines: use the nearest real line's title split

**Running variable**: gap = w − w_req, where w_req = smallest score in half-point
steps with rc + dp(w_req/n) >= L. Rows where the line is unreachable (w_req > n or
w_req < 0) are excluded. Gap restricted to [−3, +3] half points.

**Inference**: Poisson(1) bootstrap, one draw per tournament per replication (same
weight for every cell of that tournament), 2000 replications in batches of 200 via
numpy matrix multiply. Point estimate computed with the SAME function using weights = 1.
Hard check: bootstrap median within 0.1 SE of point estimate and CI contains point
estimate; else exit non-zero.

**Stratification** (reported alongside pooled):
- By n: 9, 10–11, 12+
- By prior rating distance to line: rc_band = floor((rc − L) / 100) × 100

**Heterogeneity** (real-minus-placebo reported separately):
- Round-robin vs Swiss/other
- Three periods: before July 2014, July 2014 – Feb 2024, Mar 2024 onwards

**Power**: report the smallest excess at gap = 0 (as a percentage of the observed
count there) that this test would detect with 80% power, derived from the bootstrap SE.

**Output**:
- Full treated gap table from −3 to +3 for all 8 lines
- K for each line, pooled and stratified
- Real-minus-placebo difference with CI, overall and by format/period
- Power statement
- `report/fide_bunching_v3.md`

#### (b-v4) NORM-THRESHOLD BUNCHING — robustness and donor test (follows b-v3)

**Registered 2026-11-14 before computation.**

**Motivation**: v3 found real-minus-placebo K = +0.034 overall, +0.189 in round-robins,
+0.002 in Swiss. But placebo 2700 has K = +0.150 (as large as the real lines), and the
claim that the effect "disappeared after July 2014 anti-cheating measures" is unsupported
(July 2014 is a K-factor rule change, not an anti-cheating measure). v4 investigates
whether the K signal is a mechanical artefact (sawtooth, dp-table convexity) or reflects
genuine bunching, and tests the donor-underperformance prediction.

**Step 1 — Format-specific K for all 8 lines**: Per-line K computed separately within
round-robins and within Swiss, all 8 lines, with tournament-clustered Poisson bootstrap
CIs and cell counts. Question: is the 2700 placebo effect also confined to round-robins?

**Step 2 — Off-line placebo (sawtooth test)**: Compute K centred at gap offsets −1,
−0.5, +0.5, and +1 for the four real lines, restricted to round-robins. If K is
significantly non-zero away from gap 0, the statistic is picking up a periodic
(sawtooth) pattern in the log-count curve, not genuine threshold bunching. Additionally,
split K at gap 0 by whether w_req is a whole number or a half-integer, and by odd vs
even n. Report all with CIs.

**Step 3 — 2700 diagnosis**: Recompute the 2700 placebo K excluding tournaments with
mean rc >= 2650 ("low-rc"), and separately for those tournaments only ("high-rc").
For each group, report the share of treated performances where gap = 0 corresponds to
a 50% score (w_req = n/2), and the share where w_req is integer vs half-integer.

**Step 4 — Period × format**: K real-minus-placebo for round-robins only in the three
periods (pre-Jul 2014, Jul 2014 – Feb 2024, Mar 2024+). Bootstrap test of the
difference between period 0 and period 2. Report the number of round-robin
norm-eligible performances per period.

**Step 5 — Donor test (H2)**: For each round-robin tournament with at least one treated
player at gap in {−1, −0.5, 0, +0.5} for the IM (2450) or GM (2600) line:
- Take the players in the same event who already hold that title or a higher one.
- Compute their mean chg (FIDE rating change from the tournament).
- Compare events where the norm-seeker finished at gap 0 or +0.5 ("made it") with
  events where the norm-seeker finished at −0.5 or −1 ("missed").
- **H2**: titled players' mean chg is lower (more negative) in "made it" events than
  in "missed" events, consistent with donors underperforming to assist the norm-seeker.
- Tournament-clustered Poisson bootstrap CI on the difference in mean chg.
- Control for field size and average rc by inverse-probability reweighting: weight
  "missed" events to match the "made it" distribution over (field_size, rc_band of 50).
- **Placebo**: repeat the same comparison at the 2350 and 2550 placebo lines; these
  must show no significant difference (no reason for titled players to underperform
  at non-norm thresholds).

**Decision rules**:
- If step 2 shows K significantly non-zero at off-line gaps, the K statistic is
  measuring a sawtooth artefact, not threshold bunching — close as artefact.
- If step 3 explains the 2700 anomaly (e.g. it is confined to high-rc tournaments
  where all scores map to gap 0), document and exclude 2700 from placebo set.
- If step 5 shows H2 with the placebo null, this is the strongest evidence that
  the round-robin bunching reflects donor underperformance (manipulation).
- If step 5 shows no difference, the bunching remains consistent with the honest-play
  alternative (players legally drawing after securing a norm).

**Output**: `report/fide_bunching_v4.md` with a verdict line for each of: sawtooth
(step 2), 2700 explained (step 3), period decline in round-robins (step 4), donor
test H2 and its placebo (step 5). A paragraph on what remains untestable without
round-by-round crosstables.

#### (EX-1) EXPLORATORY: Strategic Behaviour in FIDE Chess

**Registered 2026-11-14. EXPLORATORY — even-hash half only; odd half reserved for confirmation.**

Three analyses of strategic behaviour (not fraud):
- **(A) Rating calibration**: Residual per game = chg/(K*n) by age, rating, rating-rc, year.
  Reform comparisons: March 2024 (adult shortfall) and July 2014 (K=40).
- **(B) Titles as option**: Activity (games/month, play probability) vs distance to title
  threshold. Discontinuity at crossing. Real vs placebo thresholds.
- **(C) Protecting rating**: Play probability vs (current - personal peak). Activity near
  round-number ratings (x00). Share of adult games in youth-heavy events over time.

Data: Layer A std monthly panel + tournament results joined for prior rating, K, birth_year.
Title spans built from Layer A. Split: even last hex digit of player_hash = explore.

#### (f-v2) REPEAT-SELLER TEST v2 — corrected norm-event definition

**Registered 2026-11-14 before computation.**

**Why v1 failed**: v1's closed definition (field_size <= 12 AND every player's n ==
field_size-1) was too strict — it missed events with byes, withdrawals, or unrated
opponents. Only 87 of ~3K named norm events were flagged; only 6 titled players had
>=2 appearances in both norm and open events.

**Step 1 — Known-positive check**: Search tournament names for patterns known to be
norm events: "First Saturday", "Elso Szombat", "Vezerkepzo", "Third Saturday", "norm",
"GM norm", "IM norm", "GM-A", "IM-A", "GM Round Robin", "IM Round Robin", "Charlotte",
"Saint Louis Norm", "Marienbad", "Djenovici". Report counts. Test whether >= 80% are
flagged under the v1 definition; if not, the definition is broken.

**Step 2 — Revised definition**: closed = field_size 6–14 AND median n >= field_size-3
(tolerates byes/withdrawals); also accept double RR (median n >= 2*field_size-6).
norm_event = closed AND >= 1 untitled player with attainable IM or GM norm (w_req <= n)
AND >= 2 players holding IM or GM. Re-check: >= 80% of known-positive names flagged.

**Step 3 — Counts**: Norm events per year. Distribution of norm-event appearances per
titled player (median, p90, p99, max). Expect long tail with players above 20.

**Step 4 — Repeat-seller test**: Per titled player with >= 8 norm-event AND >= 8 open
(field >= 30) appearances: gap_i = mean(chg/n in norm) - mean(chg/n in open). Null:
permute norm/open labels within 5-year windows, 1000 times. Test 1st and 5th percentile
tails. Placebo: closed non-norm events. Control: also compare against closed non-norm
for the same player where available.

**Step 5 — Pairwise results probe**: For 10 titled players with many norm-event
appearances, fetch FIDE profile calculation pages for one period containing a norm
event. Extract opponent + result pairs. 30 requests max, 1/s. Report whether data
contains per-game opponents and estimate requests for full coverage.

**Step 6 — Known cases (verified)**: Only cases with a URL to an official FIDE document
explicitly concerning manipulated/fictitious/annulled tournaments or revoked norms.
No engine cheating, no online. Match survivors to tournament_ids by name+federation+date.

**Decision rules**:
- If step 1/2 known-positive check < 80%, stop and report.
- If step 4 H3 passes and placebo is null, seller screen is open.
- If step 4 H3 fails, seller screen is closed.

#### (f) REPEAT-SELLER TEST v1 — SUPERSEDED by f-v2

**Registered 2026-11-14 before computation.**

**Motivation**: Bunching (b-v3/v4) is closed due to a sawtooth artefact. This test
takes a player-level approach instead: if titled players systematically "donate"
rating points in norm events (closed round-robins where untitled players can earn
norms), they should show worse chg per game in norm events than in open (Swiss >=30)
events, after controlling for ageing. The test does not rely on the gap statistic.

**Data**: `core/fide_tournament_results.parquet` joined to `core/fide_tournaments.parquet`
for time control (type_code = 's'), field size, and event classification.

**Step 1 — Build titled-events table**: For players holding GM or IM at tournament time,
standard time control, n >= 7. Classify each tournament as:
- **closed**: field_size <= 12 and every player's n equals field_size-1 or 2*(field_size-1)
- **norm_event**: closed, and at least 2 untitled-for-that-level players whose required
  IM or GM norm score was attainable (w_req <= n)
- **open**: not closed, field_size >= 30

**Step 2 — Per-player gap**: For each titled player with >= 8 norm_event appearances AND
>= 8 open appearances: gap_i = mean(chg/n in norm_events) - mean(chg/n in open_events).

**Step 3 — H3 test**: Null: for each player, permute norm/open labels across his own events
1,000 times within 5-year windows to control for ageing. Test whether the observed
distribution of gap_i has a heavier negative tail than the permutation null:
- Compare 1st and 5th percentiles of the observed gap_i distribution to the permutation
  null's distribution of those percentiles.
- Report the share of players below the null's 1st percentile (with CI).

**Step 4 — Placebo**: Repeat with closed events that are NOT norm events (no norm-eligible
untitled players, e.g. all-GM invitationals). The tail must not appear there.

**Step 5 — Concentration** (if H3 passes): Report share of norm-event appearances by
tail players, number of distinct federations/cities they cluster in, and whether
norm-seekers who finished at or above w_req faced tail players more often than those
who missed (tournament-clustered CI). Aggregates only.

**Decision rule**: H3 passes if the observed 5th percentile is below the null's 2.5th
percentile of 5th percentiles, AND the placebo shows no such tail. If H3 fails, report
it plainly and close the seller screen.

#### (g) GAME-LEVEL DATA FEASIBILITY PROBE

**Registered 2026-11-14 before computation.**

Probe whether FIDE serves round-by-round pairings for norm_event tournaments.
Test 20 tournament_ids spread across years, max 40 HTTP requests at 1 req/s.
For each: HTTP status, whether content contains TRF-style per-round lines, and size.
Report share with usable pairings by year and estimate total requests needed.
Do NOT start a crawl.

#### (h) KNOWN CASES — documented manipulation

**Registered 2026-11-14 before computation.**

Search for officially documented FIDE Ethics/Disciplinary Commission decisions and
Qualification Commission notices on fictitious/manipulated tournaments, annulled events,
and revoked norms/titles. Record in raw/fide/known_cases.csv (event name, federation,
dates, source URL). Match to tournament_ids. Report match count. If Part 1 produced
tail players, report whether known-case tournaments contain them at a higher rate.

#### (b') NORM-THRESHOLD BUNCHING (v5, replaces b) — SUPERSEDED by b-v3

**H1**: Among norm-eligible performances there is excess mass just above a title-norm line relative to just below.

**Norm-eligible**: standard time control, n >= 9 games, player without that title at the time of the tournament. Lines: 2450 (IM norm), 2600 (GM norm), 2250 (WIM norm), 2400 (WGM norm).

**Method**: Estimate density of (rp_computed - line) in 10-point bins from -150 to +150. Fit a smooth polynomial (degree 4) to the density excluding the window [-30, +30]. Compute:
- Excess mass = observed count in [0, +30] minus polynomial prediction for [0, +30]
- Missing mass = polynomial prediction for [-30, 0) minus observed count in [-30, 0)
- Bootstrap CIs clustered by tournament (1000 resamples).

**Placebo test**: same procedure at lines 2350, 2500, 2550, 2700 (no norm exists). These must show no significant jump.

**Heterogeneity**: by event format (round-robin <= 12 players vs open Swiss), by federation group, and before/after March 2024.

**Donor-bunching link (b'')**: For performances in [0, +30] above a line: compare same-event established-player donor z-scores and norm-earner's 12-month rating persistence with performances in [-30, 0). Manipulated norms predict more donor underperformance and worse persistence just above the line.

### Composite score

Rank-sum of (a'), (a''), (a'''), (b), (c), (d) z-scores per tournament. Top 100 reported.

### Validation

- Report age/K composition of the top 100 vs the full base: top-100 should NOT be dominated by youth championships or K=40 fields.
- Report share of top 100 flagged by donor side alone (a', a''') vs beneficiary side alone (b, d) vs both.
- "Both" list is the highest-priority reading list.

### Output

- `report/fide_screen_stage2.md`: top 100 tournaments, component z-values, validation tables
- `core/fide_tournament_scores.parquet`: all scored tournaments with component values
- Re-runs automatically at each 25% crawl milestone (idempotent)
