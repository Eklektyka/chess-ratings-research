# chess_data DECISIONS LOG

## 2026-12-08 Chase study: HuggingFace UTCTime null issue

The Lichess/standard-chess-games HuggingFace parquet mirror has UTCTime null for 99.9%
of games (1,402,138 / 1,404,031 in the first 2025/09 file). The first few hundred rows
have valid times; the rest do not. Without game-start timestamps, session construction
(consecutive games by one player within a gap) is impossible.

Options:
1. Download .zst PGN from database.lichess.org — has all timestamps, but ~30GB compressed,
   ~40 hours at this connection speed.
2. Lichess API — rate-limited, impractical for bulk data.
3. Use a different HF dataset format or partition.

Decision: need to run a .zst download overnight. The chase_stage0.py script already has
the processing pipeline; only the data source needs to change.

## 2026-12-07 Zak v2d identity-check reconciliation

v2d continued past a registered identity-check failure (gap 0.010 > 0.002).
v2e reconciliation: the asymmetry of the empirical binned curve (mean |gap| 0.033)
was the sole source. Symmetrising the curve (forcing curve(d)+curve(-d)=1) closes
the gap to 0.0002. With the symmetrised curve: t = +0.011 [+0.005, +0.017] —
a genuine positive symmetric travel effect, overturning the v2c/v2d t ≈ 0 finding.
v2d decomposition and verdict are now REPLACED by v2e results.

## 2026-12-05 Confirmatory Study (EX-4, odd half)

### Registration
Committed as EX-4 before examining any odd-half data. Five hypotheses.

### Deviations
1. **Rating-point offset not computed.** Odd-half event_resid rebuilt from raw results
   lacks prior_rating (the original event_residuals.parquet was even-half only).
   K was assumed K=20 for all odd-half players. Within-player design makes K cancel
   (same player, same K).
2. **H4 and H5 untestable.** chg column is unpopulated for 2024-2025 in FIDE results.
   No valid post-March-2024 residuals on the odd half.
3. **UZB and KAZ significant on odd half** (exploratory: null). Not pre-registered;
   reported as descriptive surprise.

### Results
H1 India PASS +0.106 [+0.096, +0.117]; H2 China PASS +0.060 [+0.043, +0.078];
H3 EUR baseline PASS −0.001 [−0.003, +0.001]; H4 FAIL (no data); H5 FAIL (no data).
Headline: IND − EUR = +0.107 [+0.096, +0.118].

## 2026-12-05 Exploratory Study Corrections (v3)

### Fix 1 — Left-censoring
- 25.1% of players (75,608) have first_list_date = 2012-09 (panel start). These are
  pre-existing players, not newcomers. Pre-2012 data unavailable (clone failed).
- Restriction: all "first rated" cohorts now require first_list >= 2013-06.
- Cohort-eligible: 220,000 / 300,810 (73.1%).

### Fix 2 — Part B FM direct share corrected
- 3,102 FM holders had title first appearing on 2012-09 (censored).
- FM direct: 48.1% → 38.5% (−9.6 pp). CM: 65.9% → 66.5% (+0.6 pp). WCM/WFM unchanged.

### Fix 3 — Part D redone
- Outcome changed to ≥6 lists at 2000+ within 10 years (was peak ≥ 2000).
- Coverage lowered to ≥200 players; smaller feds pooled by sub-region.
- Pool-supply controls (pct_2000, share_abroad) narrow NED by 1.7 pp.
- D6 abroad residual baseline-subtracted: NED is now zero, v2 "home inflation" withdrawn.

### Fix 4 — Part C within-player
- IND within-player (abroad − home): +0.106, all ages significant including adults +0.090.
- CHN: +0.051, significant. UZB/KAZ/VIE/IRI: not significant within-player.
- GER→FRA neutral pair: −0.037 (universal home-field advantage).

### Fix 5 — 2024 anomalies
- CM/WCM spike is June 2024 (671/232), not March. Zero crossed floor via March adjustment.
- Spike is administrative batch processing of pending direct titles.
- Transfer spike: 77 from CUR↔AHO code change; 26 UKR↔GER war-related.

## 2026-12-05 Exploratory Study (Titles, Floors, Regions)

### Step 0.1 — FIDE Title Regulations (verified from handbook.fide.com)
Sources: B012024 (Title Regulations) and B01DirectTitles2026 (Direct Titles Table).
Saved under raw/fide/direct_titles/.

**Direct title minimum ratings (Section 0.6.2):**
GM 2300, IM 2200, FM 2100, CM 2000; WGM 2100, WIM 2000, WFM 1900, WCM 1800.
These are the PUBLISHED/INTERIM rating thresholds — a player meeting the rating
gets the title directly without norms. Confirmed: matches the expected values.

**Norm-based title minimum ratings (Section 1.5.3):**
GM 2500, IM 2400, WGM 2300, WIM 2200. FM/CM/WFM/WCM are direct-only (no norms).

**30-game condition (effective 1 January 2024):**
"For ratings achieved after 1st January 2024, the player must at that time have
played at least 30 rated games." This is new — before 2024, reaching the rating
was sufficient regardless of game count.

**Olympiad exemption:** The 30-game condition does NOT apply to direct CM/WCM
titles earned at the Open and Women's Chess Olympiads.

**Event types awarding direct titles (for tournament name matching):**
1. Olympiad (Open + Women's)
2. Continental Individual + Team championships
3. Zonal / Sub-zonal (FIDE uses "Regional" for these)
4. World Youth (U7–U18) + Continental/Regional U18
5. World Junior (U20) + Regional U20
6. World Schools Chess Championship
7. World Amateur (<2300, <1700)
8. World Senior (>65, >50)
9. ASEAN championships (U8–U20)
10. Arab Individual championships
11. Commonwealth championships
12. Francophone championships
13. Iberoamerican championships
14. Oceania (falls under Regional/Continental for zone 3.5)
15. Disabled World championships

**Rating floors (for Part B classification of "direct" titles):**
A title is considered "direct" (rating-based, not norm-based) when the holder's
peak rating within 12 months of title date is below the NORM-BASED requirement:
- CM direct if peak < 2200 (norm-based IM requires 2400, but CM has no norm path;
  the meaningful threshold is whether peak stays below the NEXT title's direct
  requirement, i.e. FM 2100... but actually CM/FM are direct-only titles, so the
  question is whether they were earned via rating alone vs event achievement)
- Revised: for Part B, "direct" = title acquired by meeting the minimum rating
  threshold, as opposed to being awarded at a specific event. Classification will
  use: if no matching direct-title event within 12 months before title date AND
  rating >= minimum at title date → rating-based direct title.

## 2026-11-07 Setup
- **Layer order**: A, C, D, B as specified (fast layers first, FIDE crawl last).
- **Salt**: generated 32-byte hex salt for player hashing, stored in .salt (gitignored).
- **Privacy**: raw/ and .salt gitignored; core/ uses sha256(FIDE_ID + salt) or sha256(lichess_username + salt).
- **Disk budget**: 30 GB cap; 81 GB free on C: — comfortable margin.
- **Bash budget**: 150 commands total; using Python scripts for heavy lifting to stay within budget.

## Layer A Decisions
- Skipped anujdahiya24/FIDE clone (956 MB repo) — fideratings.com API covers all dates from 1967 to present including std/rpd/blz since 2012-08. 569 downloads at 1 req/sec = ~10 min vs multi-hour clone + parse.
- Only fetching 2001-01 onward as specified (ignoring pre-2001 lists also available).
- robots.txt at fideratings.com uses content-signal format, no explicit API rate limits or disallow rules. Respecting 1 req/sec and descriptive UA as specified.
- FIDE official archive (ratings.fide.com/a_download.php) only has ZIP files from ~2012-07 onward. Pre-2012 rating lists not available from this system.
- fideratings.com CSV API requires paid key (403). JSON API only returns top 100 per list (insufficient for full player-month table).
- Attempting GitHub clone of anujdahiya24/FIDE (956 MB) for 2001-2012 data as background task. If clone fails or takes too long, Layer A will proceed with 2012+ only and document the gap.
- Pre-2012 lists were quarterly (before 2009) and bimonthly (2009-2012), so only ~55 standard-only periods are missing.
- anujdahiya24/FIDE clone FAILED (network disconnect during 956 MB download — same slow connection affecting Layer C). Pre-2012 data not available. Layer A proceeds with 2012+ only.

## Layer C Decisions
- Most recent month: 2026-10 (31 GB compressed PGN). Streaming decompression via zstandard, batch writes every 1M games to manage 8 GB RAM.
- Will take several hours due to file size. Script writes batch parquets during streaming, merges and computes session IDs at end.
- Non-resumable per spec: if stream breaks, restart from scratch (max 3 attempts).
- ETA ~43 hours at current download speed (~190 KB/s for the 31 GB compressed file). Letting it run unattended alongside Layer B. If it fails after hours, a resumed run should try a smaller recent month.
- Filter stats at 500K: 61% kept (blitz+rapid), 38% dropped (wrong TC=bullet/classical/ultrabullet), 0.5% BOT, 0.25% abandoned.
- 2026-11-08 ~02:30: DNS outage killed Layer C (all 3 attempts exhausted) and D v2 Kalshi re-pull. Layer C batch files lost, must restart from scratch. Layer A and B survived (exponential backoff).
- 2026-11-08 ~03:35: Layer B MemoryError — Layer A parsing at 4.3 GB starved B of RAM on 8 GB machine. B crashed at 4,000 reports (checkpoint saved). Will restart after A completes and frees memory.

## Layer D Decisions
- Polymarket: chess markets found via keyword search in edge/core/markets.parquet (729K markets). Trades filtered from 62.7M-row trades file using streaming scan + asset_id filter (I10 compliant).
- Kalshi: 3344 markets across KXTITLEDTUESDAY (836) and KXTITLEDTUESTOP (2508). Auth uses RSA-PSS from env.env.
- Cross-venue matching: by normalized player last name + event date.
- Forward collector did NOT capture Titled Tuesday (confirmed by checking existing collector configs).

### Layer D Fix (2026-11-08 01:28)
- **Classification bug**: Original classifier put 72% of PM markets in "other". Root cause: only matched event-name patterns (world_championship, candidates, etc.), missed FIDE World Cup, Grand Chess Tour, Sinquefield Cup, Chess.com Classic, FTX Crypto Cup, and many others. Also had false positives: "Fidesz" (Hungarian politics matching "fide"), Counter-Strike, tennis Grand Slams. Fix: added 15 sub-categories, explicit false-positive blocklist, expanded player-name matching. Result: 663 markets (28 false positives removed), other_chess = 4.5% (was 72%).
- **Kalshi price bug**: Trade API returns `yes_price_dollars` (string like "0.0800") and `count_fp` (string like "23.48"), not `yes_price` (int cents) or `count` (int). Fix: map correct field names, parse as float. Volume now $54,100 (was $0).
- **Titled Tuesday on PM**: Confirmed absent via CLOB API 51-page exhaustive scan + edge markets full-text search. PM never listed Titled Tuesday. Cross-venue matching = 0 is correct (structural venue split).
- **Gate**: 1,109 Kalshi TT markets with trades across 11 event dates (Sep–Nov 2026).

### Layer D Fix v2 (2026-11-08 03:25)
- **PM Titled Tuesday discovered**: 56 events, 3,822 child markets across 14 event dates (Aug–Nov 2026). Found via Gamma slug enumeration (/events?slug=titled-tuesday-YYYY-MM-DD-{winner,topN}). Not in edge/core/markets.parquet (created after dump period). Not findable via CLOB /markets pagination or Gamma /events pagination (filtered by default category).
- **PM TT trades**: 0 from CLOB /trades endpoint (markets too new, no trade history served). Volume available from Gamma metadata only.
- **Kalshi re-pull**: Confirmed 836 KXTITLEDTUESDAY + 2,508 KXTITLEDTUESTOP. Earliest market open: 2026-08-25 (both venues started TT in late Aug 2026). Trade prices: yes_price_dollars (float string), count_fp (float string). 9,726 total Kalshi trades, $54K+ volume.
- **Cross-venue match**: 0 — PM child market questions use outcome text ("4?") not player names, preventing automated matching. Manual matching by event date is possible (14 PM dates, 11 Kalshi dates, overlap exists).
- **Gate v2**: PM TT 3,822 markets / 14 dates / 0 trades; Kalshi TT 1,110 markets with trades / 11 dates / 9,726 trades.

## Match Rate Diagnostic (2026-11-12 session 6)

Decomposition of 599,145 unmatched result players (200 sampled, raw FIDE IDs extracted from HTML):
- **(a) ID format mismatch**: 0% — hashing is identical in both layers
- **(b) Rapid/blitz only**: adds 13.8pp (42.1% -> 55.9%) but 0% of remaining unmatched are rpd/blz only
- **(c/d) Not in any 2012+ rating list**: 100% of sampled unmatched. Direct ZIP lookup confirms: 0/20 found in latest standard or rapid ZIPs. These are UNRATED PLAYERS — FIDE assigns them IDs when they register for rated events but they never appear on published rating lists (which exclude unrated).
- Not concentrated pre-2012: 87K unmatched in 2024, 100K in 2025. Problem grows because FIDE registration outpaces rating acquisition.

Fix: download FIDE's "players list including not-rated" for identity coverage. Unrated players are not "established" (no K, no games, no rating history) so they don't enter the donor computation. The match rate target (>= 95% identity) requires this list.
Impact on donor screen: none — only established players (K<=20, 100+ games, age>=20, stable rating) enter the computation, and all of those are rated by definition.

## Stage 2 v3 holdout FAIL (2026-11-13)

Simulation-based p-values with Binomial(n, E) model produced bimodal p-value distribution
(49.7% near 0, 32.3% near 1, KS p=0.0000). Root cause: the model variance is wrong.
Replaced with empirical approach:
- Residual = chg/K (FIDE's own rating change, uses correct tournament-time rating)
- chg coverage: 100% for 2002-2022, 91.5% 2023, 0% 2024-2025 (FIDE website stopped publishing chg)
- Fallback for 2024-2025: w - n*E(prior_rating - rc), validated mean diff +0.13 vs chg/K
- Bug (a) confirmed: v3 used latest rating instead of prior-list → +1.8 mean bias (fixed)
- Bug (b) not confirmed: -1.5 threshold was correctly applied; bimodality came from model, not threshold
- Standardisation: empirical percentile → normal score within bins (n, rating, rating-rc, tc, period)
- Null: resampling from same bins (no game simulation), 2000 draws

## Stage 2 Full Run (2026-11-12): issues found

Run completed on 15.9M rows / 379,781 tournaments. Five issues need revision:

1. **Donor calibration too loose**: 26.8% of tournaments flagged (65K/243K). Fisher-combined
   p-values under the normal-z assumption are too powerful when players have many tournaments.
   Fix: use a stricter threshold (BH at 0.1% or require minimum shortfall magnitude), or switch
   to a permutation-based null per tournament.
2. **link_z not z-scored**: `consistent_pairs * 2.0` produces raw counts up to 544 in large
   team events, dominating the composite. Fix: z-score link_z like the other components.
3. **Top flags are team championships** (French Nationale, Dutch Klasse): legitimate large team
   events where many established players underperform because they face weaker opponents in
   lower divisions. The screen needs a team-event filter or a division-aware null.
4. **Arbiter hash 9288783c895a on 100% of events**: parser returns the same hash for all
   tournaments — likely a metadata extraction bug. Arbiter/organiser parsing returns the first
   matching field in the HTML, which for these team events is the umbrella organiser, not
   the per-round arbiter. Needs investigation.
5. **Match rate 42.1%**: 787K rated players unmatched to Layer A. The delta partitions only
   cover standard-type lists; many result players may play only rapid/blitz (not in std panel).
   Fix: also load rpd/blz type partitions.

## Layer B Decisions
- Tournament dump from lichess-org/lila#18989 (GitHub attachment).
- Report crawl: 1 req/s to ratings.fide.com, priority order: recent 36 periods first, then 10% random sample, then remainder.
- Raw HTML cached to chess_data/raw/fide/reports_cache/, gzipped if cache exceeds 10 GB.
- Checkpoint every 500 pages in fide_report_coverage.parquet — fully resumable.
- This is the only step allowed to run for many hours.

## Stage 2 input diagnosis and repair (2026-11-08)

### Bugs found and fixed
1. **Parser column matching**: `Tit.` and `Chg.` headers in FIDE HTML not matched by parser tuples that lacked the period. Fixed: added `"Tit."` to _TITLE_COLS, `"Chg."` to _CHG_COLS. Result: chg went from 0% to 100% non-null.
2. **rp sparsity**: FIDE only computes rp for a subset of players. Fix: compute rp_computed = rc + dp(W/N) using the FIDE dp table (B02) for all rows with n > 0. rp coverage: 24% -> 100%.
3. **Tournament count**: re-parse found 21,676 tournaments (was 3,961 in the stale results parquet, which only had partial partition data). Full re-parse from 21,676 cached HTML files yielded 938,265 rows (was 175,693).
4. **Established player join**: result_players was built from res_rp (rp-non-null only, 35K players) instead of res (all, 321K). Fix: use full result set. Match rate to Layer A: 66.3% (the 34% unmatched are unrated/very new players).
5. **Closed-group (c) performance**: O(T×P²) nested loop took 43+ min and didn't finish. Rewritten with inverted player-to-tournament index + precomputed overlap partners. Runs in ~3 min.

### Funnel after fixes
- Result players: 321,842
- Matched to Layer A: 213,486 (66.3%)
- K <= 20: 92,521
- >= 100 games: 50,618
- Age >= 20: 47,735
- Stable +-50 over 12 lists: 46,607

### Stage 2 re-run results
- 21,676 tournaments, 938K rows, 100% rp coverage
- Donor (a'): 190,292 personal-z rows, 3,486 donor tournaments, 2,970 with >=2 severe
- Beneficiary-donor link (a''): 1,583 linked
- Reciprocity (a'''): 3,362 pairs, 2,387 tournaments
- Bunching (b): 21,676 scored
- Closed-group (c): 21,676 scored
- Persistence (d): 20,812 scored
- Top composite: 2,159.83
- Top 100: 89 donor-only, 2 benef-only, 9 both, 0 neither
- Non-established share: 64.3% (base 85.5%) — NOT youth-dominated

## Session 4 Decisions (2026-11-08 ~19:30)

### Task 1: Crawler speedup
- Rewrote fide_reports_crawl.py: 3 threaded workers + token-bucket limiter at 2.5 req/s total.
- Auto-degrade to 1 req/s for 30 min if 5-min error rate > 5% or median latency > 3s.
- Global pause on 429. Reloadable priority queue from core/fide_priority_tournaments.parquet.
- Test: 200 pages at 2.49 req/s, 0 errors, 0.12s median latency. Production: 2.35 req/s, ETA 44h (was 136h).
- Priority queue reverted to original order (recent-36 → sample → remainder). Stage 1 priority IDs not used (gate FAIL).

### Task 2: Tilt H2 empirical Bayes
- Players with ≥150 games. After-2-losses effect on session-start-Elo residual.
- 92.9% of raw between-player variance is sampling noise. tau² = 0.00108.
- Shrunk SD = 0.013, bootstrap CI [0.008, 0.018]. H2 FAIL (< 0.03). No personalisation support.
- H1 FAIL stands (positive tilt effect = regression to mean).

### Task 3: FIDE Screen v2 (permutation null)
- Strata: age band (<16, 16-20, 21-40, 40+) × K × 100-pt rating band × year.
- Thresholds = 99.5th percentile within stratum (not fixed cutoffs).
- Flags dropped from 120,944 (v1) to 22,888 (v2). Still 22,758 unique player-lists >> 2,000 gate.
- Top strata driving flags: <16 / K=40 / 1400-1600 / 2024-2026 = young beginners, not integrity signals.
- Gate FAIL: priority queue NOT updated. These are mechanical artifacts of K=40 volatility in young players.

## FIDE Integrity Screen Stage 1 (2026-11-08)
- Flag counts: a=47,573 (gain rate), b=50,959 (inflate-collapse), c=16,529 (threshold entry), d=5,883 (K=40 rocket). Total=120,944 across 601K std-type players, 2012–2026.
- 55.8% of flags are from under-16 players (sensitivity exclusion doesn't change ranking).
- Top anomalous federations: POL (7 of top 18), FID (federation-level events), IND, KAZ, SRI, TUR.
- POL 2020 z=27.16 is the strongest signal (COVID year — many flags may be from floor/inactivity effects).
- Floor-change years (2012, 2024) excluded from main ranking; reported separately.
- Tournament coverage: 0 reports crawled for flagged federations (tournaments parquet lacks federation column).
- Crawler updated to insert 142K priority tournament IDs (flagged years) after recent-36 slice.

## Layer C switched to 2016-03 (2026-11-08)
- Rewrote layer_c_lichess.py to accept month as CLI arg with speed test + two-step download fallback.
- Speed test: 0.22 MB/s — two-step mode activated (download .zst with resume, then parse).
- 2016-03 is ~1.5 GB compressed; ETA ~2h download + 15 min parse at current speed.
- Tilt gate will run automatically after Layer C finishes.

## Resume Point 2 (2026-11-08 second crash recovery)

Disk inventory at session start:
- **Layer D**: COMPLETE. 6 core parquets + README.
- **Layer A raw**: 506 ZIPs in fide_cache/ (2.4 GB). 281 per-ZIP parquets + 9 legacy batch parquets in parse_batches/ (4 GB). 225 ZIPs still need parsing. No merged output exists — previous OOM during global concat+dedup.
- **Layer C**: 60 batch files in raw/lichess/batches/ (~6 GB). No final output. Must restart (non-resumable per spec).
- **Layer B**: 4,089 HTML files in reports_cache/ (checkpoint at 4,000). Fully resumable.
- **System**: 15.7 GB RAM, 65 GB free disk, no Python processes running.

**Fix for Layer A OOM**: Rewrote layer_a_complete.py to partition the merge. Instead of loading all ~50M rows for a global dedup, it processes one (list_date, type) at a time: collects rows for that partition from source parquets, dedup within partition, writes to core/fide_player_month/list_date=YYYY-MM/type=std|rpd|blz/part.parquet. Peak memory ≈ one month's worth of players (~500K rows, ~100 MB). Deltas computed in year chunks with one-list overlap.

## Resume Point (2026-11-08 session crash recovery)

Previous session crashed. Inventory taken at resume:

**Layer D** (chess markets): COMPLETE and committed.
- core/pm_chess_markets.parquet (127 KB, 4,035 markets)
- core/pm_chess_trades.parquet (3.6 MB, 71,891 trades)
- core/pm_chess_event_match.parquet (35 KB)
- core/fide_tournaments.parquet (11 MB, 387,973 tournaments)
- core/fide_tournament_results.parquet (7.7 MB, 23,161+ results)
- core/fide_report_coverage.parquet (51 KB, checkpoint at 4,000)
- core/README_layer_d.md (4.2 KB)

**Layer A** (FIDE ratings): Downloads COMPLETE (506 ZIPs, 2.4 GB in raw/fide/fide_cache/). Parsing crashed with MemoryError at 300/506 ZIPs (37.9M rows accumulated in memory). No output parquet exists. Column detection for pre-2015 abbreviated headers (e.g. "dec13") was fixed in script but OOM pattern remains.

**Layer C** (Lichess games): Stream died at ~45% (batch 25 of ~56). 26 batch-pair files in raw/lichess/batches/ (6.2 GB). Per spec, non-resumable — must restart from scratch.

**Layer B** (FIDE reports): Crawled 4,000/387,973 reports (checkpoint saved). 4,089 HTML files in raw/fide/reports_cache/ (251 MB). Crashed with MemoryError when Layer A starved RAM. Fully resumable from checkpoint.

**Action plan**: Fix Layer A OOM (batch writes), restart Layer C detached, write standalone Layer B crawler and launch detached.


## Repeat-seller test v2 (2026-11-14)

**Definition gate**: FAILED. Both v1 (4.6%) and v2 (0%) norm-event definitions miss the
vast majority of known norm events (624 standard tournaments matched by name patterns
like "First Saturday", "Third Saturday", "norm", etc.). Root causes:
1. **Field size**: Many known norm events have field > 14 because FIDE's tournament dump
   combines multiple sections (IM-A, FM-B, etc.) under one event name/ID. Example:
   "Third Saturday Mix 200" has field=18 (two 9-player sections merged).
2. **Title sparsity**: The title column in fide_tournament_results is blank for ~99.6% of
   rows. In a typical 10-player norm event with 5 titled players, only 1-2 may have
   titles recorded. The >=2 GM/IM requirement fails for most events.
3. **Multi-section events**: "First Saturday" runs FM, IM, GM sections simultaneously.
   The dump merges them into one event with 15-22 players but varying n (FM players
   play 9 games, IM players play 9 games, but in different groups).

**Repeat-seller test**: H3 FAIL. 0 eligible players with >=8 norm + >=8 open events
(maximum norm appearances per player: 7, with only 51 norm events found).

**Pairwise probe (key positive result)**: 10/10 FIDE calculation pages
(ratings.fide.com/profile/<id>/calculations) contain per-opponent game results.
Pages are 100-500 KB, list every game with opponent name, rating, and result.
Full coverage of norm events would require ~442 requests (2 per player-period).
This is the only viable path to game-level analysis.

**Known cases**: 2 verified with official FIDE document URLs (Djenovici annulments,
March 2024 norm verification reform). 37 Djenovici tournaments matched by name.

**Next step**: The seller test cannot work from aggregate (w, n, chg) data because
the norm-event classifier is broken. The path forward is to crawl FIDE calculation
pages for game-level data, which the probe confirmed is available and parseable.

## Repeat-seller test v1, game-level probe, known cases (2026-11-14)

**Part 1 — Repeat-seller test**: H3 FAIL. Only 6 titled players appear in >= 2 norm
events AND >= 2 open events (from 1,845 norm events and 130K opens). The data does not
support a player-level seller test because:
- Norm events are rare (1,845 of ~286K standard tournaments)
- Individual titled players rarely repeat across norm events (max 3 appearances)
- The title field in the results table is correctly populated, but the eligible population
  is structurally too small for statistical testing
- Placebo: 0 eligible players (closed non-norm events are even rarer for titled players)

**Part 2 — Game-level probe**: 0/20 norm events returned usable round-by-round pairings
from ratings.fide.com/view_source.phtml. All 20 probes returned HTTP 200 with identical
52 KB response (a template page, not tournament-specific data). The TRF-format source
files are not served through the public FIDE website for these tournaments. Round-by-round
data would require alternative sources (chess-results.com, national federation sites, or
direct organiser contact).

**Part 3 — Known cases**: 5 publicly documented FIDE EDC/QC cases of norm manipulation
or irregular events (Montenegro Djenovici, Greece Ikaros, Sri Lanka norm events, etc.).
Automated matching to tournament_ids not attempted (insufficient event-level detail in
publicly available decisions).

**Conclusion**: The integrity screen based on aggregate (w, n, rc, chg) data from FIDE
rating reports cannot identify individual manipulation at the tournament or player level.
The bunching approach (v3/v4) found a sawtooth artefact. The seller test lacks statistical
power. Game-level data (pairings, individual game results) is not available from FIDE's
public API for the identified norm events. The screen is closed pending access to
round-by-round crosstables from alternative sources.

## Bunching v4 — Robustness and donor test (2026-11-14)

v3's K statistic is significantly contaminated by a sawtooth artefact: the log-count
curve in round-robins has systematic curvature at every half-point, not just at gap = 0.
For IM in RR, K is significantly non-zero at gap -1.0 (+0.057), -0.5 (-0.165), +0.5 (-0.302).

**Key findings**:
1. **Sawtooth artefact (step 2)**: FAIL. K is significantly non-zero at off-line gaps
   for IM/GM/WGM in round-robins. The K statistic is not specific to the norm threshold.
   The sawtooth likely arises because scores in half-point steps interact with integer-valued
   field sizes: when w_req is integer, integer scores have higher probability than half-integer
   scores, creating an alternating pattern. IM RR shows K = +0.48 when w_req is integer vs
   +0.23 when w_req is half.
2. **2700 diagnosis (step 3)**: All 2700 placebo data comes from low-rc tournaments (no
   tournaments with mean rc >= 2650 have treated players at the 2700 line). The anomaly is
   a dp-table effect at high lines where counts fall steeply.
3. **Period decline in RR (step 4)**: Pre-2014 diff = +0.279 [+0.204, +0.356], Jul 2014-Feb 2024
   = +0.135 [+0.055, +0.215], Mar 2024+ = -0.040 [-0.223, +0.121]. Decline is significant
   (+0.319 [+0.144, +0.514]). But given the sawtooth, this decline could be compositional
   (fewer norm-eligible RR events recently).
4. **Donor test H2 (step 5)**: NULL. IM diff = -0.9 [-2.0, +0.2], GM diff = -0.2 [-1.8, +1.3].
   Direction is consistent with donors (titled players underperform more in "made it" events)
   but CIs include zero for both lines. Placebo P2350 actually shows a significant -1.8
   [-3.2, -0.3], violating the placebo null.
5. **Format-specific K (step 1)**: IM/GM show K ~ +0.35-0.39 in RR and +0.11-0.13 in Swiss.
   P2700 shows K = +0.12 (NS) in RR but +0.17 (sig) in Swiss — the 2700 anomaly is primarily
   Swiss, not RR.

**Conclusion**: The K statistic measures a real pattern (more mass at integer-score gaps
in round-robins) but this pattern is not specific to norm thresholds — it exists at every
half-point and is stronger when w_req is integer. The donor test does not confirm H2.
The bunching approach cannot distinguish manipulation from the mechanical sawtooth plus
the honest-play draw alternative. Without round-by-round crosstables, the screen is closed.

## Bunching v3 — K curvature statistic (2026-11-13)

v2 had two bugs: (1) Poisson bootstrap CIs did not contain point estimates (e.g. point
−0.234, CI [+2.505, +2.597]); (2) titled players as control is invalid because their
rating clusters near the line.

v3 drops the control group entirely and uses a curvature statistic K on treated counts
only: K(L) = log c(0) − log c(−0.5) − 0.5×[(log c(−0.5) − log c(−1)) + (log c(+0.5) − log c(0))].
K > 0 = excess mass at the threshold relative to local slope.

**Results**:
- Overall: mean K(real) − mean K(placebo) = +0.0339, CI [+0.0133, +0.0541] — **H1 PASS**
- Round-robin: diff = +0.1885, CI [+0.1378, +0.2365] — **very strong**
- Swiss/other: diff = +0.0018, CI [−0.0202, +0.0242] — **null**
- Pre-Jul 2014: diff = +0.0662, CI [+0.0352, +0.0970] — significant
- Jul 2014 – Feb 2024: diff = +0.0126, CI [−0.0163, +0.0428] — null
- Mar 2024+: diff = −0.0003, CI [−0.0658, +0.0667] — null
- P2700 is high (+0.1497) — mechanically, the dp table creates convexity in the log-count
  curve at very high lines where counts are small and the dp function is steep.

**Interpretation**: The bunching signal is entirely driven by round-robin tournaments
(field <= 12, all play all). These are exactly the setting where result manipulation
is structurally feasible (fixed pairings, small fields, known opponents). Swiss
tournaments show zero signal. The pooled-across-format period cut shows the signal
concentrated pre-2014, but this does not by itself establish a causal link to any
specific FIDE rule change — July 2014 is the K-factor reform, not an anti-cheating
measure. v4 tests the period decline within round-robins specifically.

**Caveat**: Honest-play alternative — a player who has secured a norm can legally draw
remaining games, creating mass at gap = 0 without manipulation. Round-by-round
crosstables (not available in this data) would be needed to distinguish.

**Power**: 7.3% excess at gap = 0 detectable with 80% power.
**Peak memory**: ~1,300 MB. Runtime: 7.9 min.

## Step 11: PM TT verification (2026-11-12)
PM Titled Tuesday confirmed via Gamma slug enumeration.
Found 60 events, 4095 child markets.
Why earlier search found zero:
1. edge/core/markets.parquet was built from dump period (Jul 2025 - Jan 2026); TT markets created Aug 2026+
2. CLOB /markets pagination doesn't support text search
3. Gamma /events pagination filters by default category, missing Sports/Chess
4. Only slug-based lookup works: /events?slug=titled-tuesday-YYYY-MM-DD-{winner,topN}

## Step 12: Kalshi re-pull (2026-11-12)
Re-pulled 3476 markets and 9890 trades.
Prices: 9890 valid, 0 invalid.
Earliest trade: 2026-09-07T00:55:25.279429Z

## Step 13: Cross-venue match (2026-11-12)
Matched dates: 0 (PM: 15, Kalshi: 11)
Player-level matches: 0 (by player name in question text vs ticker)
PM uses outcome text like '4?' not player names; Kalshi uses player name in ticker.
Matching is partial — PM winner markets can match but topN markets mostly can't.

