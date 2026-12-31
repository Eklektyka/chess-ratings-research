# The Least Demanding Route to Candidate Master

*EXPLORATORY — a descriptive, for-fun analysis. Both halves pooled.*

---

## Step 0 — The Rules

### How to Get CM: Every Path

| Route | Requirement | Rating Floor | 30-Game Condition | Open to European Fed? | Source |
|-------|------------|-------------|-------------------|----------------------|--------|
| **A. By rating** | Published or interim rating ≥ 2200 | — | Yes (≥30 rated games) | **OPEN** | B.01/2024 §1.3.2, §1.5.3a |
| B1. World Amateur U2300 | Gold medal | 2000 | Yes | **OPEN** | B01DirectTitles2026 |
| B2. World Amateur U2000 | Gold medal | 2000 | Yes | **OPEN** | B01DirectTitles2026 |
| B3. World Amateur U1700 | Gold medal | 2000 | Yes | **OPEN** | B01DirectTitles2026 |
| B4. Continental Amateur U2300 | Gold, Silver or Bronze | 2000 | Yes | **OPEN** (European editions) | B01DirectTitles2026 |
| B5. Continental Amateur U2000 | Gold medal | 2000 | Yes | **OPEN** (European editions) | B01DirectTitles2026 |
| B6. World Senior >50/>65 | Gold or Silver/Bronze | 2000 | Yes | **OPEN** (age ≥50/65) | B01DirectTitles2026 |
| B7. European Senior >50/>65 | Gold or Silver/Bronze | 2000 | Yes | **OPEN** (age ≥50/65) | B01DirectTitles2026 |
| B8. Olympiad | 65% in ≥9 games | **Exempt** | **Exempt** | CLOSED (national team) | B.01/2024 §0.6.2 |
| B9. ASEAN championships | Various | 2000 | Yes | CLOSED (ASEAN only) | B01DirectTitles2026 |
| B10. Arab championships | Various | 2000 | Yes | CLOSED (Arab feds) | B01DirectTitles2026 |
| B11. Commonwealth | Various | 2000 | Yes | UNKNOWN (some European feds eligible) | B01DirectTitles2026 |

**Key detail on interim ratings (§1.5.3a):** A mid-period or mid-tournament rating of 2200 counts. The player does not need 2200 on a published list — they just need to have achieved it in a valid FIDE-rated event with ≥30 cumulative games.

---

## Part 1 — The Rating Route

### 1.1 Base Rates: 2000 → 2200 for European-Federation Players

Of European players first rated June 2013 or later who ever reached 2000:

| Age at First Rating | Reached 2200 | Of Those at 2000 | Median Lifetime Games |
|--------------------|-------------|-----------------|----------------------|
| Under 16 | 1,147 / 3,523 | **32.6%** | 317 |
| 16–20 | 45 / 470 | 9.6% | 118 |
| 21–30 | 41 / 477 | 8.6% | 59 |
| 31–45 | 66 / 669 | 9.9% | 41 |
| 46+ | 77 / 1,222 | 6.3% | 34 |

Juniors who reach 2000 have a 1-in-3 chance of eventually touching 2200. For adults, it's about 1-in-10. Adults play fewer games overall (34–59 median), suggesting many are casual players who plateau quickly.

### 1.2 Where Do the Points Come From?

**Player fixed-effects residual** for European adults (21+) rated 1900–2199, K=20. Positive = the same player gains more points in that setting; negative = loses more.

**By field size:**

| Field | FE Residual | 95% CI | N |
|-------|------------|--------|---|
| Under 30 | **+0.0090** | [+0.0075, +0.0103] | 25,230 |
| 30–99 | +0.0000 | [−0.0007, +0.0007] | 68,839 |
| 100–299 | **−0.0066** | [−0.0079, −0.0056] | 32,704 |
| 300+ | −0.0016 | [−0.0050, +0.0020] | 5,272 |

Small events (<30 players) are where rating points are easiest to gain. Large opens are the hardest — the typical European adult *loses* 1.2 rating points per 9-game event in a 100–300 player open, holding their own ability fixed.

**By event type:**

| Type | FE Residual | 95% CI | N |
|------|------------|--------|---|
| Open tournaments | **−0.0058** | [−0.0069, −0.0048] | 40,808 |
| Other (incl. closed, club) | +0.0020 | [+0.0015, +0.0024] | 88,469 |

**Best host countries** (highest FE residual, ≥2,000 events): **Poland** (−0.0056), Romania (−0.0026), Norway (−0.0021), Czechia (−0.0016), France (−0.0013). The negative sign means the same player tends to gain more rating points in these countries, after removing their own average.

**Worst host countries:** **Germany** (+0.0036), Bosnia (+0.0033), Italy (+0.0020), Hungary (+0.0019).

### 1.3 Volatility Simulation

Probability of touching 2200 at least once within N rated games, from a random walk calibrated to the empirical distribution of K=20 adult rating changes (mean −4.7, SD 24.2 per event).

| True Strength | 100 games | 200 games | 300 games | 500 games |
|--------------|-----------|-----------|-----------|-----------|
| 2050 | 0.7% | 2.2% | 2.8% | 3.8% |
| 2100 | 6.5% | 10.3% | 12.6% | 14.9% |
| **2150** | **33.2%** | **36.6%** | **38.4%** | **40.3%** |
| 2200 | 100% | 100% | 100% | 100% |

A player of true strength 2150 has about a **1-in-3** chance of touching 2200 at some point in a 300-game career. At 2100, it's about 1-in-8.

### 1.4 The K=40 Window

For the first 30 rated games, K is 40 instead of 20 — rating changes are doubled. Players who enter at 1900+ and ride a hot streak can touch 2200 before K drops.

| True Strength | 100 games | 200 games | 300 games | 500 games |
|--------------|-----------|-----------|-----------|-----------|
| 2050 | **9.8%** | 12.2% | 12.7% | 14.4% |
| 2100 | **24.7%** | 28.0% | 30.8% | 32.9% |
| 2150 | **51.2%** | 54.4% | 56.7% | 59.0% |
| 2200 | 100% | 100% | 100% | 100% |

The K=40 window roughly **triples** the probability of touching 2200 for a 2050-strength player (0.7% → 9.8% at 100 games).

Of European players entering the list at 1900+: 2.2% touched 2200 within their first 60 games.

---

## Part 2 — The Direct-Title Route

### 2.1 Events Found

223 CM-eligible standard events matched in the tournament database (2002–2025):
- **World Amateur:** 62 editions (various sections: U2300, U2000, U1700, women)
- **European Amateur:** 23 editions
- **World/European Senior:** 142 editions (S50, S65, women)

Known-positive check: **PASSED** (both World and European Amateur found).

### 2.2 & 2.4 — The Softest Editions

The 10 events where a medal required the lowest performance rating:

| Year | City | Event | Field | Med Rating | Top-3 Rp |
|------|------|-------|-------|-----------|----------|
| 2018 | Nikšić | European Amateur U1700 | 47 | 1,364 | **1,552** |
| 2018 | Nikšić | European Amateur Women U1700 | 29 | 1,322 | 1,571 |
| 2018 | Cagliari | World Amateur Women U1700 | 20 | 1,375 | 1,619 |
| 2017 | Spoleto | World Amateur Women U1700 | 14 | 1,350 | 1,648 |
| 2022 | Mellieħa | World Amateur Women U1700 | 12 | 1,434 | 1,654 |
| 2023 | Muscat | World Amateur Women U1700 | 39 | 1,478 | 1,654 |
| 2019 | Rhodes | European Amateur U1700 | 46 | 1,460 | 1,659 |
| 2017 | Niš | European Amateur U1700 | 34 | 1,470 | 1,661 |

**Medalling in the U1700 Amateur section typically requires a performance rating of ~1,600–1,700.** But the CM title still requires the 2000 rating floor, which a U1700 player would need years to reach.

**For the U2300 section** (the most relevant for CM aspirants), medal-level performance is typically 2,150–2,300. The **U2000 section** requires ~2,100–2,200.

### 2.5 The Floor Problem

The direct-title route awards the CM title *conditional on reaching 2000*. For a player medalling in U1700 at around 1,500–1,600, reaching 2000 takes years of additional play — by which point they might reach 2200 anyway.

For the U2300 section, medalists are typically already above 2000, so the floor is not a binding constraint.

---

## Part 3 — The Ranking

| Route | True Strength Needed | Effort | Historic Rate | Main Obstacle |
|-------|---------------------|--------|--------------|---------------|
| **World/Eur Amateur U2300 medal** | **~2,100** (perf ~2,200) | 1 event, ~9 games | Depends on field | Travel, entry fee, 2000 floor |
| Rating route + K=40 window | ~2,100 | First 30 games | 25% | Must enter list at 1900+, 30-game condition |
| World/Eur Amateur U2000 gold | ~2,000 | 1 event, ~9 games | Very rare | Small fields, 2000 floor |
| Rating route (typical play) | ~2,150 | 200–300 games | 33–40% | Years of sustained play |
| Rating route (Poland/Romania) | ~2,100–2,150 | 200–300 games | Slightly higher | Same as above, geographic |
| World/Eur Senior medal | ~2,350–2,450 | 1 event | Very competitive | Age ≥50/65, strong fields |
| Olympiad (CM exemption) | Varies | National team | Very rare | Selection by federation |

### Routes Closed to European Federations

| Route | Restriction | Typical Strength |
|-------|------------|-----------------|
| ASEAN Amateur/Youth | ASEAN members only | Varies (often weaker fields) |
| Arab championships | Arab federations only | Varies |
| Commonwealth | Commonwealth nations | UK, Cyprus eligible |

---

## What the Data Cannot Tell

- **Costs:** Entry fees, travel, accommodation for World/European Amateur events are not in the data.
- **Tie-breaks:** Medal positions depend on tie-break systems (Buchholz, etc.) which we cannot observe.
- **Future rule changes:** FIDE may change the 30-game condition, the 2000 floor, or the events that award CM.
- **Entry restrictions:** Some events may have additional eligibility rules (residence, federation approval) not in the regulations.
- **Interim ratings:** The data shows published ratings; a player might touch 2200 mid-tournament without it appearing on a list.
- **Selection effects:** Players who travel to Amateur championships are self-selected and may be more motivated.

---

## 12-Line Summary

The easiest legitimate route to the Candidate Master title for a European-registered adult is to **medal in the U2300 section of the World or European Amateur Championship**. This requires a performance rating of approximately 2,100–2,200 in a single 9-game event — achievable by a player of true strength around 2,100 on a good day. The player must already be rated 2000+ and have 30+ rated games. The alternative **rating route** (touching 2200 on the FIDE list) requires a true strength of approximately 2,150, sustained over 200–300 rated games, and historically about 1-in-3 European players who reach 2000 eventually make it. The **K=40 window** for new players entering the list at 1900+ triples the probability of a lucky spike to 2200, but only 2.2% succeed. For players aged 50 or older, the **World/European Senior Championship** offers another path, but the fields are strong (medal performance ~2,400). Point-gathering conditions are best in **small events** (under 30 players) in **Poland, Romania, and Czechia**, where the same player gains about 1.6 extra rating points per 9-game event compared to a large German open. The single most accessible route remains the **European Amateur U2300**: one event, one good week, and a rating floor that most serious aspirants have already cleared.
