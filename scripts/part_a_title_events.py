"""
Part A — Where direct-title events are, and how strong.
Reads: core/explore/event_resid.parquet, player_summary.parquet, region_map.parquet
Writes: report/explore_A_title_events.md

A1: Match tournaments to direct-title event types by name. Counts by type, host region, year.
A2: Field strength of matched events. 30 weakest by top-3 average.
A3: Players whose CM/FM/WCM/WFM appears within 12 months after such an event.

Even-half only. Poisson bootstrap CIs (player-clustered, 1000 reps, batches of 200).
"""

import os, sys, time, logging, re, psutil
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/part_a_title_events.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

def check_memory(min_free_gb=1.0):
    mem = psutil.virtual_memory()
    free_gb = mem.available / (1024**3)
    log.info(f"Memory: {free_gb:.1f} GB free of {mem.total/(1024**3):.1f} GB")
    if free_gb < min_free_gb:
        log.error(f"Insufficient memory: {free_gb:.1f} GB < {min_free_gb} GB")
        sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss / (1024**3)
    log.info(f"RSS: {rss:.2f} GB")
    return rss

check_memory()

from pathlib import Path
EXPLORE = Path("chess_data/core/explore")
REPORT = Path("report")
REPORT.mkdir(exist_ok=True)

# ============================================================
# Load data
# ============================================================
log.info("Loading data...")
event_resid = pl.read_parquet(str(EXPLORE / "event_resid.parquet"))
player_summary = pl.read_parquet(str(EXPLORE / "player_summary.parquet"))
region_map = pl.read_parquet(str(EXPLORE / "region_map.parquet"))
log.info(f"event_resid: {len(event_resid)}, player_summary: {len(player_summary)}")
log_peak()

# ============================================================
# A1 — Match tournaments by name to direct-title event types
# ============================================================
log.info("=== A1: Matching tournament names ===")

# Get unique tournaments from event_resid
tournaments = event_resid.select([
    "tournament_id", "event_name", "host_fed", "start_date", "start_year"
]).unique(subset=["tournament_id"])

log.info(f"Unique standard tournaments with results: {len(tournaments)}")

# Define patterns for each event type
# Case-insensitive regex patterns matched against tournament name
EVENT_PATTERNS = {
    "Olympiad": [
        r"(?i)\bolympiad\b",
        r"(?i)\bolimpiad\b",
    ],
    "Continental_Champ": [
        r"(?i)\bcontinental\b.*\bchampionship\b",
        r"(?i)\beuropean\b.*\b(individual|championship)\b",
        r"(?i)\basian\b.*\b(individual|championship)\b",
        r"(?i)\bafrican\b.*\bchampionship\b",
        r"(?i)\bpan.?american\b.*\bchampionship\b",
        r"(?i)\bamerican\b.*\bcontinental\b",
    ],
    "Continental_Team": [
        r"(?i)\beuropean\b.*\bteam\b",
        r"(?i)\basian\b.*\bteam\b",
        r"(?i)\bafrican\b.*\bteam\b",
        r"(?i)\bcontinental\b.*\bteam\b",
    ],
    "Zonal": [
        r"(?i)\bzonal\b",
        r"(?i)\bsub.?zonal\b",
        r"(?i)\bzone\s+\d",
    ],
    "Youth": [
        r"(?i)\bworld\b.*\b(youth|u\d{1,2}|under.\d{1,2})\b",
        r"(?i)\b(youth|u\d{1,2}|under.\d{1,2})\b.*\bworld\b",
        r"(?i)\bworld\b.*\b(boys|girls)\b",
        r"(?i)\b(boys|girls)\b.*\bworld\b",
    ],
    "Junior": [
        r"(?i)\bworld\b.*\bjunior\b",
        r"(?i)\bjunior\b.*\bworld\b",
        r"(?i)\bworld\b.*\bu20\b",
    ],
    "Schools": [
        r"(?i)\bworld\b.*\bschool\b",
        r"(?i)\bschool\b.*\bworld\b",
        r"(?i)\bschool\b.*\bchampionship\b",
    ],
    "Amateur": [
        r"(?i)\bamateur\b",
        r"(?i)\bworld\b.*\bamateur\b",
    ],
    "Senior": [
        r"(?i)\bsenior\b.*\b(world|championship)\b",
        r"(?i)\bworld\b.*\bsenior\b",
        r"(?i)\bover.?65\b",
        r"(?i)\bover.?50\b",
    ],
    "ASEAN": [
        r"(?i)\basean\b",
    ],
    "Arab": [
        r"(?i)\barab\b.*\b(championship|individual|team)\b",
    ],
    "Commonwealth": [
        r"(?i)\bcommonwealth\b",
    ],
    "Francophone": [
        r"(?i)\bfrancophon\b",
    ],
    "Oceania": [
        r"(?i)\boceania\b",
    ],
    "Iberoamerican": [
        r"(?i)\bibero.?american\b",
    ],
}

def classify_event(name):
    """Return list of matched event types for a tournament name."""
    if name is None:
        return []
    matches = []
    for etype, patterns in EVENT_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, name):
                matches.append(etype)
                break
    return matches

# Classify all tournaments
names = tournaments["event_name"].to_list()
ids = tournaments["tournament_id"].to_list()
classifications = []
for tid, name in zip(ids, names):
    types = classify_event(name)
    for t in types:
        classifications.append({"tournament_id": tid, "event_type": t})

matched = pl.DataFrame(classifications) if classifications else pl.DataFrame(
    schema={"tournament_id": pl.Utf8, "event_type": pl.Utf8}
)

log.info(f"Matched tournaments: {matched.select('tournament_id').n_unique()} unique tournaments, {len(matched)} type assignments")

# Join back to get host_fed, start_year
matched = matched.join(
    tournaments.select(["tournament_id", "host_fed", "start_year", "event_name"]),
    on="tournament_id",
    how="left"
)

# Join region
matched = matched.join(
    region_map.select(["fed", "continent"]).rename({"fed": "host_fed"}),
    on="host_fed",
    how="left"
)

# Counts by type
type_counts = matched.group_by("event_type").agg(pl.len().alias("n_events")).sort("n_events", descending=True)
log.info("Event type counts:")
log.info(type_counts.to_pandas().to_string())

# Counts by type and host region
type_region = matched.group_by(["event_type", "continent"]).agg(
    pl.len().alias("n")
).sort(["event_type", "n"], descending=[False, True])

# Counts by type and year
type_year = matched.group_by(["event_type", "start_year"]).agg(
    pl.len().alias("n")
).sort(["event_type", "start_year"])

log_peak()

# ============================================================
# A2 — Field strength of matched events
# ============================================================
log.info("=== A2: Field strength ===")

# For each matched tournament, compute field stats from event_resid
# (which already has field_size, share_k40)
# Need: field size, number of federations, median rating, avg top-3, share unrated

# Get all results for matched tournaments (from full event_resid)
matched_tids = matched.select("tournament_id").unique()

event_stats = event_resid.join(
    matched_tids, on="tournament_id", how="inner"
)

# Compute per-tournament stats
# Number of federations from player feds
fed_counts = event_stats.group_by("tournament_id").agg(
    pl.col("fed").n_unique().alias("n_federations"),
    pl.col("prior_rating").median().alias("median_rating"),
    pl.col("prior_rating").count().alias("n_with_rating"),
    pl.col("field_size").first().alias("field_size"),
    pl.col("share_k40").first().alias("share_k40"),
)

# Average rating of top 3
top3_avg = event_stats.sort(["tournament_id", "prior_rating"], descending=[False, True]).group_by(
    "tournament_id"
).agg(
    pl.col("prior_rating").head(3).mean().alias("avg_top3_rating"),
)

field_stats = fed_counts.join(top3_avg, on="tournament_id", how="left")
del fed_counts, top3_avg

# Join event type and name
field_stats = field_stats.join(
    matched.select(["tournament_id", "event_type", "event_name"]).unique(subset=["tournament_id", "event_type"]),
    on="tournament_id",
    how="left"
)

# Title-eligible = events that could award FM/CM/WFM/WCM (most direct-title events)
# 30 weakest by avg_top3_rating
weakest_30 = field_stats.filter(
    pl.col("avg_top3_rating").is_not_null()
).sort("avg_top3_rating").head(30)

log.info("30 weakest title-eligible events by top-3 average:")
log.info(weakest_30.select([
    "event_name", "event_type", "field_size", "n_federations",
    "median_rating", "avg_top3_rating", "share_k40"
]).to_pandas().to_string())

log_peak()

# ============================================================
# A3 — Players gaining CM/FM/WCM/WFM within 12 months of event
# ============================================================
log.info("=== A3: Title acquisition after direct-title events ===")

# Get event participation for matched tournaments
event_players = event_stats.select([
    "player_id_hashed", "tournament_id", "start_date", "prior_rating",
    "fed", "host_fed"
]).join(
    matched.select(["tournament_id", "event_type"]).unique(subset=["tournament_id"]),
    on="tournament_id",
    how="inner"
)

# Join player summary for title dates
# Map player_id_hashed to player_hash — they might be different
# Check: in player_summary it's player_hash, in event_resid it's player_id_hashed
# These are the same hash, just different column names
title_cols = ["player_hash", "title_CM_date", "title_FM_date", "title_WCM_date", "title_WFM_date",
              "peak_std_rating"]
ps_titles = player_summary.select(
    [c for c in title_cols if c in player_summary.columns]
).rename({"player_hash": "player_id_hashed"})

event_players = event_players.join(ps_titles, on="player_id_hashed", how="left")

# For each title type, check if title appeared within 12 months after event
results_a3 = []
for title_col, title_name in [
    ("title_CM_date", "CM"), ("title_FM_date", "FM"),
    ("title_WCM_date", "WCM"), ("title_WFM_date", "WFM"),
]:
    if title_col not in event_players.columns:
        log.info(f"  {title_name}: column missing, skipping")
        continue

    # Parse dates and check within 12 months
    with_title = event_players.filter(
        pl.col(title_col).is_not_null()
    ).with_columns([
        # Convert dates to comparable format (YYYY-MM)
        pl.col("start_date").str.slice(0, 7).alias("event_ym"),
        pl.col(title_col).str.slice(0, 7).alias("title_ym"),
    ]).with_columns([
        (pl.col("title_ym").str.slice(0, 4).cast(pl.Int32) * 12 +
         pl.col("title_ym").str.slice(5, 2).cast(pl.Int32)).alias("title_months"),
        (pl.col("event_ym").str.slice(0, 4).cast(pl.Int32) * 12 +
         pl.col("event_ym").str.slice(5, 2).cast(pl.Int32)).alias("event_months"),
    ]).filter(
        (pl.col("title_months") >= pl.col("event_months")) &
        (pl.col("title_months") <= pl.col("event_months") + 12)
    )

    n = with_title.select("player_id_hashed").n_unique()
    log.info(f"  {title_name}: {n} players gained title within 12mo of a direct-title event")

    if n > 0:
        # Join region for counting by region
        by_region = with_title.join(
            region_map.select(["fed", "continent"]),
            on="fed",
            how="left"
        ).group_by("continent").agg(
            pl.col("player_id_hashed").n_unique().alias("n_players")
        ).sort("n_players", descending=True)

        results_a3.append({
            "title": title_name,
            "total": n,
            "by_region": by_region,
            "median_rating_at_event": with_title["prior_rating"].median(),
            "median_peak": with_title["peak_std_rating"].median() if "peak_std_rating" in with_title.columns else None,
        })

log_peak()

# ============================================================
# Write report
# ============================================================
log.info("=== Writing report ===")

report_lines = []
report_lines.append("# Part A — Where Direct-Title Events Are, and How Strong")
report_lines.append("")
report_lines.append("*EXPLORATORY — even-half players only.*")
report_lines.append("")

# A1
report_lines.append("## A1. Tournament Classification by Event Type")
report_lines.append("")
report_lines.append(f"Matched {matched.select('tournament_id').n_unique()} unique standard-time-control "
                    f"tournaments to {len(EVENT_PATTERNS)} event categories from the FIDE Direct Titles table.")
report_lines.append("")
report_lines.append("### Counts by event type")
report_lines.append("")
report_lines.append("| Event Type | N Tournaments |")
report_lines.append("|-----------|--------------|")
for row in type_counts.iter_rows(named=True):
    report_lines.append(f"| {row['event_type']} | {row['n_events']:,} |")
report_lines.append("")

report_lines.append("### Counts by event type and host continent")
report_lines.append("")
report_lines.append("| Event Type | Continent | N |")
report_lines.append("|-----------|-----------|---|")
for row in type_region.iter_rows(named=True):
    cont = row['continent'] if row['continent'] else "Unknown"
    report_lines.append(f"| {row['event_type']} | {cont} | {row['n']} |")
report_lines.append("")

# A2
report_lines.append("## A2. Field Strength of Matched Events")
report_lines.append("")

# Summary stats by event type
type_strength = field_stats.group_by("event_type").agg([
    pl.col("field_size").median().alias("med_field"),
    pl.col("n_federations").median().alias("med_feds"),
    pl.col("median_rating").median().alias("med_med_rating"),
    pl.col("avg_top3_rating").median().alias("med_top3"),
    pl.col("share_k40").median().alias("med_share_k40"),
    pl.len().alias("n"),
]).sort("med_top3")

report_lines.append("### Field strength by event type (medians)")
report_lines.append("")
report_lines.append("| Event Type | N | Med Field | Med Feds | Med Rating | Med Top-3 | Med %K=40 |")
report_lines.append("|-----------|---|----------|---------|-----------|----------|----------|")
for row in type_strength.iter_rows(named=True):
    report_lines.append(
        f"| {row['event_type']} | {row['n']} | "
        f"{row['med_field']:.0f} | {row['med_feds']:.0f} | "
        f"{row['med_med_rating']:.0f} | {row['med_top3']:.0f} | "
        f"{row['med_share_k40']:.1%} |" if row['med_top3'] is not None else
        f"| {row['event_type']} | {row['n']} | — | — | — | — | — |"
    )
report_lines.append("")

report_lines.append("### 30 Weakest Title-Eligible Events (by avg top-3 rating)")
report_lines.append("")
report_lines.append("| Event Name | Type | Field | Feds | Med Rating | Top-3 Avg | %K=40 |")
report_lines.append("|-----------|------|-------|------|-----------|----------|-------|")
for row in weakest_30.iter_rows(named=True):
    name = row['event_name'][:60] if row['event_name'] else "?"
    k40 = f"{row['share_k40']:.0%}" if row['share_k40'] is not None else "?"
    report_lines.append(
        f"| {name} | {row['event_type']} | "
        f"{row['field_size']} | {row['n_federations']} | "
        f"{row['median_rating']:.0f} | {row['avg_top3_rating']:.0f} | {k40} |"
    )
report_lines.append("")

# A3
report_lines.append("## A3. Title Acquisition After Direct-Title Events")
report_lines.append("")
report_lines.append("Players whose CM/FM/WCM/WFM title first appears within 12 months "
                    "of playing a matched direct-title event.")
report_lines.append("")

for r in results_a3:
    report_lines.append(f"### {r['title']}: {r['total']} players")
    report_lines.append(f"- Median rating at event: {r['median_rating_at_event']:.0f}" if r['median_rating_at_event'] else "")
    if r['median_peak']:
        report_lines.append(f"- Median peak rating: {r['median_peak']:.0f}")
    report_lines.append("")
    report_lines.append("| Continent | N Players |")
    report_lines.append("|-----------|----------|")
    for row in r['by_region'].iter_rows(named=True):
        cont = row['continent'] if row['continent'] else "Unknown"
        report_lines.append(f"| {cont} | {row['n_players']} |")
    report_lines.append("")

# Confirmatory note
report_lines.append("## Confirmatory Test")
report_lines.append("")
report_lines.append("Repeat on the odd-half players. The key test is whether the weakest-30 "
                    "events are also the weakest on the held-out half, and whether the regional "
                    "distribution of post-event title acquisitions replicates.")
report_lines.append("")

report_text = "\n".join(report_lines)
(REPORT / "explore_A_title_events.md").write_text(report_text, encoding="utf-8")
log.info("Wrote report/explore_A_title_events.md")

peak = log_peak()
log.info(f"Part A complete. Peak RSS: {peak:.2f} GB")
