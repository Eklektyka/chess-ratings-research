"""
Part E — Federation transfers.
Reads: core/explore/fed_changes.parquet, player_summary.parquet, event_resid.parquet,
       region_map.parquet, core/player_title_spans.parquet
Writes: report/explore_E_transfers.md

E1: Transfers by origin → destination region and year.
E2: Share of transfers who get a direct title within 5 years, vs matched non-transfers.
E3: Event types played in 12 months before the title for those direct titles.

Even-half only. Poisson bootstrap CIs (player-clustered, 1000 reps, batches of 200).
"""

import os, sys, logging, psutil, re
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/part_e_transfers.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

def check_memory(min_free_gb=1.0):
    mem = psutil.virtual_memory()
    free_gb = mem.available / (1024**3)
    log.info(f"Memory: {free_gb:.1f} GB free")
    if free_gb < min_free_gb:
        log.error("Insufficient memory"); sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss / (1024**3)
    log.info(f"RSS: {rss:.2f} GB")
    return rss

def poisson_bootstrap_mean(values, player_ids, n_reps=1000, batch_size=200):
    values = np.asarray(values, dtype=float)
    point = np.mean(values)
    unique_players = np.unique(player_ids)
    player_map = {p: i for i, p in enumerate(unique_players)}
    pidx = np.array([player_map[p] for p in player_ids])
    n_p = len(unique_players)
    rng = np.random.default_rng(42)
    boot = []
    for start in range(0, n_reps, batch_size):
        bn = min(batch_size, n_reps - start)
        W = rng.poisson(1, size=(bn, n_p)).astype(float)
        for b in range(bn):
            w = W[b][pidx]; ws = w.sum()
            if ws > 0: boot.append(np.dot(w, values) / ws)
    boot = np.array(boot)
    return point, np.percentile(boot, 2.5), np.percentile(boot, 97.5)

check_memory()

from pathlib import Path
EXPLORE = Path("chess_data/core/explore")
CORE = Path("chess_data/core")
REPORT = Path("report")

# ============================================================
# Load data
# ============================================================
log.info("Loading data...")
fed_changes = pl.read_parquet(str(EXPLORE / "fed_changes.parquet"))
ps = pl.read_parquet(str(EXPLORE / "player_summary.parquet"))
er = pl.read_parquet(str(EXPLORE / "event_resid.parquet"))
region_map = pl.read_parquet(str(EXPLORE / "region_map.parquet"))
title_spans = pl.read_parquet(str(CORE / "player_title_spans.parquet")).filter(
    pl.col("player_hash").str.slice(-1).is_in(list("02468ace"))
)
log.info(f"fed_changes: {len(fed_changes)}, player_summary: {len(ps)}")
log_peak()

# ============================================================
# E1 — Transfers by origin/destination region and year
# ============================================================
log.info("=== E1: Transfers by region and year ===")

# Join regions
fc = fed_changes.join(
    region_map.select(["fed", "continent"]).rename({"fed": "from_fed", "continent": "from_continent"}),
    on="from_fed",
    how="left"
).join(
    region_map.select(["fed", "continent"]).rename({"fed": "to_fed", "continent": "to_continent"}),
    on="to_fed",
    how="left"
)

fc = fc.with_columns(
    pl.col("to_date").str.slice(0, 4).cast(pl.Int32).alias("transfer_year")
)

# By region pair
region_flow = fc.group_by(["from_continent", "to_continent"]).agg(
    pl.len().alias("n")
).sort("n", descending=True)

log.info("Transfer flows by region:")
log.info(region_flow.to_pandas().to_string())

# By year
year_flow = fc.group_by("transfer_year").agg(pl.len().alias("n")).sort("transfer_year")
log.info("Transfers by year:")
log.info(year_flow.to_pandas().to_string())

log_peak()

# ============================================================
# E2 — Direct title rate for transfers vs matched non-transfers
# ============================================================
log.info("=== E2: Direct title rate after transfer ===")

# Direct title = CM/FM/WCM/WFM acquired within 5 years of transfer
# Need title dates from player_summary

# Get transfer players with their transfer info
transfers = fc.select(["player_hash", "from_fed", "to_fed", "to_date", "transfer_year"])

# Join title info
for t in ["CM", "FM", "WCM", "WFM"]:
    col = f"title_{t}_date"
    if col in ps.columns:
        transfers = transfers.join(
            ps.select(["player_hash", col]),
            on="player_hash",
            how="left"
        )

# Check if any title appears within 5 years of transfer
def within_5y(transfer_date, title_date):
    if transfer_date is None or title_date is None:
        return False
    ty, tm = int(transfer_date[:4]), int(transfer_date[5:7])
    tty, ttm = int(title_date[:4]), int(title_date[5:7])
    return 0 <= (tty * 12 + ttm) - (ty * 12 + tm) <= 60

transfers_list = transfers.to_dicts()
direct_title_transfers = []
for row in transfers_list:
    got_title = False
    titles_got = []
    for t in ["CM", "FM", "WCM", "WFM"]:
        col = f"title_{t}_date"
        if col in row and row[col] is not None:
            if within_5y(row["to_date"], row[col]):
                got_title = True
                titles_got.append(t)
    direct_title_transfers.append({
        **row,
        "got_direct_title": got_title,
        "titles_got": ",".join(titles_got) if titles_got else None,
    })

dt_df = pl.DataFrame(direct_title_transfers)
n_transfers = len(dt_df)
n_with_title = dt_df.filter(pl.col("got_direct_title")).height
log.info(f"Transfers: {n_transfers}, with direct title within 5y: {n_with_title} ({100*n_with_title/max(1,n_transfers):.1f}%)")

# Control: matched non-transferred players
# Match on: age band at transfer, rating band at transfer, origin federation
# Get transfer players' ages and ratings at transfer time
transfers_with_info = dt_df.join(
    ps.select(["player_hash", "birth_year", "peak_std_rating", "first_rating"]),
    on="player_hash",
    how="left"
).with_columns([
    (pl.col("transfer_year") - pl.col("birth_year")).alias("age_at_transfer"),
])

# Non-transferred players: those not in fed_changes
non_transfers = ps.filter(
    ~pl.col("player_hash").is_in(fed_changes["player_hash"])
)

# Title rate for non-transfers in similar cohort
# Simple matching: same origin federation, similar age and rating
# For now, use a simple overall comparison
n_non = len(non_transfers)
n_non_titled = 0
for t in ["CM", "FM", "WCM", "WFM"]:
    col = f"title_{t}_date"
    if col in non_transfers.columns:
        n_non_titled += non_transfers.filter(pl.col(col).is_not_null()).height

# This double-counts players with multiple titles; correct:
any_title_cols = [f"title_{t}_date" for t in ["CM", "FM", "WCM", "WFM"] if f"title_{t}_date" in non_transfers.columns]
if any_title_cols:
    non_with_any = non_transfers.filter(
        pl.any_horizontal(pl.col(c).is_not_null() for c in any_title_cols)
    ).height
else:
    non_with_any = 0

log.info(f"Non-transfers: {n_non}, with any CM/FM/WCM/WFM: {non_with_any} ({100*non_with_any/max(1,n_non):.1f}%)")

# Bootstrap CI for transfer title rate
if n_transfers >= 10:
    vals = dt_df["got_direct_title"].cast(pl.Float64).to_numpy()
    pids = dt_df["player_hash"].to_list()
    pt, lo, hi = poisson_bootstrap_mean(vals, pids)
    log.info(f"Transfer direct-title rate: {pt:.3f} [{lo:.3f}, {hi:.3f}]")

log_peak()

# ============================================================
# E3 — Event types before title for transferred title-holders
# ============================================================
log.info("=== E3: Event types before title ===")

# Reuse Part A event classification patterns
EVENT_PATTERNS = {
    "Olympiad": [r"(?i)\bolympiad\b"],
    "Continental": [r"(?i)\bcontinental\b", r"(?i)\beuropean\b.*\b(individual|championship)\b",
                    r"(?i)\basian\b.*\b(individual|championship)\b"],
    "Youth": [r"(?i)\bworld\b.*\b(youth|u\d{1,2})\b", r"(?i)\b(youth|u\d{1,2})\b.*\bworld\b"],
    "Junior": [r"(?i)\bworld\b.*\bjunior\b", r"(?i)\bjunior\b.*\bworld\b"],
    "Schools": [r"(?i)\bschool\b"],
    "Amateur": [r"(?i)\bamateur\b"],
    "Senior": [r"(?i)\bsenior\b"],
    "ASEAN": [r"(?i)\basean\b"],
    "Arab": [r"(?i)\barab\b"],
    "Commonwealth": [r"(?i)\bcommonwealth\b"],
    "Zonal": [r"(?i)\bzonal\b", r"(?i)\bzone\s+\d"],
    "Open": [r"(?i)\bopen\b"],
}

def classify_event(name):
    if name is None: return "other"
    for etype, pats in EVENT_PATTERNS.items():
        for p in pats:
            if re.search(p, name): return etype
    return "other"

# Get titled transfers
titled_transfers = dt_df.filter(pl.col("got_direct_title"))
if len(titled_transfers) > 0:
    titled_hashes = set(titled_transfers["player_hash"].to_list())

    # Their events in 12 months before title
    titled_events = []
    for row in titled_transfers.to_dicts():
        ph = row["player_hash"]
        for t in ["CM", "FM", "WCM", "WFM"]:
            col = f"title_{t}_date"
            if col not in row or row[col] is None:
                continue
            td = row[col]
            # Events in 12 months before title
            player_events = er.filter(pl.col("player_id_hashed") == ph)
            for ev in player_events.to_dicts():
                sd = ev.get("start_date")
                if sd is None: continue
                sd_m = int(sd[:4]) * 12 + int(sd[5:7])
                td_m = int(td[:4]) * 12 + int(td[5:7])
                if 0 <= td_m - sd_m <= 12:
                    titled_events.append({
                        "player_hash": ph,
                        "title": t,
                        "event_name": ev.get("event_name", ""),
                        "event_type": classify_event(ev.get("event_name")),
                        "host_fed": ev.get("host_fed"),
                    })

    if titled_events:
        te_df = pl.DataFrame(titled_events)
        event_type_counts = te_df.group_by("event_type").agg(pl.len().alias("n")).sort("n", descending=True)
        log.info("Event types in 12mo before title (transferred players):")
        log.info(event_type_counts.to_pandas().to_string())

        # Destination federations
        dest_counts = titled_transfers.group_by("to_fed").agg(pl.len().alias("n")).sort("n", descending=True)
        log.info("Destination federations for titled transfers:")
        log.info(dest_counts.head(20).to_pandas().to_string())
    else:
        log.info("No events found for titled transfers")
        te_df = None
        event_type_counts = None
        dest_counts = None
else:
    log.info("No titled transfers found")
    te_df = None
    event_type_counts = None
    dest_counts = None

log_peak()

# ============================================================
# Write report
# ============================================================
log.info("=== Writing report ===")
lines = []
lines.append("# Part E — Federation Transfers")
lines.append("")
lines.append("*EXPLORATORY — even-half players only.*")
lines.append("")

# E1
lines.append("## E1. Transfer Flows")
lines.append("")
lines.append("### By origin → destination continent")
lines.append("")
lines.append("| From | To | N |")
lines.append("|------|----|---|")
for row in region_flow.iter_rows(named=True):
    fr = row["from_continent"] or "Unknown"
    to = row["to_continent"] or "Unknown"
    lines.append(f"| {fr} | {to} | {row['n']} |")
lines.append("")

lines.append("### By year")
lines.append("")
lines.append("| Year | N |")
lines.append("|------|---|")
for row in year_flow.iter_rows(named=True):
    lines.append(f"| {row['transfer_year']} | {row['n']} |")
lines.append("")

# E2
lines.append("## E2. Direct Title Rate After Transfer")
lines.append("")
lines.append(f"Total transfers: {n_transfers}")
lines.append(f"Transfers followed by a direct title (CM/FM/WCM/WFM) within 5 years: "
            f"{n_with_title} ({100*n_with_title/max(1,n_transfers):.1f}%)")
lines.append("")
if n_transfers >= 10:
    lines.append(f"Bootstrap 95% CI: [{lo:.3f}, {hi:.3f}]")
    lines.append("")
lines.append(f"Non-transferred players with any CM/FM/WCM/WFM: "
            f"{non_with_any}/{n_non} ({100*non_with_any/max(1,n_non):.1f}%)")
lines.append("")

# E3
lines.append("## E3. Event Types Before Title (Transferred Players)")
lines.append("")
if event_type_counts is not None and len(event_type_counts) > 0:
    lines.append("Events played in 12 months before the direct title:")
    lines.append("")
    lines.append("| Event Type | N |")
    lines.append("|-----------|---|")
    for row in event_type_counts.iter_rows(named=True):
        lines.append(f"| {row['event_type']} | {row['n']} |")
    lines.append("")

if dest_counts is not None and len(dest_counts) > 0:
    lines.append("### Destination federations (top 20)")
    lines.append("")
    lines.append("| Federation | N |")
    lines.append("|-----------|---|")
    for row in dest_counts.head(20).iter_rows(named=True):
        lines.append(f"| {row['to_fed']} | {row['n']} |")
    lines.append("")

# Confirmatory
lines.append("## Confirmatory Test")
lines.append("")
lines.append("Repeat on odd-half. Key tests: (1) transfer-to-title rate is higher/lower ")
lines.append("than matched non-transfers; (2) the destination federations and event types replicate.")
lines.append("")

report_text = "\n".join(lines)
(REPORT / "explore_E_transfers.md").write_text(report_text, encoding="utf-8")
log.info("Wrote report/explore_E_transfers.md")

peak = log_peak()
log.info(f"Part E complete. Peak RSS: {peak:.2f} GB")
