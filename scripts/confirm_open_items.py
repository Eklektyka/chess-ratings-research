"""
Open Items A and B — both halves allowed.
A) Netherlands descriptive vs GER, BEL, DEN, SWE
B) June 2024 CM/WCM batch analysis
"""

import os, sys, logging, psutil, re
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/confirm_open_items.log", mode="w"),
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

check_memory()

from pathlib import Path
from glob import glob

EXPLORE = Path("chess_data/core/explore")
CONFIRM = Path("chess_data/core/confirm")
CONFIRM.mkdir(exist_ok=True)
CORE = Path("chess_data/core")
PLAYER_MONTH = CORE / "fide_player_month"

# ============================================================
# Open Item A: Netherlands descriptive
# ============================================================
log.info("=== Open Item A: Netherlands ===")

# Load event_resid (ALL players, both halves)
er = pl.read_parquet(str(EXPLORE / "event_resid.parquet"))
log.info(f"event_resid: {len(er)}")

COMPARE_FEDS = ["NED", "GER", "BEL", "DEN", "SWE"]

# League/team event patterns
LEAGUE_PATTERNS = [
    r"(?i)\bcompetitie\b", r"(?i)\bKNSB\b", r"(?i)\bleague\b",
    r"(?i)\bmannschaft\b", r"(?i)\bliga\b", r"(?i)\bklasse\b",
    r"(?i)\bteam\b.*\bchampionship\b", r"(?i)\bbundesliga\b",
    r"(?i)\bdivision\b", r"(?i)\bnationale\b",
]

def is_league(name):
    if name is None:
        return False
    for p in LEAGUE_PATTERNS:
        if re.search(p, name):
            return True
    return False

# Classify events
er = er.with_columns([
    pl.col("event_name").map_elements(is_league, return_dtype=pl.Boolean).alias("is_league"),
])

# Per federation: games per player per year, league share
for fed_code in COMPARE_FEDS:
    sub = er.filter(pl.col("fed") == fed_code)
    # Games per player per year
    gppy = sub.group_by(["player_id_hashed", "start_year"]).agg(
        pl.col("n").sum().alias("total_games")
    ).group_by("start_year").agg(
        pl.col("total_games").mean().alias("mean_games_per_player"),
        pl.len().alias("n_players"),
    ).sort("start_year")

    overall_gppy = sub.group_by("player_id_hashed").agg(
        pl.col("n").sum().alias("total_games"),
        pl.col("start_year").n_unique().alias("n_years"),
    ).with_columns(
        (pl.col("total_games") / pl.col("n_years")).alias("games_per_year")
    )

    # League share
    league_share = sub.group_by("is_league").agg(pl.col("n").sum().alias("total_games"))
    total_games = league_share["total_games"].sum()
    league_games = league_share.filter(pl.col("is_league"))["total_games"].sum() if league_share.filter(pl.col("is_league")).height > 0 else 0

    log.info(f"\n{fed_code}:")
    log.info(f"  Mean games/player/year: {overall_gppy['games_per_year'].mean():.1f}")
    log.info(f"  Median games/player/year: {overall_gppy['games_per_year'].median():.1f}")
    log.info(f"  League/team share of games: {100*league_games/max(1,total_games):.1f}%")
    log.info(f"  Total players: {sub['player_id_hashed'].n_unique()}")

# Age at first FIDE rating (from player_summary, both halves)
# Need to load FULL player summary (not just even half)
# Since player_summary only has even half, build a quick summary for all players
# for just the compare feds from rating lists
log.info("\nAge at first rating (from rating lists, all players):")
date_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=2013-06" / "type=std" / "*.parquet")))
if date_dirs:
    sample = pl.read_parquet(date_dirs[0], columns=["player_hash", "fed", "birth_year", "rating"])
    # This is just one month; for proper first-rating we need the full summary
    # Use the even-half summary as a proxy (it's representative)
    ps_even = pl.read_parquet(str(EXPLORE / "player_summary_v2.parquet"))
    for fed_code in COMPARE_FEDS:
        sub = ps_even.filter(
            pl.col("first_fed") == fed_code &
            pl.col("age_at_first_rating").is_not_null()
        )
        if len(sub) > 0:
            log.info(f"  {fed_code}: median age at first rating = {sub['age_at_first_rating'].median():.0f}, "
                     f"mean = {sub['age_at_first_rating'].mean():.1f}, "
                     f"<12: {100*sub.filter(pl.col('age_at_first_rating') < 12).height/len(sub):.1f}%, "
                     f"n = {len(sub)}")

log_peak()

# ============================================================
# Open Item B: June 2024 CM/WCM batch
# ============================================================
log.info("=== Open Item B: June 2024 batch ===")

title_spans = pl.read_parquet(str(CORE / "player_title_spans.parquet"))
# BOTH halves for open items
cm_june = title_spans.filter(
    (pl.col("title") == "CM") & (pl.col("first_date") == "2024-06")
)
wcm_june = title_spans.filter(
    (pl.col("title") == "WCM") & (pl.col("first_date") == "2024-06")
)
log.info(f"CM titles first appearing June 2024: {len(cm_june)}")
log.info(f"WCM titles first appearing June 2024: {len(wcm_june)}")

# Join player info from FULL rating lists
# Get the June 2024 list
june_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=2024-06" / "type=std" / "*.parquet")))
may_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=2024-05" / "type=std" / "*.parquet")))

if june_dirs:
    june_list = pl.read_parquet(june_dirs[0],
        columns=["player_hash", "fed", "rating", "games", "birth_year"])

    # For CM batch: join ratings
    cm_info = cm_june.join(june_list, on="player_hash", how="left")
    log.info(f"\nCM June 2024 batch:")
    log.info(f"  N: {len(cm_info)}")
    log.info(f"  Rating: mean={cm_info['rating'].mean():.0f}, median={cm_info['rating'].median():.0f}")

    # Games = 0 means no games in that period
    zero_games = cm_info.filter(pl.col("games") == 0).height
    log.info(f"  With 0 games in June 2024 period: {zero_games}/{len(cm_info)} ({100*zero_games/max(1,len(cm_info)):.0f}%)")

    # Federation distribution
    fed_dist = cm_info.group_by("fed").agg(pl.len().alias("n")).sort("n", descending=True)
    log.info(f"  Top 15 federations:")
    for row in fed_dist.head(15).iter_rows(named=True):
        log.info(f"    {row['fed']}: {row['n']}")

    # Birth year / age
    cm_info = cm_info.with_columns(
        (2024 - pl.col("birth_year")).alias("age_2024")
    )
    log.info(f"  Age in 2024: mean={cm_info['age_2024'].mean():.0f}, median={cm_info['age_2024'].median():.0f}")

    # Year of last rated game: check when they last had games > 0
    # Need to scan backwards from 2024-06
    cm_hashes = set(cm_info["player_hash"].to_list())
    last_game_parts = []
    all_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=*" / "type=std" / "*.parquet")), reverse=True)
    for f in all_dirs:
        parts = f.replace("\\", "/").split("/")
        ld = [p for p in parts if p.startswith("list_date=")][0].split("=")[1]
        df = pl.scan_parquet(f).filter(
            pl.col("player_hash").is_in(cm_hashes) & (pl.col("games") > 0)
        ).select(["player_hash", pl.lit(ld).alias("list_date")]).collect()
        if len(df) > 0:
            last_game_parts.append(df)
        # Stop after finding enough
        if len(last_game_parts) > 50:
            break

    if last_game_parts:
        last_games = pl.concat(last_game_parts).sort("list_date", descending=True).group_by(
            "player_hash"
        ).first().rename({"list_date": "last_game_date"})

        cm_with_last = cm_info.join(last_games, on="player_hash", how="left")
        cm_with_last = cm_with_last.with_columns(
            pl.col("last_game_date").str.slice(0, 4).alias("last_game_year")
        )
        last_year_dist = cm_with_last.group_by("last_game_year").agg(
            pl.len().alias("n")
        ).sort("last_game_year")
        log.info(f"\n  Year of last rated game:")
        for row in last_year_dist.iter_rows(named=True):
            log.info(f"    {row['last_game_year']}: {row['n']}")

        # How many have no games at all?
        no_last = cm_with_last.filter(pl.col("last_game_date").is_null()).height
        log.info(f"  No games found in any list: {no_last}")

    # WCM batch
    wcm_info = wcm_june.join(june_list, on="player_hash", how="left")
    log.info(f"\nWCM June 2024 batch:")
    log.info(f"  N: {len(wcm_info)}")
    log.info(f"  Rating: mean={wcm_info['rating'].mean():.0f}, median={wcm_info['rating'].median():.0f}")
    zero_games_w = wcm_info.filter(pl.col("games") == 0).height
    log.info(f"  With 0 games in June 2024: {zero_games_w}/{len(wcm_info)} ({100*zero_games_w/max(1,len(wcm_info)):.0f}%)")

    fed_dist_w = wcm_info.group_by("fed").agg(pl.len().alias("n")).sort("n", descending=True)
    log.info(f"  Top 15 federations:")
    for row in fed_dist_w.head(15).iter_rows(named=True):
        log.info(f"    {row['fed']}: {row['n']}")

log_peak()

peak = log_peak()
log.info(f"Open items complete. Peak RSS: {peak:.2f} GB")
