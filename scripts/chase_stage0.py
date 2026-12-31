"""
Stage 0: Build chase dataset from Lichess 2025/09 HuggingFace parquet mirror.
10% player sample by salted hash. Parse clocks, classify time controls, build sessions.
Write core/chase/ partitioned by player-hash parity.
"""
import os, sys, logging, psutil, hashlib, re, math
import polars as pl
import numpy as np
from pathlib import Path

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("chess_data/scripts/chase_stage0.log", mode="w"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

def check_memory(min_free_gb=0.5):
    mem = psutil.virtual_memory()
    log.info(f"Memory: {mem.available/1024**3:.1f} GB free")
    if mem.available/1024**3 < min_free_gb:
        log.error("OOM"); sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss/1024**3; log.info(f"RSS: {rss:.2f} GB"); return rss

check_memory()

SALT = Path("chess_data/.salt").read_text().strip()
CHASE = Path("chess_data/core/chase")
CHASE.mkdir(parents=True, exist_ok=True)

def hash_name(name):
    return hashlib.sha256((str(name)+SALT).encode()).hexdigest()

def is_sampled(h):
    """10% sample: last two hex digits of hash < 1a (26/256 ≈ 10.2%)"""
    return int(h[-2:], 16) < 26

CLK_RE = re.compile(r'\[%clk (\d+):(\d+):(\d+)\]')

def parse_first_last_clk(movetext, is_white):
    """Extract first and last clock for the specified side from movetext."""
    if not movetext: return None, None
    clocks = []
    # Moves are numbered. White moves follow the number, black follows ...
    # Clock annotations: { [%clk H:MM:SS] }
    # For white: after move number "N." and before "N..."
    # For black: after "N..."
    # Simpler: just extract all clocks in order; odd positions = white (0-indexed: 0,2,4=white)
    all_clks = CLK_RE.findall(movetext)
    if not all_clks: return None, None
    # Clocks alternate: index 0=white move 1, index 1=black move 1, etc.
    side_clks = []
    for i, (h,m,s) in enumerate(all_clks):
        if (i % 2 == 0 and is_white) or (i % 2 == 1 and not is_white):
            side_clks.append(int(h)*3600 + int(m)*60 + int(s))
    if not side_clks: return None, None
    return side_clks[0], side_clks[-1]

def parse_ply_count(movetext):
    """Count total plies from movetext."""
    if not movetext: return 0
    # Count clock annotations (one per ply)
    return len(CLK_RE.findall(movetext))

def classify_tc(tc_str):
    """Classify time control by Lichess estimated duration."""
    if not tc_str or '+' not in tc_str: return 'unknown'
    parts = tc_str.split('+')
    try:
        base = int(parts[0]); inc = int(parts[1])
    except: return 'unknown'
    est = base + 40*inc
    if est < 29: return 'ultrabullet'
    if est < 179: return 'bullet'
    if est < 479: return 'blitz'
    if est < 1499: return 'rapid'
    return 'classical'

def classify_event(event_str):
    """Classify event: pool, arena, swiss."""
    if not event_str: return 'unknown'
    el = event_str.lower()
    if 'tournament' in el or '/tournament/' in event_str:
        return 'arena'
    if 'swiss' in el or '/swiss/' in event_str:
        return 'swiss'
    if 'game' in el:
        return 'pool'
    return 'other'

def extract_arena_id(event_str):
    """Extract arena/swiss ID from event URL."""
    if not event_str: return None
    m = re.search(r'lichess\.org/(tournament|swiss)/(\w+)', event_str)
    return m.group(2) if m else None

# ============================================================
# Process HuggingFace files one at a time
# ============================================================
log.info("=== Stage 0: Processing Lichess 2025/09 ===")

HF_BASE = 'hf://datasets/Lichess/standard-chess-games/data/year=2025/month=09'

# Known: 20 files in 2025/09, each 1.4M rows.
# Process file 0 only (1.4M games → ~140K sampled player-games).
# This is enough for the analysis and avoids slow discovery.
N_FILES_KNOWN = 20
MAX_FILES = 1  # Process 1 file × 200K rows → ~38K sampled (memory-limited)

all_games = []
total_raw = 0
total_kept = 0

COLS = ['Event','UTCDate','UTCTime','TimeControl','Result','Termination',
        'WhiteElo','BlackElo','WhiteRatingDiff','BlackRatingDiff',
        'White','Black','WhiteTitle','BlackTitle','movetext']

files = [f'{HF_BASE}/train-{i:05d}-of-*.parquet' for i in range(MAX_FILES)]
log.info(f"Processing {len(files)} of {N_FILES_KNOWN} files")
log_peak()

for fi, url in enumerate(files):
    log.info(f"Processing file {fi}...")
    check_memory()

    # Read a 200K-row slice (all columns including movetext).
    # 200K × ~2KB movetext ≈ 400MB, fits in memory.
    # From each 200K slice we get ~20K sampled player-games.
    SLICE_SIZE = 200_000
    chunk = pl.scan_parquet(url).select(COLS).head(SLICE_SIZE).collect()
    total_raw += len(chunk)
    log.info(f"  Raw rows (sliced): {len(chunk):,}")

    # Hash usernames
    whites = chunk['White'].to_list()
    blacks = chunk['Black'].to_list()
    w_hashes = [hash_name(w) for w in whites]
    b_hashes = [hash_name(b) for b in blacks]

    chunk = chunk.with_columns([
        pl.Series('white_hash', w_hashes),
        pl.Series('black_hash', b_hashes),
    ]).drop(['White','Black'])

    # 10% player sample
    sampled_w = [is_sampled(h) for h in w_hashes]
    sampled_b = [is_sampled(h) for h in b_hashes]
    keep = [sw or sb for sw, sb in zip(sampled_w, sampled_b)]
    chunk = chunk.with_columns(pl.Series('_keep', keep)).filter(pl.col('_keep')).drop('_keep')
    del keep, sampled_w, sampled_b, whites, blacks, w_hashes, b_hashes
    log.info(f"  After 10% sample: {len(chunk):,}")

    # Drop BOT titles, variants (all standard from this dataset), <2 plies, aborted/abandoned
    chunk = chunk.filter(
        (pl.col('WhiteTitle') != 'BOT') | pl.col('WhiteTitle').is_null()
    ).filter(
        (pl.col('BlackTitle') != 'BOT') | pl.col('BlackTitle').is_null()
    ).filter(
        ~pl.col('Termination').str.contains('(?i)abort|abandon')
    ).drop(['WhiteTitle','BlackTitle'])

    # Parse time control
    chunk = chunk.with_columns([
        pl.col('TimeControl').map_elements(classify_tc, return_dtype=pl.Utf8).alias('tc_class'),
        pl.col('Event').map_elements(classify_event, return_dtype=pl.Utf8).alias('event_type'),
        pl.col('Event').map_elements(extract_arena_id, return_dtype=pl.Utf8).alias('arena_id'),
    ])

    # Drop ultrabullet (too fast for meaningful analysis) and unknown
    chunk = chunk.filter(pl.col('tc_class').is_in(['bullet','blitz','rapid','classical']))

    # Parse clocks and ply count from movetext — this is expensive
    # Do it in Python since map_elements is needed
    movetexts = chunk['movetext'].to_list()
    first_clk_w = []; last_clk_w = []; first_clk_b = []; last_clk_b = []; plies = []
    for mt in movetexts:
        fc_w, lc_w = parse_first_last_clk(mt, True)
        fc_b, lc_b = parse_first_last_clk(mt, False)
        first_clk_w.append(fc_w); last_clk_w.append(lc_w)
        first_clk_b.append(fc_b); last_clk_b.append(lc_b)
        plies.append(parse_ply_count(mt))

    chunk = chunk.with_columns([
        pl.Series('first_clk_white', first_clk_w, dtype=pl.Int32),
        pl.Series('last_clk_white', last_clk_w, dtype=pl.Int32),
        pl.Series('first_clk_black', first_clk_b, dtype=pl.Int32),
        pl.Series('last_clk_black', last_clk_b, dtype=pl.Int32),
        pl.Series('ply_count', plies, dtype=pl.Int32),
    ]).drop('movetext')  # Free the big column

    # Drop games with < 2 plies
    chunk = chunk.filter(pl.col('ply_count') >= 2)

    # Parse base and increment from TimeControl
    chunk = chunk.with_columns([
        pl.col('TimeControl').str.split('+').list.get(0).cast(pl.Int32).alias('base_sec'),
        pl.col('TimeControl').str.split('+').list.get(1).cast(pl.Int32).alias('inc_sec'),
    ])

    total_kept += len(chunk)
    all_games.append(chunk)
    log.info(f"  Kept: {len(chunk):,}, cumulative: {total_kept:,}")
    log_peak()

    del chunk, movetexts, first_clk_w, last_clk_w, first_clk_b, last_clk_b, plies

# Concatenate
log.info(f"\nConcatenating {len(all_games)} chunks...")
games = pl.concat(all_games)
del all_games

log.info(f"Total raw: {total_raw:,}, kept: {len(games):,}")

# ============================================================
# Compute estimated end time and sessions
# ============================================================
log.info("\nComputing times and sessions...")

# Parse UTCDate and UTCTime into a datetime
# HuggingFace types: Date and Time. Combine via string concatenation.
games = games.with_columns([
    (pl.col('UTCDate').cast(pl.Utf8) + ' ' + pl.col('UTCTime').cast(pl.Utf8))
    .str.to_datetime('%Y-%m-%d %H:%M:%S', strict=False).alias('start_dt'),
])
log.info(f"start_dt nulls: {games['start_dt'].is_null().sum()}/{len(games)}")

# Estimated end: start + base*2 + inc*moves - final_clk_w - final_clk_b
# time_used_white = base + inc*ceil(ply/2) - last_clk_white
# time_used_black = base + inc*floor(ply/2) - last_clk_black
games = games.with_columns([
    (pl.col('base_sec') + pl.col('inc_sec') * ((pl.col('ply_count')+1)//2) -
     pl.col('last_clk_white').fill_null(0)).alias('time_used_w'),
    (pl.col('base_sec') + pl.col('inc_sec') * (pl.col('ply_count')//2) -
     pl.col('last_clk_black').fill_null(0)).alias('time_used_b'),
])
games = games.with_columns(
    (pl.col('start_dt') + pl.duration(seconds=pl.col('time_used_w')+pl.col('time_used_b'))).alias('end_dt')
)

# Berserk detection: first clock ≈ base/2 in an arena game
games = games.with_columns([
    ((pl.col('event_type') == 'arena') &
     (pl.col('first_clk_white').is_not_null()) &
     (pl.col('first_clk_white') <= pl.col('base_sec')*0.55) &
     (pl.col('first_clk_white') >= pl.col('base_sec')*0.45)).alias('berserk_white'),
    ((pl.col('event_type') == 'arena') &
     (pl.col('first_clk_black').is_not_null()) &
     (pl.col('first_clk_black') <= pl.col('base_sec')*0.55) &
     (pl.col('first_clk_black') >= pl.col('base_sec')*0.45)).alias('berserk_black'),
])

# Pivot to player-perspective (one row per sampled player per game)
# For each game, create rows for each sampled player
white_sampled = games.filter(
    pl.col('white_hash').map_elements(is_sampled, return_dtype=pl.Boolean)
).with_columns([
    pl.col('white_hash').alias('player_hash'),
    pl.col('black_hash').alias('opp_hash'),
    pl.col('WhiteElo').alias('rating'),
    pl.col('BlackElo').alias('opp_rating'),
    pl.col('WhiteRatingDiff').alias('rating_diff'),
    pl.lit(True).alias('is_white'),
    pl.when(pl.col('Result')=='1-0').then(1.0)
    .when(pl.col('Result')=='0-1').then(0.0)
    .otherwise(0.5).alias('score'),
    pl.col('berserk_white').alias('berserked'),
    pl.col('first_clk_white').alias('first_clk'),
    pl.col('last_clk_white').alias('last_clk'),
])

black_sampled = games.filter(
    pl.col('black_hash').map_elements(is_sampled, return_dtype=pl.Boolean)
).with_columns([
    pl.col('black_hash').alias('player_hash'),
    pl.col('white_hash').alias('opp_hash'),
    pl.col('BlackElo').alias('rating'),
    pl.col('WhiteElo').alias('opp_rating'),
    pl.col('BlackRatingDiff').alias('rating_diff'),
    pl.lit(False).alias('is_white'),
    pl.when(pl.col('Result')=='0-1').then(1.0)
    .when(pl.col('Result')=='1-0').then(0.0)
    .otherwise(0.5).alias('score'),
    pl.col('berserk_black').alias('berserked'),
    pl.col('first_clk_black').alias('first_clk'),
    pl.col('last_clk_black').alias('last_clk'),
])

KEEP_COLS = ['player_hash','opp_hash','rating','opp_rating','rating_diff',
             'is_white','score','berserked','first_clk','last_clk',
             'start_dt','end_dt','tc_class','event_type','arena_id',
             'base_sec','inc_sec','ply_count','Termination']

player_games = pl.concat([
    white_sampled.select(KEEP_COLS),
    black_sampled.select(KEEP_COLS),
])
del white_sampled, black_sampled, games

log.info(f"Player-perspective rows: {len(player_games):,}")

# ============================================================
# Sessions (pool games only, gap < 30 min)
# ============================================================
log.info("\nBuilding sessions (G=30 min)...")

# Sort by player and start time
player_games = player_games.sort(['player_hash','start_dt'])

# Session ID: increment when gap > 30 min or different player
# For pool games only
pool = player_games.filter(pl.col('event_type')=='pool')
pool = pool.with_columns([
    (pl.col('start_dt') - pl.col('end_dt').shift(1).over('player_hash')).dt.total_seconds().alias('gap_sec'),
    (pl.col('player_hash') != pl.col('player_hash').shift(1)).alias('new_player'),
])
pool = pool.with_columns(
    (pl.col('new_player') | pl.col('gap_sec').is_null() | (pl.col('gap_sec') > 1800)).cum_sum().alias('session_id')
)

# Session-level aggregates
pool = pool.with_columns([
    pl.col('score').cum_sum().over('session_id').alias('session_score_cum'),
    pl.col('rating_diff').cum_sum().over('session_id').alias('session_rating_change'),
    pl.arange(0, pl.len()).over('session_id').alias('game_in_session'),
])

# Parity for partitioning
pool = pool.with_columns(
    pl.col('player_hash').str.slice(-1).is_in(list('02468ace')).alias('even_hash')
)

# Write partitioned
even = pool.filter(pl.col('even_hash'))
odd = pool.filter(~pl.col('even_hash'))

even.write_parquet(str(CHASE / 'pool_even.parquet'))
odd.write_parquet(str(CHASE / 'pool_odd.parquet'))

# Also write arena games for berserk analysis
arena = player_games.filter(pl.col('event_type')=='arena')
arena = arena.with_columns(
    pl.col('player_hash').str.slice(-1).is_in(list('02468ace')).alias('even_hash')
)
arena.filter(pl.col('even_hash')).write_parquet(str(CHASE / 'arena_even.parquet'))
arena.filter(~pl.col('even_hash')).write_parquet(str(CHASE / 'arena_odd.parquet'))

log.info(f"\nPool games: even={len(even):,}, odd={len(odd):,}")
log.info(f"Arena games: {len(arena):,}")

# Report counts by category
for label, df in [('Pool even', even), ('Pool odd', odd)]:
    tc_counts = df.group_by('tc_class').agg(pl.len().alias('n')).sort('n', descending=True)
    log.info(f"\n{label} by time control:")
    for r in tc_counts.iter_rows(named=True):
        log.info(f"  {r['tc_class']}: {r['n']:,}")

n_sessions_even = even['session_id'].n_unique()
n_players_even = even['player_hash'].n_unique()
log.info(f"\nEven: {n_players_even:,} players, {n_sessions_even:,} sessions")

peak = log_peak()
log.info(f"\n=== Stage 0 DONE. Peak RSS: {peak:.2f} GB ===")
