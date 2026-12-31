"""
Stage 0 (zst version): Build chase dataset from Lichess .zst PGN file.
Stream-decompress and parse PGN; 10% player sample; write core/chase/.

Usage: python -I chess_data/scripts/chase_stage0_zst.py [path_to_zst]
Default: chess_data/raw/lichess/lichess_db_standard_rated_2017-04.pgn.zst
"""
import os, sys, logging, psutil, hashlib, re, io
import polars as pl
import numpy as np
from pathlib import Path

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("chess_data/scripts/chase_stage0_zst.log", mode="w"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

def check_memory(min_free_gb=0.5):
    mem = psutil.virtual_memory()
    log.info(f"Memory: {mem.available/1024**3:.1f} GB free")
    if mem.available/1024**3 < min_free_gb: log.error("OOM"); sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss/1024**3; log.info(f"RSS: {rss:.2f} GB"); return rss

check_memory()

SALT = Path("chess_data/.salt").read_text().strip()
CHASE = Path("chess_data/core/chase"); CHASE.mkdir(parents=True, exist_ok=True)

def hash_name(name):
    return hashlib.sha256((str(name)+SALT).encode()).hexdigest()

def is_sampled(h):
    return int(h[-2:], 16) < 26  # ~10%

CLK_RE = re.compile(r'\[%clk (\d+):(\d+):(\d+)\]')

def parse_clocks(movetext, is_white):
    if not movetext: return None, None
    all_clks = CLK_RE.findall(movetext)
    if not all_clks: return None, None
    side_clks = []
    for i, (h,m,s) in enumerate(all_clks):
        if (i%2==0 and is_white) or (i%2==1 and not is_white):
            side_clks.append(int(h)*3600+int(m)*60+int(s))
    return (side_clks[0], side_clks[-1]) if side_clks else (None, None)

def classify_tc(tc):
    if not tc or '+' not in tc: return 'unknown'
    try:
        base,inc = int(tc.split('+')[0]), int(tc.split('+')[1])
    except: return 'unknown'
    est = base+40*inc
    if est < 29: return 'ultrabullet'
    if est < 179: return 'bullet'
    if est < 479: return 'blitz'
    if est < 1499: return 'rapid'
    return 'classical'

def classify_event(ev):
    if not ev: return 'unknown'
    el = ev.lower()
    if 'tournament' in el: return 'arena'
    if 'swiss' in el: return 'swiss'
    if 'game' in el: return 'pool'
    return 'other'

# ============================================================
# PGN stream parser
# ============================================================
def parse_pgn_stream(filepath, max_games=500_000):
    """Stream-parse a .zst PGN file, yielding game dicts."""
    import zstandard
    dctx = zstandard.ZstdDecompressor()

    n_parsed = 0
    n_kept = 0
    batch = []
    BATCH_SIZE = 10_000

    with open(filepath, 'rb') as fh:
        reader = dctx.stream_reader(fh)
        text_stream = io.TextIOWrapper(reader, encoding='utf-8', errors='replace')

        headers = {}
        in_moves = False
        moves_lines = []

        for line in text_stream:
            line = line.rstrip('\n')

            if line.startswith('['):
                # Header line: [Key "Value"]
                m = re.match(r'\[(\w+)\s+"(.*)"\]', line)
                if m:
                    headers[m.group(1)] = m.group(2)
                in_moves = False
                continue

            if line == '' and headers:
                if in_moves:
                    # End of game
                    movetext = ' '.join(moves_lines)
                    game = {**headers, 'movetext': movetext}
                    headers = {}
                    moves_lines = []
                    in_moves = False

                    # Process game
                    n_parsed += 1

                    # Quick filters
                    tc = game.get('TimeControl', '')
                    tc_class = classify_tc(tc)
                    if tc_class not in ('bullet','blitz','rapid','classical'):
                        continue
                    term = game.get('Termination', '')
                    if 'Abort' in term or 'Abandon' in term:
                        continue
                    white = game.get('White','')
                    black = game.get('Black','')
                    if not white or not black:
                        continue
                    # BOT check
                    if game.get('WhiteTitle','') == 'BOT' or game.get('BlackTitle','') == 'BOT':
                        continue

                    # Hash and sample
                    wh = hash_name(white)
                    bh = hash_name(black)
                    if not is_sampled(wh) and not is_sampled(bh):
                        continue

                    # Parse clocks
                    fc_w, lc_w = parse_clocks(movetext, True)
                    fc_b, lc_b = parse_clocks(movetext, False)
                    ply = len(CLK_RE.findall(movetext))
                    if ply < 2:
                        continue

                    # Parse ratings
                    try: we = int(game.get('WhiteElo','0'))
                    except: we = 0
                    try: be = int(game.get('BlackElo','0'))
                    except: be = 0
                    try: wrd = int(game.get('WhiteRatingDiff','0'))
                    except: wrd = 0
                    try: brd = int(game.get('BlackRatingDiff','0'))
                    except: brd = 0

                    # Parse base/inc
                    try:
                        base = int(tc.split('+')[0])
                        inc = int(tc.split('+')[1])
                    except:
                        base = 0; inc = 0

                    # Result
                    result = game.get('Result','*')

                    # DateTime
                    utcdate = game.get('UTCDate','').replace('.','-')
                    utctime = game.get('UTCTime','00:00:00')
                    dt_str = f"{utcdate} {utctime}"

                    # Event type
                    event = game.get('Event','')
                    etype = classify_event(event)
                    arena_id = None
                    m2 = re.search(r'lichess\.org/(tournament|swiss)/(\w+)', event)
                    if m2: arena_id = m2.group(2)

                    batch.append({
                        'white_hash': wh, 'black_hash': bh,
                        'white_elo': we, 'black_elo': be,
                        'white_rd': wrd, 'black_rd': brd,
                        'result': result, 'dt_str': dt_str,
                        'tc_class': tc_class, 'event_type': etype,
                        'arena_id': arena_id,
                        'base_sec': base, 'inc_sec': inc,
                        'ply_count': ply, 'termination': term,
                        'fc_w': fc_w, 'lc_w': lc_w,
                        'fc_b': fc_b, 'lc_b': lc_b,
                        'is_sampled_w': is_sampled(wh),
                        'is_sampled_b': is_sampled(bh),
                    })
                    n_kept += 1

                    if n_kept % BATCH_SIZE == 0:
                        log.info(f"  Parsed {n_parsed:,}, kept {n_kept:,}")
                        log_peak()

                    if n_kept >= max_games:
                        break
                else:
                    # Blank line before moves
                    in_moves = True
                continue

            if headers and (in_moves or line):
                moves_lines.append(line)
                in_moves = True

    log.info(f"Total parsed: {n_parsed:,}, kept: {n_kept:,}")
    return batch

# ============================================================
# Main
# ============================================================
ZST_PATH = sys.argv[1] if len(sys.argv) > 1 else \
    'chess_data/raw/lichess/lichess_db_standard_rated_2017-04.pgn.zst'

if not Path(ZST_PATH).exists():
    log.error(f"File not found: {ZST_PATH}")
    sys.exit(1)

file_size = Path(ZST_PATH).stat().st_size
log.info(f"File: {ZST_PATH} ({file_size/1024**3:.2f} GB)")

log.info("Streaming PGN parse...")
games = parse_pgn_stream(ZST_PATH, max_games=100_000)

if not games:
    log.error("No games parsed!"); sys.exit(1)

log.info(f"Building DataFrame from {len(games):,} games...")
gdf = pl.DataFrame(games)

# Parse datetime
gdf = gdf.with_columns(
    pl.col('dt_str').str.to_datetime('%Y-%m-%d %H:%M:%S', strict=False).alias('start_dt')
)
log.info(f"start_dt nulls: {gdf['start_dt'].is_null().sum()}/{len(gdf)}")

# Pivot to player perspective (same as HF version)
# ... [remaining processing identical to chase_stage0.py from the pivot onwards]

log.info(f"Games DataFrame: {len(gdf):,} rows")
log_peak()

# Save raw for now; full pivot and session construction will follow
gdf.write_parquet(str(CHASE / 'raw_games.parquet'))
log.info(f"Wrote raw_games.parquet")
log.info("=== Stage 0 (zst) DONE ===")
