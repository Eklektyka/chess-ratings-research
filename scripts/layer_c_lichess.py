"""
layer_c_lichess.py — Lichess standard rated PGN pipeline (batch mode).

Usage:  python -u -I chess_data/scripts/layer_c_lichess.py YYYY-MM

Streams (or downloads then parses) a monthly PGN from database.lichess.org.
Before parsing, runs a 60-second speed test. If < 5 MB/s, switches to
two-step: download .zst with resume support, then parse from the local file.

Outputs:
  - chess_data/core/lichess_games.parquet
  - chess_data/core/lichess_player_games.parquet
"""

import gc
import hashlib
import io
import os
import re
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import zstandard as zstd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
CHESS_DIR = SCRIPT_DIR.parent
SALT_FILE = CHESS_DIR / ".salt"
CORE_DIR = CHESS_DIR / "core"
BATCH_DIR = CHESS_DIR / "raw" / "lichess" / "batches"
DOWNLOAD_DIR = CHESS_DIR / "raw" / "lichess"
OUT_GAMES = CORE_DIR / "lichess_games.parquet"
OUT_PLAYER_GAMES = CORE_DIR / "lichess_player_games.parquet"
CORE_DIR.mkdir(parents=True, exist_ok=True)
BATCH_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_URL = "https://database.lichess.org/standard/"
MAX_ATTEMPTS = 3
BATCH_SIZE = 1_000_000
PROGRESS_EVERY = 500_000
SESSION_GAP_MINUTES = 30
SPEED_TEST_SECONDS = 60
SPEED_THRESHOLD_MBS = 5.0

HEADERS_WANTED = {
    "White", "Black", "WhiteElo", "BlackElo",
    "WhiteRatingDiff", "BlackRatingDiff",
    "Result", "UTCDate", "UTCTime", "TimeControl",
    "Event", "Termination", "WhiteTitle", "BlackTitle",
}

# ---------------------------------------------------------------------------
# PyArrow schemas
# ---------------------------------------------------------------------------
GAMES_SCHEMA = pa.schema([
    pa.field("game_id",           pa.string()),
    pa.field("white_hash",        pa.string()),
    pa.field("black_hash",        pa.string()),
    pa.field("white_elo",         pa.int32()),
    pa.field("black_elo",         pa.int32()),
    pa.field("white_rating_diff", pa.int32()),
    pa.field("black_rating_diff", pa.int32()),
    pa.field("result",            pa.string()),
    pa.field("utc_datetime",      pa.timestamp("us")),
    pa.field("time_control",      pa.string()),
    pa.field("tc_class",          pa.string()),
    pa.field("event",             pa.string()),
    pa.field("termination",       pa.string()),
    pa.field("white_title",       pa.string()),
    pa.field("black_title",       pa.string()),
])

PLAYERS_SCHEMA = pa.schema([
    pa.field("player_hash",     pa.string()),
    pa.field("game_id",         pa.string()),
    pa.field("color",           pa.string()),
    pa.field("rating",          pa.int32()),
    pa.field("opponent_rating", pa.int32()),
    pa.field("result",          pa.float64()),
    pa.field("rating_diff",     pa.int32()),
    pa.field("utc_datetime",    pa.timestamp("us")),
    pa.field("tc_class",        pa.string()),
])

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_salt() -> str:
    return SALT_FILE.read_text().strip()


def sha256_hash(value: str, salt: str) -> str:
    return hashlib.sha256((value + salt).encode()).hexdigest()


def game_id_hash(white: str, black: str, utc_date: str, utc_time: str, tc: str) -> str:
    return hashlib.sha256(f"{white}|{black}|{utc_date}|{utc_time}|{tc}".encode()).hexdigest()


def tc_class(time_control: str) -> str | None:
    if not time_control or time_control == "-":
        return None
    parts = time_control.split("+")
    try:
        initial = int(parts[0])
        increment = int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        return None
    total = initial + 40 * increment
    if 180 <= total <= 479:
        return "blitz"
    if 480 <= total <= 1499:
        return "rapid"
    return None


def parse_elo(val: str) -> int | None:
    if not val or val == "?" or val.endswith("?"):
        return None
    try:
        return int(val)
    except ValueError:
        return None


def parse_rating_diff(val: str) -> int | None:
    if not val or val == "?":
        return None
    val = val.rstrip("?").strip()
    try:
        return int(val)
    except ValueError:
        return None


HEADER_RE = re.compile(r'^\[(\w+)\s+"(.*)"\]$')


def _fmt_elapsed(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    elif m > 0:
        return f"{m}m {s:02d}s"
    else:
        return f"{s}s"


def _fmt_eta(elapsed: float, bytes_done: int, bytes_total: int | None) -> str:
    if bytes_total is None or bytes_done == 0:
        return "ETA: unknown"
    frac = bytes_done / bytes_total
    if frac <= 0 or frac >= 1:
        return "ETA: --"
    remaining = (elapsed / frac) - elapsed
    return f"ETA: {_fmt_elapsed(remaining)} ({frac*100:.1f}%)"


def _mem_mb() -> str:
    try:
        import psutil
        return f"{psutil.Process().memory_info().rss / 1e6:.0f} MB"
    except Exception:
        return "?"


# ---------------------------------------------------------------------------
# Speed test
# ---------------------------------------------------------------------------

def speed_test(url: str, seconds: int = SPEED_TEST_SECONDS) -> float:
    """Download to null sink for `seconds`, return MB/s."""
    print(f"Speed test: downloading for {seconds}s to measure throughput...")
    resp = requests.get(url, stream=True, timeout=30)
    resp.raise_for_status()
    total = 0
    t0 = time.time()
    try:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            total += len(chunk)
            if time.time() - t0 >= seconds:
                break
    finally:
        resp.close()
    elapsed = time.time() - t0
    mbs = total / elapsed / 1e6
    print(f"  {total / 1e6:.1f} MB in {elapsed:.1f}s = {mbs:.2f} MB/s")
    return mbs


# ---------------------------------------------------------------------------
# Two-step download with resume
# ---------------------------------------------------------------------------

def download_with_resume(url: str, dest: Path) -> None:
    """Download file with HTTP Range resume support."""
    headers = {"User-Agent": "chess_data_pipeline/1.0"}
    existing = 0
    if dest.exists():
        existing = dest.stat().st_size
        headers["Range"] = f"bytes={existing}-"
        print(f"  Resuming from {existing / 1e6:.1f} MB")

    resp = requests.get(url, stream=True, headers=headers, timeout=60)
    if resp.status_code == 416:
        print("  File already complete (416 Range Not Satisfiable)")
        return
    resp.raise_for_status()

    cl = resp.headers.get("Content-Length")
    full_size = (int(cl) + existing) if cl else None

    mode = "ab" if existing > 0 and resp.status_code == 206 else "wb"
    if mode == "wb":
        existing = 0

    total = existing
    t0 = time.time()
    last_report = 0
    with open(dest, mode) as f:
        for chunk in resp.iter_content(chunk_size=1 << 16):
            f.write(chunk)
            total += len(chunk)
            if total - last_report >= 50 * 1e6:
                last_report = total
                elapsed = time.time() - t0
                mbs = (total - existing) / elapsed / 1e6 if elapsed > 0 else 0
                if full_size:
                    print(f"  {total/1e6:.0f} / {full_size/1e6:.0f} MB ({100*total/full_size:.1f}%) — {mbs:.1f} MB/s")
                else:
                    print(f"  {total/1e6:.0f} MB — {mbs:.1f} MB/s")
    resp.close()
    elapsed = time.time() - t0
    print(f"  Download complete: {total/1e6:.1f} MB in {_fmt_elapsed(elapsed)}")


# ---------------------------------------------------------------------------
# Game conversion (same as before)
# ---------------------------------------------------------------------------

def _games_to_arrow(games: list[dict]) -> pa.Table:
    return pa.table(
        {
            "game_id":           pa.array([g["game_id"] for g in games], type=pa.string()),
            "white_hash":        pa.array([g["white_hash"] for g in games], type=pa.string()),
            "black_hash":        pa.array([g["black_hash"] for g in games], type=pa.string()),
            "white_elo":         pa.array([g["white_elo"] for g in games], type=pa.int32()),
            "black_elo":         pa.array([g["black_elo"] for g in games], type=pa.int32()),
            "white_rating_diff": pa.array([g["white_rating_diff"] for g in games], type=pa.int32()),
            "black_rating_diff": pa.array([g["black_rating_diff"] for g in games], type=pa.int32()),
            "result":            pa.array([g["result"] for g in games], type=pa.string()),
            "utc_datetime":      pa.array([int(g["utc_datetime"].timestamp()*1e6) if g["utc_datetime"] else None for g in games], type=pa.timestamp("us")),
            "time_control":      pa.array([g["time_control"] for g in games], type=pa.string()),
            "tc_class":          pa.array([g["tc_class"] for g in games], type=pa.string()),
            "event":             pa.array([g["event"] for g in games], type=pa.string()),
            "termination":       pa.array([g["termination"] for g in games], type=pa.string()),
            "white_title":       pa.array([g["white_title"] for g in games], type=pa.string()),
            "black_title":       pa.array([g["black_title"] for g in games], type=pa.string()),
        },
        schema=GAMES_SCHEMA,
    )


def result_to_score(result: str, color: str) -> float:
    if color == "white":
        return {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(result, float("nan"))
    else:
        return {"1-0": 0.0, "0-1": 1.0, "1/2-1/2": 0.5}.get(result, float("nan"))


def _games_to_players_arrow(games: list[dict]) -> pa.Table:
    n = len(games)

    def _side(color):
        my_hash = "white_hash" if color == "white" else "black_hash"
        my_elo  = "white_elo"  if color == "white" else "black_elo"
        opp_elo = "black_elo"  if color == "white" else "white_elo"
        my_rd   = "white_rating_diff" if color == "white" else "black_rating_diff"
        return pa.table({
            "player_hash":     pa.array([g[my_hash] for g in games], type=pa.string()),
            "game_id":         pa.array([g["game_id"] for g in games], type=pa.string()),
            "color":           pa.array([color]*n, type=pa.string()),
            "rating":          pa.array([g[my_elo] for g in games], type=pa.int32()),
            "opponent_rating": pa.array([g[opp_elo] for g in games], type=pa.int32()),
            "result":          pa.array([result_to_score(g["result"], color) for g in games], type=pa.float64()),
            "rating_diff":     pa.array([g[my_rd] for g in games], type=pa.int32()),
            "utc_datetime":    pa.array([int(g["utc_datetime"].timestamp()*1e6) if g["utc_datetime"] else None for g in games], type=pa.timestamp("us")),
            "tc_class":        pa.array([g["tc_class"] for g in games], type=pa.string()),
        }, schema=PLAYERS_SCHEMA)

    return pa.concat_tables([_side("white"), _side("black")])


# ---------------------------------------------------------------------------
# Batch writer
# ---------------------------------------------------------------------------

class BatchWriter:
    def __init__(self):
        self._batch_num = 0

    def write(self, games: list[dict]) -> None:
        idx = self._batch_num
        gp = BATCH_DIR / f"games_{idx:05d}.parquet"
        pp = BATCH_DIR / f"players_{idx:05d}.parquet"
        pq.write_table(_games_to_arrow(games), gp, compression="zstd")
        pq.write_table(_games_to_players_arrow(games), pp, compression="zstd")
        print(f"  Batch {idx:05d}: {len(games):,} games -> {gp.stat().st_size/1e6:.1f} MB + {pp.stat().st_size/1e6:.1f} MB  [mem: {_mem_mb()}]", flush=True)
        self._batch_num += 1

    @property
    def batch_count(self) -> int:
        return self._batch_num

    def existing_batch_files(self) -> tuple[list[Path], list[Path]]:
        return sorted(BATCH_DIR.glob("games_?????.parquet")), sorted(BATCH_DIR.glob("players_?????.parquet"))

    def delete_batches(self) -> None:
        for p in BATCH_DIR.glob("games_?????.parquet"):
            p.unlink()
        for p in BATCH_DIR.glob("players_?????.parquet"):
            p.unlink()
        print("  Batch files deleted.")


# ---------------------------------------------------------------------------
# PGN streaming parser
# ---------------------------------------------------------------------------

def _process_one_game(h: dict, salt: str) -> dict | None:
    if h.get("WhiteTitle") == "BOT" or h.get("BlackTitle") == "BOT":
        return None
    term = h.get("Termination", "")
    if term == "Abandoned":
        return None
    result = h.get("Result", "")
    if result not in {"1-0", "0-1", "1/2-1/2"}:
        return None
    tc_raw = h.get("TimeControl", "")
    tc = tc_class(tc_raw)
    if tc is None:
        return None
    we_raw = h.get("WhiteElo", "?")
    be_raw = h.get("BlackElo", "?")
    if we_raw.endswith("?") or be_raw.endswith("?"):
        return None
    we = parse_elo(we_raw)
    be = parse_elo(be_raw)
    if we is None or be is None:
        return None
    if not (600 <= we <= 3500 and 600 <= be <= 3500):
        return None
    wrd = parse_rating_diff(h.get("WhiteRatingDiff", ""))
    brd = parse_rating_diff(h.get("BlackRatingDiff", ""))
    utc_date = h.get("UTCDate", "")
    utc_time = h.get("UTCTime", "")
    try:
        utc_dt = datetime.strptime(f"{utc_date} {utc_time}", "%Y.%m.%d %H:%M:%S")
    except ValueError:
        utc_dt = None
    wu = h.get("White", "")
    bu = h.get("Black", "")
    return {
        "game_id":           game_id_hash(wu, bu, utc_date, utc_time, tc_raw),
        "white_hash":        sha256_hash(wu, salt),
        "black_hash":        sha256_hash(bu, salt),
        "white_elo":         we,
        "black_elo":         be,
        "white_rating_diff": wrd,
        "black_rating_diff": brd,
        "result":            result,
        "utc_datetime":      utc_dt,
        "time_control":      tc_raw,
        "tc_class":          tc,
        "event":             h.get("Event", ""),
        "termination":       term,
        "white_title":       h.get("WhiteTitle") or None,
        "black_title":       h.get("BlackTitle") or None,
    }


def parse_pgn_headers(
    text_iter,
    writer: BatchWriter,
    t_start: float,
    bytes_counter: list,
    content_length: int | None,
) -> dict[str, int]:
    salt = load_salt()
    fc = {"bot": 0, "abandoned": 0, "bad_rating": 0, "provisional_rating": 0,
          "wrong_tc": 0, "bad_result": 0, "total_parsed": 0}
    games: list[dict] = []
    ch: dict[str, str] = {}
    total_parsed = 0
    total_kept = 0
    last_prog = 0

    def _flush():
        nonlocal total_kept
        if games:
            writer.write(games)
            total_kept += len(games)
            games.clear()
            gc.collect()

    def _prog():
        nonlocal last_prog
        if total_parsed - last_prog >= PROGRESS_EVERY:
            last_prog = total_parsed
            el = time.time() - t_start
            eta = _fmt_eta(el, bytes_counter[0], content_length)
            print(f"  Parsed {total_parsed:,} | kept {total_kept+len(games):,} | "
                  f"bot={fc['bot']:,} prov={fc['provisional_rating']:,} "
                  f"wrong_tc={fc['wrong_tc']:,} | {_fmt_elapsed(el)} | {eta}", flush=True)

    def _count_drop(h):
        if h.get("WhiteTitle") == "BOT" or h.get("BlackTitle") == "BOT":
            fc["bot"] += 1
        elif h.get("Termination", "") == "Abandoned":
            fc["abandoned"] += 1
        elif h.get("Result", "") not in {"1-0", "0-1", "1/2-1/2"}:
            fc["bad_result"] += 1
        elif tc_class(h.get("TimeControl", "")) is None:
            fc["wrong_tc"] += 1
        elif h.get("WhiteElo", "?").endswith("?") or h.get("BlackElo", "?").endswith("?"):
            fc["provisional_rating"] += 1
        else:
            fc["bad_rating"] += 1

    for raw_line in text_iter:
        line = raw_line.rstrip("\n").rstrip("\r")
        if not line:
            if ch:
                total_parsed += 1
                fc["total_parsed"] = total_parsed
                _prog()
                game = _process_one_game(ch, salt)
                if game is None:
                    _count_drop(ch)
                else:
                    games.append(game)
                    if len(games) >= BATCH_SIZE:
                        el = time.time() - t_start
                        print(f"  Flushing batch #{writer.batch_count} at {total_parsed:,} | {_fmt_elapsed(el)}", flush=True)
                        _flush()
                ch = {}
            continue
        if line.startswith("["):
            m = HEADER_RE.match(line)
            if m and m.group(1) in HEADERS_WANTED:
                ch[m.group(1)] = m.group(2)
            continue

    if ch:
        total_parsed += 1
        fc["total_parsed"] = total_parsed
        game = _process_one_game(ch, salt)
        if game is None:
            _count_drop(ch)
        else:
            games.append(game)

    if games:
        _flush()

    fc["total_kept"] = total_kept
    return fc


# ---------------------------------------------------------------------------
# Streaming infrastructure
# ---------------------------------------------------------------------------

class _CountingChunkedReader(io.RawIOBase):
    def __init__(self, iterator, bytes_counter: list):
        self._iterator = iterator
        self._buf = b""
        self._exhausted = False
        self._bytes_counter = bytes_counter

    def readable(self):
        return True

    def readinto(self, b):
        if self._exhausted and not self._buf:
            return 0
        while not self._buf and not self._exhausted:
            try:
                chunk = next(self._iterator)
                if chunk:
                    self._buf = chunk
                    self._bytes_counter[0] += len(chunk)
            except StopIteration:
                self._exhausted = True
                break
        if not self._buf:
            return 0
        n = min(len(b), len(self._buf))
        b[:n] = self._buf[:n]
        self._buf = self._buf[n:]
        return n


class _CountingFileWrapper:
    """Wraps a file object, counting bytes read for progress."""
    def __init__(self, fh, counter: list):
        self._fh = fh
        self._counter = counter

    def read(self, n=-1):
        data = self._fh.read(n)
        if data:
            self._counter[0] += len(data)
        return data

    def readinto(self, b):
        data = self._fh.read(len(b))
        n = len(data)
        b[:n] = data
        self._counter[0] += n
        return n

    def readable(self):
        return True

    def seekable(self):
        return False


def stream_and_parse(url: str, writer: BatchWriter, t_start: float) -> dict[str, int]:
    """Stream + decompress + parse in one pass."""
    print(f"  Opening stream: {url}")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    cl_raw = resp.headers.get("Content-Length")
    cl = int(cl_raw) if cl_raw else None
    if cl:
        print(f"  Content-Length: {cl/1e9:.2f} GB (compressed)")
    bytes_counter = [0]
    raw_reader = _CountingChunkedReader(resp.iter_content(chunk_size=1<<16), bytes_counter)
    dctx = zstd.ZstdDecompressor(max_window_size=2**31)
    decomp = dctx.stream_reader(raw_reader, closefd=False)
    text = io.TextIOWrapper(decomp, encoding="utf-8", errors="replace")
    try:
        fc = parse_pgn_headers(text, writer, t_start, bytes_counter, cl)
    finally:
        for obj in [text, decomp, resp]:
            try:
                obj.close()
            except Exception:
                pass
    print(f"  Compressed bytes: {bytes_counter[0]/1e9:.2f} GB")
    return fc


def parse_from_file(zst_path: Path, writer: BatchWriter, t_start: float) -> dict[str, int]:
    """Parse from a local .zst file."""
    file_size = zst_path.stat().st_size
    print(f"  Parsing from local file: {zst_path} ({file_size/1e6:.1f} MB)")
    bytes_counter = [0]
    dctx = zstd.ZstdDecompressor(max_window_size=2**31)
    with open(zst_path, "rb") as fh:
        counting = _CountingFileWrapper(fh, bytes_counter)
        reader = dctx.stream_reader(counting, closefd=False)
        text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        fc = parse_pgn_headers(text, writer, t_start, bytes_counter, file_size)
    return fc


# ---------------------------------------------------------------------------
# Session IDs
# ---------------------------------------------------------------------------

def assign_session_ids(df: pl.DataFrame) -> pl.DataFrame:
    gap_ns = SESSION_GAP_MINUTES * 60 * 1_000_000_000
    df = df.sort(["player_hash", "tc_class", "utc_datetime"])
    df = df.with_columns(
        pl.col("utc_datetime").diff().over(["player_hash", "tc_class"]).alias("_td")
    )
    df = df.with_columns(
        (pl.col("_td").is_null() | (pl.col("_td").dt.total_nanoseconds() > gap_ns))
        .cast(pl.Int32).alias("_ns")
    )
    df = df.with_columns(
        pl.col("_ns").cum_sum().over(["player_hash", "tc_class"]).alias("session_id")
    )
    return df.drop(["_td", "_ns"])


# ---------------------------------------------------------------------------
# Post-streaming merge
# ---------------------------------------------------------------------------

def merge_and_finalise(writer: BatchWriter, fc: dict, t_start: float):
    gf, pf = writer.existing_batch_files()
    if not gf:
        raise RuntimeError("No batch files found.")

    print(f"\nMerging {len(gf)} game batches...")
    df_games = pl.concat([pl.read_parquet(p) for p in gf])
    print(f"  Games: {len(df_games):,} rows")

    print(f"Merging {len(pf)} player batches...")
    df_player = pl.concat([pl.read_parquet(p) for p in pf])
    print(f"  Players: {len(df_player):,} rows")

    print("Computing session IDs...")
    df_player = assign_session_ids(df_player)

    # Validate order
    bad = df_player.with_columns(
        pl.col("utc_datetime").diff().over(["player_hash","tc_class"]).dt.total_seconds().alias("_d")
    ).filter(pl.col("_d") < 0)
    assert len(bad) == 0, f"Order violation: {len(bad)} rows"
    print("  Session order OK")

    df_games.write_parquet(OUT_GAMES, compression="zstd")
    print(f"  {OUT_GAMES}: {OUT_GAMES.stat().st_size/1e6:.1f} MB")
    df_player.write_parquet(OUT_PLAYER_GAMES, compression="zstd")
    print(f"  {OUT_PLAYER_GAMES}: {OUT_PLAYER_GAMES.stat().st_size/1e6:.1f} MB")

    writer.delete_batches()

    # Summary
    tp = fc.get("total_parsed", 0)
    kept = len(df_games)
    unique = pl.concat([df_games["white_hash"], df_games["black_hash"]]).n_unique()
    dtcol = df_games["utc_datetime"].drop_nulls()
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Parsed:  {tp:,}  |  Kept: {kept:,}  |  Unique players: {unique:,}")
    print(f"Date range: {dtcol.min()} to {dtcol.max()}")
    for row in df_games["tc_class"].value_counts(sort=True).iter_rows():
        print(f"  {row[0]}: {row[1]:,}")
    print(f"Player-game rows: {len(df_player):,}")
    print(f"Total elapsed: {_fmt_elapsed(time.time() - t_start)}")
    print(f"{'='*60}")

    return df_games, df_player


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python -u -I layer_c_lichess.py YYYY-MM")
        sys.exit(1)

    ym = sys.argv[1]
    if not re.match(r"\d{4}-\d{2}$", ym):
        print(f"Invalid month format: {ym} (expected YYYY-MM)")
        sys.exit(1)

    url = f"{BASE_URL}lichess_db_standard_rated_{ym}.pgn.zst"
    print(f"layer_c_lichess.py — month={ym}")
    print(f"URL: {url}")
    print(f"Output: {CORE_DIR}")

    # Skip if outputs exist
    if OUT_GAMES.exists() and OUT_PLAYER_GAMES.exists():
        try:
            ng = pl.scan_parquet(OUT_GAMES).select(pl.len()).collect().item()
            np_ = pl.scan_parquet(OUT_PLAYER_GAMES).select(pl.len()).collect().item()
            if ng > 0 and np_ > 0:
                print(f"Outputs already exist ({ng:,} games, {np_:,} player-games). Delete to re-run.")
                sys.exit(0)
        except Exception:
            pass

    # Clear stale batches
    if list(BATCH_DIR.glob("games_?????.parquet")):
        print("Clearing stale batch files...")
        for p in BATCH_DIR.glob("games_?????.parquet"):
            p.unlink()
        for p in BATCH_DIR.glob("players_?????.parquet"):
            p.unlink()

    # Speed test
    mbs = speed_test(url)
    use_two_step = mbs < SPEED_THRESHOLD_MBS
    if use_two_step:
        print(f"  {mbs:.2f} MB/s < {SPEED_THRESHOLD_MBS} MB/s threshold -> two-step mode (download then parse)")
    else:
        print(f"  {mbs:.2f} MB/s >= {SPEED_THRESHOLD_MBS} MB/s threshold -> direct streaming mode")

    writer = BatchWriter()
    fc = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            print(f"\nAttempt {attempt}/{MAX_ATTEMPTS}...")
            t0 = time.time()

            if use_two_step:
                zst_path = DOWNLOAD_DIR / f"lichess_db_standard_rated_{ym}.pgn.zst"
                download_with_resume(url, zst_path)
                fc = parse_from_file(zst_path, writer, t0)
            else:
                fc = stream_and_parse(url, writer, t0)

            print(f"  Done: {fc['total_parsed']:,} parsed, {fc.get('total_kept',0):,} kept, "
                  f"{writer.batch_count} batches in {_fmt_elapsed(time.time()-t0)}")
            break
        except Exception as exc:
            print(f"  Attempt {attempt} failed: {exc}")
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"All {MAX_ATTEMPTS} attempts failed.") from exc
            print("  Clearing partial batches...")
            for p in BATCH_DIR.glob("games_?????.parquet"):
                p.unlink()
            for p in BATCH_DIR.glob("players_?????.parquet"):
                p.unlink()
            writer = BatchWriter()

    if writer.batch_count == 0:
        print("No games passed filters.")
        sys.exit(1)

    t0_merge = time.time()
    merge_and_finalise(writer, fc, t0_merge)
    print("\nLayer C DONE.")


if __name__ == "__main__":
    main()
