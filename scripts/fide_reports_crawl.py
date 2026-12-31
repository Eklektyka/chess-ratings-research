"""
fide_reports_crawl.py — Multi-worker FIDE tournament report crawler.

3 workers sharing a token-bucket limiter at 2.5 req/s total.
Auto-degrades to 1 req/s for 30 min if 5-min error rate > 5% or median
latency > 3s. Global pause on any 429.

Priority: recent-36 → random 10% → remainder.
Reloadable priority queue from core/fide_priority_tournaments.parquet
(inserted after recent-36 slice). Checked every 5,000 pages.

Run:  python -u -I chess_data/scripts/fide_reports_crawl.py [--test N]
"""

import argparse
import collections
import gc
import gzip
import hashlib
import logging
import os
import random
import re
import statistics
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

try:
    import requests
except ImportError:
    sys.exit("requests required")
try:
    import polars as pl
except ImportError:
    sys.exit("polars required")
try:
    from bs4 import BeautifulSoup
except ImportError:
    sys.exit("beautifulsoup4 required")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
CHESS_DIR = Path(__file__).resolve().parents[1]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s [%(threadName)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(CHESS_DIR / "layer_b_crawl.log", mode="a", encoding="utf-8"),
    ],
)
log = logging.getLogger("fide_crawl")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CORE_DIR    = CHESS_DIR / "core"
CACHE_DIR   = CHESS_DIR / "raw" / "fide" / "reports_cache"
SALT_FILE   = CHESS_DIR / ".salt"
RESULTS_DIR = CHESS_DIR / "raw" / "fide" / "results_partitions"

OUT_TOURN    = CORE_DIR / "fide_tournaments.parquet"
OUT_RESULTS  = CORE_DIR / "fide_tournament_results.parquet"
OUT_COVERAGE = CORE_DIR / "fide_report_coverage.parquet"
PRIORITY_PATH = CORE_DIR / "fide_priority_tournaments.parquet"

for _d in (CACHE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SALT = SALT_FILE.read_text().strip()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
UA               = "ChessDataAcademicProject/1.0 (academic research)"
FIDE_BASE        = "https://ratings.fide.com"
REPORT_URL       = f"{FIDE_BASE}/report.phtml"
NUM_WORKERS      = 3
NORMAL_RPS       = 2.5
DEGRADED_RPS     = 1.0
DEGRADE_WINDOW   = 300       # 5-min rolling window
DEGRADE_ERR_PCT  = 5.0       # error rate threshold
DEGRADE_LAT_S    = 3.0       # median latency threshold
DEGRADE_DURATION = 1800      # 30 min degraded
CHECKPOINT_EVERY = 500
PROGRESS_EVERY   = 100
DISK_CAP_BYTES   = 30 * 1024**3
GZIP_THRESHOLD   = 5 * 1024**3
RECENT_PERIODS   = 36
SAMPLE_SEED      = 42
SAMPLE_FRAC      = 0.10
BACKOFF_BASE     = 2.0
BACKOFF_MAX      = 120.0
QUEUE_RELOAD_EVERY = 5000

# ---------------------------------------------------------------------------
# Token bucket rate limiter (thread-safe)
# ---------------------------------------------------------------------------

class TokenBucket:
    def __init__(self, rate: float):
        self._rate = rate
        self._tokens = 1.0
        self._max_tokens = 1.0
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def set_rate(self, rate: float):
        with self._lock:
            now = time.monotonic()
            self._tokens = min(self._max_tokens, self._tokens + (now - self._last) * self._rate)
            self._last = now
            self._rate = rate

    @property
    def rate(self):
        return self._rate

    def acquire(self):
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self._max_tokens, self._tokens + (now - self._last) * self._rate)
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
            time.sleep(0.05)


class GlobalPause:
    """All workers pause when a 429 is seen."""
    def __init__(self):
        self._until = 0.0
        self._lock = threading.Lock()

    def pause(self, seconds: float):
        with self._lock:
            self._until = max(self._until, time.monotonic() + seconds)

    def wait(self):
        with self._lock:
            until = self._until
        remaining = until - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)


# ---------------------------------------------------------------------------
# Metrics (thread-safe rolling window)
# ---------------------------------------------------------------------------

class Metrics:
    def __init__(self, window: float = DEGRADE_WINDOW):
        self._window = window
        self._lock = threading.Lock()
        self._latencies: collections.deque = collections.deque()
        self._errors: collections.deque = collections.deque()
        self._requests: collections.deque = collections.deque()

    def record(self, latency: float, is_error: bool):
        now = time.monotonic()
        with self._lock:
            self._latencies.append((now, latency))
            self._requests.append(now)
            if is_error:
                self._errors.append(now)
            cutoff = now - self._window
            while self._latencies and self._latencies[0][0] < cutoff:
                self._latencies.popleft()
            while self._requests and self._requests[0] < cutoff:
                self._requests.popleft()
            while self._errors and self._errors[0] < cutoff:
                self._errors.popleft()

    def error_rate(self) -> float:
        with self._lock:
            n = len(self._requests)
            if n < 10:
                return 0.0
            return 100.0 * len(self._errors) / n

    def median_latency(self) -> float:
        with self._lock:
            lats = [l for _, l in self._latencies]
        if not lats:
            return 0.0
        return statistics.median(lats)

    def achieved_rps(self) -> float:
        with self._lock:
            n = len(self._requests)
        if n < 2:
            return 0.0
        return n / self._window


# ---------------------------------------------------------------------------
# Helpers (same parsing as before, condensed)
# ---------------------------------------------------------------------------

def _hash_id(fide_id) -> str:
    return hashlib.sha256((str(fide_id) + SALT).encode()).hexdigest()


def _disk_usage(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _cache_path(tid: str, gz: bool = False) -> Path:
    return CACHE_DIR / (f"{tid}.html.gz" if gz else f"{tid}.html")


def _load_cached_html(tid: str) -> Optional[str]:
    for gz in (True, False):
        p = _cache_path(tid, gz=gz)
        if p.exists():
            try:
                if gz:
                    return gzip.open(p, "rt", encoding="utf-8", errors="replace").read()
                else:
                    return p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
    return None


def _save_html_cache(tid: str, html: str, use_gz: bool = False) -> None:
    if use_gz:
        with gzip.open(_cache_path(tid, gz=True), "wt", encoding="utf-8") as f:
            f.write(html)
    else:
        _cache_path(tid, gz=False).write_text(html, encoding="utf-8")


_COV_SCHEMA = {
    "tournament_id": pl.Utf8, "status": pl.Utf8,
    "n_players": pl.Int32, "crawled_at": pl.Utf8, "http_status": pl.Int32,
}

_RES_SCHEMA = {
    "tournament_id": pl.Utf8, "player_id_hashed": pl.Utf8,
    "fed": pl.Utf8, "title": pl.Utf8,
    "rc": pl.Float64, "rp": pl.Float64, "w": pl.Float64,
    "n": pl.Int32, "chg": pl.Int32,
    "event_name": pl.Utf8, "federation": pl.Utf8, "period": pl.Utf8,
    "arbiter": pl.Utf8, "organiser": pl.Utf8,
}

_TITLE_COLS = ("title", "Title", "Tit", "Tit.", "TIT")
_FED_COLS   = ("fed", "Fed", "FED")
_ID_COLS    = ("id", "ID", "FIDEID", "FideID")
_RC_COLS    = ("Rc", "RC", "rc")
_RP_COLS    = ("Rp", "RP", "rp")
_W_COLS     = ("w", "W", "pts", "Pts", "PTS", "Score", "score")
_N_COLS     = ("n", "N", "games", "Games")
_CHG_COLS   = ("chg", "Chg", "CHG", "Chg.", "+/-", "Change")


def _find_col(headers, candidates):
    for i, h in enumerate(headers):
        if h.strip() in candidates:
            return i
    return None


def _parse_report_html(html: str, tid: str) -> tuple[dict, list]:
    soup = BeautifulSoup(html, "html.parser")
    header = {"event_name": "", "federation": "", "period": "",
              "arbiter": "", "organiser": "", "tournament_id": tid}

    for tag in soup.find_all(["td", "th", "b", "strong", "h1", "h2", "h3"]):
        text = tag.get_text(" ", strip=True)
        tl = text.lower()
        if ("tournament name" in tl or "event name" in tl) and not header["event_name"]:
            nxt = tag.find_next(string=True)
            if nxt: header["event_name"] = nxt.strip()[:500]
        elif "federation" in tl and not header["federation"]:
            nxt = tag.find_next(string=True)
            if nxt: header["federation"] = nxt.strip()[:100]
        elif "period" in tl and not header["period"]:
            nxt = tag.find_next(string=True)
            if nxt: header["period"] = nxt.strip()[:50]
        elif "arbiter" in tl and not header["arbiter"]:
            nxt = tag.find_next(string=True)
            if nxt: header["arbiter"] = nxt.strip()[:200]
        elif "organis" in tl and not header["organiser"]:
            nxt = tag.find_next(string=True)
            if nxt: header["organiser"] = nxt.strip()[:200]

    if not header["event_name"]:
        t = soup.find("title")
        if t: header["event_name"] = t.get_text(strip=True)[:500]

    player_rows = []
    for table in soup.find_all("table"):
        thead = table.find("thead") or table.find("tr")
        if not thead: continue
        col_names = [c.get_text(strip=True) for c in thead.find_all(["th", "td"])]
        id_col = _find_col(col_names, _ID_COLS)
        w_col  = _find_col(col_names, _W_COLS)
        if id_col is None and w_col is None: continue
        fed_col = _find_col(col_names, _FED_COLS)
        title_col = _find_col(col_names, _TITLE_COLS)
        rc_col = _find_col(col_names, _RC_COLS)
        rp_col = _find_col(col_names, _RP_COLS)
        n_col  = _find_col(col_names, _N_COLS)
        chg_col = _find_col(col_names, _CHG_COLS)

        tbody = table.find("tbody") or table
        for row in tbody.find_all("tr"):
            cells = row.find_all(["td", "th"])
            if not cells or all(c.name == "th" for c in cells): continue
            def _cell(idx):
                if idx is None or idx >= len(cells): return ""
                return cells[idx].get_text(strip=True)
            raw_id = _cell(id_col) if id_col is not None else ""
            if not raw_id or not re.match(r"\d+", raw_id): continue
            def _flt(s):
                try: return float(s.strip().replace(",", "."))
                except: return None
            def _int(s):
                try: return int(s.strip())
                except:
                    try: return int(float(s.strip()))
                    except: return None
            player_rows.append({
                "tournament_id": tid,
                "player_id_hashed": _hash_id(raw_id),
                "fed": _cell(fed_col) if fed_col is not None else "",
                "title": _cell(title_col) if title_col is not None else "",
                "rc": _flt(_cell(rc_col)) if rc_col is not None else None,
                "rp": _flt(_cell(rp_col)) if rp_col is not None else None,
                "w": _flt(_cell(w_col)) if w_col is not None else None,
                "n": _int(_cell(n_col)) if n_col is not None else None,
                "chg": _int(_cell(chg_col)) if chg_col is not None else None,
                "event_name": header["event_name"],
                "federation": header["federation"],
                "period": header["period"],
                "arbiter": header["arbiter"],
                "organiser": header["organiser"],
            })
        if player_rows: break

    del soup
    return header, player_rows


# ---------------------------------------------------------------------------
# Priority ordering
# ---------------------------------------------------------------------------

def _build_crawl_queue(tourn_df: pl.DataFrame, done_ids: set) -> list:
    all_ids = tourn_df["tournament_id"].to_list()
    id_to_date = dict(zip(tourn_df["tournament_id"].to_list(),
                          tourn_df["rating_date"].to_list()))
    all_dates = sorted({d for d in id_to_date.values() if d}, reverse=True)
    recent_periods = set(all_dates[:RECENT_PERIODS])

    recent = sorted([tid for tid in all_ids if id_to_date.get(tid, "") in recent_periods],
                    key=lambda t: id_to_date.get(t, ""), reverse=True)
    recent_set = set(recent)

    older = sorted([tid for tid in all_ids if tid not in recent_set],
                   key=lambda t: id_to_date.get(t, ""))
    rng = random.Random(SAMPLE_SEED)
    sample_older = rng.sample(older, k=max(0, int(len(older) * SAMPLE_FRAC)))
    sample_set = set(sample_older)
    remainder = [tid for tid in older if tid not in sample_set]

    # Check for reloadable priority file
    priority_ids = _load_priority_ids(all_ids, recent_set, id_to_date)

    prio_set = set(priority_ids)
    sample_older = [t for t in sample_older if t not in prio_set]
    remainder = [t for t in remainder if t not in prio_set]

    ordered = recent + priority_ids + sample_older + remainder
    queue = [tid for tid in ordered if tid not in done_ids]

    log.info("Queue: %d recent + %d priority + %d sampled + %d remainder = %d total; "
             "%d done -> %d to crawl",
             len(recent), len(priority_ids), len(sample_older), len(remainder),
             len(ordered), len(done_ids), len(queue))
    return queue


def _load_priority_ids(all_ids, recent_set, id_to_date) -> list:
    if not PRIORITY_PATH.exists():
        return []
    try:
        prio_df = pl.read_parquet(PRIORITY_PATH)
        col = "tournament_id" if "tournament_id" in prio_df.columns else None
        if col is None:
            return []
        prio_set = set(prio_df[col].to_list()) - recent_set
        ids = [tid for tid in all_ids if tid in prio_set]
        ids.sort(key=lambda t: id_to_date.get(t, ""), reverse=True)
        return ids
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Worker function
# ---------------------------------------------------------------------------

def _worker(
    queue_iter,          # thread-safe iterator over (index, tid)
    bucket: TokenBucket,
    pause: GlobalPause,
    metrics: Metrics,
    results_lock: threading.Lock,
    results_buf: list,
    coverage_buf: list,
    counters: dict,      # {"ok": int, "empty": int, "failed": int}
    use_gz_flag: list,   # mutable [bool]
    stop_event: threading.Event,
):
    sess = requests.Session()
    sess.headers.update({"User-Agent": UA})

    for idx, tid in queue_iter:
        if stop_event.is_set():
            return

        html = _load_cached_html(tid)
        http_status = 0
        is_error = False

        if html is None:
            pause.wait()
            bucket.acquire()
            url = f"{REPORT_URL}?event={tid}"
            delay = BACKOFF_BASE
            fetched = False
            for attempt in range(8):
                if stop_event.is_set():
                    return
                try:
                    t_req = time.monotonic()
                    resp = sess.get(url, timeout=30)
                    lat = time.monotonic() - t_req
                    http_status = resp.status_code

                    if resp.status_code == 200:
                        metrics.record(lat, False)
                        html = resp.text
                        _save_html_cache(tid, html, use_gz=use_gz_flag[0])
                        fetched = True
                        break
                    elif resp.status_code == 429:
                        metrics.record(lat, True)
                        log.warning("429 on %s — global pause 60s", tid)
                        pause.pause(60)
                        pause.wait()
                        bucket.acquire()
                        delay = min(delay * 2, BACKOFF_MAX)
                    elif resp.status_code >= 500:
                        metrics.record(lat, True)
                        time.sleep(min(delay, BACKOFF_MAX))
                        delay = min(delay * 2, BACKOFF_MAX)
                        bucket.acquire()
                    else:
                        metrics.record(lat, True)
                        is_error = True
                        break
                except requests.RequestException as exc:
                    metrics.record(30.0, True)
                    time.sleep(min(delay, BACKOFF_MAX))
                    delay = min(delay * 2, BACKOFF_MAX)

            if not fetched and html is None:
                is_error = True
                with results_lock:
                    coverage_buf.append({
                        "tournament_id": tid, "status": "http_error",
                        "n_players": 0,
                        "crawled_at": datetime.now(timezone.utc).isoformat(),
                        "http_status": http_status,
                    })
                    counters["failed"] += 1
                continue
        else:
            http_status = 200

        # Parse
        try:
            _, player_rows = _parse_report_html(html, tid)
        except Exception:
            with results_lock:
                coverage_buf.append({
                    "tournament_id": tid, "status": "failed", "n_players": 0,
                    "crawled_at": datetime.now(timezone.utc).isoformat(),
                    "http_status": http_status,
                })
                counters["failed"] += 1
            continue

        with results_lock:
            if player_rows:
                results_buf.extend(player_rows)
                coverage_buf.append({
                    "tournament_id": tid, "status": "ok",
                    "n_players": len(player_rows),
                    "crawled_at": datetime.now(timezone.utc).isoformat(),
                    "http_status": http_status,
                })
                counters["ok"] += 1
            else:
                coverage_buf.append({
                    "tournament_id": tid, "status": "empty",
                    "n_players": 0,
                    "crawled_at": datetime.now(timezone.utc).isoformat(),
                    "http_status": http_status,
                })
                counters["empty"] += 1


# ---------------------------------------------------------------------------
# Thread-safe queue iterator
# ---------------------------------------------------------------------------

class ThreadSafeQueueIter:
    def __init__(self, queue: list):
        self._queue = queue
        self._idx = 0
        self._lock = threading.Lock()

    def __iter__(self):
        return self

    def __next__(self):
        with self._lock:
            if self._idx >= len(self._queue):
                raise StopIteration
            idx = self._idx
            tid = self._queue[idx]
            self._idx += 1
            return idx, tid

    @property
    def progress(self):
        with self._lock:
            return self._idx


# ---------------------------------------------------------------------------
# Partition counter (thread-safe)
# ---------------------------------------------------------------------------

_part_lock = threading.Lock()
_part_counter = 0

def _next_partition_path() -> Path:
    global _part_counter
    with _part_lock:
        existing = list(RESULTS_DIR.glob("part_*.parquet"))
        if existing and _part_counter == 0:
            nums = [int(re.match(r"part_(\d+)", p.stem).group(1))
                    for p in existing if re.match(r"part_(\d+)", p.stem)]
            _part_counter = max(nums) + 1 if nums else 0
        path = RESULTS_DIR / f"part_{_part_counter:06d}.parquet"
        _part_counter += 1
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=int, default=0,
                        help="Run N pages in foreground for testing")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("fide_reports_crawl.py — %d-worker crawler (%.1f req/s)",
             NUM_WORKERS, NORMAL_RPS)
    log.info("=" * 60)

    tourn_df = pl.read_parquet(OUT_TOURN)
    log.info("Loaded %d tournaments", len(tourn_df))

    cov_df = pl.DataFrame(schema=_COV_SCHEMA)
    done_ids = set()
    if OUT_COVERAGE.exists():
        cov_df = pl.read_parquet(OUT_COVERAGE)
        done_ids = set(cov_df["tournament_id"].to_list())
    log.info("Already crawled: %d", len(done_ids))

    queue = _build_crawl_queue(tourn_df, done_ids)
    if not queue:
        log.info("Nothing to crawl.")
        return

    if args.test > 0:
        queue = queue[:args.test]
        log.info("TEST MODE: %d pages", len(queue))

    bucket = TokenBucket(NORMAL_RPS)
    gpause = GlobalPause()
    metrics = Metrics()
    results_lock = threading.Lock()
    results_buf = []
    coverage_buf = []
    counters = {"ok": 0, "empty": 0, "failed": 0}
    use_gz_flag = [False]  # skip slow _disk_usage walk; switch manually if cache > 5 GB
    stop_event = threading.Event()

    qi = ThreadSafeQueueIter(queue)

    t0 = time.time()
    degraded_until = 0.0

    # Launch workers
    threads = []
    for i in range(NUM_WORKERS):
        t = threading.Thread(
            target=_worker,
            args=(qi, bucket, gpause, metrics, results_lock,
                  results_buf, coverage_buf, counters, use_gz_flag, stop_event),
            name=f"w{i}",
            daemon=True,
        )
        t.start()
        threads.append(t)

    # Coordinator loop
    last_checkpoint = 0
    last_progress = 0
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(2)
            prog = qi.progress
            total_done = len(done_ids) + counters["ok"] + counters["empty"] + counters["failed"]

            # Auto-degrade check
            now = time.monotonic()
            if now > degraded_until:
                err_rate = metrics.error_rate()
                med_lat = metrics.median_latency()
                if err_rate > DEGRADE_ERR_PCT or med_lat > DEGRADE_LAT_S:
                    log.warning("DEGRADE: err=%.1f%% lat=%.2fs -> 1 req/s for 30 min",
                                err_rate, med_lat)
                    bucket.set_rate(DEGRADED_RPS)
                    degraded_until = now + DEGRADE_DURATION
                elif bucket.rate < NORMAL_RPS:
                    log.info("Restoring to %.1f req/s", NORMAL_RPS)
                    bucket.set_rate(NORMAL_RPS)

            # Progress
            if prog - last_progress >= PROGRESS_EVERY:
                last_progress = prog
                elapsed = time.time() - t0
                rate = prog / elapsed if elapsed > 0 else 0
                remaining = (len(queue) - prog) / rate if rate > 0 else 0
                log.info("Progress: %d/%d crawled | ok=%d empty=%d failed=%d | "
                         "%.2f/s | med_lat=%.2fs | ETA %.0fh",
                         total_done, len(tourn_df),
                         counters["ok"], counters["empty"], counters["failed"],
                         rate, metrics.median_latency(), remaining / 3600)

            # Checkpoint
            with results_lock:
                buf_len = len(coverage_buf)
            if buf_len >= CHECKPOINT_EVERY and buf_len > last_checkpoint:
                with results_lock:
                    if coverage_buf:
                        new_cov = pl.DataFrame(coverage_buf, schema=_COV_SCHEMA)
                        cov_df = pl.concat([cov_df, new_cov]).unique(
                            subset=["tournament_id"], keep="last")
                        cov_df.write_parquet(OUT_COVERAGE)
                        coverage_buf.clear()
                        log.info("Checkpoint: %d total coverage rows", len(cov_df))

                    if results_buf:
                        new_res = pl.DataFrame(results_buf, schema=_RES_SCHEMA)
                        pp = _next_partition_path()
                        new_res.write_parquet(pp, compression="zstd")
                        log.info("  Results partition: %s (%d rows)", pp.name, len(new_res))
                        results_buf.clear()

                last_checkpoint = buf_len
                gc.collect()

    except KeyboardInterrupt:
        log.info("Interrupted — flushing...")
        stop_event.set()

    # Final flush
    with results_lock:
        if coverage_buf:
            new_cov = pl.DataFrame(coverage_buf, schema=_COV_SCHEMA)
            cov_df = pl.concat([cov_df, new_cov]).unique(
                subset=["tournament_id"], keep="last")
            cov_df.write_parquet(OUT_COVERAGE)
        if results_buf:
            new_res = pl.DataFrame(results_buf, schema=_RES_SCHEMA)
            pp = _next_partition_path()
            new_res.write_parquet(pp, compression="zstd")

    for t in threads:
        t.join(timeout=5)

    elapsed = time.time() - t0
    total = counters["ok"] + counters["empty"] + counters["failed"]
    log.info("=" * 60)
    log.info("SESSION COMPLETE: %d pages in %.1f min (%.2f/s)",
             total, elapsed / 60, total / elapsed if elapsed > 0 else 0)
    log.info("  ok=%d empty=%d failed=%d", counters["ok"], counters["empty"], counters["failed"])
    log.info("  Median latency: %.2fs  Error rate: %.1f%%",
             metrics.median_latency(), metrics.error_rate())
    log.info("  Total coverage: %d / %d", len(done_ids) + total, len(tourn_df))
    log.info("=" * 60)

    if args.test > 0:
        print(f"\nTEST RESULTS:")
        print(f"  Pages: {total}")
        print(f"  Rate:  {total / elapsed:.2f} req/s")
        print(f"  Errors: {counters['failed']} ({100*counters['failed']/max(1,total):.1f}%)")
        print(f"  Med latency: {metrics.median_latency():.2f}s")


if __name__ == "__main__":
    main()
