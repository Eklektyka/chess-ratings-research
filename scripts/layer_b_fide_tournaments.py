"""
layer_b_fide_tournaments.py — Layer B: FIDE tournament data

Downloads the lichess-org/lila issue #18989 tournament dump, brings the list
up to date via ratings.fide.com API, then crawls individual tournament report
pages to collect player results.

Outputs
-------
  chess_data/core/fide_tournaments.parquet          — tournament index
  chess_data/core/fide_tournament_results.parquet   — player results
  chess_data/core/fide_report_coverage.parquet      — crawl progress
  chess_data/raw/fide/tournaments_dump/             — raw ZIP + dump files
  chess_data/raw/fide/reports_cache/                — cached HTML pages

Run
---
  python -I chess_data/scripts/layer_b_fide_tournaments.py

Resumable: re-running skips already-crawled tournament IDs.
"""

# ---------------------------------------------------------------------------
# stdlib
# ---------------------------------------------------------------------------
import gzip
import hashlib
import io
import json
import logging
import os
import random
import re
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
try:
    import requests
except ImportError:
    sys.exit("requests required: pip install requests")

try:
    import polars as pl
except ImportError:
    sys.exit("polars required: pip install polars")

try:
    from bs4 import BeautifulSoup
except ImportError:
    sys.exit("beautifulsoup4 required: pip install beautifulsoup4")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("layer_b")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CHESS_DIR    = Path(__file__).resolve().parents[1]
CORE_DIR     = CHESS_DIR / "core"
RAW_FIDE     = CHESS_DIR / "raw" / "fide"
DUMP_DIR     = RAW_FIDE / "tournaments_dump"
CACHE_DIR    = RAW_FIDE / "reports_cache"
SALT_FILE    = CHESS_DIR / ".salt"

OUT_TOURN    = CORE_DIR / "fide_tournaments.parquet"
OUT_RESULTS  = CORE_DIR / "fide_tournament_results.parquet"
OUT_COVERAGE = CORE_DIR / "fide_report_coverage.parquet"

for _d in (CORE_DIR, DUMP_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Salt
# ---------------------------------------------------------------------------
SALT = SALT_FILE.read_text().strip()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
UA = (
    "ChessDataAcademicProject/1.0 "
    "(academic research; github.com/lichess-org/lila/issues/18989)"
)
HEADERS = {"User-Agent": UA}

FIDE_BASE        = "https://ratings.fide.com"
PANEL_URL        = f"{FIDE_BASE}/a_tournaments_panel.php"
RATED_URL        = f"{FIDE_BASE}/rated_tournaments.phtml"
REPORT_URL       = f"{FIDE_BASE}/report.phtml"
INFO_URL         = f"{FIDE_BASE}/tournament_information.phtml"

# GitHub attachment URLs from lichess-org/lila issue #18989
ZIP_URL          = "https://github.com/user-attachments/files/24357071/fide_tournaments.zip"
DUMP_SCRIPT_URL  = "https://github.com/user-attachments/files/24357070/fide_tournaments.py"

RATE_LIMIT_SEC   = 1.0          # max 1 req/s to ratings.fide.com
CHECKPOINT_EVERY = 500          # write coverage checkpoint every N pages
PROGRESS_EVERY   = 100          # print progress every N reports
DISK_CAP_BYTES   = 30 * 1024**3 # 30 GB total chess_data/ cap
GZIP_THRESHOLD   = 10 * 1024**3 # start gzip-ing cache above 10 GB
RECENT_PERIODS   = 36           # crawl all tournaments in last 36 rating periods
SAMPLE_SEED      = 42
SAMPLE_FRAC      = 0.10         # 10% sample for older tournaments

# Exponential back-off on 429/5xx
BACKOFF_BASE     = 2.0
BACKOFF_MAX      = 120.0

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hash_id(fide_id) -> str:
    """SHA-256 of str(fide_id) + salt."""
    return hashlib.sha256((str(fide_id) + SALT).encode()).hexdigest()


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


_last_fide_request = 0.0


def _get_fide(session: requests.Session, url: str, **kwargs) -> requests.Response:
    """Rate-limited GET to ratings.fide.com (1 req/s) with exponential backoff."""
    global _last_fide_request
    wait = RATE_LIMIT_SEC - (time.monotonic() - _last_fide_request)
    if wait > 0:
        time.sleep(wait)
    delay = BACKOFF_BASE
    for attempt in range(8):
        try:
            resp = session.get(url, timeout=30, **kwargs)
            _last_fide_request = time.monotonic()
            if resp.status_code == 200:
                return resp
            if resp.status_code in (429, 503):
                log.warning("HTTP %d from %s — back-off %.0fs", resp.status_code, url, delay)
                time.sleep(min(delay, BACKOFF_MAX))
                delay = min(delay * 2, BACKOFF_MAX)
                continue
            if resp.status_code >= 500:
                log.warning("HTTP %d from %s — back-off %.0fs", resp.status_code, url, delay)
                time.sleep(min(delay, BACKOFF_MAX))
                delay = min(delay * 2, BACKOFF_MAX)
                continue
            # 4xx other than 429 — no point retrying
            resp.raise_for_status()
        except requests.RequestException as exc:
            log.warning("Request error (%s) — back-off %.0fs", exc, delay)
            time.sleep(min(delay, BACKOFF_MAX))
            delay = min(delay * 2, BACKOFF_MAX)
    raise RuntimeError(f"Failed to fetch {url} after retries")


def _disk_usage(path: Path) -> int:
    """Return total bytes used under path."""
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _maybe_gzip_cache() -> None:
    """Gzip uncompressed HTML files in reports_cache if cache > GZIP_THRESHOLD."""
    cache_size = _disk_usage(CACHE_DIR)
    if cache_size < GZIP_THRESHOLD:
        return
    log.info("Cache size %.1f GB — gzip-ing uncompressed HTML files ...",
             cache_size / 1024**3)
    converted = 0
    for html_file in CACHE_DIR.glob("*.html"):
        gz_file = html_file.with_suffix(".html.gz")
        if gz_file.exists():
            html_file.unlink()
            continue
        try:
            data = html_file.read_bytes()
            with gzip.open(gz_file, "wb") as f:
                f.write(data)
            html_file.unlink()
            converted += 1
        except OSError as exc:
            log.warning("Could not gzip %s: %s", html_file, exc)
    if converted:
        log.info("Gzip-ed %d files; cache now %.1f GB",
                 converted, _disk_usage(CACHE_DIR) / 1024**3)


def _check_disk_cap() -> None:
    """Raise if total chess_data/ exceeds DISK_CAP_BYTES."""
    used = _disk_usage(CHESS_DIR)
    if used > DISK_CAP_BYTES:
        raise RuntimeError(
            f"Disk cap exceeded: {used/1024**3:.1f} GB used "
            f"(cap {DISK_CAP_BYTES/1024**3:.0f} GB)"
        )

# ---------------------------------------------------------------------------
# Step 1 — Download & parse the dump ZIP
# ---------------------------------------------------------------------------

DUMP_ZIP_PATH    = DUMP_DIR / "fide_tournaments.zip"
DUMP_SCRIPT_PATH = DUMP_DIR / "fide_tournaments.py"   # treat as text, never exec


def _download_dump(session: requests.Session) -> None:
    """Download ZIP and Python script from GitHub if not already present."""
    for url, dest in [(ZIP_URL, DUMP_ZIP_PATH), (DUMP_SCRIPT_URL, DUMP_SCRIPT_PATH)]:
        if dest.exists():
            log.info("Already have %s — skip download", dest.name)
            continue
        log.info("Downloading %s ...", url)
        resp = session.get(url, timeout=120, stream=True)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                f.write(chunk)
        log.info("Saved %s (%.1f MB)", dest.name, dest.stat().st_size / 1024**2)


def _read_dump_script_params() -> dict:
    """
    Read the dump Python script AS TEXT to learn API parameters.
    Returns a dict of any parameters we can extract (e.g. endpoint, pagination).
    Never executes the script.
    """
    if not DUMP_SCRIPT_PATH.exists():
        log.warning("Dump script not found — skipping param inspection")
        return {}
    text = DUMP_SCRIPT_PATH.read_text(errors="replace")
    params = {}
    # Look for the panel URL and any query parameters embedded in the script
    for m in re.finditer(r'a_tournaments_panel\.php[^\'\"]*[\'"]\s*\+?\s*.*', text):
        params["panel_url_fragment"] = m.group(0)[:200]
    # Look for pagination / page size params
    for m in re.finditer(r'[\'"](perpage|start|length|draw|search)[\'"]', text):
        params[m.group(1)] = True
    # Look for AJAX / DataTables params
    for m in re.finditer(r'[\'"](sEcho|iDisplayStart|iDisplayLength)[\'"]', text):
        params[m.group(1)] = True
    log.info("Dump script API params extracted: %s", list(params.keys()))
    return params


def _parse_dump_zip() -> pl.DataFrame:
    """
    Extract JSONL tournament data from the ZIP.
    Returns a polars DataFrame with columns:
      tournament_id, name, city, type_code, start_date, end_date,
      rating_period, rating_date
    """
    if not DUMP_ZIP_PATH.exists():
        log.warning("Dump ZIP not found — returning empty DataFrame")
        return _empty_tournament_df()

    rows = []
    with zipfile.ZipFile(DUMP_ZIP_PATH, "r") as zf:
        names = zf.namelist()
        log.info("ZIP contains: %s", names)
        for name in names:
            if name.endswith(".py"):
                # save as text for param inspection (don't execute)
                content = zf.read(name)
                dest = DUMP_DIR / Path(name).name
                if not dest.exists():
                    dest.write_bytes(content)
                    log.info("Extracted script (not executed): %s", dest.name)
                continue
            # Assume any other file contains JSONL tournament data
            with zf.open(name) as f:
                for lineno, raw in enumerate(f, 1):
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError as exc:
                        log.debug("JSONL parse error line %d in %s: %s", lineno, name, exc)
                        continue
                    rows.append(obj)

    log.info("Parsed %d raw tournament records from dump", len(rows))
    return _normalise_dump_rows(rows)


def _normalise_dump_rows(rows: list) -> pl.DataFrame:
    """
    Convert raw dump dicts to a normalised DataFrame.

    Dump schema (from issue):
      fide_id, name, city, s (type code), start, country (fed),
      rcvd (end/received date), period (rating period as YYYY-MM-DD)

    We also handle the alternative 9-element list format described in the
    issue body:
      [tournament_id, name, city, type_code, start_date, end_date,
       rating_period_label, rating_date, unknown_field]
    """
    normalised = []
    for obj in rows:
        if isinstance(obj, list):
            # List format from the issue description
            if len(obj) < 8:
                continue
            normalised.append({
                "tournament_id":  str(obj[0]).strip(),
                "name":           str(obj[1]).strip(),
                "city":           str(obj[2]).strip(),
                "type_code":      str(obj[3]).strip(),
                "start_date":     str(obj[4]).strip(),
                "end_date":       str(obj[5]).strip(),
                "rating_period":  str(obj[6]).strip(),
                "rating_date":    str(obj[7]).strip(),
            })
        elif isinstance(obj, dict):
            tid = str(obj.get("fide_id", obj.get("tournament_id", ""))).strip()
            if not tid:
                continue
            # period field can be "YYYY-MM-DD" or "Month YYYY"
            period_raw = str(obj.get("period", "")).strip()
            rating_date = _parse_period_to_date(period_raw)
            normalised.append({
                "tournament_id":  tid,
                "name":           str(obj.get("name", "")).strip(),
                "city":           str(obj.get("city", "")).strip(),
                "type_code":      str(obj.get("s", obj.get("type_code", ""))).strip(),
                "start_date":     str(obj.get("start", obj.get("start_date", ""))).strip(),
                "end_date":       str(obj.get("rcvd", obj.get("end_date", ""))).strip(),
                "rating_period":  period_raw,
                "rating_date":    rating_date,
            })
    if not normalised:
        return _empty_tournament_df()
    df = pl.DataFrame(normalised, schema=_tournament_schema())
    return df.unique(subset=["tournament_id"], keep="first")


def _parse_period_to_date(period: str) -> str:
    """
    Convert 'January 2026' -> '2026-01-01', or pass through 'YYYY-MM-DD'.
    Returns '' on failure.
    """
    if not period:
        return ""
    # Already ISO format
    if re.match(r"\d{4}-\d{2}-\d{2}", period):
        return period[:10]
    # 'Month YYYY'
    try:
        dt = datetime.strptime(period.strip(), "%B %Y")
        return dt.strftime("%Y-%m-%d")
    except ValueError:
        pass
    # 'Mon YYYY'
    try:
        dt = datetime.strptime(period.strip(), "%b %Y")
        return dt.strftime("%Y-%m-%d")
    except ValueError:
        pass
    return ""


def _tournament_schema():
    return {
        "tournament_id": pl.Utf8,
        "name":          pl.Utf8,
        "city":          pl.Utf8,
        "type_code":     pl.Utf8,
        "start_date":    pl.Utf8,
        "end_date":      pl.Utf8,
        "rating_period": pl.Utf8,
        "rating_date":   pl.Utf8,
    }


def _empty_tournament_df() -> pl.DataFrame:
    return pl.DataFrame(schema=_tournament_schema())


# ---------------------------------------------------------------------------
# Step 2 — Bring tournament list up to date
# ---------------------------------------------------------------------------

def _fetch_panel_page(session: requests.Session, start: int, length: int = 100) -> list:
    """
    Query a_tournaments_panel.php with DataTables-style params.
    Returns a list of raw row arrays, or [] on failure.
    """
    # The dump script inspection showed DataTables params; try both styles
    params = {
        "draw":   1,
        "start":  start,
        "length": length,
        # DataTables search
        "search[value]": "",
        "search[regex]": "false",
        # Order: descending by start date (column 4)
        "order[0][column]": 4,
        "order[0][dir]":    "desc",
    }
    try:
        resp = _get_fide(session, PANEL_URL, params=params)
        data = resp.json()
        # DataTables response has "data" key
        return data.get("data", [])
    except Exception as exc:
        log.warning("Panel API failed (start=%d): %s", start, exc)
        return []


def _fetch_panel_all(session: requests.Session) -> pl.DataFrame:
    """Page through a_tournaments_panel.php and collect all tournaments."""
    rows = []
    start = 0
    length = 500
    consecutive_empty = 0
    log.info("Fetching tournament list from panel API ...")
    while True:
        page = _fetch_panel_page(session, start, length)
        if not page:
            consecutive_empty += 1
            if consecutive_empty >= 2:
                break
            start += length
            continue
        consecutive_empty = 0
        rows.extend(page)
        log.info("  panel API: fetched %d rows (total so far: %d)", len(page), len(rows))
        if len(page) < length:
            break
        start += length
    log.info("Panel API returned %d total rows", len(rows))
    return _normalise_dump_rows(rows)


def _fetch_rated_phtml(session: requests.Session, known_ids: set) -> pl.DataFrame:
    """
    Fallback: scrape rated_tournaments.phtml to find tournament IDs.
    Returns a DataFrame of newly-discovered tournaments.
    """
    log.info("Falling back to rated_tournaments.phtml ...")
    try:
        resp = _get_fide(session, RATED_URL)
    except Exception as exc:
        log.error("Could not fetch rated_tournaments.phtml: %s", exc)
        return _empty_tournament_df()

    soup = BeautifulSoup(resp.text, "html.parser")
    rows = []
    for link in soup.find_all("a", href=True):
        href = link["href"]
        m = re.search(r"event=(\d+)", href)
        if not m:
            continue
        tid = m.group(1)
        if tid in known_ids:
            continue
        rows.append({
            "tournament_id": tid,
            "name":          link.get_text(strip=True),
            "city":          "",
            "type_code":     "",
            "start_date":    "",
            "end_date":      "",
            "rating_period": "",
            "rating_date":   "",
        })
    if not rows:
        return _empty_tournament_df()
    return pl.DataFrame(rows, schema=_tournament_schema()).unique(
        subset=["tournament_id"], keep="first"
    )


def _update_tournament_list(
    session: requests.Session,
    existing: pl.DataFrame,
) -> pl.DataFrame:
    """
    Query FIDE for newer tournaments and append to existing.
    Returns the merged, deduped DataFrame.
    """
    known_ids = set(existing["tournament_id"].to_list())

    # Try panel API first
    new_df = _fetch_panel_all(session)

    if new_df.is_empty():
        log.warning("Panel API returned nothing — trying rated_tournaments.phtml")
        new_df = _fetch_rated_phtml(session, known_ids)
    else:
        # Filter to genuinely new IDs only (for logging)
        truly_new = new_df.filter(~pl.col("tournament_id").is_in(list(known_ids)))
        log.info("Panel API: %d new tournaments not in dump", len(truly_new))

    combined = pl.concat([existing, new_df]).unique(
        subset=["tournament_id"], keep="first"
    )
    log.info("Tournament list: %d total (was %d)", len(combined), len(existing))
    return combined


# ---------------------------------------------------------------------------
# Step 3 — Build crawl priority order
# ---------------------------------------------------------------------------

def _crawl_priority_order(tourn_df: pl.DataFrame, done_ids: set) -> list:
    """
    Returns an ordered list of tournament_id strings to crawl.

    Priority:
      a. All tournaments from the 36 most recent rating periods (newest first)
      b. Uniform random 10% sample of earlier tournaments (seed=42)
      c. Remainder, oldest last
    """
    all_ids = tourn_df["tournament_id"].to_list()
    # Map tournament_id -> rating_date for sorting
    id_to_date = dict(
        zip(tourn_df["tournament_id"].to_list(),
            tourn_df["rating_date"].to_list())
    )

    # Sort all periods descending
    all_dates = sorted(
        {d for d in tourn_df["rating_date"].to_list() if d},
        reverse=True,
    )
    recent_periods = set(all_dates[:RECENT_PERIODS])

    # Bucket a: recent 36 periods, sorted newest first
    recent = [
        tid for tid in all_ids
        if id_to_date.get(tid, "") in recent_periods
    ]
    recent.sort(key=lambda tid: id_to_date.get(tid, ""), reverse=True)

    # Remaining IDs (older)
    recent_set = set(recent)
    older = [tid for tid in all_ids if tid not in recent_set]
    # Sort oldest last (ascending date)
    older.sort(key=lambda tid: id_to_date.get(tid, ""))

    # Bucket b: 10% sample
    rng = random.Random(SAMPLE_SEED)
    sample_older = rng.sample(older, k=max(0, int(len(older) * SAMPLE_FRAC)))
    sample_set = set(sample_older)

    # Bucket c: remainder
    remainder = [tid for tid in older if tid not in sample_set]

    ordered = recent + sample_older + remainder

    # Remove already-done IDs
    ordered = [tid for tid in ordered if tid not in done_ids]

    log.info(
        "Crawl queue: %d total (%d recent, %d sampled-older, %d remainder); "
        "%d already done → %d to crawl",
        len(ordered) + len(done_ids),
        len(recent),
        len(sample_older),
        len(remainder),
        len(done_ids),
        len(ordered),
    )
    return ordered


# ---------------------------------------------------------------------------
# Step 3 — HTML parsing
# ---------------------------------------------------------------------------

_TITLE_COLS = ("title", "Title")
_FED_COLS   = ("fed", "Fed", "FED")
_ID_COLS    = ("id", "ID", "FIDEID", "FideID")
_RC_COLS    = ("Rc", "RC", "rc")
_RP_COLS    = ("Rp", "RP", "rp")
_W_COLS     = ("w", "W", "pts", "Pts", "PTS", "Score", "score")
_N_COLS     = ("n", "N", "games", "Games")
_CHG_COLS   = ("chg", "Chg", "CHG", "+/-", "Change")


def _find_col(headers: list, candidates: tuple) -> Optional[int]:
    for i, h in enumerate(headers):
        h_clean = h.strip()
        if h_clean in candidates:
            return i
    return None


def _parse_report_html(html: str, tournament_id: str) -> tuple[dict, list]:
    """
    Parse a report.phtml page.

    Returns:
        header_fields: dict with keys event_name, federation, period,
                       arbiter, organiser
        player_rows:   list of dicts with player result fields
    """
    soup = BeautifulSoup(html, "html.parser")
    header = {
        "event_name":  "",
        "federation":  "",
        "period":      "",
        "arbiter":     "",
        "organiser":   "",
        "tournament_id": tournament_id,
    }

    # --- Extract header fields ---
    # FIDE report pages use a table at the top with key-value pairs
    for tag in soup.find_all(["td", "th", "b", "strong", "h1", "h2", "h3"]):
        text = tag.get_text(" ", strip=True)
        tl = text.lower()
        if "tournament name" in tl or "event name" in tl:
            nxt = tag.find_next(string=True)
            if nxt:
                header["event_name"] = nxt.strip()
        elif "federation" in tl and not header["federation"]:
            nxt = tag.find_next(string=True)
            if nxt:
                header["federation"] = nxt.strip()
        elif "rating period" in tl or "period" in tl and not header["period"]:
            nxt = tag.find_next(string=True)
            if nxt:
                header["period"] = nxt.strip()
        elif "arbiter" in tl and not header["arbiter"]:
            nxt = tag.find_next(string=True)
            if nxt:
                header["arbiter"] = nxt.strip()
        elif "organis" in tl and not header["organiser"]:
            nxt = tag.find_next(string=True)
            if nxt:
                header["organiser"] = nxt.strip()

    # Try page title as fallback for event_name
    if not header["event_name"]:
        title_tag = soup.find("title")
        if title_tag:
            header["event_name"] = title_tag.get_text(strip=True)

    # --- Find the results table ---
    # Look for a table that has at least an ID column and a score column
    player_rows = []
    tables = soup.find_all("table")

    for table in tables:
        thead = table.find("thead") or table.find("tr")
        if not thead:
            continue
        header_cells = thead.find_all(["th", "td"])
        col_names = [c.get_text(strip=True) for c in header_cells]

        # Must have recognisable columns
        id_col  = _find_col(col_names, _ID_COLS)
        fed_col = _find_col(col_names, _FED_COLS)
        w_col   = _find_col(col_names, _W_COLS)

        if id_col is None and w_col is None:
            continue  # not the results table

        title_col = _find_col(col_names, _TITLE_COLS)
        rc_col    = _find_col(col_names, _RC_COLS)
        rp_col    = _find_col(col_names, _RP_COLS)
        n_col     = _find_col(col_names, _N_COLS)
        chg_col   = _find_col(col_names, _CHG_COLS)

        # Parse data rows
        tbody = table.find("tbody") or table
        for row in tbody.find_all("tr"):
            cells = row.find_all(["td", "th"])
            if not cells:
                continue
            # Skip header rows
            if all(c.name == "th" for c in cells):
                continue

            def _cell(idx):
                if idx is None or idx >= len(cells):
                    return ""
                return cells[idx].get_text(strip=True)

            raw_id = _cell(id_col) if id_col is not None else ""
            # Skip rows with no FIDE ID
            if not raw_id or not re.match(r"\d+", raw_id):
                continue

            w_raw   = _cell(w_col) if w_col is not None else ""
            n_raw   = _cell(n_col) if n_col is not None else ""
            chg_raw = _cell(chg_col) if chg_col is not None else ""

            def _float_or_none(s):
                s = s.strip().replace(",", ".")
                try:
                    return float(s)
                except (ValueError, TypeError):
                    return None

            def _int_or_none(s):
                s = s.strip()
                try:
                    return int(s)
                except (ValueError, TypeError):
                    # try float->int
                    try:
                        return int(float(s))
                    except (ValueError, TypeError):
                        return None

            w_val   = _float_or_none(w_raw)
            n_val   = _int_or_none(n_raw)
            chg_val = _int_or_none(chg_raw)

            player_rows.append({
                "tournament_id":    tournament_id,
                "player_id_hashed": _hash_id(raw_id),
                "fed":              _cell(fed_col) if fed_col is not None else "",
                "title":            _cell(title_col) if title_col is not None else "",
                "rc":               _float_or_none(_cell(rc_col)) if rc_col is not None else None,
                "rp":               _float_or_none(_cell(rp_col)) if rp_col is not None else None,
                "w":                w_val,
                "n":                n_val,
                "chg":              chg_val,
            })
        if player_rows:
            break  # found the right table

    return header, player_rows


def _parse_info_html(html: str) -> dict:
    """
    Parse tournament_information.phtml to extract arbiter/organiser.
    Returns dict with arbiter, organiser keys.
    """
    soup = BeautifulSoup(html, "html.parser")
    result = {"arbiter": "", "organiser": ""}
    full_text = soup.get_text(" ", strip=True)
    for line in full_text.splitlines():
        ll = line.lower()
        if "arbiter" in ll and not result["arbiter"]:
            m = re.search(r"(?i)arbiter[:\s]+(.+)", line)
            if m:
                result["arbiter"] = m.group(1).strip()[:200]
        if "organis" in ll and not result["organiser"]:
            m = re.search(r"(?i)organis(?:er|or)[:\s]+(.+)", line)
            if m:
                result["organiser"] = m.group(1).strip()[:200]
    return result


# ---------------------------------------------------------------------------
# Step 3 — Cache helpers
# ---------------------------------------------------------------------------

def _cache_path(tournament_id: str, gz: bool = False) -> Path:
    return CACHE_DIR / (f"{tournament_id}.html.gz" if gz else f"{tournament_id}.html")


def _load_cached_html(tournament_id: str) -> Optional[str]:
    """Return cached HTML string or None if not cached."""
    p_gz  = _cache_path(tournament_id, gz=True)
    p_raw = _cache_path(tournament_id, gz=False)
    if p_gz.exists():
        try:
            return gzip.open(p_gz, "rt", encoding="utf-8", errors="replace").read()
        except OSError:
            pass
    if p_raw.exists():
        try:
            return p_raw.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    return None


def _save_html_cache(tournament_id: str, html: str, use_gz: bool = False) -> None:
    """Write HTML to cache, gzip if requested."""
    if use_gz:
        p = _cache_path(tournament_id, gz=True)
        with gzip.open(p, "wt", encoding="utf-8") as f:
            f.write(html)
    else:
        p = _cache_path(tournament_id, gz=False)
        p.write_text(html, encoding="utf-8")


def _failed_path(tournament_id: str) -> Path:
    return CACHE_DIR / f"{tournament_id}.FAILED.html"


# ---------------------------------------------------------------------------
# Step 3 — Coverage checkpoint
# ---------------------------------------------------------------------------

_COVERAGE_SCHEMA = {
    "tournament_id": pl.Utf8,
    "status":        pl.Utf8,   # "ok", "empty", "failed", "http_error"
    "n_players":     pl.Int32,
    "crawled_at":    pl.Utf8,
    "http_status":   pl.Int32,
}


def _load_coverage() -> tuple[pl.DataFrame, set]:
    """Load existing coverage, return (df, done_id_set)."""
    if OUT_COVERAGE.exists():
        try:
            df = pl.read_parquet(OUT_COVERAGE)
            done = set(df["tournament_id"].to_list())
            log.info("Loaded coverage: %d already crawled", len(done))
            return df, done
        except Exception as exc:
            log.warning("Could not load coverage file: %s — starting fresh", exc)
    return pl.DataFrame(schema=_COVERAGE_SCHEMA), set()


def _save_coverage(df: pl.DataFrame) -> None:
    df.write_parquet(OUT_COVERAGE)


def _load_results() -> pl.DataFrame:
    if OUT_RESULTS.exists():
        try:
            return pl.read_parquet(OUT_RESULTS)
        except Exception as exc:
            log.warning("Could not load results file: %s — starting fresh", exc)
    return pl.DataFrame(schema={
        "tournament_id":    pl.Utf8,
        "player_id_hashed": pl.Utf8,
        "fed":              pl.Utf8,
        "title":            pl.Utf8,
        "rc":               pl.Float64,
        "rp":               pl.Float64,
        "w":                pl.Float64,
        "n":                pl.Int32,
        "chg":              pl.Int32,
        "event_name":       pl.Utf8,
        "federation":       pl.Utf8,
        "period":           pl.Utf8,
        "arbiter":          pl.Utf8,
        "organiser":        pl.Utf8,
    })


# ---------------------------------------------------------------------------
# Step 3 — Main crawl loop
# ---------------------------------------------------------------------------

def _crawl_reports(
    session: requests.Session,
    tourn_df: pl.DataFrame,
    ordered_ids: list,
    recent_set: set,
) -> None:
    """
    Main crawl loop. Fetches report.phtml for each tournament, writes results
    to parquet, and checkpoints coverage every CHECKPOINT_EVERY pages.
    """
    coverage_df, done_ids = _load_coverage()
    # Filter ordered_ids to not-yet-done
    queue = [tid for tid in ordered_ids if tid not in done_ids]
    log.info("Crawl: %d tournaments in queue", len(queue))

    # Decide if we're in gzip mode from the start
    use_gz = _disk_usage(CACHE_DIR) >= GZIP_THRESHOLD

    results_buffer    = []   # list of player-row dicts
    coverage_buffer   = []   # list of coverage-row dicts
    total_ok          = 0
    total_failed      = 0
    total_empty       = 0

    def _flush_buffers(force: bool = False) -> None:
        nonlocal results_buffer, coverage_buffer

        if coverage_buffer:
            new_cov = pl.DataFrame(coverage_buffer, schema=_COVERAGE_SCHEMA)
            coverage_df_ref = pl.read_parquet(OUT_COVERAGE) if OUT_COVERAGE.exists() else \
                              pl.DataFrame(schema=_COVERAGE_SCHEMA)
            merged_cov = pl.concat([coverage_df_ref, new_cov]).unique(
                subset=["tournament_id"], keep="last"
            )
            _save_coverage(merged_cov)
            coverage_buffer = []

        if results_buffer:
            new_res = pl.DataFrame(results_buffer)
            # Cast columns to expected types
            new_res = new_res.with_columns([
                pl.col("n").cast(pl.Int32),
                pl.col("chg").cast(pl.Int32),
            ])
            if OUT_RESULTS.exists():
                old_res = pl.read_parquet(OUT_RESULTS)
                merged_res = pl.concat([old_res, new_res]).unique(
                    subset=["tournament_id", "player_id_hashed"], keep="last"
                )
            else:
                merged_res = new_res
            merged_res.write_parquet(OUT_RESULTS)
            results_buffer = []

    for idx, tid in enumerate(queue):
        # --- Check disk cap ---
        if idx % 200 == 0:
            _check_disk_cap()
            # Possibly switch to gzip mode
            use_gz = _disk_usage(CACHE_DIR) >= GZIP_THRESHOLD
            if use_gz and idx % 1000 == 0:
                _maybe_gzip_cache()

        # --- Fetch or use cache ---
        html = _load_cached_html(tid)
        http_status = 0

        if html is None:
            url = f"{REPORT_URL}?event={tid}"
            try:
                resp = _get_fide(session, url)
                http_status = resp.status_code
                html = resp.text
                _save_html_cache(tid, html, use_gz=use_gz)
            except RuntimeError as exc:
                log.warning("Failed to fetch tournament %s: %s", tid, exc)
                coverage_buffer.append({
                    "tournament_id": tid,
                    "status":        "http_error",
                    "n_players":     0,
                    "crawled_at":    datetime.now(timezone.utc).isoformat(),
                    "http_status":   http_status,
                })
                total_failed += 1
                # Save failed marker
                _failed_path(tid).write_text(str(exc), encoding="utf-8")
                if len(coverage_buffer) >= CHECKPOINT_EVERY:
                    _flush_buffers()
                continue
        else:
            http_status = 200  # from cache

        # --- Parse ---
        try:
            header_fields, player_rows = _parse_report_html(html, tid)
        except Exception as exc:
            log.warning("Parse error for tournament %s: %s", tid, exc)
            coverage_buffer.append({
                "tournament_id": tid,
                "status":        "failed",
                "n_players":     0,
                "crawled_at":    datetime.now(timezone.utc).isoformat(),
                "http_status":   http_status,
            })
            total_failed += 1
            # Keep the HTML for inspection
            _failed_path(tid).write_text(html[:100_000], encoding="utf-8")
            if len(coverage_buffer) >= CHECKPOINT_EVERY:
                _flush_buffers()
            continue

        # --- For recent-period tournaments, also fetch tournament_information ---
        if tid in recent_set and not header_fields.get("arbiter"):
            try:
                info_resp = _get_fide(session, f"{INFO_URL}?event={tid}")
                info = _parse_info_html(info_resp.text)
                header_fields["arbiter"]   = info.get("arbiter", "")
                header_fields["organiser"] = info.get("organiser", "")
            except Exception as exc:
                log.debug("Could not fetch info for %s: %s", tid, exc)

        # --- Attach header to each player row ---
        for row in player_rows:
            row.update({
                "event_name":  header_fields.get("event_name", ""),
                "federation":  header_fields.get("federation", ""),
                "period":      header_fields.get("period", ""),
                "arbiter":     header_fields.get("arbiter", ""),
                "organiser":   header_fields.get("organiser", ""),
            })
        results_buffer.extend(player_rows)

        status = "ok" if player_rows else "empty"
        if player_rows:
            total_ok += 1
        else:
            total_empty += 1

        coverage_buffer.append({
            "tournament_id": tid,
            "status":        status,
            "n_players":     len(player_rows),
            "crawled_at":    datetime.now(timezone.utc).isoformat(),
            "http_status":   http_status,
        })

        # --- Progress ---
        processed = idx + 1
        if processed % PROGRESS_EVERY == 0:
            log.info(
                "Progress: %d/%d crawled | ok=%d empty=%d failed=%d",
                processed, len(queue), total_ok, total_empty, total_failed,
            )

        # --- Checkpoint ---
        if len(coverage_buffer) >= CHECKPOINT_EVERY:
            _flush_buffers()
            log.info("Checkpoint written (every %d pages)", CHECKPOINT_EVERY)

    # Final flush
    _flush_buffers(force=True)
    log.info(
        "Crawl complete: ok=%d empty=%d failed=%d",
        total_ok, total_empty, total_failed,
    )


# ---------------------------------------------------------------------------
# Step 4 — Validation
# ---------------------------------------------------------------------------

def _validate(tourn_df: pl.DataFrame, results_df: pl.DataFrame) -> None:
    """Run data-quality checks and log results."""
    log.info("=== Validation ===")
    n = len(results_df)
    if n == 0:
        log.warning("No results to validate")
        return

    # w <= n
    if "w" in results_df.columns and "n" in results_df.columns:
        bad_w = results_df.filter(
            pl.col("w").is_not_null() &
            pl.col("n").is_not_null() &
            (pl.col("w") > pl.col("n"))
        )
        log.info("w > n violations: %d / %d (%.2f%%)", len(bad_w), n, 100*len(bad_w)/n)

    # n > 0
    if "n" in results_df.columns:
        bad_n = results_df.filter(
            pl.col("n").is_not_null() & (pl.col("n") <= 0)
        )
        log.info("n <= 0 violations: %d / %d (%.2f%%)", len(bad_n), n, 100*len(bad_n)/n)

    # chg in [-400, 400]
    if "chg" in results_df.columns:
        bad_chg = results_df.filter(
            pl.col("chg").is_not_null() &
            ((pl.col("chg") < -400) | (pl.col("chg") > 400))
        )
        log.info("chg out of [-400,400]: %d / %d (%.2f%%)",
                 len(bad_chg), n, 100*len(bad_chg)/n)

    # Every result tournament_id exists in fide_tournaments
    known = set(tourn_df["tournament_id"].to_list())
    result_ids = set(results_df["tournament_id"].to_list())
    orphan = result_ids - known
    log.info("Result tournament_ids not in fide_tournaments: %d", len(orphan))
    if orphan:
        log.info("  First 10 orphan IDs: %s", list(orphan)[:10])

    # Parse failure rate
    if OUT_COVERAGE.exists():
        cov = pl.read_parquet(OUT_COVERAGE)
        total_crawled = len(cov)
        failed = cov.filter(pl.col("status").is_in(["failed", "http_error"]))
        pct = 100 * len(failed) / max(total_crawled, 1)
        log.info("Parse/fetch failure rate: %d / %d (%.2f%%)",
                 len(failed), total_crawled, pct)
        empty = cov.filter(pl.col("status") == "empty")
        log.info("Empty report pages: %d / %d (%.2f%%)",
                 len(empty), total_crawled, 100*len(empty)/max(total_crawled,1))

    log.info("Total player results: %d", n)
    log.info("Unique tournaments with results: %d", len(result_ids))
    log.info("=== Validation done ===")


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------

_CACHE_README = """\
# reports_cache/

This directory caches raw HTML from FIDE tournament report pages.

## File naming
- `{tournament_id}.html`      — uncompressed HTML (while cache < 10 GB)
- `{tournament_id}.html.gz`   — gzip-compressed HTML (once cache >= 10 GB)
- `{tournament_id}.FAILED.html` — failed page (kept for inspection)

## Source URL
`https://ratings.fide.com/report.phtml?event={tournament_id}`

## Notes
- Files are written by layer_b_fide_tournaments.py
- The cache is used for resumability: already-cached pages are not re-fetched
- Gzip compression is applied automatically when total cache size exceeds 10 GB
- Failed pages (HTTP errors, parse errors) are kept as .FAILED.html for
  manual inspection
- Do NOT execute any .py files that may appear in this directory
"""


def _write_cache_readme() -> None:
    readme = CACHE_DIR / "README.md"
    if not readme.exists():
        readme.write_text(_CACHE_README, encoding="utf-8")
        log.info("Wrote %s", readme)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    log.info("=== Layer B: FIDE Tournament Crawl ===")
    log.info("chess_data dir: %s", CHESS_DIR)
    _check_disk_cap()
    _write_cache_readme()

    session = _session()

    # ------------------------------------------------------------------
    # Step 1 — Download and parse dump
    # ------------------------------------------------------------------
    log.info("--- Step 1: Download & parse dump ---")
    _download_dump(session)
    _read_dump_script_params()
    dump_df = _parse_dump_zip()
    log.info("Dump: %d tournaments", len(dump_df))

    # Load any already-saved tournament list (allows resuming step 2)
    if OUT_TOURN.exists():
        try:
            existing_tourn = pl.read_parquet(OUT_TOURN)
            log.info("Loaded existing tournament list: %d rows", len(existing_tourn))
            # Merge dump into existing
            dump_df = pl.concat([existing_tourn, dump_df]).unique(
                subset=["tournament_id"], keep="first"
            )
        except Exception as exc:
            log.warning("Could not load existing tournaments: %s", exc)

    # ------------------------------------------------------------------
    # Step 2 — Update tournament list
    # ------------------------------------------------------------------
    log.info("--- Step 2: Update tournament list ---")
    tourn_df = _update_tournament_list(session, dump_df)
    tourn_df.write_parquet(OUT_TOURN)
    log.info("Wrote %s (%d rows)", OUT_TOURN, len(tourn_df))

    # ------------------------------------------------------------------
    # Step 3 — Build priority order and crawl
    # ------------------------------------------------------------------
    log.info("--- Step 3: Crawl tournament reports ---")
    _coverage_df, done_ids = _load_coverage()

    # Determine recent-period set (for info page fetching)
    all_dates = sorted(
        {d for d in tourn_df["rating_date"].to_list() if d},
        reverse=True,
    )
    recent_periods = set(all_dates[:RECENT_PERIODS])
    id_to_date = dict(
        zip(tourn_df["tournament_id"].to_list(),
            tourn_df["rating_date"].to_list())
    )
    recent_set = {
        tid for tid in tourn_df["tournament_id"].to_list()
        if id_to_date.get(tid, "") in recent_periods
    }

    ordered_ids = _crawl_priority_order(tourn_df, done_ids)

    if not ordered_ids:
        log.info("Nothing left to crawl — all tournaments already processed")
    else:
        _crawl_reports(session, tourn_df, ordered_ids, recent_set)

    # ------------------------------------------------------------------
    # Step 4 — Validation
    # ------------------------------------------------------------------
    log.info("--- Step 4: Validation ---")
    final_tourn = pl.read_parquet(OUT_TOURN)
    final_results = _load_results()
    _validate(final_tourn, final_results)

    # Final disk usage report
    used = _disk_usage(CHESS_DIR)
    log.info("Total chess_data/ disk usage: %.2f GB / %.0f GB cap",
             used / 1024**3, DISK_CAP_BYTES / 1024**3)
    log.info("=== Layer B complete ===")


if __name__ == "__main__":
    main()
