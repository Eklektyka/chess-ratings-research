"""
layer_a_fide_ratings.py — Layer A: FIDE monthly rating lists

Downloads ALL available FIDE rating lists from ratings.fide.com ZIP system
(official FIDE download page), harmonises into polars DataFrames, writes:
    chess_data/core/fide_player_month.parquet
    chess_data/core/fide_player_month_deltas.parquet

Data sources:
  - Date enumeration: fideratings.com/api/lists (JSON, no key needed)
  - Current month direct download: ratings.fide.com/download/{type}_rating_list.zip
  - Archive download: ratings.fide.com/download/{type}_{mon3}{yy}frl.zip
    discovered via ratings.fide.com/a_download.php?period=YYYY-MM-01

Run: python -I chess_data/scripts/layer_a_fide_ratings.py
"""
import hashlib
import io
import json
import logging
import re
import sys
import time
import zipfile
from datetime import date, datetime
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("requests required: pip install requests")

try:
    import polars as pl
except ImportError:
    sys.exit("polars required: pip install polars")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("layer_a")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CHESS_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = CHESS_DIR / "raw" / "fide" / "fide_cache"
CORE_DIR  = CHESS_DIR / "core"
SALT_FILE = CHESS_DIR / ".salt"
OUT_MAIN  = CORE_DIR / "fide_player_month.parquet"
OUT_DELTA = CORE_DIR / "fide_player_month_deltas.parquet"

for _d in (CACHE_DIR, CORE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Salt
# ---------------------------------------------------------------------------
SALT = SALT_FILE.read_text().strip()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
UA = "ChessDataAcademicProject/1.0 (academic research)"
HEADERS = {"User-Agent": UA}

TYPE_MAP = {"standard": "std", "rapid": "rpd", "blitz": "blz"}

# Map full type name to filename prefix used by FIDE
TYPE_PREFIX = {
    "standard": "standard",
    "rapid":    "rapid",
    "blitz":    "blitz",
}

# Map full type name to current-month ZIP filename
CURRENT_ZIP = {
    "standard": "standard_rating_list.zip",
    "rapid":    "rapid_rating_list.zip",
    "blitz":    "blitz_rating_list.zip",
}

FIDE_BASE        = "https://ratings.fide.com"
FIDERATINGS_API  = "https://fideratings.com/api/lists"
RATE_LIMIT_SEC   = 1.0        # seconds between network requests


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hash(fide_id: str) -> str:
    return hashlib.sha256((str(fide_id) + SALT).encode()).hexdigest()


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


SESSION = _session()
_last_request_time: float = 0.0


def _rate_limited_get(url: str, timeout: int = 90, max_retries: int = 5,
                       stream: bool = False) -> requests.Response | None:
    """GET with rate limiting and exponential backoff. Returns Response or None."""
    global _last_request_time
    # Enforce rate limit
    elapsed = time.monotonic() - _last_request_time
    if elapsed < RATE_LIMIT_SEC:
        time.sleep(RATE_LIMIT_SEC - elapsed)

    delay = 2.0
    for attempt in range(max_retries):
        try:
            resp = SESSION.get(url, timeout=timeout, stream=stream)
            _last_request_time = time.monotonic()
            if resp.status_code == 200:
                return resp
            if resp.status_code in (403, 404, 410):
                log.warning(f"  HTTP {resp.status_code} for {url} — skipping")
                return None
            if resp.status_code == 429 or resp.status_code >= 500:
                log.warning(f"  HTTP {resp.status_code} attempt {attempt+1}/{max_retries} for {url}")
            else:
                log.warning(f"  HTTP {resp.status_code} for {url} — skipping")
                return None
        except Exception as exc:
            log.warning(f"  Request error attempt {attempt+1}/{max_retries}: {exc}")
        if attempt < max_retries - 1:
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
    return None


# ---------------------------------------------------------------------------
# Step 1: Enumerate available (date, type) pairs
# ---------------------------------------------------------------------------

def fetch_available_periods() -> list[tuple[str, str]]:
    """
    Call fideratings.com/api/lists to get JSON with all available periods.
    Returns list of (YYYY-MM, type_name) tuples filtered to our date ranges.
    """
    log.info(f"Fetching period list from {FIDERATINGS_API} ...")
    resp = _rate_limited_get(FIDERATINGS_API, timeout=30)
    if resp is None:
        sys.exit("Cannot fetch period list from fideratings.com — aborting.")

    try:
        api_data = resp.json()
    except Exception as exc:
        sys.exit(f"JSON parse error from fideratings.com/api/lists: {exc}")

    by_date = api_data.get("byDate", {})
    if not by_date:
        # Try alternate key structures
        # Some versions return a flat list of objects with 'date' and 'type'
        if isinstance(api_data, list):
            by_date = {}
            for entry in api_data:
                dt  = entry.get("date", "")
                typ = entry.get("type", "")
                if dt and typ:
                    by_date.setdefault(dt, []).append(typ)
        else:
            # Try top-level keys that look like dates
            for k, v in api_data.items():
                if re.match(r"\d{4}-\d{2}", k):
                    by_date[k] = v if isinstance(v, list) else [v]

    if not by_date:
        log.error(f"Unexpected API response structure: {str(api_data)[:500]}")
        sys.exit("Cannot parse period list — aborting.")

    tasks: list[tuple[str, str]] = []
    for dt_raw, types in sorted(by_date.items()):
        # Normalise to YYYY-MM
        m = re.match(r"(\d{4})-(\d{2})", dt_raw)
        if not m:
            continue
        yi, mi = int(m.group(1)), int(m.group(2))
        dt = f"{yi:04d}-{mi:02d}"

        if isinstance(types, str):
            types = [types]

        for typ in types:
            if typ not in TYPE_MAP:
                continue
            # Date filters: standard from 2001-01, rapid/blitz from 2012-01
            if yi < 2001:
                continue
            if typ != "standard" and yi < 2012:
                continue
            tasks.append((dt, typ))

    log.info(f"  Found {len(tasks)} (date, type) periods to process")
    return tasks


# ---------------------------------------------------------------------------
# Step 2: Resolve download URL for a given period
# ---------------------------------------------------------------------------

def _period_to_archive_filename(dt: str, typ: str) -> str | None:
    """
    Convert YYYY-MM + type to the FIDE archive filename pattern.
    Pattern: {type_prefix}_{mon3}{yy}frl.zip
    e.g. standard_jan24frl.zip, rapid_mar12frl.zip
    """
    try:
        y, mo = dt.split("-")
        yi, mi = int(y), int(mo)
    except ValueError:
        return None

    mon3 = ["jan", "feb", "mar", "apr", "may", "jun",
            "jul", "aug", "sep", "oct", "nov", "dec"][mi - 1]
    yy   = f"{yi % 100:02d}"
    prefix = TYPE_PREFIX.get(typ, typ)
    return f"{prefix}_{mon3}{yy}frl.zip"


def resolve_archive_url(dt: str, typ: str) -> str | None:
    """
    Try direct construction first. If 404, scrape the archive page
    ratings.fide.com/a_download.php?period=YYYY-MM-01 and extract the link.
    Returns full URL or None.
    """
    fname = _period_to_archive_filename(dt, typ)
    if fname is None:
        return None

    direct_url = f"{FIDE_BASE}/download/{fname}"

    # Probe the direct URL with a HEAD request (no rate-limit cost, quick)
    try:
        head = SESSION.head(direct_url, timeout=15)
        if head.status_code == 200:
            return direct_url
    except Exception:
        pass

    # Fall back to scraping the archive page
    page_url = f"{FIDE_BASE}/a_download.php?period={dt}-01"
    resp = _rate_limited_get(page_url, timeout=30)
    if resp is None:
        return None

    html = resp.text
    # Look for links containing the type prefix and 'frl.zip'
    prefix = TYPE_PREFIX.get(typ, typ)
    pattern = rf'href=["\']([^"\']*{re.escape(prefix)}[^"\']*frl\.zip)["\']'
    matches = re.findall(pattern, html, re.IGNORECASE)
    if not matches:
        # Broader search: any zip link for this type
        pattern2 = rf'href=["\']([^"\']*{re.escape(prefix)}[^"\']*\.zip)["\']'
        matches = re.findall(pattern2, html, re.IGNORECASE)

    if not matches:
        log.debug(f"  No ZIP link found in archive page for {dt}/{typ}")
        return None

    link = matches[0]
    if link.startswith("http"):
        return link
    if link.startswith("/"):
        return FIDE_BASE + link
    return FIDE_BASE + "/" + link


# ---------------------------------------------------------------------------
# Step 3: Download and cache a ZIP
# ---------------------------------------------------------------------------

def download_zip(dt: str, typ: str, is_current: bool = False) -> Path | None:
    """
    Download the ZIP for (dt, typ) and cache it.
    Returns the cached Path or None on failure.
    """
    cache_path = CACHE_DIR / f"{dt}_{typ}.zip"
    if cache_path.exists() and cache_path.stat().st_size > 1000:
        return cache_path  # Already cached

    if is_current:
        zip_name = CURRENT_ZIP.get(typ)
        if not zip_name:
            return None
        url = f"{FIDE_BASE}/download/{zip_name}"
    else:
        url = resolve_archive_url(dt, typ)
        if url is None:
            log.warning(f"  Could not resolve URL for {dt}/{typ}")
            return None

    log.info(f"  Downloading {dt}/{typ}: {url}")
    resp = _rate_limited_get(url, timeout=180)
    if resp is None:
        return None

    data = resp.content
    if len(data) < 1000:
        log.warning(f"  Response too small ({len(data)} bytes) for {dt}/{typ}")
        return None

    cache_path.write_bytes(data)
    log.info(f"  Cached {cache_path.name} ({len(data)/1e6:.1f} MB)")
    return cache_path


# ---------------------------------------------------------------------------
# Step 4: Parse one ZIP → list of row dicts
# ---------------------------------------------------------------------------

def _detect_columns(header_line: str) -> dict[str, tuple[int, int]]:
    """
    Parse a fixed-width header line and return a dict mapping field name
    to (start, end) byte/char offsets (end is exclusive).

    The header looks like:
      ID Number      Name                 ... Fed Sex Tit  WTit OTit  FOA JAN24 Gms K  B-day Flag

    Strategy: find each token start position, next token start = end.
    """
    # Find all tokens and their starting positions
    tokens: list[tuple[str, int]] = []
    for m in re.finditer(r"\S+", header_line):
        tokens.append((m.group(), m.start()))

    # Merge "ID" + "Number" if adjacent (they form one logical column)
    merged: list[tuple[str, int]] = []
    i = 0
    while i < len(tokens):
        name, start = tokens[i]
        if name == "ID" and i + 1 < len(tokens) and tokens[i+1][0] == "Number":
            merged.append(("ID Number", start))
            i += 2
        else:
            merged.append((name, start))
            i += 1

    # Build (name, start, end) triples; end = start of next token
    cols: dict[str, tuple[int, int]] = {}
    for idx, (name, start) in enumerate(merged):
        end = merged[idx + 1][1] if idx + 1 < len(merged) else None
        cols[name] = (start, end)

    return cols


def _extract_field(line: str, start: int, end: int | None) -> str:
    """Extract and strip a field from a fixed-width line."""
    if end is None:
        return line[start:].strip()
    return line[start:end].strip()


def parse_zip(zip_path: Path, list_date: str, rating_type: str) -> list[dict]:
    """
    Open a FIDE ZIP, extract the TXT, parse fixed-width rows.
    Returns list of row dicts.
    """
    rows: list[dict] = []

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # Find the TXT file inside
            txt_names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
            if not txt_names:
                log.warning(f"  No .txt file in {zip_path.name}")
                return rows
            txt_name = txt_names[0]
            raw_bytes = zf.read(txt_name)
    except zipfile.BadZipFile as exc:
        log.warning(f"  Bad ZIP {zip_path.name}: {exc}")
        return rows
    except Exception as exc:
        log.warning(f"  Error reading ZIP {zip_path.name}: {exc}")
        return rows

    # Decode — FIDE TXTs are latin-1 or utf-8 with some garbage
    try:
        text = raw_bytes.decode("utf-8", errors="replace")
    except Exception:
        text = raw_bytes.decode("latin-1", errors="replace")

    lines = text.splitlines()
    if not lines:
        log.warning(f"  Empty TXT in {zip_path.name}")
        return rows

    # First non-empty line is the header
    header_line = ""
    data_start = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped:
            header_line = line  # preserve original spacing for offset detection
            data_start = idx + 1
            break

    if not header_line:
        log.warning(f"  No header found in {zip_path.name}")
        return rows

    try:
        cols = _detect_columns(header_line)
    except Exception as exc:
        log.warning(f"  Column detection failed for {zip_path.name}: {exc}")
        return rows

    # Determine the rating column name (the one that changes, e.g. "JAN24")
    # It's the column whose name is NOT one of the known fixed columns
    KNOWN_FIXED = {
        "ID Number", "Name", "Fed", "Sex", "Tit", "WTit", "OTit",
        "FOA", "Gms", "K", "B-day", "Flag",
    }
    rating_col = None
    for col_name in cols:
        if col_name not in KNOWN_FIXED and re.match(r"[A-Za-z]{3}\d{2}", col_name):
            rating_col = col_name
            break

    if rating_col is None:
        # Fallback: look for any column not in KNOWN_FIXED that looks like a rating
        for col_name in cols:
            if col_name not in KNOWN_FIXED and (col_name.isupper() or re.match(r"[a-z]{3}\d{2}", col_name)):
                rating_col = col_name
                break

    if rating_col is None:
        log.warning(f"  Cannot find rating column in header of {zip_path.name}: {list(cols.keys())}")
        return rows

    id_start, id_end     = cols.get("ID Number", (0, 14))
    fed_range            = cols.get("Fed", (None, None))
    sex_range            = cols.get("Sex", (None, None))
    tit_range            = cols.get("Tit", (None, None))
    wtit_range           = cols.get("WTit", (None, None))
    otit_range           = cols.get("OTit", (None, None))
    foa_range            = cols.get("FOA", (None, None))
    rat_range            = cols.get(rating_col, (None, None))
    gms_range            = cols.get("Gms", (None, None))
    k_range              = cols.get("K", (None, None))
    bday_range           = cols.get("B-day", (None, None))
    flag_range           = cols.get("Flag", (None, None))

    parse_errors = 0
    for line in lines[data_start:]:
        if not line.strip():
            continue
        if len(line) < id_end if id_end else 5:
            continue

        # FIDE ID
        fide_id = _extract_field(line, id_start, id_end)
        if not fide_id or not fide_id.isdigit():
            parse_errors += 1
            if parse_errors <= 5:
                log.debug(f"  Non-numeric ID '{fide_id}' in {zip_path.name}")
            continue

        # Rating
        if rat_range[0] is None:
            continue
        rating_str = _extract_field(line, rat_range[0], rat_range[1])
        try:
            rating = int(rating_str)
        except (ValueError, TypeError):
            # 0 means unrated in some lists — skip
            continue

        if rating <= 0:
            continue

        # Games
        games = 0
        if gms_range[0] is not None:
            gms_str = _extract_field(line, gms_range[0], gms_range[1])
            try:
                games = int(gms_str)
            except (ValueError, TypeError):
                games = 0

        # Federation
        fed = ""
        if fed_range[0] is not None:
            fed = _extract_field(line, fed_range[0], fed_range[1]).upper()

        # Sex
        sex = ""
        if sex_range[0] is not None:
            sx = _extract_field(line, sex_range[0], sex_range[1]).upper()
            if sx in ("M", "F"):
                sex = sx

        # Title
        title = ""
        if tit_range[0] is not None:
            title = _extract_field(line, tit_range[0], tit_range[1])

        # Women's title
        wtitle = ""
        if wtit_range[0] is not None:
            wtitle = _extract_field(line, wtit_range[0], wtit_range[1])

        # Other title
        otitle = ""
        if otit_range[0] is not None:
            otitle = _extract_field(line, otit_range[0], otit_range[1])

        # K-factor
        k_factor = None
        if k_range[0] is not None:
            k_str = _extract_field(line, k_range[0], k_range[1])
            try:
                k_factor = int(k_str)
            except (ValueError, TypeError):
                k_factor = None

        # Birth year
        birth_year = None
        if bday_range[0] is not None:
            bday = _extract_field(line, bday_range[0], bday_range[1])
            if bday:
                try:
                    if len(bday) == 4:
                        birth_year = int(bday)
                    elif len(bday) >= 4:
                        birth_year = int(bday[:4])
                except ValueError:
                    pass

        # Flag
        flag_str = ""
        if flag_range[0] is not None:
            flag_str = _extract_field(line, flag_range[0], flag_range[1]).lower()

        # FOA
        foa_str = ""
        if foa_range[0] is not None:
            foa_str = _extract_field(line, foa_range[0], foa_range[1])

        # Build flags list
        flags: list[str] = []
        if flag_str and flag_str not in ("", "0"):
            # 'i' = inactive, 'wi' = women inactive, etc.
            if "i" in flag_str:
                flags.append("inactive")
        if sex == "F":
            flags.append("woman")

        rows.append({
            "player_hash":  _hash(fide_id),
            "list_date":    list_date,
            "type":         rating_type,
            "fed":          fed[:3] if fed else "",
            "sex":          sex,
            "title":        title if title else None,
            "wtitle":       wtitle if wtitle else None,
            "other_titles": otitle if otitle else None,
            "rating":       rating,
            "games":        max(0, games),
            "k_factor":     k_factor,
            "birth_year":   birth_year,
            "flags":        ",".join(flags),
            "source_file":  zip_path.name,
        })

    if parse_errors > 0:
        log.debug(f"  {parse_errors} non-data lines skipped in {zip_path.name}")

    return rows


# ---------------------------------------------------------------------------
# Step 5: Determine the current month
# ---------------------------------------------------------------------------

def _current_period() -> str:
    """Return today's YYYY-MM (the most recent FIDE list month)."""
    today = date.today()
    return f"{today.year:04d}-{today.month:02d}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    log.info("Layer A — FIDE monthly rating lists (ZIP-based)")
    log.info(f"Cache dir : {CACHE_DIR}")
    log.info(f"Output    : {OUT_MAIN}")
    log.info(f"           {OUT_DELTA}")

    # ------------------------------------------------------------------
    # 1. Get list of available periods
    # ------------------------------------------------------------------
    tasks = fetch_available_periods()
    current_period = _current_period()

    # Count already cached
    cached_count = sum(
        1 for dt, typ in tasks
        if (CACHE_DIR / f"{dt}_{typ}.zip").exists()
        and (CACHE_DIR / f"{dt}_{typ}.zip").stat().st_size > 1000
    )
    log.info(f"Tasks     : {len(tasks)} total, {cached_count} already cached")

    # ------------------------------------------------------------------
    # 2. Download all ZIPs (with caching)
    # ------------------------------------------------------------------
    zip_paths: list[tuple[str, str, Path]] = []  # (dt, type_short, path)
    failed:    list[tuple[str, str, str]]  = []

    for i, (dt, typ) in enumerate(tasks, 1):
        is_current = (dt == current_period)
        zip_path = download_zip(dt, typ, is_current=is_current)

        if zip_path:
            zip_paths.append((dt, TYPE_MAP[typ], zip_path))
        else:
            failed.append((dt, typ, "download_failed"))

        if i % 25 == 0:
            log.info(
                f"  Progress: {i}/{len(tasks)} tasks processed, "
                f"{len(zip_paths)} downloaded OK, {len(failed)} failed"
            )

    log.info(
        f"Download phase complete: {len(zip_paths)} OK, {len(failed)} failed"
    )
    if failed:
        log.warning(f"First 10 failures:")
        for dt, typ, reason in failed[:10]:
            log.warning(f"  {dt}/{typ}: {reason}")

    # ------------------------------------------------------------------
    # 3. Also ensure we have the current month via direct links
    #    (may already be covered above, but re-fetch if missing)
    # ------------------------------------------------------------------
    for typ in ("standard", "rapid", "blitz"):
        if typ not in TYPE_MAP:
            continue
        entry = (current_period, TYPE_MAP[typ])
        already_have = any(
            dt == current_period and ts == TYPE_MAP[typ]
            for dt, ts, _ in zip_paths
        )
        if not already_have:
            zip_path = download_zip(current_period, typ, is_current=True)
            if zip_path:
                zip_paths.append((current_period, TYPE_MAP[typ], zip_path))
                log.info(f"  Added current month direct download: {current_period}/{typ}")

    # ------------------------------------------------------------------
    # 4. Parse all ZIPs
    # ------------------------------------------------------------------
    log.info("Parsing ZIPs...")
    all_rows: list[dict] = []
    parse_failed: list[str] = []

    for i, (dt, type_short, zip_path) in enumerate(zip_paths, 1):
        rows = parse_zip(zip_path, dt, type_short)
        if rows:
            all_rows.extend(rows)
        else:
            parse_failed.append(str(zip_path.name))

        if i % 25 == 0:
            log.info(
                f"  Parsed {i}/{len(zip_paths)} ZIPs, "
                f"{len(all_rows):,} rows so far"
            )

    log.info(f"Parse complete: {len(all_rows):,} raw rows from {len(zip_paths)} ZIPs")
    if parse_failed:
        log.warning(f"  {len(parse_failed)} ZIPs produced no rows:")
        for name in parse_failed[:10]:
            log.warning(f"    {name}")

    if not all_rows:
        log.error("No data collected. Exiting.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 5. Build polars DataFrame
    # ------------------------------------------------------------------
    log.info("Building DataFrame...")

    schema = {
        "player_hash":  pl.Utf8,
        "list_date":    pl.Utf8,
        "type":         pl.Utf8,
        "fed":          pl.Utf8,
        "sex":          pl.Utf8,
        "title":        pl.Utf8,
        "wtitle":       pl.Utf8,
        "other_titles": pl.Utf8,
        "rating":       pl.Int32,
        "games":        pl.Int32,
        "k_factor":     pl.Int32,
        "birth_year":   pl.Int32,
        "flags":        pl.Utf8,
        "source_file":  pl.Utf8,
    }

    df = pl.DataFrame(all_rows, schema=schema)

    # Convert list_date string "YYYY-MM" to date (1st of month)
    df = df.with_columns(
        pl.col("list_date")
          .str.strptime(pl.Date, "%Y-%m")
          .alias("list_date")
    )

    log.info(f"Raw DataFrame: {len(df):,} rows")

    # ------------------------------------------------------------------
    # 6. Validation
    # ------------------------------------------------------------------
    log.info("Validating...")

    # Deduplicate on (player_hash, list_date, type)
    before = len(df)
    df = df.unique(subset=["player_hash", "list_date", "type"], keep="first")
    dupes = before - len(df)
    if dupes > 0:
        log.info(f"  Removed {dupes:,} duplicate (player, date, type) rows")

    # Rating in [1000, 3000]
    out_range = df.filter((pl.col("rating") < 1000) | (pl.col("rating") > 3000))
    if len(out_range) > 0:
        log.warning(
            f"  {len(out_range):,} ratings outside [1000, 3000] — removing"
        )
        df = df.filter((pl.col("rating") >= 1000) & (pl.col("rating") <= 3000))

    # games >= 0 (should already be enforced in parser, but double-check)
    neg_games = df.filter(pl.col("games") < 0)
    if len(neg_games) > 0:
        log.warning(f"  {len(neg_games):,} rows with negative games — clamping to 0")
        df = df.with_columns(
            pl.when(pl.col("games") < 0)
              .then(0)
              .otherwise(pl.col("games"))
              .alias("games")
        )

    # Coverage gap check: after 2012-01, no gap > 3 months (93 days)
    for check_type, type_short in [("standard", "std"), ("rapid", "rpd"), ("blitz", "blz")]:
        min_year = 2012 if check_type != "standard" else 2001
        dates_sorted = (
            df.filter(pl.col("type") == type_short)
              .select("list_date")
              .unique()
              .sort("list_date")
              .to_series()
              .to_list()
        )
        post2012 = [d for d in dates_sorted if d.year >= 2012]
        if len(post2012) >= 2:
            max_gap_days = 0
            gap_after = None
            for idx in range(1, len(post2012)):
                gap = (post2012[idx] - post2012[idx - 1]).days
                if gap > max_gap_days:
                    max_gap_days = gap
                    gap_after = post2012[idx - 1]
            if max_gap_days > 93:
                log.error(
                    f"  VALIDATION FAIL [{type_short}]: coverage gap of "
                    f"{max_gap_days} days after {gap_after} (post-2012)"
                )
                # Don't sys.exit — report and continue; operator should inspect
            else:
                log.info(
                    f"  [{type_short}] Max post-2012 gap: "
                    f"{max_gap_days} days after {gap_after} — PASS"
                )

    log.info(f"Post-validation: {len(df):,} rows")

    # ------------------------------------------------------------------
    # 7. Write main parquet
    # ------------------------------------------------------------------
    log.info(f"Writing {OUT_MAIN} ...")
    df.write_parquet(OUT_MAIN, compression="zstd")
    log.info(f"  Size: {OUT_MAIN.stat().st_size / 1e6:.1f} MB")

    # ------------------------------------------------------------------
    # 8. Build deltas
    # ------------------------------------------------------------------
    log.info("Building deltas...")
    df_sorted = df.sort(["player_hash", "type", "list_date"])

    df_delta = df_sorted.with_columns([
        pl.col("rating")
          .shift(1)
          .over(["player_hash", "type"])
          .alias("prev_rating"),
        pl.col("list_date")
          .shift(1)
          .over(["player_hash", "type"])
          .alias("prev_date"),
    ])

    df_delta = df_delta.with_columns(
        (pl.col("rating") - pl.col("prev_rating")).alias("rating_change")
    )

    df_delta = df_delta.with_columns(
        pl.when(pl.col("games") > 0)
          .then(
              pl.col("rating_change").cast(pl.Float64)
              / pl.col("games").cast(pl.Float64)
          )
          .otherwise(None)
          .alias("change_per_game")
    )

    df_delta = df_delta.with_columns(
        pl.col("games").alias("games_in_period")
    )

    df_delta = df_delta.with_columns(
        pl.col("prev_rating").is_null().alias("is_entry")
    )

    df_delta = df_delta.with_columns(
        pl.col("list_date")
          .shift(-1)
          .over(["player_hash", "type"])
          .alias("next_date")
    )

    df_delta = df_delta.with_columns(
        pl.when(pl.col("next_date").is_null())
          .then(True)
          .when(
              (pl.col("next_date") - pl.col("list_date")).dt.total_days() > 180
          )
          .then(True)
          .otherwise(False)
          .alias("is_exit")
    )

    # Flag rows near FIDE rating floor changes (for downstream awareness)
    df_delta = df_delta.with_columns([
        # 2012 floor: removed the 2200-floor requirement for new players
        (
            (pl.col("rating") < 2200)
            & (pl.col("list_date") >= date(2011, 7, 1))
            & (pl.col("list_date") <= date(2013, 1, 1))
        ).alias("near_floor_change_2012"),
        # 2024-03 floor: moved from 1000 hard floor to lower
        (
            (pl.col("rating") < 1400)
            & (pl.col("list_date") >= date(2023, 10, 1))
            & (pl.col("list_date") <= date(2024, 9, 1))
        ).alias("near_floor_change_2024"),
    ])

    df_delta = df_delta.drop(["prev_date", "next_date"])

    log.info(f"Writing {OUT_DELTA} ...")
    df_delta.write_parquet(OUT_DELTA, compression="zstd")
    log.info(f"  Size: {OUT_DELTA.stat().st_size / 1e6:.1f} MB")

    # ------------------------------------------------------------------
    # 9. Summary
    # ------------------------------------------------------------------
    log.info("=" * 65)
    log.info("LAYER A SUMMARY")
    log.info("=" * 65)
    log.info(f"Total rows (main)  : {len(df):,}")
    log.info(f"Total rows (deltas): {len(df_delta):,}")
    log.info(
        f"Date range         : {df['list_date'].min()} "
        f"to {df['list_date'].max()}"
    )
    type_counts = df["type"].value_counts().sort("type")
    for row in type_counts.iter_rows():
        log.info(f"  {row[0]}: {row[1]:,} rows")
    unique_dates   = df.select("list_date").unique().height
    unique_players = df.select("player_hash").unique().height
    log.info(f"Unique list dates  : {unique_dates}")
    log.info(f"Unique players     : {unique_players:,}")
    log.info(f"Downloaded ZIPs    : {len(zip_paths)}")
    log.info(f"Failed downloads   : {len(failed)}")
    log.info(f"ZIPs w/ no rows    : {len(parse_failed)}")
    log.info(f"Cache dir size     : {CACHE_DIR}")
    log.info("=" * 65)
    log.info("Layer A DONE")


if __name__ == "__main__":
    main()
