#!/usr/bin/env python3
"""
layer_d_chess_markets.py  —  Layer D: chess prediction markets (Polymarket + Kalshi).

Outputs:
  chess_data/core/pm_chess_markets.parquet   — one row per market
  chess_data/core/pm_chess_trades.parquet    — trade-level data
  chess_data/core/pm_chess_event_match.parquet — cross-venue event matches

Run with:  python -I chess_data/scripts/layer_d_chess_markets.py
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import time
import datetime as dt
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

# Windows cp1252 fix: force stdout/stderr to UTF-8 so Unicode log messages don't crash
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT   = Path(__file__).resolve().parents[2]        # Prediction_Markets_Public/
CHESS_DIR   = REPO_ROOT / "chess_data"
CORE_DIR    = CHESS_DIR / "core"
RAW_KALSHI  = CHESS_DIR / "raw" / "kalshi"
RAW_PM      = CHESS_DIR / "raw" / "polymarket"
SALT_FILE   = CHESS_DIR / ".salt"

PM_MARKETS_SRC = REPO_ROOT / "edge" / "core" / "markets.parquet"
PM_TRADES_SRC  = REPO_ROOT / "edge" / "core" / "trades.parquet"

OUT_MARKETS = CORE_DIR / "pm_chess_markets.parquet"
OUT_TRADES  = CORE_DIR / "pm_chess_trades.parquet"
OUT_MATCH   = CORE_DIR / "pm_chess_event_match.parquet"

for d in (CORE_DIR, RAW_KALSHI, RAW_PM):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("layer_d")

# ---------------------------------------------------------------------------
# Salt for hashing addresses
# ---------------------------------------------------------------------------
def load_salt() -> bytes:
    if SALT_FILE.exists():
        return SALT_FILE.read_text().strip().encode()
    raise SystemExit(f"Salt file not found: {SALT_FILE}")

def hash_addr(addr: str | None, salt: bytes) -> str | None:
    if not addr:
        return None
    return hashlib.sha256(salt + addr.encode()).hexdigest()

# ---------------------------------------------------------------------------
# Kalshi auth client (lifted from kalshi_forward_collector.py)
# ---------------------------------------------------------------------------
def _build_kalshi_client():
    """Return (Kalshi client, key_id) or (None, None) on auth failure."""
    try:
        import base64, requests
        from cryptography.hazmat.primitives import serialization, hashes
        from cryptography.hazmat.primitives.asymmetric import padding

        env_path = REPO_ROOT / "env.env"
        if env_path.exists():
            load_dotenv(str(env_path))

        key_id  = os.getenv("KALSHI_KEYID")
        keyfile = os.getenv("KALSHI_KEYFILE")
        pem_raw = os.getenv("KALSHI_PRIVATE_KEY")

        if not key_id:
            log.warning("KALSHI_KEYID not set — skipping Kalshi")
            return None, None

        if keyfile and (REPO_ROOT / keyfile).exists():
            key_data = (REPO_ROOT / keyfile).read_bytes()
        elif keyfile and Path(keyfile).exists():
            key_data = Path(keyfile).read_bytes()
        elif pem_raw:
            key_data = pem_raw.encode()
        else:
            log.warning("No Kalshi private key found — skipping Kalshi")
            return None, None

        pk = serialization.load_pem_private_key(key_data, password=None)

        BASE_URL = os.getenv("KALSHI_BASE_URL", "https://external-api.kalshi.com")

        class KalshiClient:
            def __init__(self):
                self.key_id = key_id
                self.pk     = pk
                self.base   = BASE_URL
                self.s      = requests.Session()

            def _headers(self, method: str, path: str) -> dict:
                ts = str(int(time.time() * 1000))
                sig = self.pk.sign(
                    (ts + method + path.split("?")[0]).encode(),
                    padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                                salt_length=padding.PSS.DIGEST_LENGTH),
                    hashes.SHA256(),
                )
                return {
                    "KALSHI-ACCESS-KEY":       self.key_id,
                    "KALSHI-ACCESS-TIMESTAMP": ts,
                    "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
                    "Content-Type":            "application/json",
                }

            def get(self, path: str, **params) -> dict:
                params = {k: v for k, v in params.items() if v is not None}
                for attempt in range(6):
                    r = self.s.get(
                        self.base + path,
                        headers=self._headers("GET", path),
                        params=params,
                        timeout=30,
                    )
                    if r.status_code == 429:
                        wait = 2 ** attempt
                        log.warning("429 — backing off %ss", wait)
                        time.sleep(wait)
                        continue
                    r.raise_for_status()
                    return r.json()
                raise RuntimeError("repeated 429s from Kalshi")

        client = KalshiClient()
        # Quick smoke-test with a markets call
        client.get("/trade-api/v2/markets", limit=1)
        log.info("Kalshi auth OK (key_id=%s...)", key_id[:8])
        return client, key_id

    except Exception as exc:
        log.warning("Kalshi auth/init failed: %s — continuing Polymarket-only", exc)
        return None, None

# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------
# Event-type classification order: first match wins.
_RULES: list[tuple[str, list[str]]] = [
    ("titled_tuesday_winner",     ["titled tuesday", "titled tues"]),
    ("titled_tuesday_topN",       ["titled tuesday top", "titled tues top"]),
    ("world_championship",        ["world chess championship", "world chess"]),
    ("candidates",                ["candidates tournament", "fide candidates", "candidates tourna"]),
    ("grand_prix",                ["grand prix", "grandprix"]),
    ("olympiad",                  ["chess olympiad", "chess olymp"]),
    ("us_championship",           ["us chess championship", "u.s. chess championship"]),
    ("freestyle",                 ["freestyle chess"]),
    ("qualification",             ["qualify for the 2026", "qualify for the 2025", "qualify for the 2024"]),
    ("other",                     []),   # catch-all
]

def classify_event_type(question: str) -> str:
    q = question.lower()
    for etype, keywords in _RULES:
        if not keywords:
            return etype
        if any(kw in q for kw in keywords):
            return etype
    return "other"

# ---------------------------------------------------------------------------
# Date extraction from question text
# ---------------------------------------------------------------------------
_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    "january": 1, "february": 2, "march": 3, "april": 4,
    "june": 6, "july": 7, "august": 8, "september": 9,
    "october": 10, "november": 11, "december": 12,
}

def _extract_year(text: str) -> int | None:
    m = re.search(r"\b(202[0-9])\b", text)
    return int(m.group(1)) if m else None

def parse_event_date(question: str, close_at) -> dt.date | None:
    """Best-effort date from question text or close_at fallback."""
    q = question.lower()
    # Try "Month DD, YYYY" or "Month DD YYYY"
    m = re.search(
        r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?)\s+(\d{1,2})[,\s]+(\d{4})",
        q,
    )
    if m:
        mon = _MONTHS.get(m.group(1)[:3], None)
        if mon:
            try:
                return dt.date(int(m.group(3)), mon, int(m.group(2)))
            except ValueError:
                pass
    # Fallback: year only → use close_at date
    if close_at is not None:
        try:
            return close_at.date() if hasattr(close_at, "date") else None
        except Exception:
            pass
    return None

# ---------------------------------------------------------------------------
# Player name normalisation for cross-venue matching
# ---------------------------------------------------------------------------
def normalise_player(name: str) -> str:
    name = name.lower().strip()
    # Remove honorifics / trailing punctuation
    name = re.sub(r"['\-\.]", " ", name)
    name = re.sub(r"\s+", " ", name)
    # Keep last name only (last token) for fuzzy matching
    tokens = name.split()
    return tokens[-1] if tokens else name

# ---------------------------------------------------------------------------
# ============================================================
# STEP 1 — Polymarket chess markets
# ============================================================
def build_pm_markets(salt: bytes) -> pl.DataFrame:
    cache_path = RAW_PM / "pm_chess_markets_raw.parquet"

    if cache_path.exists():
        log.info("[PM] Loading cached Polymarket chess markets from %s", cache_path)
        return pl.read_parquet(cache_path)

    log.info("[PM] Scanning edge/core/markets.parquet for chess markets …")

    # Chess-related keyword filters — applied before collect (streaming-safe)
    chess_filter = (
        pl.col("category").str.to_lowercase().str.contains("chess")
        | pl.col("question").str.to_lowercase().str.contains("chess")
        | pl.col("question").str.to_lowercase().str.contains("fide")
        | pl.col("question").str.to_lowercase().str.contains("world chess")
        | pl.col("question").str.to_lowercase().str.contains("candidates tournament")
        | pl.col("question").str.to_lowercase().str.contains("titled tuesday")
        | pl.col("question").str.to_lowercase().str.contains("titled tues")
        | pl.col("question").str.to_lowercase().str.contains("grand slam")
        # Additional chess keywords
        | pl.col("question").str.to_lowercase().str.contains("chess olympiad")
        | pl.col("question").str.to_lowercase().str.contains("us chess championship")
        | pl.col("question").str.to_lowercase().str.contains("freestyle chess")
    )

    df_raw = (
        pl.scan_parquet(PM_MARKETS_SRC)
        .filter(chess_filter)
        .collect(streaming=True)
    )
    log.info("[PM] Raw chess markets: %d", len(df_raw))

    # Classify event type (Python loop over strings — small dataset, fine)
    questions = df_raw["question"].to_list()
    event_types = [classify_event_type(q) for q in questions]
    close_ats   = df_raw["close_at"].to_list()
    event_dates = [parse_event_date(q, c) for q, c in zip(questions, close_ats)]

    df_raw = df_raw.with_columns([
        pl.Series("event_type",  event_types),
        pl.Series("event_date",  [d.isoformat() if d else None for d in event_dates]),
    ])

    # Volume and trade counts — will be joined from trades later; placeholder here
    df_raw = df_raw.with_columns([
        pl.lit(None).cast(pl.Float64).alias("volume_usd"),
        pl.lit(0).cast(pl.Int64).alias("n_trades"),
        pl.lit(False).alias("has_reward_config"),   # no reward config in core markets file
    ])

    df_raw.write_parquet(cache_path)
    log.info("[PM] Cached %d chess markets → %s", len(df_raw), cache_path)
    return df_raw

# ---------------------------------------------------------------------------
# STEP 2 — Polymarket chess trades
# ---------------------------------------------------------------------------
def build_pm_trades(pm_markets: pl.DataFrame, salt: bytes) -> pl.DataFrame:
    cache_path = RAW_PM / "pm_chess_trades_raw.parquet"

    if cache_path.exists():
        log.info("[PM] Loading cached Polymarket chess trades from %s", cache_path)
        return pl.read_parquet(cache_path)

    # Collect asset_id_yes values for all chess markets
    # Integrity guard I10: key on asset_id, never conditionId/market_id
    asset_ids_yes = pm_markets["asset_id_yes"].drop_nulls().to_list()
    asset_ids_no  = pm_markets["asset_id_no"].drop_nulls().to_list()
    all_asset_ids = set(asset_ids_yes) | set(asset_ids_no)

    log.info("[PM] Scanning 62.7M trades for %d chess asset_ids (streaming) …",
             len(all_asset_ids))

    # Use streaming scan — filter on asset_id BEFORE collect (memory guard)
    asset_id_set = pl.Series("asset_id", list(all_asset_ids))

    df_trades = (
        pl.scan_parquet(PM_TRADES_SRC)
        .filter(pl.col("asset_id").is_in(asset_id_set))
        .collect(streaming=True)
    )
    log.info("[PM] Chess trades collected: %d rows", len(df_trades))

    # Hash maker/taker addresses with salt
    maker_hashes  = [hash_addr(a, salt) for a in df_trades["maker_addr"].to_list()]
    taker_hashes  = [hash_addr(a, salt) for a in df_trades["taker_addr"].to_list()]

    # Build market_id lookup: asset_id → market_id
    asset_to_market: dict[str, str] = {}
    for row in pm_markets.select(["market_id", "asset_id_yes", "asset_id_no"]).iter_rows():
        mid, ayes, ano = row
        if ayes:
            asset_to_market[ayes] = mid
        if ano:
            asset_to_market[ano] = mid

    df_out = df_trades.with_columns([
        pl.lit("polymarket").alias("venue"),
        pl.Series("maker_hash",  maker_hashes),
        pl.Series("taker_hash",  taker_hashes),
    ]).rename({
        "ts":          "timestamp",
        "taker_side":  "side",
    }).select([
        "trade_id",
        "market_id",
        pl.lit("polymarket").alias("venue"),
        "asset_id",
        "timestamp",
        "price",
        "size",
        "side",
        "maker_hash",
        "taker_hash",
    ])

    df_out.write_parquet(cache_path)
    log.info("[PM] Cached %d chess trades → %s", len(df_out), cache_path)
    return df_out

# ---------------------------------------------------------------------------
# STEP 3 — Enrich markets with trade-level aggregates
# ---------------------------------------------------------------------------
def enrich_markets_with_trades(pm_markets: pl.DataFrame,
                                pm_trades: pl.DataFrame) -> pl.DataFrame:
    """Add volume_usd and n_trades columns to pm_markets from trade data."""
    if pm_trades.is_empty():
        return pm_markets

    # Build asset_id → market_id map
    aid_yes = pm_markets.select(["market_id", "asset_id_yes"]).rename({"asset_id_yes": "asset_id"})
    aid_no  = pm_markets.select(["market_id", "asset_id_no"]).rename({"asset_id_no": "asset_id"})
    aid_map = pl.concat([aid_yes, aid_no]).drop_nulls()

    # Join trades → market_id, then aggregate
    agg = (
        pm_trades
        .join(aid_map, on="asset_id", how="left")
        .group_by("market_id")
        .agg([
            (pl.col("price") * pl.col("size")).sum().alias("volume_usd"),
            pl.len().alias("n_trades"),
        ])
    )

    # Drop old placeholders, join in new aggregates
    pm_markets = (
        pm_markets
        .drop(["volume_usd", "n_trades"])
        .join(agg, on="market_id", how="left")
        .with_columns([
            pl.col("volume_usd").fill_null(0.0),
            pl.col("n_trades").fill_null(0).cast(pl.Int64),
        ])
    )
    return pm_markets

# ---------------------------------------------------------------------------
# STEP 4 — Kalshi chess markets
# ---------------------------------------------------------------------------
# Chess-related Kalshi series to query
KALSHI_CHESS_SERIES = [
    "KXTITLEDTUESDAY",
    "KXTITLEDTUESTOP",
    "KXCHESS",
    "KXWORLDCHESS",
    "KXFIDECHESS",
]

KALSHI_MARKETS_PATH = "/trade-api/v2/markets"
KALSHI_TRADES_PATH  = "/trade-api/v2/markets/trades"


def _list_kalshi_series_markets(client, series: str) -> list[dict]:
    """List all markets under a Kalshi series (all statuses), paginated."""
    markets, cursor = [], None
    while True:
        try:
            page = client.get(KALSHI_MARKETS_PATH, series_ticker=series,
                              limit=1000, cursor=cursor)
        except Exception as exc:
            log.warning("[Kalshi] series %s listing failed: %s", series, exc)
            break
        batch = page.get("markets", [])
        markets.extend(batch)
        cursor = page.get("cursor")
        if not cursor or not batch:
            break
        time.sleep(0.1)
    return markets


def _fetch_kalshi_market_trades(client, ticker: str) -> list[dict]:
    """Page all trades for a single Kalshi market ticker."""
    trades, cursor = [], None
    while True:
        try:
            page = client.get(KALSHI_TRADES_PATH, ticker=ticker,
                              limit=1000, cursor=cursor)
        except Exception as exc:
            log.warning("[Kalshi] trades for %s failed: %s", ticker, exc)
            break
        batch = page.get("trades", [])
        trades.extend(batch)
        cursor = page.get("cursor")
        if not cursor or not batch:
            break
        time.sleep(0.1)
    return trades


def _kalshi_market_to_row(m: dict) -> dict:
    """Normalize a Kalshi market dict to our schema."""
    ticker = m.get("ticker", "")
    # Infer event_type from ticker / title
    q = (m.get("title") or m.get("subtitle") or ticker or "").lower()
    event_type = classify_event_type(q)

    # Try to parse a date from the title
    close_at_raw = m.get("close_time") or m.get("close_date")
    close_at = None
    if close_at_raw:
        try:
            close_at = dt.datetime.fromisoformat(close_at_raw.replace("Z", "+00:00"))
        except Exception:
            pass

    event_date = parse_event_date(q, close_at)

    resolved_at_raw = m.get("result_at") or m.get("settlement_time")
    resolved_at = None
    if resolved_at_raw:
        try:
            resolved_at = dt.datetime.fromisoformat(resolved_at_raw.replace("Z", "+00:00"))
        except Exception:
            pass

    created_at_raw = m.get("open_time") or m.get("created_time")
    created_at = None
    if created_at_raw:
        try:
            created_at = dt.datetime.fromisoformat(created_at_raw.replace("Z", "+00:00"))
        except Exception:
            pass

    result = m.get("result") or m.get("resolved_outcome") or ""
    volume = float(m.get("volume") or m.get("volume_24h") or 0.0)

    return {
        "market_id":        ticker,
        "venue":            "kalshi",
        "asset_id":         None,
        "ticker":           ticker,
        "event_type":       event_type,
        "event_date":       event_date.isoformat() if event_date else None,
        "question":         m.get("title") or m.get("subtitle") or ticker,
        "created_at":       created_at,
        "close_at":         close_at,
        "resolved_at":      resolved_at,
        "resolved_outcome": result,
        "volume_usd":       volume,
        "n_trades":         0,     # filled in later
        "has_reward_config": bool(m.get("liquidity_incentive") or m.get("reward_config")),
    }


def build_kalshi_markets(client) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (kalshi_markets_df, kalshi_trades_df)."""
    markets_cache = RAW_KALSHI / "kalshi_chess_markets.json"
    trades_cache  = RAW_KALSHI / "kalshi_chess_trades.json"

    # Load or fetch markets
    all_markets: list[dict] = []
    if markets_cache.exists():
        log.info("[Kalshi] Loading cached markets from %s", markets_cache)
        all_markets = json.loads(markets_cache.read_text())
    else:
        log.info("[Kalshi] Querying series: %s", KALSHI_CHESS_SERIES)
        seen_tickers: set[str] = set()
        for series in KALSHI_CHESS_SERIES:
            log.info("[Kalshi] series %s …", series)
            try:
                batch = _list_kalshi_series_markets(client, series)
                for m in batch:
                    t = m.get("ticker", "")
                    if t and t not in seen_tickers:
                        seen_tickers.add(t)
                        all_markets.append(m)
                log.info("[Kalshi] series %s: %d markets", series, len(batch))
            except Exception as exc:
                log.warning("[Kalshi] series %s error: %s", series, exc)
        # Also do a free-text search for chess in market titles via status filter
        # (Kalshi doesn't support full-text search, so series coverage is best effort)
        markets_cache.write_text(json.dumps(all_markets, indent=2, default=str))
        log.info("[Kalshi] Cached %d markets → %s", len(all_markets), markets_cache)

    if not all_markets:
        log.info("[Kalshi] No chess markets found on Kalshi")
        empty_markets = pl.DataFrame(schema={
            "market_id": pl.Utf8, "venue": pl.Utf8, "asset_id": pl.Utf8,
            "ticker": pl.Utf8, "event_type": pl.Utf8, "event_date": pl.Utf8,
            "question": pl.Utf8, "created_at": pl.Utf8, "close_at": pl.Utf8,
            "resolved_at": pl.Utf8, "resolved_outcome": pl.Utf8,
            "volume_usd": pl.Float64, "n_trades": pl.Int64,
            "has_reward_config": pl.Boolean,
        })
        empty_trades = pl.DataFrame(schema={
            "trade_id": pl.Utf8, "market_id": pl.Utf8, "venue": pl.Utf8,
            "ticker": pl.Utf8, "timestamp": pl.Utf8,
            "price": pl.Float64, "size": pl.Float64, "side": pl.Utf8,
            "maker_hash": pl.Utf8, "taker_hash": pl.Utf8,
        })
        return empty_markets, empty_trades

    # Load or fetch trades
    all_trades_by_ticker: dict[str, list[dict]] = {}
    if trades_cache.exists():
        log.info("[Kalshi] Loading cached trades from %s", trades_cache)
        all_trades_by_ticker = json.loads(trades_cache.read_text())
    else:
        tickers = [m["ticker"] for m in all_markets if m.get("ticker")]
        log.info("[Kalshi] Fetching trades for %d markets …", len(tickers))
        t0 = time.time()
        for i, ticker in enumerate(tickers, 1):
            trades = _fetch_kalshi_market_trades(client, ticker)
            if trades:
                all_trades_by_ticker[ticker] = trades
            if i % 50 == 0:
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                eta_s = (len(tickers) - i) / rate if rate > 0 else 0
                log.info("[Kalshi]   %d/%d tickers done  (%.1f/s, ETA %.0fm)",
                         i, len(tickers), rate, eta_s / 60)
        trades_cache.write_text(json.dumps(all_trades_by_ticker, indent=2, default=str))
        log.info("[Kalshi] Cached trades → %s", trades_cache)

    # Build markets DataFrame
    rows = [_kalshi_market_to_row(m) for m in all_markets]
    # Compute n_trades from fetched trade data
    for row in rows:
        ticker = row["ticker"]
        row["n_trades"] = len(all_trades_by_ticker.get(ticker, []))

    df_markets = pl.DataFrame(rows)
    # Cast datetime columns properly — Kalshi timestamps include timezone info
    for col in ("created_at", "close_at", "resolved_at"):
        if col in df_markets.columns:
            # Convert via Python: parse ISO strings eagerly to avoid polars tz issues
            raw_vals = df_markets[col].to_list()
            parsed = []
            for v in raw_vals:
                if v is None or (isinstance(v, str) and not v.strip()):
                    parsed.append(None)
                elif isinstance(v, dt.datetime):
                    parsed.append(v)
                elif isinstance(v, str):
                    try:
                        parsed.append(dt.datetime.fromisoformat(v.replace("Z", "+00:00")))
                    except Exception:
                        parsed.append(None)
                else:
                    parsed.append(None)
            df_markets = df_markets.drop(col).with_columns(
                pl.Series(col, parsed, dtype=pl.Datetime("us", "UTC"))
            )

    # Build trades DataFrame
    salt = load_salt()
    trade_rows = []
    for ticker, trades in all_trades_by_ticker.items():
        for t in trades:
            ts_raw = t.get("created_time") or t.get("ts") or ""
            maker  = t.get("maker_id") or t.get("maker_user_id") or ""
            taker  = t.get("taker_id") or t.get("taker_user_id") or ""
            trade_rows.append({
                "trade_id":    t.get("trade_id") or t.get("id") or "",
                "market_id":   ticker,
                "venue":       "kalshi",
                "ticker":      ticker,
                "timestamp":   ts_raw,
                "price":       float(t.get("yes_price") or t.get("price") or 0),
                "size":        float(t.get("count") or t.get("size") or 0),
                "side":        t.get("taker_side") or t.get("side") or "",
                "maker_hash":  hash_addr(maker, salt) if maker else None,
                "taker_hash":  hash_addr(taker, salt) if taker else None,
            })

    if trade_rows:
        df_trades = pl.DataFrame(trade_rows)
    else:
        df_trades = pl.DataFrame(schema={
            "trade_id": pl.Utf8, "market_id": pl.Utf8, "venue": pl.Utf8,
            "ticker": pl.Utf8, "timestamp": pl.Utf8,
            "price": pl.Float64, "size": pl.Float64, "side": pl.Utf8,
            "maker_hash": pl.Utf8, "taker_hash": pl.Utf8,
        })

    log.info("[Kalshi] %d markets, %d trades", len(df_markets), len(df_trades))
    return df_markets, df_trades

# ---------------------------------------------------------------------------
# STEP 5 — Build unified markets parquet
# ---------------------------------------------------------------------------
def build_unified_markets(pm_markets: pl.DataFrame,
                           kalshi_markets: pl.DataFrame) -> pl.DataFrame:
    # Normalise PM markets to unified schema
    pm_norm = pm_markets.select([
        pl.col("market_id"),
        pl.lit("polymarket").alias("venue"),
        pl.col("asset_id_yes").alias("asset_id"),
        pl.lit(None).cast(pl.Utf8).alias("ticker"),
        pl.col("event_type"),
        pl.col("event_date"),
        pl.col("question"),
        pl.col("created_at").cast(pl.Datetime("us", "UTC")),
        pl.col("close_at").cast(pl.Datetime("us", "UTC")),
        pl.col("resolved_at").cast(pl.Datetime("us", "UTC")),
        pl.col("resolved_outcome"),
        pl.col("volume_usd"),
        pl.col("n_trades").cast(pl.Int64),
        pl.col("has_reward_config"),
    ])

    # Normalise Kalshi markets to unified schema
    if not kalshi_markets.is_empty():
        kalshi_norm = kalshi_markets.select([
            pl.col("market_id"),
            pl.col("venue"),
            pl.lit(None).cast(pl.Utf8).alias("asset_id"),
            pl.col("ticker"),
            pl.col("event_type"),
            pl.col("event_date"),
            pl.col("question"),
            pl.col("created_at").cast(pl.Datetime("us", "UTC")),
            pl.col("close_at").cast(pl.Datetime("us", "UTC")),
            pl.col("resolved_at").cast(pl.Datetime("us", "UTC")),
            pl.col("resolved_outcome"),
            pl.col("volume_usd"),
            pl.col("n_trades").cast(pl.Int64),
            pl.col("has_reward_config"),
        ])
        df_all = pl.concat([pm_norm, kalshi_norm], how="diagonal")
    else:
        df_all = pm_norm

    return df_all

# ---------------------------------------------------------------------------
# STEP 6 — Build unified trades parquet
# ---------------------------------------------------------------------------
def build_unified_trades(pm_trades: pl.DataFrame,
                          kalshi_trades: pl.DataFrame) -> pl.DataFrame:
    # PM trades — cast timestamp to us precision for consistency
    pm_norm = pm_trades.select([
        pl.col("trade_id"),
        pl.col("market_id"),
        pl.col("venue"),
        pl.col("asset_id"),
        pl.lit(None).cast(pl.Utf8).alias("ticker"),
        pl.col("timestamp").cast(pl.Datetime("us", "UTC")),
        pl.col("price"),
        pl.col("size"),
        pl.col("side"),
        pl.col("maker_hash"),
        pl.col("taker_hash"),
    ])

    if not kalshi_trades.is_empty():
        kalshi_norm = kalshi_trades.select([
            pl.col("trade_id"),
            pl.col("market_id"),
            pl.col("venue"),
            pl.lit(None).cast(pl.Utf8).alias("asset_id"),
            pl.col("ticker"),
            pl.col("timestamp").cast(pl.Utf8).str.replace(r"Z$", "+00:00").str.to_datetime(
                format="%Y-%m-%dT%H:%M:%S%.f%:z", strict=False, time_zone="UTC"
            ).cast(pl.Datetime("us", "UTC")).alias("timestamp"),
            pl.col("price"),
            pl.col("size"),
            pl.col("side"),
            pl.col("maker_hash"),
            pl.col("taker_hash"),
        ])
        df_all = pl.concat([pm_norm, kalshi_norm], how="diagonal")
    else:
        df_all = pm_norm

    return df_all

# ---------------------------------------------------------------------------
# STEP 7 — Cross-venue event matching
# ---------------------------------------------------------------------------
def build_event_match(pm_markets: pl.DataFrame,
                       kalshi_markets: pl.DataFrame) -> pl.DataFrame:
    """
    Match Polymarket and Kalshi markets that refer to the same chess event.
    Strategy: match on (event_date, normalised player name last token).
    """
    # Only keep markets with an event_date
    pm_chess = pm_markets.filter(pl.col("event_date").is_not_null())
    kl_chess = kalshi_markets.filter(pl.col("event_date").is_not_null()) if not kalshi_markets.is_empty() else pl.DataFrame()

    if pm_chess.is_empty() or kl_chess.is_empty():
        log.info("[Match] One venue has no dated markets — producing unmatched list only")
        schema = {
            "event_date": pl.Utf8, "player_name_normalized": pl.Utf8,
            "pm_market_id": pl.Utf8, "kalshi_market_id": pl.Utf8,
            "pm_volume": pl.Float64, "kalshi_volume": pl.Float64,
            "matched": pl.Boolean,
        }
        # Return unmatched PM markets
        rows = []
        for row in pm_chess.iter_rows(named=True):
            rows.append({
                "event_date":              row["event_date"],
                "player_name_normalized":  normalise_player(row["question"]),
                "pm_market_id":            row["market_id"],
                "kalshi_market_id":        None,
                "pm_volume":               row.get("volume_usd") or 0.0,
                "kalshi_volume":           0.0,
                "matched":                 False,
            })
        return pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)

    # Build lookup structures
    pm_by_date_player: dict[tuple, list[dict]] = {}
    for row in pm_chess.iter_rows(named=True):
        key = (row["event_date"], normalise_player(row["question"]))
        pm_by_date_player.setdefault(key, []).append(row)

    kl_by_date_player: dict[tuple, list[dict]] = {}
    for row in kl_chess.iter_rows(named=True):
        key = (row["event_date"], normalise_player(row["question"]))
        kl_by_date_player.setdefault(key, []).append(row)

    matched_rows: list[dict] = []
    used_pm: set  = set()
    used_kl: set  = set()

    # Exact (date, player_last_name) matches
    for key, pm_list in pm_by_date_player.items():
        if key in kl_by_date_player:
            for pm_row in pm_list:
                for kl_row in kl_by_date_player[key]:
                    matched_rows.append({
                        "event_date":             key[0],
                        "player_name_normalized": key[1],
                        "pm_market_id":           pm_row["market_id"],
                        "kalshi_market_id":       kl_row["market_id"],
                        "pm_volume":              float(pm_row.get("volume_usd") or 0),
                        "kalshi_volume":          float(kl_row.get("volume_usd") or 0),
                        "matched":                True,
                    })
                    used_pm.add(pm_row["market_id"])
                    used_kl.add(kl_row["market_id"])

    # Unmatched PM markets
    for row in pm_chess.iter_rows(named=True):
        if row["market_id"] not in used_pm:
            matched_rows.append({
                "event_date":             row["event_date"],
                "player_name_normalized": normalise_player(row["question"]),
                "pm_market_id":           row["market_id"],
                "kalshi_market_id":       None,
                "pm_volume":              float(row.get("volume_usd") or 0),
                "kalshi_volume":          0.0,
                "matched":                False,
            })

    # Unmatched Kalshi markets
    for row in kl_chess.iter_rows(named=True):
        if row["market_id"] not in used_kl:
            matched_rows.append({
                "event_date":             row["event_date"],
                "player_name_normalized": normalise_player(row["question"]),
                "pm_market_id":           None,
                "kalshi_market_id":       row["market_id"],
                "pm_volume":              0.0,
                "kalshi_volume":          float(row.get("volume_usd") or 0),
                "matched":                False,
            })

    match_schema = {
        "event_date": pl.Utf8, "player_name_normalized": pl.Utf8,
        "pm_market_id": pl.Utf8, "kalshi_market_id": pl.Utf8,
        "pm_volume": pl.Float64, "kalshi_volume": pl.Float64,
        "matched": pl.Boolean,
    }
    df_match = pl.DataFrame(matched_rows, schema=match_schema) if matched_rows else pl.DataFrame(schema=match_schema)

    n_matched = int(df_match["matched"].sum()) if not df_match.is_empty() else 0
    log.info("[Match] %d matched pairs, %d unmatched PM, %d unmatched Kalshi",
             n_matched,
             int((~df_match["matched"] & df_match["pm_market_id"].is_not_null()).sum()),
             int((~df_match["matched"] & df_match["kalshi_market_id"].is_not_null()).sum()),
    )
    return df_match

# ---------------------------------------------------------------------------
# STEP 8 — Print README summary to stdout
# ---------------------------------------------------------------------------
def print_readme(unified_markets: pl.DataFrame,
                 unified_trades: pl.DataFrame,
                 event_match: pl.DataFrame) -> None:
    sep = "=" * 72
    print(f"\n{sep}")
    print("LAYER D — CHESS PREDICTION MARKETS  README SUMMARY")
    print(sep)

    for venue in ("polymarket", "kalshi"):
        vm = unified_markets.filter(pl.col("venue") == venue)
        vt = unified_trades.filter(pl.col("venue") == venue) if not unified_trades.is_empty() else pl.DataFrame()
        print(f"\n--- {venue.upper()} ---")
        print(f"  Total chess markets:  {len(vm):,}")

        if not vm.is_empty():
            # Event type breakdown
            et = vm.group_by("event_type").agg(pl.len().alias("n")).sort("n", descending=True)
            for row in et.iter_rows(named=True):
                print(f"    {row['event_type']:<35} {row['n']:>5}")

            # Date range
            dates = vm.filter(pl.col("event_date").is_not_null())["event_date"]
            if len(dates) > 0:
                print(f"  Event date range:  {dates.min()} → {dates.max()}")

            # Resolved vs unresolved
            if "resolved_outcome" in vm.columns:
                res = vm["resolved_outcome"].drop_nulls()
                n_yes = int((res == "YES").sum())
                n_no  = int((res == "NO").sum())
                n_na  = int((res == "NA").sum())
                n_other = len(res) - n_yes - n_no - n_na
                n_unresolved = int(vm["resolved_outcome"].is_null().sum())
                print(f"  Resolved YES/NO/NA/other/unresolved: "
                      f"{n_yes}/{n_no}/{n_na}/{n_other}/{n_unresolved}")

                # DQ / disputed / N/A flag
                dq_flags = vm.filter(
                    pl.col("resolved_outcome").is_not_null() &
                    (pl.col("resolved_outcome").str.to_lowercase().str.contains("dq")
                     | pl.col("resolved_outcome").str.to_lowercase().str.contains("disqualif")
                     | pl.col("resolved_outcome").str.to_lowercase().str.contains("disputed")
                     | pl.col("resolved_outcome").str.to_lowercase().str.contains("void"))
                )
                if len(dq_flags) > 0:
                    print(f"  DQ/disputed/void resolutions: {len(dq_flags)}")
                    for row in dq_flags.select(["market_id", "question", "resolved_outcome"]).iter_rows():
                        print(f"    {row[0]}  {row[2]}  {row[1][:60]}")

            # Volume
            total_vol = vm["volume_usd"].drop_nulls().sum()
            med_vol   = vm["volume_usd"].drop_nulls().median()
            print(f"  Total volume USD:   ${total_vol:,.0f}")
            print(f"  Median market vol:  ${med_vol:,.1f}")

            # Reward configs
            if "has_reward_config" in vm.columns:
                n_reward = int(vm["has_reward_config"].sum())
                print(f"  Markets with reward config: {n_reward}")

        if not vt.is_empty() and len(vt) > 0:
            print(f"  Trade rows:         {len(vt):,}")
            if "timestamp" in vt.columns:
                ts_valid = vt["timestamp"].drop_nulls()
                if len(ts_valid) > 0:
                    print(f"  Trade date range:   {ts_valid.min()} → {ts_valid.max()}")
        else:
            print("  Trade rows:         0  (no trade data for this venue)")

    # Cross-venue match summary
    print(f"\n--- CROSS-VENUE MATCHING ---")
    if not event_match.is_empty():
        n_matched   = int(event_match["matched"].sum())
        n_pm_only   = int((~event_match["matched"] & event_match["pm_market_id"].is_not_null()).sum())
        n_kl_only   = int((~event_match["matched"] & event_match["kalshi_market_id"].is_not_null()).sum())
        print(f"  Matched PM+Kalshi pairs:   {n_matched}")
        print(f"  Polymarket-only markets:   {n_pm_only}")
        print(f"  Kalshi-only markets:       {n_kl_only}")
    else:
        print("  No match table produced.")

    # Structural notes
    print(f"\n--- STRUCTURAL NOTES ---")
    print("  2025-09-02: Titled Tuesday time-control change (classical → rapid/blitz).")
    print("  This is a structural break in event format; treat pre/post as separate populations.")
    print()
    print("  Forward collector (kalshi_forward_collector.py) DEFAULT_SERIES does NOT")
    print("  include KXTITLEDTUESDAY or KXTITLEDTUESTOP — Titled Tuesday was NOT")
    print("  captured by the incremental collector. All Kalshi chess data must come")
    print("  from the targeted series fetch in this script.")
    print()

    # Check forward collector coverage
    kl_markets = unified_markets.filter(pl.col("venue") == "kalshi")
    if kl_markets.is_empty():
        print("  NOTE: Zero Kalshi chess markets found. Either the series do not exist,")
        print("  auth failed, or the API returned no markets for KXTITLEDTUESDAY etc.")
    else:
        tt_kl = kl_markets.filter(
            pl.col("event_type").str.contains("titled_tuesday")
        )
        print(f"  Kalshi Titled Tuesday markets found: {len(tt_kl)}")

    print(f"\n{sep}\n")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    log.info("Layer D — Chess prediction markets")
    log.info("Repo root: %s", REPO_ROOT)

    salt = load_salt()
    log.info("Salt loaded (%d chars)", len(salt))

    # --- Kalshi (may fail gracefully) ---
    client, _ = _build_kalshi_client()
    if client is not None:
        log.info("[Kalshi] Auth OK — fetching chess markets")
        kalshi_markets, kalshi_trades = build_kalshi_markets(client)
    else:
        log.info("[Kalshi] Skipping — no auth")
        kalshi_markets = pl.DataFrame()
        kalshi_trades  = pl.DataFrame()

    # --- Polymarket ---
    pm_markets_raw = build_pm_markets(salt)
    pm_trades_raw  = build_pm_trades(pm_markets_raw, salt)

    # Enrich PM markets with trade aggregates
    pm_markets_enriched = enrich_markets_with_trades(pm_markets_raw, pm_trades_raw)

    # --- Build unified outputs ---
    unified_markets = build_unified_markets(pm_markets_enriched, kalshi_markets)
    unified_trades  = build_unified_trades(pm_trades_raw, kalshi_trades)
    event_match     = build_event_match(pm_markets_enriched, kalshi_markets)

    # --- Write outputs ---
    log.info("Writing %s (%d rows)", OUT_MARKETS, len(unified_markets))
    unified_markets.write_parquet(OUT_MARKETS)

    log.info("Writing %s (%d rows)", OUT_TRADES, len(unified_trades))
    unified_trades.write_parquet(OUT_TRADES)

    log.info("Writing %s (%d rows)", OUT_MATCH, len(event_match))
    event_match.write_parquet(OUT_MATCH)

    # --- README to stdout ---
    print_readme(unified_markets, unified_trades, event_match)

    log.info("Layer D complete.")
    log.info("  markets → %s", OUT_MARKETS)
    log.info("  trades  → %s", OUT_TRADES)
    log.info("  match   → %s", OUT_MATCH)


if __name__ == "__main__":
    main()
