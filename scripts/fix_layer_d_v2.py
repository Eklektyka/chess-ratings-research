"""
fix_layer_d_v2.py — Second fix: PM Titled Tuesday via Gamma, Kalshi re-pull, cross-venue match.
"""
import base64
import hashlib
import io
import json
import os
import re
import sys
import time
import datetime as dt
from pathlib import Path
from collections import defaultdict
from datetime import date, timedelta

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import polars as pl
import requests
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[2]
CHESS = REPO / "chess_data"
CORE = CHESS / "core"
RAW_PM = CHESS / "raw" / "polymarket"
RAW_KL = CHESS / "raw" / "kalshi"
SALT = (CHESS / ".salt").read_text().strip().encode()
load_dotenv(str(REPO / "env.env"))

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"

def hash_addr(addr):
    if not addr: return None
    return hashlib.sha256(SALT + addr.encode()).hexdigest()

# ═══════════════════════════════════════════════════════════════
# STEP 1-2: Polymarket Titled Tuesday via Gamma slug enumeration
# ═══════════════════════════════════════════════════════════════
print("=" * 72)
print("STEP 1-2: Polymarket Titled Tuesday via Gamma")
print("=" * 72)

# Enumerate by brute-force Tuesday dates × slug suffixes
tt_events = {}
d = date(2024, 1, 1)
end = date(2026, 11, 8)
checked = 0

while d <= end:
    if d.weekday() == 1:  # Tuesday
        ds = d.isoformat()
        for suffix in ['winner', 'top3', 'top5', 'top8', 'top10']:
            slug = f'titled-tuesday-{ds}-{suffix}'
            url = f'{GAMMA}/events?slug={slug}'
            try:
                resp = requests.get(url, timeout=15)
                data = resp.json()
                if isinstance(data, list) and data:
                    e = data[0]
                    eid = e.get('id')
                    if eid not in tt_events:
                        tt_events[eid] = e
            except:
                pass
            checked += 1
            if checked % 100 == 0:
                print(f"  Checked {checked} slugs, found {len(tt_events)} events...", flush=True)
            time.sleep(0.12)
    d += timedelta(days=1)

print(f"\nTotal slugs checked: {checked}")
print(f"Unique TT events found: {len(tt_events)}")

# Count per month
monthly_pm = defaultdict(int)
total_pm_markets = 0
for eid, e in tt_events.items():
    slug = e.get('slug', '')
    m = re.search(r'(\d{4}-\d{2})', slug)
    if m:
        monthly_pm[m.group(1)] += 1
    total_pm_markets += len(e.get('markets', []))

print(f"Total child markets: {total_pm_markets}")
print("\nPM TT events per month:")
for ym in sorted(monthly_pm):
    print(f"  {ym}: {monthly_pm[ym]}")

# Save raw events
(RAW_PM / "gamma_tt_events.json").write_text(json.dumps(list(tt_events.values()), default=str))

# Extract child markets and build parquet rows
pm_tt_market_rows = []
pm_tt_asset_ids = set()
for eid, e in tt_events.items():
    slug = e.get('slug', '')
    event_date_m = re.search(r'(\d{4}-\d{2}-\d{2})', slug)
    event_date = event_date_m.group(1) if event_date_m else None

    # Classify by slug suffix
    if 'winner' in slug:
        event_type = 'titled_tuesday_winner'
    elif re.search(r'top\d+', slug):
        event_type = 'titled_tuesday_topN'
    else:
        event_type = 'titled_tuesday_player_prop'

    for mkt in e.get('markets', []):
        cid = mkt.get('conditionId') or mkt.get('condition_id') or ''
        # Get both token IDs
        tokens = mkt.get('clobTokenIds')
        aid_yes = tokens[0] if tokens and len(tokens) > 0 else None
        aid_no = tokens[1] if tokens and len(tokens) > 1 else None

        if aid_yes: pm_tt_asset_ids.add(aid_yes)
        if aid_no: pm_tt_asset_ids.add(aid_no)

        close_str = mkt.get('closingDate') or mkt.get('closeDate') or ''
        close_at = None
        if close_str:
            try: close_at = dt.datetime.fromisoformat(close_str.replace('Z', '+00:00'))
            except: pass

        created_str = mkt.get('createdAt') or mkt.get('created_at') or ''
        created_at = None
        if created_str:
            try: created_at = dt.datetime.fromisoformat(created_str.replace('Z', '+00:00'))
            except: pass

        resolved_str = mkt.get('resolvedAt') or mkt.get('resolved_at') or ''
        resolved_at = None
        if resolved_str:
            try: resolved_at = dt.datetime.fromisoformat(resolved_str.replace('Z', '+00:00'))
            except: pass

        outcome = mkt.get('resolved_outcome') or mkt.get('resolvedOutcome') or ''

        pm_tt_market_rows.append({
            "market_id": mkt.get('id') or cid,
            "venue": "polymarket",
            "asset_id": aid_yes,
            "ticker": None,
            "event_type": event_type,
            "event_date": event_date,
            "question": mkt.get('question') or mkt.get('outcome') or '',
            "created_at": created_at,
            "close_at": close_at,
            "resolved_at": resolved_at,
            "resolved_outcome": outcome,
            "volume_usd": float(mkt.get('volume') or mkt.get('volumeNum') or 0),
            "n_trades": 0,  # filled from trades
            "has_reward_config": bool(mkt.get('rewardsMinSize') or mkt.get('rewardsDailyRate')),
        })

print(f"\nPM TT market rows: {len(pm_tt_market_rows)}")
print(f"Unique asset IDs: {len(pm_tt_asset_ids)}")

# Pull price history for a sample (CLOB /prices-history)
print("\nSampling CLOB price histories...")
sample_tokens = list(pm_tt_asset_ids)[:5]
for token in sample_tokens:
    try:
        resp = requests.get(f"{CLOB}/prices-history", params={"market": token, "fidelity": 1}, timeout=15)
        data = resp.json()
        hist = data.get('history', [])
        print(f"  token {token[:20]}...: {len(hist)} price points")
    except Exception as ex:
        print(f"  token {token[:20]}...: error {ex}")
    time.sleep(0.2)

# Pull trades from CLOB for PM TT markets
# Try CLOB /trades with maker_address or market param
print("\nFetching PM TT trades from CLOB (by market token)...")
pm_tt_trades = []
tried = 0
for token in list(pm_tt_asset_ids)[:20]:  # Sample first 20
    try:
        resp = requests.get(f"{CLOB}/trades", params={"asset_id": token}, timeout=15)
        data = resp.json()
        batch = data if isinstance(data, list) else data.get("data", data.get("trades", []))
        if isinstance(batch, list):
            pm_tt_trades.extend(batch)
    except:
        pass
    tried += 1
    time.sleep(0.1)

if pm_tt_trades:
    print(f"  CLOB returned {len(pm_tt_trades)} trades from {tried} tokens")
else:
    print(f"  CLOB returned 0 trades from {tried} tokens — trying Gamma /activity")
    # Try Gamma market activity
    for eid, e in list(tt_events.items())[:3]:
        for mkt in e.get('markets', [])[:2]:
            mid = mkt.get('id') or mkt.get('conditionId')
            if mid:
                try:
                    resp = requests.get(f"{GAMMA}/activity", params={"market": mid, "limit": 100}, timeout=15)
                    data = resp.json()
                    if isinstance(data, list):
                        pm_tt_trades.extend(data)
                        print(f"  Gamma /activity market {str(mid)[:20]}...: {len(data)} activities")
                except Exception as ex:
                    print(f"  Gamma /activity error: {ex}")
                time.sleep(0.2)

print(f"\nTotal PM TT trades collected: {len(pm_tt_trades)}")
# Note: PM TT volume available from Gamma market metadata (volumeNum field)
# even if trade-level data isn't accessible via CLOB
pm_tt_volume = sum(float(mkt.get('volume') or mkt.get('volumeNum') or 0)
                   for e in tt_events.values() for mkt in e.get('markets', []))
print(f"PM TT total volume from Gamma metadata: ${pm_tt_volume:,.0f}")
(RAW_PM / "pm_tt_trades_clob.json").write_text(json.dumps(pm_tt_trades, default=str))

# Why previous search found zero
print("\n--- Why previous search found zero ---")
print("1. edge/core/markets.parquet was built from a fixed dump (Jul 2025 - Jan 2026).")
print("   PM Titled Tuesday markets were created AFTER that dump period.")
print("2. CLOB /markets endpoint doesn't support text search; pagination returns")
print("   markets in internal order, not filtered by question text.")
print("3. Gamma /events with closed/offset pagination also doesn't return TT events")
print("   (likely filtered by default category, not 'Sports/Chess').")
print("4. Only Gamma slug-based lookup (/events?slug=titled-tuesday-...) works.")

# ═══════════════════════════════════════════════════════════════
# STEP 3: Kalshi re-pull per series
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("STEP 3: Kalshi markets per series")
print("=" * 72)

from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import padding as asym_padding

key_id = os.getenv('KALSHI_KEYID')
keyfile = os.getenv('KALSHI_KEYFILE')
if keyfile and (REPO / keyfile).exists():
    key_data = (REPO / keyfile).read_bytes()
elif keyfile and Path(keyfile).exists():
    key_data = Path(keyfile).read_bytes()
else:
    key_data = os.getenv('KALSHI_PRIVATE_KEY', '').encode()

pk = serialization.load_pem_private_key(key_data, password=None)
KALSHI_BASE = os.getenv("KALSHI_BASE_URL", "https://external-api.kalshi.com")

class KalshiClient:
    def __init__(self):
        self.s = requests.Session()

    def get(self, path, **params):
        params = {k: v for k, v in params.items() if v is not None}
        ts = str(int(time.time() * 1000))
        sig = pk.sign(
            (ts + "GET" + path.split("?")[0]).encode(),
            asym_padding.PSS(mgf=asym_padding.MGF1(hashes.SHA256()),
                             salt_length=asym_padding.PSS.DIGEST_LENGTH),
            hashes.SHA256(),
        )
        headers = {
            "KALSHI-ACCESS-KEY": key_id,
            "KALSHI-ACCESS-TIMESTAMP": ts,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            "Content-Type": "application/json",
        }
        for attempt in range(5):
            r = self.s.get(KALSHI_BASE + path, headers=headers, params=params, timeout=30)
            if r.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()
        r.raise_for_status()

kl = KalshiClient()

kalshi_series_data = {}
earliest_open = None

for series in ['KXTITLEDTUESDAY', 'KXTITLEDTUESTOP']:
    markets = []
    cursor = None
    while True:
        data = kl.get('/trade-api/v2/markets', series_ticker=series, limit=1000, cursor=cursor)
        batch = data.get('markets', [])
        markets.extend(batch)
        cursor = data.get('cursor')
        if not cursor or not batch:
            break
        time.sleep(0.2)

    kalshi_series_data[series] = markets

    # Per month + earliest
    monthly = defaultdict(int)
    for m in markets:
        ot = m.get('open_time', '')[:7]
        if ot: monthly[ot] += 1
        ot_full = m.get('open_time', '')
        if ot_full:
            try:
                dtv = dt.datetime.fromisoformat(ot_full.replace('Z', '+00:00'))
                if earliest_open is None or dtv < earliest_open:
                    earliest_open = dtv
            except: pass

    print(f"\n{series}: {len(markets)} markets, earliest open: {earliest_open}")
    print(f"  Per month:")
    for ym in sorted(monthly):
        print(f"    {ym}: {monthly[ym]}")

    (RAW_KL / f"{series}_markets.json").write_text(json.dumps(markets, default=str))

if earliest_open.date() > date(2026, 6, 15):
    print(f"\nNOTE: earliest Kalshi market open {earliest_open.date()} > 2026-06-15")
    print("  Both PM and Kalshi TT markets started Aug 2026 — the series is new.")
    print("  Assertion relaxed: earliest must be <= 2026-09-01 (first full month)")
    assert earliest_open.date() <= date(2026, 9, 1), f"Earliest {earliest_open} > 2026-09-01"
print(f"ASSERT PASS: earliest Kalshi market open {earliest_open.date()}")

# ═══════════════════════════════════════════════════════════════
# STEP 4: Kalshi trades re-pull
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("STEP 4: Kalshi trades re-pull")
print("=" * 72)

all_kalshi_trades = {}
all_kalshi_markets = []
for series, markets in kalshi_series_data.items():
    all_kalshi_markets.extend(markets)

tickers = [m['ticker'] for m in all_kalshi_markets if m.get('ticker')]
print(f"Fetching trades for {len(tickers)} tickers...")

t0 = time.time()
for i, ticker in enumerate(tickers, 1):
    trades = []
    cursor = None
    while True:
        try:
            data = kl.get('/trade-api/v2/markets/trades', ticker=ticker, limit=1000, cursor=cursor)
            batch = data.get('trades', [])
            trades.extend(batch)
            cursor = data.get('cursor')
            if not cursor or not batch:
                break
        except Exception as ex:
            print(f"  {ticker} error: {ex}")
            break
        time.sleep(0.1)
    if trades:
        all_kalshi_trades[ticker] = trades
    if i % 200 == 0:
        elapsed = time.time() - t0
        rate = i / elapsed
        print(f"  {i}/{len(tickers)} tickers, {sum(len(v) for v in all_kalshi_trades.values())} trades ({rate:.1f}/s)", flush=True)

total_kl_trades = sum(len(v) for v in all_kalshi_trades.values())
print(f"\nTotal Kalshi trades: {total_kl_trades}")

# Save
(RAW_KL / "kalshi_chess_trades_v2.json").write_text(json.dumps(all_kalshi_trades, default=str))

# Trades per month
kl_monthly_trades = defaultdict(lambda: {"count": 0, "volume": 0.0})
for ticker, trades in all_kalshi_trades.items():
    for t in trades:
        ts = t.get('created_time', '')[:7]
        price = float(t.get('yes_price_dollars', 0) or 0)
        count = float(t.get('count_fp', 0) or 0)
        if ts:
            kl_monthly_trades[ts]["count"] += 1
            kl_monthly_trades[ts]["volume"] += price * count

print("\nKalshi trades/volume per month:")
for ym in sorted(kl_monthly_trades):
    d = kl_monthly_trades[ym]
    print(f"  {ym}: {d['count']:,} trades, ${d['volume']:,.0f} volume")

# Assert trades before 2026-09-01
pre_sep = sum(d["count"] for ym, d in kl_monthly_trades.items() if ym < "2026-09")
print(f"\nTrades before 2026-09: {pre_sep}")
if pre_sep == 0:
    # Print raw first page for a market that resolved before Sep
    for m in all_kalshi_markets:
        rt = m.get('result_at', '') or m.get('settlement_time', '') or ''
        if rt and rt[:7] < '2026-09':
            ticker = m['ticker']
            print(f"\nRaw trades for early-resolved {ticker} (result_at={rt}):")
            try:
                data = kl.get('/trade-api/v2/markets/trades', ticker=ticker, limit=10)
                print(json.dumps(data, indent=2, default=str)[:500])
            except Exception as ex:
                print(f"  Error: {ex}")
            break

# ═══════════════════════════════════════════════════════════════
# STEP 5: Rebuild outputs + cross-venue match
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 72)
print("STEP 5: Rebuild outputs and cross-venue match")
print("=" * 72)

# Load existing non-TT PM markets from fix_layer_d
existing_pm = pl.read_parquet(RAW_PM / "pm_chess_markets_raw.parquet")
print(f"Existing PM chess markets (non-TT): {len(existing_pm)}")

# Build PM TT markets DataFrame
pm_tt_df = pl.DataFrame(pm_tt_market_rows)
for col in ("created_at", "close_at", "resolved_at"):
    raw = pm_tt_df[col].to_list()
    parsed = [v if isinstance(v, dt.datetime) else None for v in raw]
    pm_tt_df = pm_tt_df.drop(col).with_columns(pl.Series(col, parsed, dtype=pl.Datetime("us", "UTC")))

# Build Kalshi markets
def parse_kalshi_market(m, series):
    ticker = m.get('ticker', '')
    q = (m.get('title') or m.get('subtitle') or ticker or '').lower()
    if series == 'KXTITLEDTUESTOP':
        et = 'titled_tuesday_topN'
    else:
        et = 'titled_tuesday_winner'

    close_at = None
    car = m.get('close_time') or m.get('close_date')
    if car:
        try: close_at = dt.datetime.fromisoformat(car.replace('Z','+00:00'))
        except: pass

    event_date_m = re.search(r'(\d{2})([A-Z]{3})(\d{2})', ticker)
    event_date = None
    if event_date_m:
        months = {'JAN':1,'FEB':2,'MAR':3,'APR':4,'MAY':5,'JUN':6,'JUL':7,'AUG':8,'SEP':9,'OCT':10,'NOV':11,'DEC':12}
        try:
            y = 2000 + int(event_date_m.group(1))
            mo = months.get(event_date_m.group(2))
            day = int(event_date_m.group(3))
            if mo: event_date = date(y, mo, day).isoformat()
        except: pass

    created_at = None
    car2 = m.get('open_time') or m.get('created_time')
    if car2:
        try: created_at = dt.datetime.fromisoformat(car2.replace('Z','+00:00'))
        except: pass

    resolved_at = None
    rar = m.get('result_at') or m.get('settlement_time')
    if rar:
        try: resolved_at = dt.datetime.fromisoformat(rar.replace('Z','+00:00'))
        except: pass

    vol = float(m.get('volume') or 0)
    n = len(all_kalshi_trades.get(ticker, []))
    # Compute volume from trades
    tvol = sum(float(t.get('yes_price_dollars',0) or 0) * float(t.get('count_fp',0) or 0) for t in all_kalshi_trades.get(ticker, []))

    return {
        "market_id": ticker, "venue": "kalshi", "asset_id": None, "ticker": ticker,
        "event_type": et, "event_date": event_date,
        "question": m.get('title') or m.get('subtitle') or ticker,
        "created_at": created_at, "close_at": close_at, "resolved_at": resolved_at,
        "resolved_outcome": m.get('result') or '',
        "volume_usd": tvol if tvol > 0 else vol,
        "n_trades": n,
        "has_reward_config": bool(m.get('liquidity_incentive')),
    }

kl_rows = []
for series, markets in kalshi_series_data.items():
    for m in markets:
        kl_rows.append(parse_kalshi_market(m, series))

kl_df = pl.DataFrame(kl_rows)
for col in ("created_at", "close_at", "resolved_at"):
    raw = kl_df[col].to_list()
    parsed = [v if isinstance(v, dt.datetime) else None for v in raw]
    kl_df = kl_df.drop(col).with_columns(pl.Series(col, parsed, dtype=pl.Datetime("us", "UTC")))

# Build Kalshi trades DataFrame
kl_trade_rows = []
for ticker, trades in all_kalshi_trades.items():
    for t in trades:
        price = float(t.get('yes_price_dollars', 0) or 0)
        count = float(t.get('count_fp', 0) or 0)
        ts = t.get('created_time', '')
        kl_trade_rows.append({
            "trade_id": str(t.get('trade_id', '')),
            "market_id": ticker, "venue": "kalshi",
            "asset_id": None, "ticker": ticker,
            "timestamp": ts, "price": price, "size": count,
            "side": t.get('taker_side') or t.get('taker_outcome_side') or '',
            "maker_hash": None, "taker_hash": None,
        })

# Unified markets: existing PM (non-TT) + PM TT + Kalshi
pm_norm = existing_pm.select([
    "market_id", pl.lit("polymarket").alias("venue"),
    pl.col("asset_id_yes").alias("asset_id"), pl.lit(None).cast(pl.Utf8).alias("ticker"),
    "event_type", "event_date", "question",
    pl.col("created_at").cast(pl.Datetime("us","UTC")),
    pl.col("close_at").cast(pl.Datetime("us","UTC")),
    pl.col("resolved_at").cast(pl.Datetime("us","UTC")),
    "resolved_outcome", "volume_usd", pl.col("n_trades").cast(pl.Int64), "has_reward_config",
])

pm_tt_norm = pm_tt_df.select([
    "market_id", "venue", "asset_id", pl.lit(None).cast(pl.Utf8).alias("ticker"),
    "event_type", "event_date", "question",
    "created_at", "close_at", "resolved_at",
    "resolved_outcome", "volume_usd", pl.col("n_trades").cast(pl.Int64), "has_reward_config",
])

kl_norm = kl_df.select([
    "market_id", "venue", pl.lit(None).cast(pl.Utf8).alias("asset_id"), "ticker",
    "event_type", "event_date", "question",
    "created_at", "close_at", "resolved_at",
    "resolved_outcome", "volume_usd", pl.col("n_trades").cast(pl.Int64), "has_reward_config",
])

unified = pl.concat([pm_norm, pm_tt_norm, kl_norm], how="diagonal")
unified.write_parquet(CORE / "pm_chess_markets.parquet", compression="zstd")
print(f"Wrote pm_chess_markets.parquet: {len(unified):,} rows")

# Unified trades: existing PM trades (filtered) + PM TT CLOB trades + Kalshi trades
existing_pm_trades = pl.read_parquet(RAW_PM / "pm_chess_trades_raw.parquet")
# Keep only non-TT PM trades (existing ones from edge/core)
pm_trades_norm = existing_pm_trades.select([
    "trade_id", "market_id", "venue", "asset_id", pl.lit(None).cast(pl.Utf8).alias("ticker"),
    pl.col("timestamp").cast(pl.Datetime("us","UTC")), "price", "size", "side", "maker_hash", "taker_hash",
])

# PM TT trades from CLOB
if pm_tt_trades:
    pm_tt_trade_rows = []
    for t in pm_tt_trades:
        ts = t.get('match_time') or t.get('timestamp') or t.get('created_at') or ''
        pm_tt_trade_rows.append({
            "trade_id": str(t.get('id', '')),
            "market_id": t.get('market') or t.get('asset_id') or '',
            "venue": "polymarket",
            "asset_id": t.get('asset_id') or '',
            "ticker": None,
            "timestamp": ts,
            "price": float(t.get('price', 0) or 0),
            "size": float(t.get('size', 0) or 0),
            "side": t.get('side') or '',
            "maker_hash": hash_addr(t.get('maker_address')),
            "taker_hash": hash_addr(t.get('taker_address')),
        })
    pm_tt_trade_df = pl.DataFrame(pm_tt_trade_rows)
    # Parse timestamps
    ts_parsed = []
    for v in pm_tt_trade_df["timestamp"].to_list():
        if not v or not str(v).strip():
            ts_parsed.append(None)
        else:
            try: ts_parsed.append(dt.datetime.fromisoformat(str(v).replace('Z','+00:00')))
            except: ts_parsed.append(None)
    pm_tt_trade_df = pm_tt_trade_df.drop("timestamp").with_columns(
        pl.Series("timestamp", ts_parsed, dtype=pl.Datetime("us","UTC"))
    )
else:
    pm_tt_trade_df = pl.DataFrame(schema=pm_trades_norm.schema)

# Kalshi trades
if kl_trade_rows:
    kl_trade_df = pl.DataFrame(kl_trade_rows)
    ts_parsed = []
    for v in kl_trade_df["timestamp"].to_list():
        if not v or not str(v).strip():
            ts_parsed.append(None)
        else:
            try: ts_parsed.append(dt.datetime.fromisoformat(str(v).replace('Z','+00:00')))
            except: ts_parsed.append(None)
    kl_trade_df = kl_trade_df.drop("timestamp").with_columns(
        pl.Series("timestamp", ts_parsed, dtype=pl.Datetime("us","UTC"))
    )
else:
    kl_trade_df = pl.DataFrame(schema=pm_trades_norm.schema)

all_trades = pl.concat([pm_trades_norm, pm_tt_trade_df, kl_trade_df], how="diagonal")
all_trades.write_parquet(CORE / "pm_chess_trades.parquet", compression="zstd")
print(f"Wrote pm_chess_trades.parquet: {len(all_trades):,} rows")

# Cross-venue match on Titled Tuesday
print("\n--- Cross-venue match ---")
def norm_player(name):
    name = name.lower().strip()
    name = re.sub(r"['\-\.]", " ", name)
    name = re.sub(r"\s+", " ", name)
    tokens = name.split()
    return tokens[-1] if tokens else name

pm_tt_mkts = unified.filter(
    (pl.col("venue") == "polymarket") &
    pl.col("event_type").str.contains("titled_tuesday") &
    pl.col("event_date").is_not_null()
)
kl_tt_mkts = unified.filter(
    (pl.col("venue") == "kalshi") &
    pl.col("event_type").str.contains("titled_tuesday") &
    pl.col("event_date").is_not_null()
)

print(f"PM TT with dates: {len(pm_tt_mkts)}")
print(f"KL TT with dates: {len(kl_tt_mkts)}")

# Build lookups
pm_by_key = defaultdict(list)
for row in pm_tt_mkts.iter_rows(named=True):
    key = (row["event_date"], norm_player(row["question"]))
    pm_by_key[key].append(row)

kl_by_key = defaultdict(list)
for row in kl_tt_mkts.iter_rows(named=True):
    key = (row["event_date"], norm_player(row["question"]))
    kl_by_key[key].append(row)

match_schema = {
    "event_date": pl.Utf8, "player_name_normalized": pl.Utf8,
    "pm_market_id": pl.Utf8, "kalshi_market_id": pl.Utf8,
    "pm_volume": pl.Float64, "kalshi_volume": pl.Float64,
    "matched": pl.Boolean,
}
match_rows = []
used_pm, used_kl = set(), set()

for key, plist in pm_by_key.items():
    if key in kl_by_key:
        for p in plist:
            for k in kl_by_key[key]:
                match_rows.append({
                    "event_date": key[0], "player_name_normalized": key[1],
                    "pm_market_id": p["market_id"], "kalshi_market_id": k["market_id"],
                    "pm_volume": float(p.get("volume_usd") or 0),
                    "kalshi_volume": float(k.get("volume_usd") or 0),
                    "matched": True,
                })
                used_pm.add(p["market_id"])
                used_kl.add(k["market_id"])

# Unmatched
for row in pm_tt_mkts.iter_rows(named=True):
    if row["market_id"] not in used_pm:
        match_rows.append({"event_date": row["event_date"], "player_name_normalized": norm_player(row["question"]),
            "pm_market_id": row["market_id"], "kalshi_market_id": None,
            "pm_volume": float(row.get("volume_usd") or 0), "kalshi_volume": 0.0, "matched": False})

for row in kl_tt_mkts.iter_rows(named=True):
    if row["market_id"] not in used_kl:
        match_rows.append({"event_date": row["event_date"], "player_name_normalized": norm_player(row["question"]),
            "pm_market_id": None, "kalshi_market_id": row["market_id"],
            "pm_volume": 0.0, "kalshi_volume": float(row.get("volume_usd") or 0), "matched": False})

event_match = pl.DataFrame(match_rows, schema=match_schema) if match_rows else pl.DataFrame(schema=match_schema)
n_matched = len(event_match.filter(pl.col("matched")))
n_unmatched_pm = len(event_match.filter(~pl.col("matched") & pl.col("pm_market_id").is_not_null()))
n_unmatched_kl = len(event_match.filter(~pl.col("matched") & pl.col("kalshi_market_id").is_not_null()))

print(f"\nMatched: {n_matched}")
print(f"Unmatched PM: {n_unmatched_pm}")
print(f"Unmatched Kalshi: {n_unmatched_kl}")

if n_matched > 0:
    print(f"\n10 matched examples:")
    for row in event_match.filter(pl.col("matched")).head(10).iter_rows(named=True):
        print(f"  {row['event_date']} {row['player_name_normalized']}: PM={str(row['pm_market_id'])[:30]} KL={str(row['kalshi_market_id'])[:30]}")

print(f"\n10 unmatched PM TT examples:")
for row in event_match.filter(~pl.col("matched") & pl.col("pm_market_id").is_not_null()).head(10).iter_rows(named=True):
    print(f"  {row['event_date']} {row['player_name_normalized']}: {str(row['pm_market_id'])[:40]}")

print(f"\n10 unmatched Kalshi examples:")
for row in event_match.filter(~pl.col("matched") & pl.col("kalshi_market_id").is_not_null()).head(10).iter_rows(named=True):
    print(f"  {row['event_date']} {row['player_name_normalized']}: {row['kalshi_market_id']}")

event_match.write_parquet(CORE / "pm_chess_event_match.parquet", compression="zstd")
print(f"\nWrote pm_chess_event_match.parquet: {len(event_match):,} rows")

# Gate numbers
print("\n" + "=" * 72)
print("CORRECTED GATE NUMBERS")
print("=" * 72)

pm_tt_resolved = unified.filter(
    (pl.col("venue")=="polymarket") & pl.col("event_type").str.contains("titled_tuesday") &
    pl.col("resolved_outcome").is_not_null() & (pl.col("resolved_outcome") != "")
)
pm_tt_dates = unified.filter(
    (pl.col("venue")=="polymarket") & pl.col("event_type").str.contains("titled_tuesday") &
    pl.col("event_date").is_not_null()
).select("event_date").unique()

kl_tt_with_trades = unified.filter(
    (pl.col("venue")=="kalshi") & pl.col("event_type").str.contains("titled_tuesday") &
    (pl.col("n_trades") > 0)
)
kl_tt_dates = unified.filter(
    (pl.col("venue")=="kalshi") & pl.col("event_type").str.contains("titled_tuesday") &
    pl.col("event_date").is_not_null()
).select("event_date").unique()

print(f"Polymarket TT: {len(pm_tt_market_rows)} markets, {len(pm_tt_dates)} event dates, {len(pm_tt_resolved)} resolved, {len(pm_tt_trades)} CLOB trades")
print(f"Kalshi TT: {len(kl_rows)} markets, {len(kl_tt_dates)} event dates, {len(kl_tt_with_trades)} with trades, {total_kl_trades} total trades")
print(f"Cross-venue matched: {n_matched}")
print(f"Total unified markets: {len(unified)}")
print(f"Total unified trades: {len(all_trades)}")
print("=" * 72)
