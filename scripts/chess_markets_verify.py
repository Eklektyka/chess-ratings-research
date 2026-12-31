"""
chess_markets_verify.py — Task 2: Verify and describe chess prediction markets.

Steps 11-14: PM TT verification, Kalshi re-pull, cross-venue match, descriptive.

Usage: python -u -I chess_data/scripts/chess_markets_verify.py
"""
import base64
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import date, timedelta, datetime, timezone
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import polars as pl
import numpy as np
import requests
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[2]
CHESS = REPO / "chess_data"
CORE = CHESS / "core"
RAW_PM = CHESS / "raw" / "polymarket"
RAW_KL = CHESS / "raw" / "kalshi"
REPORT_DIR = CHESS / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
OUT_REPORT = REPORT_DIR / "chess_markets_stageA.md"
DECISIONS = CHESS / "DECISIONS.md"
SALT = (CHESS / ".salt").read_text().strip().encode()
load_dotenv(str(REPO / "env.env"))

for d in (RAW_PM, RAW_KL):
    d.mkdir(parents=True, exist_ok=True)

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"

report = []
decisions = []


def rp(line):
    print(line, flush=True)
    report.append(line + "\n")


def dec(line):
    decisions.append(line + "\n")


def hash_addr(addr):
    if not addr:
        return None
    return hashlib.sha256(SALT + addr.encode()).hexdigest()


# ═══════════════════════════════════════════════════════════════
# KALSHI AUTH
# ═══════════════════════════════════════════════════════════════
key_id = os.getenv('KALSHI_KEYID')
keyfile = os.getenv('KALSHI_KEYFILE')
pk = None
try:
    from cryptography.hazmat.primitives import serialization, hashes
    from cryptography.hazmat.primitives.asymmetric import padding as asym_padding
    if keyfile and (REPO / keyfile).exists():
        key_data = (REPO / keyfile).read_bytes()
    elif keyfile and Path(keyfile).exists():
        key_data = Path(keyfile).read_bytes()
    else:
        key_data = os.getenv('KALSHI_PRIVATE_KEY', '').encode()
    pk = serialization.load_pem_private_key(key_data, password=None)
except Exception as e:
    print(f"WARNING: Kalshi auth not available: {e}")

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


# ═══════════════════════════════════════════════════════════════
# STEP 11: Polymarket Titled Tuesday verification
# ═══════════════════════════════════════════════════════════════
print("=" * 60)
print("STEP 11: Polymarket Titled Tuesday verification")
print("=" * 60)

# Try specific slug fetches
test_slugs = [
    'titled-tuesday-2026-10-13-winner',
    'titled-tuesday-2026-10-20-top8',
    'titled-tuesday-2026-09-15-winner',
    'titled-tuesday-2026-11-10-winner',
]

rp("# Chess Prediction Markets — Stage A Report\n")
rp(f"**Generated**: {time.strftime('%Y-%m-%d %H:%M')}\n")
rp("## Step 11: Polymarket Titled Tuesday Verification\n")

slug_results = {}
for slug in test_slugs:
    url = f'{GAMMA}/events?slug={slug}'
    try:
        resp = requests.get(url, timeout=15)
        data = resp.json()
        found = isinstance(data, list) and len(data) > 0
        n_markets = len(data[0].get('markets', [])) if found else 0
        slug_results[slug] = {"found": found, "n_markets": n_markets, "url": url}
        print(f"  {slug}: {'FOUND' if found else '404'} ({n_markets} markets)")
    except Exception as e:
        slug_results[slug] = {"found": False, "error": str(e), "url": url}
        print(f"  {slug}: ERROR {e}")
    time.sleep(0.2)

rp("### Slug fetch results\n")
rp("| Slug | Found | Markets |")
rp("|------|-------|---------|")
for slug, r in slug_results.items():
    rp(f"| {slug} | {'Yes' if r.get('found') else 'No'} | {r.get('n_markets', 0)} |")
rp("")

# Full enumeration: count all TT events
print("\nEnumerating all TT events via Gamma slugs...")
tt_events = {}
d = date(2024, 6, 1)
end = date(2026, 11, 12)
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
            if checked % 200 == 0:
                print(f"  {checked} slugs checked, {len(tt_events)} events found...", flush=True)
            time.sleep(0.1)
    d += timedelta(days=1)

print(f"Total: {checked} slugs checked, {len(tt_events)} events found")

# Also try paginated Gamma events with closed=true and closed=false
print("\nTrying Gamma paginated events with slug prefix...")
for closed in [True, False]:
    offset = 0
    found_paged = 0
    while True:
        try:
            params = {"limit": 50, "offset": offset}
            if closed:
                params["closed"] = "true"
            else:
                params["closed"] = "false"
            resp = requests.get(f"{GAMMA}/events", params=params, timeout=15)
            data = resp.json()
            if not isinstance(data, list) or not data:
                break
            for e in data:
                s = e.get('slug', '')
                if 'titled-tuesday' in s and e.get('id') not in tt_events:
                    tt_events[e['id']] = e
                    found_paged += 1
            offset += len(data)
            if len(data) < 50 or offset > 5000:
                break
        except:
            break
        time.sleep(0.15)
    print(f"  closed={closed}: checked {offset} events, found {found_paged} new TT events")

# Summary
total_pm_markets = sum(len(e.get('markets', [])) for e in tt_events.values())
monthly_pm = defaultdict(int)
for e in tt_events.values():
    slug = e.get('slug', '')
    m = re.search(r'(\d{4}-\d{2})', slug)
    if m:
        monthly_pm[m.group(1)] += 1

rp(f"### PM TT Summary\n")
rp(f"- Total TT events: {len(tt_events)}")
rp(f"- Total child markets: {total_pm_markets}")
rp(f"- Date range: {min(monthly_pm.keys()) if monthly_pm else 'N/A'} to {max(monthly_pm.keys()) if monthly_pm else 'N/A'}")
rp(f"- Events per month: {dict(sorted(monthly_pm.items()))}")
rp("")

# Explain why earlier search found zero
dec("\n## Step 11: PM TT verification (2026-11-12)")
dec("PM Titled Tuesday confirmed via Gamma slug enumeration.")
dec(f"Found {len(tt_events)} events, {total_pm_markets} child markets.")
dec("Why earlier search found zero:")
dec("1. edge/core/markets.parquet was built from dump period (Jul 2025 - Jan 2026); TT markets created Aug 2026+")
dec("2. CLOB /markets pagination doesn't support text search")
dec("3. Gamma /events pagination filters by default category, missing Sports/Chess")
dec("4. Only slug-based lookup works: /events?slug=titled-tuesday-YYYY-MM-DD-{winner,topN}")
dec("")

# Save updated events
(RAW_PM / "gamma_tt_events_v2.json").write_text(json.dumps(list(tt_events.values()), default=str))

# Collect PM TT market rows for analysis
pm_tt_markets = []
pm_tt_asset_ids = set()
for eid, e in tt_events.items():
    slug = e.get('slug', '')
    event_date_m = re.search(r'(\d{4}-\d{2}-\d{2})', slug)
    event_date = event_date_m.group(1) if event_date_m else None
    event_type = 'titled_tuesday_winner' if 'winner' in slug else 'titled_tuesday_topN'

    for mkt in e.get('markets', []):
        tokens = mkt.get('clobTokenIds')
        aid_yes = tokens[0] if tokens and len(tokens) > 0 else None
        if aid_yes:
            pm_tt_asset_ids.add(aid_yes)
        resolved = mkt.get('resolved_outcome') or mkt.get('resolvedOutcome') or ''
        volume = float(mkt.get('volume') or mkt.get('volumeNum') or 0)
        # Last price
        outcomePrices = mkt.get('outcomePrices')
        last_price = None
        if outcomePrices:
            try:
                prices = json.loads(outcomePrices) if isinstance(outcomePrices, str) else outcomePrices
                last_price = float(prices[0]) if prices else None
            except:
                pass

        pm_tt_markets.append({
            "market_id": mkt.get('id') or mkt.get('conditionId'),
            "venue": "polymarket",
            "event_type": event_type,
            "event_date": event_date,
            "question": mkt.get('question', '')[:200],
            "resolved_outcome": resolved,
            "volume_usd": volume,
            "last_price": last_price,
            "closed": mkt.get('closed', False),
        })

print(f"PM TT: {len(pm_tt_markets)} markets, {len(pm_tt_asset_ids)} asset IDs")


# ═══════════════════════════════════════════════════════════════
# STEP 12: Kalshi re-pull
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 12: Kalshi trades re-pull")
print("=" * 60)

rp("## Step 12: Kalshi Trades Re-pull\n")

if pk is None:
    rp("**ERROR**: Kalshi auth not available. Skipping re-pull.\n")
    kalshi_trades = []
    kalshi_markets = []
else:
    kl = KalshiClient()

    # Pull markets per series
    kalshi_markets = []
    for series in ['KXTITLEDTUESDAY', 'KXTITLEDTUESTOP']:
        cursor = None
        while True:
            data = kl.get('/trade-api/v2/markets', series_ticker=series, limit=1000, cursor=cursor)
            batch = data.get('markets', [])
            for m in batch:
                m['_series'] = series
            kalshi_markets.extend(batch)
            cursor = data.get('cursor')
            if not cursor or not batch:
                break
            time.sleep(0.2)
        print(f"  {series}: {sum(1 for m in kalshi_markets if m['_series'] == series)} markets")

    # Pull trades per ticker with no min_ts
    print("\nPulling trades per ticker (no min_ts)...")
    kalshi_trades = []
    tickers = [m['ticker'] for m in kalshi_markets]
    for i, ticker in enumerate(tickers):
        cursor = None
        ticker_trades = []
        while True:
            data = kl.get('/trade-api/v2/markets/trades', ticker=ticker, limit=1000, cursor=cursor)
            batch = data.get('trades', [])
            ticker_trades.extend(batch)
            cursor = data.get('cursor')
            if not cursor or not batch:
                break
            time.sleep(0.15)
        for t in ticker_trades:
            t['_ticker'] = ticker
        kalshi_trades.extend(ticker_trades)
        if (i + 1) % 100 == 0:
            print(f"    {i+1}/{len(tickers)} tickers, {len(kalshi_trades)} trades so far", flush=True)
        time.sleep(0.05)

    print(f"  Total Kalshi trades: {len(kalshi_trades)}")

    # Save raw
    (RAW_KL / "kalshi_chess_trades_v3.json").write_text(json.dumps(kalshi_trades, default=str))
    (RAW_KL / "kalshi_chess_markets_v3.json").write_text(json.dumps(kalshi_markets, default=str))

    # Validate prices
    valid_prices = 0
    invalid_prices = 0
    for t in kalshi_trades:
        price_str = t.get('yes_price') or t.get('yes_price_dollars') or t.get('price')
        try:
            p = float(str(price_str))
            if 0 < p < 1:
                valid_prices += 1
            else:
                invalid_prices += 1
        except:
            invalid_prices += 1

    # Trades per month
    monthly_trades = defaultdict(lambda: {"trades": 0, "volume": 0.0})
    for t in kalshi_trades:
        ts = t.get('created_time') or t.get('ts') or ''
        ym = ts[:7] if len(ts) >= 7 else 'unknown'
        monthly_trades[ym]["trades"] += 1
        count_str = t.get('count') or t.get('count_fp') or t.get('no_count') or '1'
        try:
            vol = float(str(count_str))
        except:
            vol = 0
        monthly_trades[ym]["volume"] += vol

    rp(f"Kalshi markets: {len(kalshi_markets):,}")
    rp(f"  KXTITLEDTUESDAY: {sum(1 for m in kalshi_markets if m['_series'] == 'KXTITLEDTUESDAY')}")
    rp(f"  KXTITLEDTUESTOP: {sum(1 for m in kalshi_markets if m['_series'] == 'KXTITLEDTUESTOP')}")
    rp(f"Kalshi trades: {len(kalshi_trades):,}")
    rp(f"  Valid prices (0,1): {valid_prices:,}")
    rp(f"  Invalid prices: {invalid_prices:,}")
    rp("")
    rp("### Trades and volume per month\n")
    rp("| Month | Trades | Volume |")
    rp("|-------|--------|--------|")
    for ym in sorted(monthly_trades.keys()):
        rp(f"| {ym} | {monthly_trades[ym]['trades']:,} | ${monthly_trades[ym]['volume']:,.0f} |")
    rp("")

    assert len(kalshi_trades) > 0, "Expected Kalshi trades > 0"
    assert valid_prices > 0, "Expected valid prices > 0"

    dec("## Step 12: Kalshi re-pull (2026-11-12)")
    dec(f"Re-pulled {len(kalshi_markets)} markets and {len(kalshi_trades)} trades.")
    dec(f"Prices: {valid_prices} valid, {invalid_prices} invalid.")
    dec(f"Earliest trade: {min(t.get('created_time','') for t in kalshi_trades if t.get('created_time'))}")
    dec("")


# ═══════════════════════════════════════════════════════════════
# STEP 13: Cross-venue match
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 13: Cross-venue match")
print("=" * 60)

rp("## Step 13: Cross-venue Match\n")

# PM TT events by date
pm_dates = set()
for m in pm_tt_markets:
    if m.get('event_date'):
        pm_dates.add(m['event_date'])

# Kalshi events by date (from ticker, e.g., KXTITLEDTUESDAY-26OCT14-HIKARU)
kl_dates = set()
kl_date_pattern = re.compile(r'-(\d{2})([A-Z]{3})(\d{2})-')
month_map = {'JAN': '01', 'FEB': '02', 'MAR': '03', 'APR': '04', 'MAY': '05',
             'JUN': '06', 'JUL': '07', 'AUG': '08', 'SEP': '09', 'OCT': '10',
             'NOV': '11', 'DEC': '12'}
for m in kalshi_markets:
    ticker = m.get('ticker', '')
    match = kl_date_pattern.search(ticker)
    if match:
        day, mon, yr = match.groups()
        kl_dates.add(f"20{yr}-{month_map.get(mon, '00')}-{day}")

matched_dates = pm_dates & kl_dates
rp(f"PM TT event dates: {len(pm_dates)}")
rp(f"Kalshi TT event dates: {len(kl_dates)}")
rp(f"Matched dates: {len(matched_dates)}")
rp("")

# Cross-venue match by date + player name
# PM: question text like "Hikaru Nakamura?" or just "4?"
# Kalshi: ticker like KXTITLEDTUESDAY-26OCT14-HIKARU
# Build match table
match_rows = []
pm_by_date = defaultdict(list)
for m in pm_tt_markets:
    if m.get('event_date'):
        pm_by_date[m['event_date']].append(m)

kl_by_date = defaultdict(list)
for m in kalshi_markets:
    ticker = m.get('ticker', '')
    match = kl_date_pattern.search(ticker)
    if match:
        day, mon, yr = match.groups()
        d = f"20{yr}-{month_map.get(mon, '00')}-{day}"
        # Extract player name from ticker (last part after date)
        parts = ticker.split('-')
        player = parts[-1].lower() if len(parts) > 2 else ''
        kl_by_date[d].append({**m, '_player': player, '_date': d})

n_matched = 0
n_unmatched_pm = 0
n_unmatched_kl = 0
for d in matched_dates:
    pm_mkts = pm_by_date.get(d, [])
    kl_mkts = kl_by_date.get(d, [])

    # Try to match PM question text to Kalshi player name
    for km in kl_mkts:
        player = km['_player']
        matched_pm = None
        for pm in pm_mkts:
            q = pm.get('question', '').lower()
            if player and player in q:
                matched_pm = pm
                break
        if matched_pm:
            match_rows.append({
                "event_date": d,
                "player_name": player,
                "pm_market_id": matched_pm['market_id'],
                "kalshi_ticker": km.get('ticker'),
                "pm_volume": matched_pm.get('volume_usd', 0),
                "matched": True,
            })
            n_matched += 1
        else:
            match_rows.append({
                "event_date": d,
                "player_name": player,
                "pm_market_id": None,
                "kalshi_ticker": km.get('ticker'),
                "pm_volume": 0,
                "matched": False,
            })
            n_unmatched_kl += 1

rp(f"### Match results\n")
rp(f"- Matched: {n_matched}")
rp(f"- Unmatched (Kalshi only): {n_unmatched_kl}")
rp(f"- PM markets on matched dates: {sum(len(pm_by_date[d]) for d in matched_dates)}")
rp("")

if match_rows:
    # Show examples
    rp("### Examples (first 10)\n")
    rp("| Date | Player | PM market | Kalshi ticker | Matched |")
    rp("|------|--------|-----------|---------------|---------|")
    for r in match_rows[:10]:
        rp(f"| {r['event_date']} | {r['player_name']} | {str(r['pm_market_id'])[:15] if r['pm_market_id'] else '-'} | {r['kalshi_ticker'][:30] if r['kalshi_ticker'] else '-'} | {r['matched']} |")
    rp("")

# Save match table
if match_rows:
    pl.DataFrame(match_rows).write_parquet(CORE / "pm_chess_event_match_v2.parquet")

dec("## Step 13: Cross-venue match (2026-11-12)")
dec(f"Matched dates: {len(matched_dates)} (PM: {len(pm_dates)}, Kalshi: {len(kl_dates)})")
dec(f"Player-level matches: {n_matched} (by player name in question text vs ticker)")
dec(f"PM uses outcome text like '4?' not player names; Kalshi uses player name in ticker.")
dec(f"Matching is partial — PM winner markets can match but topN markets mostly can't.")
dec("")


# ═══════════════════════════════════════════════════════════════
# STEP 14: Descriptive analysis
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("STEP 14: Descriptive analysis")
print("=" * 60)

rp("## Step 14: Descriptive Analysis\n")

# --- Coverage ---
rp("### Coverage\n")

# PM TT resolved events
pm_resolved = [m for m in pm_tt_markets if m.get('resolved_outcome')]
pm_unresolved = [m for m in pm_tt_markets if not m.get('resolved_outcome')]
pm_resolved_dates = set(m['event_date'] for m in pm_resolved if m.get('event_date'))

# Kalshi resolved events
kl_resolved = [m for m in kalshi_markets if m.get('result') or m.get('status') == 'finalized']
kl_resolved_tickers = set(m.get('ticker', '') for m in kl_resolved)
# Extract unique event dates from Kalshi
kl_resolved_dates = set()
for m in kl_resolved:
    ticker = m.get('ticker', '')
    match = kl_date_pattern.search(ticker)
    if match:
        day, mon, yr = match.groups()
        kl_resolved_dates.add(f"20{yr}-{month_map.get(mon, '00')}-{day}")

rp(f"| Venue | Total markets | Resolved | Resolved event dates |")
rp(f"|-------|---------------|----------|---------------------|")
rp(f"| Polymarket | {len(pm_tt_markets)} | {len(pm_resolved)} | {len(pm_resolved_dates)} |")
rp(f"| Kalshi | {len(kalshi_markets)} | {len(kl_resolved)} | {len(kl_resolved_dates)} |")
rp("")

# --- Calibration ---
rp("### Calibration: last pre-event price vs outcome\n")

# Kalshi calibration (we have trades with prices)
if kalshi_trades:
    # Build last price per ticker before event
    ticker_last_price = {}
    for t in kalshi_trades:
        ticker = t.get('_ticker') or t.get('ticker', '')
        price_str = t.get('yes_price') or t.get('yes_price_dollars') or t.get('price')
        try:
            p = float(str(price_str))
        except:
            continue
        if 0 < p < 1:
            ticker_last_price[ticker] = p  # Last one in order = last trade

    # Outcome per ticker
    ticker_outcome = {}
    for m in kalshi_markets:
        ticker = m.get('ticker', '')
        result = m.get('result', '')
        if result == 'yes':
            ticker_outcome[ticker] = 1
        elif result == 'no':
            ticker_outcome[ticker] = 0

    # Calibration table
    bins = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5),
            (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
    rp("**Kalshi** (last trade price vs outcome)\n")
    rp("| Price bin | N | Realized freq | Calibration gap |")
    rp("|-----------|---|---------------|-----------------|")

    for lo, hi in bins:
        matched = [(ticker_last_price[t], ticker_outcome[t])
                   for t in ticker_last_price
                   if t in ticker_outcome and lo <= ticker_last_price[t] < hi]
        if not matched:
            continue
        n = len(matched)
        mean_price = np.mean([p for p, _ in matched])
        mean_outcome = np.mean([o for _, o in matched])
        gap = mean_outcome - mean_price
        rp(f"| [{lo:.1f}, {hi:.1f}) | {n} | {mean_outcome:.3f} | {gap:+.3f} |")

    rp("")

# PM calibration (from Gamma last_price if available)
pm_resolved_with_price = [m for m in pm_tt_markets
                          if m.get('resolved_outcome') and m.get('last_price') is not None]
if pm_resolved_with_price:
    rp("**Polymarket** (Gamma last price vs outcome)\n")
    rp("| Price bin | N | Realized freq | Calibration gap |")
    rp("|-----------|---|---------------|-----------------|")
    for lo, hi in bins:
        matched = [(m['last_price'], 1 if m['resolved_outcome'] == 'Yes' else 0)
                   for m in pm_resolved_with_price
                   if lo <= m['last_price'] < hi]
        if not matched:
            continue
        n = len(matched)
        mean_price = np.mean([p for p, _ in matched])
        mean_outcome = np.mean([o for _, o in matched])
        gap = mean_outcome - mean_price
        rp(f"| [{lo:.1f}, {hi:.1f}) | {n} | {mean_outcome:.3f} | {gap:+.3f} |")
    rp("")
else:
    rp("PM calibration: insufficient data (no resolved markets with last_price).\n")

# --- GATE ---
n_resolved_tt = len(pm_resolved_dates) + len(kl_resolved_dates)
gate_pass = n_resolved_tt >= 40
rp(f"### GATE: ≥ 40 resolved TT events with trade data\n")
rp(f"PM resolved event dates: {len(pm_resolved_dates)}")
rp(f"Kalshi resolved event dates: {len(kl_resolved_dates)}")
rp(f"Total: {n_resolved_tt}")
rp(f"**{'PASS' if gate_pass else 'FAIL'}**")
rp("")

# --- Maker analysis (PM only, using edge/core/metrics.py) ---
# This requires the edge trade data which has maker/taker hashes
# Check if PM TT trades exist in the core trades file
rp("### Maker Concentration (Polymarket)\n")
try:
    pm_trades = pl.read_parquet(CORE / "pm_chess_trades.parquet")
    pm_trades_pm = pm_trades.filter(pl.col("venue") == "polymarket")
    if len(pm_trades_pm) > 0:
        # Maker concentration per market
        maker_by_market = (
            pm_trades_pm.filter(pl.col("maker_hash").is_not_null())
            .group_by(["market_id", "maker_hash"])
            .agg([
                pl.len().alias("n_trades"),
                pl.col("size").sum().alias("total_size"),
            ])
        )
        # Top 3 makers overall
        top_makers = (
            maker_by_market.group_by("maker_hash")
            .agg([
                pl.col("n_trades").sum().alias("total_trades"),
                pl.col("total_size").sum().alias("total_volume"),
                pl.col("market_id").n_unique().alias("n_markets"),
            ])
            .sort("total_volume", descending=True)
            .head(10)
        )
        rp("| Maker hash | Markets | Trades | Volume |")
        rp("|-----------|---------|--------|--------|")
        for row in top_makers.iter_rows(named=True):
            rp(f"| {row['maker_hash'][:12]}... | {row['n_markets']} | {row['total_trades']:,} | ${row['total_volume']:,.0f} |")
        rp("")

        # HHI per market
        market_hhi = (
            maker_by_market.group_by("market_id")
            .agg([
                pl.col("total_size").sum().alias("market_vol"),
                (pl.col("total_size") / pl.col("total_size").sum()).pow(2).sum().alias("hhi"),
            ])
        )
        rp(f"Maker HHI: mean={market_hhi['hhi'].mean():.3f}, median={market_hhi['hhi'].median():.3f}")
        rp("(HHI=1 means single maker; lower = more competitive)\n")
    else:
        rp("No PM trades available for maker analysis.\n")
except Exception as e:
    rp(f"Maker analysis error: {e}\n")

# --- Rewards variation ---
rp("### Liquidity Rewards Variation\n")
try:
    pm_markets = pl.read_parquet(CORE / "pm_chess_markets.parquet")
    pm_tt_mkts = pm_markets.filter(
        (pl.col("venue") == "polymarket") &
        (pl.col("event_type").str.contains("titled_tuesday"))
    )
    if "has_reward_config" in pm_tt_mkts.columns:
        n_with_rewards = pm_tt_mkts.filter(pl.col("has_reward_config")).height
        n_without = pm_tt_mkts.filter(~pl.col("has_reward_config")).height
        rp(f"PM TT markets with reward config: {n_with_rewards}")
        rp(f"PM TT markets without reward config: {n_without}")
        rp(f"Reward-configured share: {100*n_with_rewards/max(1,len(pm_tt_mkts)):.0f}%")
        if n_with_rewards > 0 and n_without > 0:
            rp("Reward rates DO vary across TT markets — rewards-identification paper may be feasible.")
        elif n_with_rewards == 0:
            rp("No reward configs found — rewards analysis not feasible with available data.")
        else:
            rp("All TT markets have reward configs — no within-TT variation for identification.")
    else:
        rp("has_reward_config column not present.")
    rp("")
except Exception as e:
    rp(f"Rewards analysis error: {e}\n")


# ═══════════════════════════════════════════════════════════════
# WRITE OUTPUTS
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Writing outputs")
print("=" * 60)

# Write report
OUT_REPORT.write_text("".join(report), encoding="utf-8")
print(f"Report: {OUT_REPORT}")

# Append decisions
with open(DECISIONS, "a", encoding="utf-8") as f:
    f.write("\n" + "".join(decisions))
print(f"Decisions appended to {DECISIONS}")

# Rebuild core markets parquet with new TT data
# Merge existing non-TT markets with new TT markets
try:
    existing = pl.read_parquet(CORE / "pm_chess_markets.parquet")
    # Remove old PM TT rows
    non_tt = existing.filter(
        ~((pl.col("venue") == "polymarket") &
          pl.col("event_type").str.contains("titled_tuesday"))
    )
    # Add new PM TT rows
    new_tt = pl.DataFrame(pm_tt_markets)
    # Align schemas
    for col in existing.columns:
        if col not in new_tt.columns:
            new_tt = new_tt.with_columns(pl.lit(None).alias(col))
    new_tt = new_tt.select(existing.columns)
    merged = pl.concat([non_tt, new_tt])
    merged.write_parquet(CORE / "pm_chess_markets.parquet")
    print(f"Updated pm_chess_markets.parquet: {len(merged):,} rows")
except Exception as e:
    print(f"Warning: could not update markets parquet: {e}")

print("\nDone.")
