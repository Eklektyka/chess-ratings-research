"""
repair_results.py — Re-parse all cached HTML with fixed column matching,
then compute rp_computed for every row using the FIDE dp table.

Fixes: Tit. and Chg. column headers not matching parser.
Adds: rp_computed = rc + dp(W/N) using FIDE expected-score lookup.

Usage: python -u -I chess_data/scripts/repair_results.py
"""
import gc
import gzip
import hashlib
import math
import re
import sys
import time
from pathlib import Path

from bs4 import BeautifulSoup
import polars as pl

CHESS_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = CHESS_DIR / "raw" / "fide" / "reports_cache"
RESULTS_DIR = CHESS_DIR / "raw" / "fide" / "results_partitions"
CORE_DIR = CHESS_DIR / "core"
OUT_RESULTS = CORE_DIR / "fide_tournament_results.parquet"
OUT_COVERAGE = CORE_DIR / "fide_report_coverage.parquet"
SALT = (CHESS_DIR / ".salt").read_text().strip()

# ---------------------------------------------------------------------------
# FIDE dp (expected score -> rating difference) table
# From FIDE Handbook B02: https://handbook.fide.com/chapter/B022017
# Maps expected score percentage to rating difference dp
# ---------------------------------------------------------------------------
# p -> dp: for p = W/N (score percentage), dp = rating difference
FIDE_DP_TABLE = [
    (1.00, 800), (0.99, 677), (0.98, 589), (0.97, 538), (0.96, 501),
    (0.95, 470), (0.94, 444), (0.93, 422), (0.92, 401), (0.91, 383),
    (0.90, 366), (0.89, 351), (0.88, 336), (0.87, 322), (0.86, 309),
    (0.85, 296), (0.84, 284), (0.83, 273), (0.82, 262), (0.81, 251),
    (0.80, 240), (0.79, 230), (0.78, 220), (0.77, 211), (0.76, 202),
    (0.75, 193), (0.74, 184), (0.73, 175), (0.72, 166), (0.71, 158),
    (0.70, 149), (0.69, 141), (0.68, 133), (0.67, 125), (0.66, 117),
    (0.65, 110), (0.64, 102), (0.63, 95),  (0.62, 87),  (0.61, 80),
    (0.60, 72),  (0.59, 65),  (0.58, 57),  (0.57, 50),  (0.56, 43),
    (0.55, 36),  (0.54, 29),  (0.53, 21),  (0.52, 14),  (0.51, 7),
    (0.50, 0),
    (0.49, -7),  (0.48, -14), (0.47, -21), (0.46, -29), (0.45, -36),
    (0.44, -43), (0.43, -50), (0.42, -57), (0.41, -65), (0.40, -72),
    (0.39, -80), (0.38, -87), (0.37, -95), (0.36, -102),(0.35, -110),
    (0.34, -117),(0.33, -125),(0.32, -133),(0.31, -141),(0.30, -149),
    (0.29, -158),(0.28, -166),(0.27, -175),(0.26, -184),(0.25, -193),
    (0.24, -202),(0.23, -211),(0.22, -220),(0.21, -230),(0.20, -240),
    (0.19, -251),(0.18, -262),(0.17, -273),(0.16, -284),(0.15, -296),
    (0.14, -309),(0.13, -322),(0.12, -336),(0.11, -351),(0.10, -366),
    (0.09, -383),(0.08, -401),(0.07, -422),(0.06, -444),(0.05, -470),
    (0.04, -501),(0.03, -538),(0.02, -589),(0.01, -677),(0.00, -800),
]

def dp_lookup(p: float) -> float:
    """Given score percentage p = W/N, return dp (rating difference)."""
    if p >= 1.0:
        return 800
    if p <= 0.0:
        return -800
    # Find the two bracketing entries and interpolate
    for i in range(len(FIDE_DP_TABLE) - 1):
        p_hi, dp_hi = FIDE_DP_TABLE[i]
        p_lo, dp_lo = FIDE_DP_TABLE[i + 1]
        if p_lo <= p <= p_hi:
            # Linear interpolation
            frac = (p - p_lo) / (p_hi - p_lo) if p_hi != p_lo else 0.5
            return dp_lo + frac * (dp_hi - dp_lo)
    return 0


def _hash_id(fide_id) -> str:
    return hashlib.sha256((str(fide_id) + SALT).encode()).hexdigest()


# Fixed column name tuples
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


def parse_report(html, tid):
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
        col_names = [c.get_text(strip=True) for c in thead.find_all(["th","td"])]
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
            cells = row.find_all(["td","th"])
            if not cells or all(c.name == "th" for c in cells): continue
            def _cell(idx):
                if idx is None or idx >= len(cells): return ""
                return cells[idx].get_text(strip=True)
            raw_id = _cell(id_col) if id_col is not None else ""
            if not raw_id or not re.match(r"\d+", raw_id): continue
            def _flt(s):
                try: return float(s.strip().replace(",","."))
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
                "chg": _flt(_cell(chg_col)) if chg_col is not None else None,
                "event_name": header["event_name"],
                "federation": header["federation"],
                "period": header["period"],
                "arbiter": header["arbiter"],
                "organiser": header["organiser"],
            })
        if player_rows: break

    del soup
    return player_rows


def main():
    t0 = time.time()
    print("repair_results.py -- Re-parse cached HTML with fixed Tit./Chg. matching")

    # Get list of tournament IDs from coverage
    cov = pl.read_parquet(OUT_COVERAGE)
    ok_tids = cov.filter(pl.col("status") == "ok")["tournament_id"].to_list()
    print(f"Tournaments to re-parse: {len(ok_tids):,}")

    all_rows = []
    parsed = 0
    failed = 0

    for tid in ok_tids:
        html = None
        for gz in (True, False):
            p = CACHE_DIR / (f"{tid}.html.gz" if gz else f"{tid}.html")
            if p.exists():
                try:
                    if gz:
                        html = gzip.open(p, "rt", encoding="utf-8", errors="replace").read()
                    else:
                        html = p.read_text(encoding="utf-8", errors="replace")
                except:
                    pass
                break

        if html is None:
            failed += 1
            continue

        rows = parse_report(html, tid)
        all_rows.extend(rows)
        parsed += 1
        del html

        if parsed % 2000 == 0:
            print(f"  Parsed {parsed:,}/{len(ok_tids):,} | {len(all_rows):,} rows")
            gc.collect()

    print(f"  Parsed: {parsed:,}, failed: {failed:,}, total rows: {len(all_rows):,}")

    # Build dataframe
    RES_SCHEMA = {
        "tournament_id": pl.Utf8, "player_id_hashed": pl.Utf8,
        "fed": pl.Utf8, "title": pl.Utf8,
        "rc": pl.Float64, "rp": pl.Float64, "w": pl.Float64,
        "n": pl.Int32, "chg": pl.Float64,
        "event_name": pl.Utf8, "federation": pl.Utf8, "period": pl.Utf8,
        "arbiter": pl.Utf8, "organiser": pl.Utf8,
    }

    df = pl.DataFrame(all_rows, schema=RES_SCHEMA)
    del all_rows
    gc.collect()

    print(f"\nBefore rp_computed:")
    print(f"  rp non-null: {df['rp'].drop_nulls().len():,} / {len(df):,}")
    print(f"  chg non-null: {df['chg'].drop_nulls().len():,} / {len(df):,}")
    print(f"  title non-empty: {df.filter(pl.col('title') != '').height:,} / {len(df):,}")

    # Compute rp_computed = rc + dp(W/N) for every row with n > 0 and rc > 0
    print("\nComputing rp_computed using FIDE dp table...")
    rp_computed = []
    for row in df.select(["rc", "w", "n"]).iter_rows():
        rc, w, n = row
        if rc and rc > 0 and n and n > 0 and w is not None:
            p = w / n
            dp = dp_lookup(p)
            rp_computed.append(rc + dp)
        else:
            rp_computed.append(None)

    df = df.with_columns(pl.Series("rp_computed", rp_computed, dtype=pl.Float64))

    # Use rp_computed where rp is null
    df = df.with_columns(
        pl.when(pl.col("rp").is_not_null())
        .then(pl.col("rp"))
        .otherwise(pl.col("rp_computed"))
        .alias("rp")
    )

    print(f"\nAfter rp_computed:")
    print(f"  rp non-null: {df['rp'].drop_nulls().len():,} / {len(df):,}")

    # Write
    df.write_parquet(OUT_RESULTS, compression="zstd")
    print(f"\nWritten to {OUT_RESULTS} ({OUT_RESULTS.stat().st_size / 1e6:.1f} MB)")

    elapsed = time.time() - t0
    print(f"Done in {elapsed:.0f}s")


if __name__ == "__main__":
    main()
