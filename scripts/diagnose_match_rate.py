"""
diagnose_match_rate.py — Step 1: Decompose unmatched result players.

For 200 sampled unmatched players, find their raw FIDE ID from cached HTML,
then classify: (a) ID format mismatch, (b) rapid/blitz only, (c) pre-2012 only,
(d) never rated, (e) other.

Usage: python -u -I chess_data/scripts/diagnose_match_rate.py
"""
import gc
import gzip
import hashlib
import io
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import polars as pl
from bs4 import BeautifulSoup

CHESS = Path(__file__).resolve().parents[1]
CORE = CHESS / "core"
CACHE = CHESS / "raw" / "fide" / "reports_cache"
ZIP_DIR = CHESS / "raw" / "fide" / "fide_cache"
SALT = (CHESS / ".salt").read_text().strip()

def _hash(fide_id):
    return hashlib.sha256((str(fide_id) + SALT).encode()).hexdigest()


def main():
    t0 = time.time()
    print("=" * 60)
    print("STEP 1: Match rate decomposition")
    print("=" * 60)

    # 1. Build set of ALL Layer A player hashes (all types: std, rpd, blz)
    print("\nCollecting all Layer A player hashes...")
    all_layer_a = set()
    for p in (CORE / "fide_player_month").rglob("*.parquet"):
        df = pl.read_parquet(p, columns=["player_hash"])
        all_layer_a.update(df["player_hash"].unique().to_list())
    print(f"  Layer A unique players (all types): {len(all_layer_a):,}")

    # 1b. Also build per-type sets
    std_players = set()
    rpd_players = set()
    blz_players = set()
    for p in (CORE / "fide_player_month").rglob("*.parquet"):
        parts = str(p)
        df = pl.read_parquet(p, columns=["player_hash"])
        phs = set(df["player_hash"].unique().to_list())
        if "type=std" in parts:
            std_players.update(phs)
        elif "type=rpd" in parts:
            rpd_players.update(phs)
        elif "type=blz" in parts:
            blz_players.update(phs)
    print(f"  std: {len(std_players):,}, rpd: {len(rpd_players):,}, blz: {len(blz_players):,}")

    # 2. Get all unique result player hashes
    print("\nCollecting result player hashes...")
    res = pl.read_parquet(
        CORE / "fide_tournament_results.parquet",
        columns=["player_id_hashed", "tournament_id", "rc", "n", "fed"]
    )
    # Keep one row per player (with their first tournament)
    players = res.unique(subset=["player_id_hashed"], keep="first")
    res_set = set(players["player_id_hashed"].to_list())
    unmatched = res_set - all_layer_a
    matched = res_set & all_layer_a
    print(f"  Result players: {len(res_set):,}")
    print(f"  Matched to Layer A: {len(matched):,} ({100*len(matched)/len(res_set):.1f}%)")
    print(f"  Unmatched: {len(unmatched):,}")

    # 3. Sample 200 unmatched and find their raw FIDE IDs from cached HTML
    print(f"\nSampling 200 unmatched players, looking up raw FIDE IDs from HTML cache...")
    sample_hashes = random.sample(list(unmatched), min(200, len(unmatched)))

    # Get tournament_ids for sample players
    sample_rows = players.filter(pl.col("player_id_hashed").is_in(sample_hashes))
    hash_to_tid = dict(zip(
        sample_rows["player_id_hashed"].to_list(),
        sample_rows["tournament_id"].to_list()
    ))

    # For each sampled player, read the cached HTML and extract raw FIDE IDs
    # Build a map: hash -> raw_fide_id
    found_raw_ids = {}  # player_hash -> raw_fide_id (string)
    tids_needed = set(hash_to_tid.values())
    checked_tids = 0

    for tid in tids_needed:
        # Load cached HTML
        html = None
        for gz in (True, False):
            p = CACHE / (f"{tid}.html.gz" if gz else f"{tid}.html")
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
            continue

        # Parse and extract ID column values
        soup = BeautifulSoup(html, "html.parser")
        _ID_COLS = ("id", "ID", "FIDEID", "FideID")
        for table in soup.find_all("table"):
            thead = table.find("thead") or table.find("tr")
            if not thead:
                continue
            col_names = [c.get_text(strip=True) for c in thead.find_all(["th", "td"])]
            id_col = None
            for i, h in enumerate(col_names):
                if h.strip() in _ID_COLS:
                    id_col = i
                    break
            if id_col is None:
                continue

            tbody = table.find("tbody") or table
            for row in tbody.find_all("tr"):
                cells = row.find_all(["td", "th"])
                if not cells or id_col >= len(cells):
                    continue
                raw_id = cells[id_col].get_text(strip=True)
                if not raw_id or not re.match(r"\d+", raw_id):
                    continue
                h = _hash(raw_id)
                if h in sample_hashes and h not in found_raw_ids:
                    found_raw_ids[h] = raw_id
            break
        del soup

        checked_tids += 1
        if checked_tids % 50 == 0:
            print(f"  Checked {checked_tids}/{len(tids_needed)} tournaments, found {len(found_raw_ids)} raw IDs")

    print(f"  Found raw FIDE IDs for {len(found_raw_ids)} / {len(sample_hashes)} sampled players")

    # 4. Classify each unmatched player
    print("\nClassifying unmatched players...")

    # Build set of all raw FIDE IDs in Layer A source ZIPs
    # Quick check: try hashing the raw_id as int (strip leading zeros)
    # and see if THAT matches Layer A
    classifications = Counter()

    for player_hash, raw_id in found_raw_ids.items():
        # (a) Check ID format: does int(raw_id) hash differently?
        try:
            int_id = str(int(raw_id))  # strip leading zeros
        except:
            int_id = raw_id

        if int_id != raw_id:
            h_int = _hash(int_id)
            if h_int in all_layer_a:
                classifications["(a) ID format mismatch (leading zeros)"] += 1
                continue

        # (b) Check if in rpd/blz but not std
        if player_hash in rpd_players or player_hash in blz_players:
            # This shouldn't happen since we already checked all_layer_a
            classifications["(b) rapid/blitz only (unexpected)"] += 1
            continue

        # We need to check if the raw FIDE ID exists in any Layer A ZIP
        # For efficiency, hash it the same way and check
        h_check = _hash(raw_id)
        if h_check in all_layer_a:
            # This means the hash matched but player_hash != h_check
            # which means the crawler hashed something different
            classifications["(a) ID format mismatch (hash differs)"] += 1
            continue

        # Not in Layer A at all. Why?
        # Check if FIDE ID is very low (old player) or very high (new player)
        try:
            fide_num = int(raw_id)
        except:
            fide_num = 0

        # FIDE IDs are roughly sequential. IDs > 40000000 are newer registrations
        # IDs < 1000000 are older
        if fide_num > 0:
            # Check: is this a very new ID that might not have a published rating yet?
            # We'd need the rating from the report page, but rc is avg opponent, not own rating
            # We can check tournament date vs layer A start
            tid = hash_to_tid.get(player_hash, "")
            # Just classify by what we know
            classifications[f"(c/d/e) not in any 2012+ list (FIDE ID={fide_num})"] += 1
        else:
            classifications["(e) other (non-numeric ID?)"] += 1

    print(f"\n=== Classification of {len(found_raw_ids)} sampled unmatched players ===")
    for cat, count in classifications.most_common():
        print(f"  {cat}: {count} ({100*count/len(found_raw_ids):.1f}%)")

    # 5. Deeper investigation: for the "not in any list" group,
    # check a few raw IDs directly against the ZIPs
    print("\n--- Direct ZIP lookup for 20 'not in list' players ---")
    not_in_list_ids = [rid for ph, rid in found_raw_ids.items()
                       if _hash(rid) not in all_layer_a][:20]

    if not_in_list_ids and ZIP_DIR.exists():
        # Read one recent ZIP and check if these IDs appear
        zips = sorted(ZIP_DIR.glob("*standard*.zip"))[-1:]
        for zp in zips:
            print(f"\nChecking {zp.name}...")
            try:
                with zipfile.ZipFile(zp) as zf:
                    for name in zf.namelist():
                        with zf.open(name) as f:
                            lines = f.read().decode("utf-8", errors="replace").splitlines()
                            # Extract IDs from first 8 chars
                            zip_ids = set()
                            for line in lines[1:]:
                                fid = line[:14].strip()
                                if fid.isdigit():
                                    zip_ids.add(fid)
                            found_in_zip = 0
                            not_found_in_zip = []
                            for rid in not_in_list_ids:
                                if rid in zip_ids:
                                    found_in_zip += 1
                                else:
                                    # Try without leading zeros
                                    rid_int = str(int(rid)) if rid.isdigit() else rid
                                    if rid_int in zip_ids:
                                        found_in_zip += 1
                                        print(f"  ID {rid} found as {rid_int} (leading zero issue)")
                                    else:
                                        not_found_in_zip.append(rid)
                            print(f"  Found in ZIP: {found_in_zip}/20")
                            print(f"  Not found: {len(not_found_in_zip)}")
                            if not_found_in_zip[:5]:
                                print(f"  Example not-found IDs: {not_found_in_zip[:5]}")
            except Exception as e:
                print(f"  Error: {e}")

    # Also check a rapid ZIP
    rpd_zips = sorted(ZIP_DIR.glob("*rapid*.zip"))[-1:]
    for zp in rpd_zips:
        print(f"\nChecking {zp.name}...")
        try:
            with zipfile.ZipFile(zp) as zf:
                for name in zf.namelist():
                    with zf.open(name) as f:
                        lines = f.read().decode("utf-8", errors="replace").splitlines()
                        zip_ids = set()
                        for line in lines[1:]:
                            fid = line[:14].strip()
                            if fid.isdigit():
                                zip_ids.add(fid)
                        found_in_rpd = sum(1 for rid in not_in_list_ids if rid in zip_ids)
                        print(f"  Found in rapid ZIP: {found_in_rpd}/20")
        except Exception as e:
            print(f"  Error: {e}")

    # 6. Overall decomposition of ALL unmatched (not just sample)
    print("\n=== Full unmatched decomposition (by Layer A type) ===")
    only_std = std_players - rpd_players - blz_players
    only_rpd = rpd_players - std_players - blz_players
    only_blz = blz_players - std_players - rpd_players
    multi = (std_players | rpd_players | blz_players) - only_std - only_rpd - only_blz

    matched_std = unmatched & std_players
    matched_rpd = unmatched & rpd_players
    matched_blz = unmatched & blz_players
    matched_any = unmatched & all_layer_a  # should be 0 by definition

    print(f"  Unmatched total: {len(unmatched):,}")
    print(f"  In std only (shouldn't happen): {len(matched_std):,}")
    print(f"  In rpd only: {len(matched_rpd):,}")
    print(f"  In blz only: {len(matched_blz):,}")
    print(f"  In any Layer A: {len(matched_any):,} (should be 0)")
    print(f"  NOT in any Layer A type: {len(unmatched) - len(matched_any):,}")

    # 7. Tournament date distribution for unmatched
    print("\n=== Unmatched players by tournament period ===")
    tourns = pl.read_parquet(CORE / "fide_tournaments.parquet", columns=["tournament_id", "rating_date"])
    tourn_dates = dict(zip(tourns["tournament_id"].to_list(), tourns["rating_date"].to_list()))

    # Get tournament dates for unmatched players
    unmatched_tids = res.filter(pl.col("player_id_hashed").is_in(list(unmatched)))
    unmatched_with_date = unmatched_tids.with_columns(
        pl.col("tournament_id").map_elements(
            lambda t: (tourn_dates.get(t, "") or "")[:4],
            return_dtype=pl.Utf8
        ).alias("year")
    )
    year_counts = unmatched_with_date.filter(pl.col("year") != "").group_by("year").agg(
        pl.col("player_id_hashed").n_unique().alias("n_players")
    ).sort("year")

    print("| Year | Unmatched players |")
    print("|------|-------------------|")
    for row in year_counts.iter_rows(named=True):
        print(f"| {row['year']} | {row['n_players']:,} |")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s")


if __name__ == "__main__":
    main()
