"""
layer_a_complete.py — Partitioned Layer A: parse + merge + validate + deltas.

OOM-safe design (6 GB ceiling):
  Phase 1: Parse remaining ZIPs → one parquet per ZIP in parse_batches/
  Phase 2: For each (list_date, type), collect rows from batch + per-ZIP
            parquets, dedup, write to core/fide_player_month/list_date=.../type=.../part.parquet
  Phase 3: Validation (lazy scan of partitioned dataset)
  Phase 4: Deltas in year chunks → core/fide_player_month_deltas/year=.../part.parquet

Run: python -I chess_data/scripts/layer_a_complete.py
"""
import gc
import hashlib
import logging
import re
import sys
import zipfile
from datetime import date
from pathlib import Path

try:
    import polars as pl
except ImportError:
    sys.exit("polars required: pip install polars")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            Path(__file__).resolve().parents[1] / "layer_a.log",
            mode="a", encoding="utf-8",
        ),
    ],
)
log = logging.getLogger("layer_a")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CHESS_DIR   = Path(__file__).resolve().parents[1]
CACHE_DIR   = CHESS_DIR / "raw" / "fide" / "fide_cache"
CORE_DIR    = CHESS_DIR / "core"
BATCH_DIR   = CHESS_DIR / "raw" / "fide" / "parse_batches"
SALT_FILE   = CHESS_DIR / ".salt"
PART_DIR    = CORE_DIR / "fide_player_month"
DELTA_DIR   = CORE_DIR / "fide_player_month_deltas"
README_OUT  = CORE_DIR / "fide_player_month_README.md"

BATCH_DIR.mkdir(parents=True, exist_ok=True)
PART_DIR.mkdir(parents=True, exist_ok=True)
DELTA_DIR.mkdir(parents=True, exist_ok=True)

SALT = SALT_FILE.read_text().strip()
TYPE_MAP = {"standard": "std", "rapid": "rpd", "blitz": "blz"}

SCHEMA = {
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


def _hash(fide_id: str) -> str:
    return hashlib.sha256((str(fide_id) + SALT).encode()).hexdigest()


def _extract_field(line: str, start: int, end: int | None) -> str:
    if end is None:
        return line[start:].strip()
    return line[start:end].strip()


def _detect_columns(header_line: str) -> dict[str, tuple[int, int]]:
    tokens = []
    for m in re.finditer(r"\S+", header_line):
        tokens.append((m.group(), m.start()))
    merged = []
    i = 0
    while i < len(tokens):
        name, start = tokens[i]
        if name == "ID" and i + 1 < len(tokens) and tokens[i+1][0] == "Number":
            merged.append(("ID Number", start))
            i += 2
        else:
            merged.append((name, start))
            i += 1
    cols = {}
    for idx, (name, start) in enumerate(merged):
        end = merged[idx + 1][1] if idx + 1 < len(merged) else None
        cols[name] = (start, end)
    return cols


def _find_rating_col(cols: dict) -> str | None:
    KNOWN_FIXED = {
        "ID Number", "Name", "Fed", "Sex", "Tit", "WTit", "OTit",
        "FOA", "Gms", "K", "B-day", "Flag", "SNo",
    }
    for col_name in cols:
        if col_name not in KNOWN_FIXED and re.match(r"[A-Za-z]{3}\d{2}$", col_name):
            return col_name
    for col_name in cols:
        if col_name not in KNOWN_FIXED and col_name.lower() in ("rating", "rtg", "srtng"):
            return col_name
    for col_name in cols:
        if col_name not in KNOWN_FIXED and col_name not in ("Name",):
            return col_name
    return None


def parse_zip(zip_path: Path, list_date: str, rating_type: str) -> list[dict]:
    rows = []
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            txt_names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
            if not txt_names:
                return rows
            raw_bytes = zf.read(txt_names[0])
    except (zipfile.BadZipFile, Exception) as exc:
        log.warning(f"  Bad ZIP {zip_path.name}: {exc}")
        return rows

    try:
        text = raw_bytes.decode("utf-8", errors="replace")
    except Exception:
        text = raw_bytes.decode("latin-1", errors="replace")

    lines = text.splitlines()
    del text, raw_bytes

    if not lines:
        return rows

    header_line = ""
    data_start = 0
    for idx, line in enumerate(lines):
        if line.strip():
            header_line = line
            data_start = idx + 1
            break

    if not header_line:
        return rows

    try:
        cols = _detect_columns(header_line)
    except Exception:
        return rows

    rating_col = _find_rating_col(cols)
    if rating_col is None:
        log.warning(f"  No rating col in {zip_path.name}: {list(cols.keys())}")
        return rows

    id_range   = cols.get("ID Number", (0, 14))
    fed_range  = cols.get("Fed", (None, None))
    sex_range  = cols.get("Sex", (None, None))
    tit_range  = cols.get("Tit", (None, None))
    wtit_range = cols.get("WTit", (None, None))
    otit_range = cols.get("OTit", (None, None))
    rat_range  = cols.get(rating_col, (None, None))
    gms_range  = cols.get("Gms", (None, None))
    k_range    = cols.get("K", (None, None))
    bday_range = cols.get("B-day", (None, None))
    flag_range = cols.get("Flag", (None, None))

    for line in lines[data_start:]:
        if not line.strip():
            continue
        if len(line) < (id_range[1] if id_range[1] else 5):
            continue

        fide_id = _extract_field(line, id_range[0], id_range[1])
        if not fide_id or not fide_id.isdigit():
            continue

        if rat_range[0] is None:
            continue
        rating_str = _extract_field(line, rat_range[0], rat_range[1])
        try:
            rating = int(rating_str)
        except (ValueError, TypeError):
            continue
        if rating <= 0:
            continue

        games = 0
        if gms_range[0] is not None:
            try:
                games = int(_extract_field(line, gms_range[0], gms_range[1]))
            except (ValueError, TypeError):
                games = 0

        fed = ""
        if fed_range[0] is not None:
            fed = _extract_field(line, fed_range[0], fed_range[1]).upper()

        sex = ""
        if sex_range[0] is not None:
            sx = _extract_field(line, sex_range[0], sex_range[1]).upper()
            if sx in ("M", "F"):
                sex = sx

        title = ""
        if tit_range[0] is not None:
            title = _extract_field(line, tit_range[0], tit_range[1])

        wtitle = ""
        if wtit_range[0] is not None:
            wtitle = _extract_field(line, wtit_range[0], wtit_range[1])

        otitle = ""
        if otit_range[0] is not None:
            otitle = _extract_field(line, otit_range[0], otit_range[1])

        k_factor = 0
        if k_range[0] is not None:
            try:
                k_factor = int(_extract_field(line, k_range[0], k_range[1]))
            except (ValueError, TypeError):
                k_factor = 0

        birth_year = 0
        if bday_range[0] is not None:
            bday_str = _extract_field(line, bday_range[0], bday_range[1])
            try:
                birth_year = int(bday_str)
            except (ValueError, TypeError):
                birth_year = 0

        flag_str = ""
        if flag_range[0] is not None:
            flag_str = _extract_field(line, flag_range[0], flag_range[1]).lower()

        flags = []
        if flag_str and flag_str not in ("", "0"):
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

    del lines
    return rows


# ===================================================================
# PHASE 1: Parse remaining ZIPs into per-ZIP parquets
# ===================================================================
def phase1_parse(zips: list[Path]) -> int:
    log.info("=== PHASE 1: Parse remaining ZIPs ===")

    existing_per_zip = set(p.stem for p in BATCH_DIR.glob("zip_*.parquet"))
    old_batches = sorted(BATCH_DIR.glob("batch_*.parquet"))
    zips_covered = len(old_batches) * 25

    parsed = 0
    skipped = 0
    failed = []

    for i, zip_path in enumerate(zips):
        stem = zip_path.stem
        parts = stem.split("_", 1)
        if len(parts) != 2 or parts[1] not in TYPE_MAP:
            continue

        per_zip_name = f"zip_{stem}"

        # Already has per-ZIP parquet
        if per_zip_name in existing_per_zip:
            skipped += 1
            continue

        # Covered by legacy batch files
        if i < zips_covered:
            skipped += 1
            continue

        dt, typ_full = parts
        type_short = TYPE_MAP[typ_full]

        rows = parse_zip(zip_path, dt, type_short)
        if rows:
            df = pl.DataFrame(rows, schema=SCHEMA)
            df.write_parquet(BATCH_DIR / f"{per_zip_name}.parquet", compression="zstd")
            parsed += 1
            del df
        else:
            failed.append(zip_path.name)

        del rows
        gc.collect()

        if (parsed + 1) % 25 == 0:
            log.info(f"  Parsed {parsed} new | skipped {skipped} | at ZIP {i+1}/{len(zips)}")

    log.info(f"Phase 1 done: {parsed} new parquets, {skipped} skipped, {len(failed)} failed")
    if failed:
        for f in failed[:10]:
            log.warning(f"  No rows: {f}")
    return parsed


# ===================================================================
# PHASE 2: Partition merge — one file per (list_date, type)
# ===================================================================
def phase2_partition_merge():
    log.info("=== PHASE 2: Partition merge ===")

    # Build index: for each (list_date, type), which source parquets have data?
    all_parquets = sorted(BATCH_DIR.glob("batch_*.parquet")) + sorted(BATCH_DIR.glob("zip_*.parquet"))
    log.info(f"  {len(all_parquets)} source parquet files")

    # Scan each file to find which (list_date, type) combos it contains
    # We'll process one (list_date, type) at a time to stay under memory
    # First, get all unique (list_date, type) keys across all files
    log.info("  Scanning for unique (list_date, type) keys...")
    all_keys = set()
    for pf in all_parquets:
        try:
            keys = (
                pl.scan_parquet(pf)
                .select("list_date", "type")
                .unique()
                .collect()
            )
            for row in keys.iter_rows():
                all_keys.add(row)
            del keys
        except Exception as e:
            log.warning(f"  Error scanning {pf.name}: {e}")

    log.info(f"  Found {len(all_keys)} unique (list_date, type) partitions")

    # Sort keys for deterministic output
    sorted_keys = sorted(all_keys)

    total_rows = 0
    written = 0
    skipped = 0

    for list_date_str, type_str in sorted_keys:
        # Output path
        part_path = PART_DIR / f"list_date={list_date_str}" / f"type={type_str}"
        out_file = part_path / "part.parquet"

        if out_file.exists():
            # Already written — count rows and skip
            try:
                n = pl.scan_parquet(out_file).select(pl.len()).collect().item()
                total_rows += n
            except Exception:
                pass
            skipped += 1
            continue

        # Collect rows for this partition from all source files
        frames = []
        for pf in all_parquets:
            try:
                chunk = (
                    pl.scan_parquet(pf)
                    .filter(
                        (pl.col("list_date") == list_date_str) &
                        (pl.col("type") == type_str)
                    )
                    .collect()
                )
                if len(chunk) > 0:
                    frames.append(chunk)
                del chunk
            except Exception:
                pass

        if not frames:
            continue

        df = pl.concat(frames, how="vertical")
        del frames

        # Filter: rating in [1000, 3000], games >= 0
        df = df.filter(
            (pl.col("rating") >= 1000) & (pl.col("rating") <= 3000)
        ).with_columns(
            pl.when(pl.col("games") < 0).then(0).otherwise(pl.col("games")).alias("games")
        )

        # Dedup within this partition (keep row from most recent source file alphabetically)
        df = df.sort("source_file", descending=True).unique(
            subset=["player_hash", "list_date", "type"], keep="first"
        )

        # Write partition
        part_path.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out_file, compression="zstd")
        n = len(df)
        total_rows += n
        written += 1

        del df
        gc.collect()

        if written % 50 == 0:
            log.info(f"  Written {written} partitions | {total_rows:,} cumulative rows")

    log.info(f"Phase 2 done: {written} new partitions, {skipped} skipped, {total_rows:,} total rows")
    return total_rows


# ===================================================================
# PHASE 3: Validation
# ===================================================================
def phase3_validate() -> dict:
    log.info("=== PHASE 3: Validation ===")

    # Discover all partition parquets
    part_files = sorted(PART_DIR.rglob("part.parquet"))
    log.info(f"  {len(part_files)} partition files")

    total_rows = 0
    rows_per_year = {}
    rows_per_type = {}

    for pf in part_files:
        # Extract list_date and type from path
        # path like: .../list_date=2024-01/type=std/part.parquet
        parts = pf.parts
        ld_part = [p for p in parts if p.startswith("list_date=")]
        tp_part = [p for p in parts if p.startswith("type=")]
        if not ld_part or not tp_part:
            continue

        ld = ld_part[0].split("=", 1)[1]
        tp = tp_part[0].split("=", 1)[1]

        try:
            n = pl.scan_parquet(pf).select(pl.len()).collect().item()
        except Exception:
            continue

        total_rows += n

        year = ld[:4]
        rows_per_year[year] = rows_per_year.get(year, 0) + n
        rows_per_type[tp] = rows_per_type.get(tp, 0) + n

    log.info(f"  Total rows: {total_rows:,}")

    # Coverage gaps per type
    gap_report = {}
    for tp in ("std", "rpd", "blz"):
        tp_dirs = sorted(PART_DIR.glob(f"list_date=*/type={tp}/part.parquet"))
        dates = []
        for pf in tp_dirs:
            ld_part = [p for p in pf.parts if p.startswith("list_date=")]
            if ld_part:
                ld = ld_part[0].split("=", 1)[1]
                try:
                    d = date.fromisoformat(ld + "-01")
                    dates.append(d)
                except ValueError:
                    pass
        dates.sort()
        post2012 = [d for d in dates if d.year >= 2012]
        max_gap = 0
        gap_after = None
        if len(post2012) >= 2:
            for i in range(1, len(post2012)):
                gap = (post2012[i] - post2012[i-1]).days
                if gap > max_gap:
                    max_gap = gap
                    gap_after = post2012[i-1]
        status = "PASS" if max_gap <= 93 else "WARN"
        gap_report[tp] = (max_gap, gap_after, status, len(dates))
        log.info(f"  [{tp}] {len(dates)} lists, max post-2012 gap: {max_gap}d after {gap_after} — {status}")

    # Write README
    readme_lines = [
        "# FIDE Player-Month Dataset\n",
        f"Total rows: {total_rows:,}\n",
        f"Partitioned by: list_date (YYYY-MM), type (std/rpd/blz)\n\n",
        "## Rows per year\n",
        "| Year | Rows |\n|------|------|\n",
    ]
    for y in sorted(rows_per_year):
        readme_lines.append(f"| {y} | {rows_per_year[y]:,} |\n")
    readme_lines.append("\n## Rows per type\n")
    readme_lines.append("| Type | Rows |\n|------|------|\n")
    for tp in sorted(rows_per_type):
        readme_lines.append(f"| {tp} | {rows_per_type[tp]:,} |\n")
    readme_lines.append("\n## Coverage gaps (post-2012)\n")
    for tp in ("std", "rpd", "blz"):
        mg, ga, st, nl = gap_report[tp]
        readme_lines.append(f"- **{tp}**: {nl} lists, max gap {mg}d after {ga} — {st}\n")

    README_OUT.write_text("".join(readme_lines), encoding="utf-8")
    log.info(f"  Wrote {README_OUT}")

    return {"total_rows": total_rows, "rows_per_year": rows_per_year, "rows_per_type": rows_per_type}


# ===================================================================
# PHASE 4: Deltas — year chunks with one-list overlap
# ===================================================================
def phase4_deltas():
    log.info("=== PHASE 4: Deltas (year chunks) ===")

    # Get all list dates
    part_files = sorted(PART_DIR.rglob("part.parquet"))
    all_dates = set()
    for pf in part_files:
        ld_part = [p for p in pf.parts if p.startswith("list_date=")]
        if ld_part:
            all_dates.add(ld_part[0].split("=", 1)[1])

    all_dates_sorted = sorted(all_dates)
    if not all_dates_sorted:
        log.warning("  No dates found, skipping deltas")
        return

    # Group dates by year
    years = sorted(set(d[:4] for d in all_dates_sorted))
    log.info(f"  Years: {years[0]} to {years[-1]}")

    total_delta_rows = 0

    for year in years:
        out_path = DELTA_DIR / f"year={year}"
        out_file = out_path / "part.parquet"
        if out_file.exists():
            try:
                n = pl.scan_parquet(out_file).select(pl.len()).collect().item()
                total_delta_rows += n
            except Exception:
                pass
            log.info(f"  [{year}] already exists, skipping")
            continue

        # Dates for this year + last date of previous year (overlap for prev_rating)
        year_dates = [d for d in all_dates_sorted if d[:4] == year]
        prev_year_dates = [d for d in all_dates_sorted if d[:4] == str(int(year) - 1)]
        overlap_date = prev_year_dates[-1] if prev_year_dates else None

        # Collect partition files for needed dates
        needed_dates = set(year_dates)
        if overlap_date:
            needed_dates.add(overlap_date)

        frames = []
        for ld in sorted(needed_dates):
            for tp in ("std", "rpd", "blz"):
                pf = PART_DIR / f"list_date={ld}" / f"type={tp}" / "part.parquet"
                if pf.exists():
                    try:
                        df = pl.read_parquet(pf)
                        frames.append(df)
                        del df
                    except Exception:
                        pass

        if not frames:
            log.info(f"  [{year}] no data")
            continue

        df = pl.concat(frames, how="vertical")
        del frames
        gc.collect()

        log.info(f"  [{year}] {len(df):,} rows loaded (incl. overlap)")

        # Convert list_date to Date for sorting
        df = df.with_columns(
            pl.col("list_date").str.strptime(pl.Date, "%Y-%m").alias("list_date_d")
        )

        # Sort and compute deltas
        df = (
            df.sort(["player_hash", "type", "list_date_d"])
            .with_columns([
                pl.col("rating").shift(1).over(["player_hash", "type"]).alias("prev_rating"),
                pl.col("list_date_d").shift(1).over(["player_hash", "type"]).alias("prev_date"),
            ])
            .with_columns(
                (pl.col("rating") - pl.col("prev_rating")).alias("rating_change")
            )
            .with_columns(
                pl.when(pl.col("games") > 0)
                .then(pl.col("rating_change").cast(pl.Float64) / pl.col("games").cast(pl.Float64))
                .otherwise(None)
                .alias("change_per_game")
            )
            .with_columns(pl.col("games").alias("games_in_period"))
            .with_columns(pl.col("prev_rating").is_null().alias("is_entry"))
            .with_columns(
                pl.col("list_date_d").shift(-1).over(["player_hash", "type"]).alias("next_date")
            )
            .with_columns(
                pl.when(pl.col("next_date").is_null()).then(True)
                .when((pl.col("next_date") - pl.col("list_date_d")).dt.total_days() > 180).then(True)
                .otherwise(False)
                .alias("is_exit")
            )
        )

        # Filter to only this year's rows (drop overlap)
        df = df.filter(pl.col("list_date").str.starts_with(year))

        # Drop helper columns
        df = df.drop(["list_date_d", "prev_date", "next_date"])

        out_path.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out_file, compression="zstd")
        n = len(df)
        total_delta_rows += n
        log.info(f"  [{year}] wrote {n:,} delta rows")

        del df
        gc.collect()

    log.info(f"Phase 4 done: {total_delta_rows:,} total delta rows across {len(years)} years")


# ===================================================================
# MAIN
# ===================================================================
def main():
    log.info("=" * 65)
    log.info("LAYER A — Partitioned build (OOM-safe, 6 GB ceiling)")
    log.info("=" * 65)

    zips = sorted(CACHE_DIR.glob("*.zip"), key=lambda p: p.name)
    log.info(f"Found {len(zips)} cached ZIPs")
    if not zips:
        log.error("No ZIPs found. Exiting.")
        sys.exit(1)

    phase1_parse(zips)
    total_rows = phase2_partition_merge()
    stats = phase3_validate()
    phase4_deltas()

    log.info("=" * 65)
    log.info("LAYER A COMPLETE")
    log.info(f"  Main dataset: {stats['total_rows']:,} rows in {PART_DIR}")
    log.info(f"  Deltas: {DELTA_DIR}")
    log.info(f"  README: {README_OUT}")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
