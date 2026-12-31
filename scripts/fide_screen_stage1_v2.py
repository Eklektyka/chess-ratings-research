"""
fide_screen_stage1_v2.py — FIDE Screen Stage 1 with permutation null.

Strata: age band (<16, 16-20, 21-40, 40+) × K factor × 100-pt rating band × year.
Flag thresholds = 99.5th percentile within each stratum (not fixed cutoffs).
Gate: < 2,000 flagged player-lists AND < 1,000 priority tournament IDs.

Memory-safe: processes year by year.

Usage: python -u -I chess_data/scripts/fide_screen_stage1_v2.py
"""
import gc
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

CHESS_DIR = Path(__file__).resolve().parents[1]
DELTA_DIR = CHESS_DIR / "core" / "fide_player_month_deltas"
MAIN_DIR  = CHESS_DIR / "core" / "fide_player_month"
TOURN_PATH = CHESS_DIR / "core" / "fide_tournaments.parquet"
COVERAGE_PATH = CHESS_DIR / "core" / "fide_report_coverage.parquet"
PRIORITY_OUT = CHESS_DIR / "core" / "fide_priority_tournaments.parquet"
REPORT_DIR = CHESS_DIR / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
OUT = REPORT_DIR / "fide_screen_stage1.md"

FLOOR_CHANGE_YEARS = {"2012", "2024"}


def age_band(list_year: int, birth_year: int) -> str:
    if birth_year is None or birth_year == 0:
        return "unknown"
    age = list_year - birth_year
    if age < 16: return "<16"
    if age <= 20: return "16-20"
    if age <= 40: return "21-40"
    return "40+"


def rating_band_100(r: int) -> str:
    lo = (r // 100) * 100
    return f"{lo}-{lo+100}"


def load_year_std(year: str, cols=None) -> pl.DataFrame:
    pf = DELTA_DIR / f"year={year}" / "part.parquet"
    if not pf.exists():
        return pl.DataFrame()
    df = pl.read_parquet(pf, columns=cols)
    return df.filter(pl.col("type") == "std") if "type" in df.columns else df


def main():
    t0 = time.time()
    print("fide_screen_stage1_v2.py — Permutation-null FIDE screen")

    years = sorted(d.parent.name.split("=")[1] for d in DELTA_DIR.glob("year=*/part.parquet"))
    print(f"Years: {years[0]}–{years[-1]}")

    # ===================================================================
    # Phase 1: Collect per-row data with strata, compute stratum percentiles
    # ===================================================================
    print("\n=== Phase 1: Collect strata statistics ===")

    # For each year, collect the metrics needed for flags (a)-(d)
    # Strata: (age_band, k_factor, rating_band_100, year)
    # We need stratum-level 99.5th percentiles for each flag metric

    # Collect stratum distributions year by year
    # For flag (a): change_per_game distribution by stratum (games >= 5)
    # For flag (d): need K=40 player trajectories (done separately)
    # For flag (b): need 12-month gain distribution (done separately)
    # For flag (c): first-list proximity to thresholds

    # Strategy: collect flag metrics per stratum, then compute 99.5th percentile thresholds

    all_rows = []  # Accumulate (player_hash, list_date, fed, rating, games, cpg, k, birth_year, year)

    for y in years:
        df = load_year_std(y, ["player_hash", "list_date", "type", "fed", "rating",
                                "games", "change_per_game", "k_factor", "birth_year"])
        if len(df) == 0:
            continue

        # Add strata columns (two steps: year first, then age_band uses it)
        yi = int(y)
        df = df.with_columns([
            pl.lit(y).alias("year"),
            ((pl.col("rating") / 100).floor() * 100).cast(pl.Int32).alias("rband"),
        ])
        df = df.with_columns(
            pl.when(pl.col("birth_year").is_null() | (pl.col("birth_year") == 0))
            .then(pl.lit("unknown"))
            .when(pl.lit(yi) - pl.col("birth_year") < 16)
            .then(pl.lit("<16"))
            .when(pl.lit(yi) - pl.col("birth_year") <= 20)
            .then(pl.lit("16-20"))
            .when(pl.lit(yi) - pl.col("birth_year") <= 40)
            .then(pl.lit("21-40"))
            .otherwise(pl.lit("40+"))
            .alias("age_band"),
        )

        all_rows.append(df.select([
            "player_hash", "list_date", "fed", "rating", "games",
            "change_per_game", "k_factor", "birth_year", "year", "age_band", "rband",
        ]))
        del df
        gc.collect()
        print(f"  Loaded {y}")

    df_all = pl.concat(all_rows, how="vertical")
    del all_rows
    gc.collect()
    print(f"  Total rows: {len(df_all):,}")

    # ===================================================================
    # Compute stratum-level 99.5th percentile for flag (a) metric
    # ===================================================================
    print("\n=== Phase 2: Stratum percentiles ===")

    # Flag (a): change_per_game (for games >= 5)
    df_cands_a = df_all.filter(pl.col("games") >= 5)
    strata_a = (
        df_cands_a
        .group_by(["age_band", "k_factor", "rband", "year"])
        .agg(pl.col("change_per_game").quantile(0.995).alias("thresh_a"))
    )
    print(f"  Flag (a) strata: {len(strata_a):,}")

    # Join thresholds back and flag
    df_cands_a = df_cands_a.join(strata_a, on=["age_band", "k_factor", "rband", "year"], how="left")
    flag_a = df_cands_a.filter(
        pl.col("change_per_game") > pl.col("thresh_a")
    ).select(["player_hash", "list_date", "fed", "rating", "k_factor", "birth_year", "year"])
    flag_a = flag_a.with_columns(pl.lit("a").alias("flag"))
    n_a = len(flag_a)
    print(f"  Flag (a): {n_a:,}")
    del df_cands_a
    gc.collect()

    # ===================================================================
    # Flag (c): first-list near threshold
    # Use 99.5th percentile of abs(rating - nearest_threshold) distribution
    # for first-list players with <= 40 games
    # ===================================================================
    print("\n  Flag (c): threshold entry...")
    # Find first appearances
    seen = set()
    first_list_rows = []
    for y in years:
        ydf = df_all.filter(pl.col("year") == y).sort("list_date")
        for row in ydf.select(["player_hash", "list_date", "fed", "rating",
                                "games", "k_factor", "birth_year", "year",
                                "age_band", "rband"]).iter_rows(named=True):
            if row["player_hash"] not in seen:
                seen.add(row["player_hash"])
                first_list_rows.append(row)
        del ydf
    del seen

    df_first = pl.DataFrame(first_list_rows)
    del first_list_rows
    gc.collect()

    # Distance to nearest threshold
    df_first = df_first.with_columns(
        pl.min_horizontal(
            (pl.col("rating") - 2200).abs(),
            (pl.col("rating") - 2300).abs(),
            (pl.col("rating") - 2500).abs(),
        ).alias("dist_to_thresh")
    )

    # Filter to <= 40 games
    df_first_cand = df_first.filter(pl.col("games") <= 40)

    # Stratum 99.5th percentile of CLOSENESS (use inverse: flag those CLOSER than 0.5th pct of distance)
    # Actually: flag those whose distance is below the 0.5th percentile within stratum
    strata_c = (
        df_first_cand
        .group_by(["age_band", "k_factor", "rband", "year"])
        .agg(pl.col("dist_to_thresh").quantile(0.005).alias("thresh_c"))
    )

    df_first_cand = df_first_cand.join(strata_c, on=["age_band", "k_factor", "rband", "year"], how="left")
    flag_c = df_first_cand.filter(
        pl.col("dist_to_thresh") <= pl.col("thresh_c").fill_null(0)
    ).select(["player_hash", "list_date", "fed", "rating", "k_factor", "birth_year", "year"])
    flag_c = flag_c.with_columns(pl.lit("c").alias("flag"))
    n_c = len(flag_c)
    print(f"  Flag (c): {n_c:,}")
    del df_first, df_first_cand
    gc.collect()

    # ===================================================================
    # Flag (d): K=40 rocket — stratum-relative
    # ===================================================================
    print("\n  Flag (d): K=40 rocket...")
    k40 = df_all.filter(pl.col("k_factor") == 40)

    # Per K=40 player: cumulative gains
    k40_players = {}
    for row in k40.select(["player_hash", "list_date", "rating", "games",
                            "fed", "birth_year", "year", "age_band", "rband"]).iter_rows(named=True):
        ph = row["player_hash"]
        if ph not in k40_players:
            k40_players[ph] = {"entries": [], "fed": row["fed"], "birth_year": row["birth_year"],
                               "year": row["year"], "age_band": row["age_band"], "rband": row["rband"]}
        k40_players[ph]["entries"].append((row["list_date"], row["rating"], row["games"]))

    # Compute gain over first 30 games per player
    k40_gains = []
    for ph, data in k40_players.items():
        entries = sorted(data["entries"], key=lambda x: x[0])
        if len(entries) < 2:
            continue
        start = entries[0][1]
        cum = 0
        for ld, rating, games in entries:
            cum += (games or 0)
            if cum >= 30:
                k40_gains.append({
                    "player_hash": ph, "list_date": ld, "fed": data["fed"],
                    "rating": rating, "k_factor": 40, "birth_year": data["birth_year"],
                    "year": data["year"], "age_band": data["age_band"], "rband": data["rband"],
                    "gain_30": rating - start,
                })
                break
    del k40_players
    gc.collect()

    if k40_gains:
        df_k40 = pl.DataFrame(k40_gains)
        # 99.5th percentile of gain_30 within stratum
        strata_d = (
            df_k40
            .group_by(["age_band", "rband", "year"])
            .agg(pl.col("gain_30").quantile(0.995).alias("thresh_d"))
        )
        df_k40 = df_k40.join(strata_d, on=["age_band", "rband", "year"], how="left")
        flag_d = df_k40.filter(
            pl.col("gain_30") > pl.col("thresh_d")
        ).select(["player_hash", "list_date", "fed", "rating", "k_factor", "birth_year", "year"])
        flag_d = flag_d.with_columns(pl.lit("d").alias("flag"))
        n_d = len(flag_d)
    else:
        flag_d = pl.DataFrame()
        n_d = 0
    print(f"  Flag (d): {n_d:,}")
    del k40_gains
    gc.collect()

    # ===================================================================
    # Flag (b): inflate-collapse — stratum-relative
    # Compute 12-month max gain per player, flag if above 99.5th pct in stratum
    # ===================================================================
    print("\n  Flag (b): inflate-collapse...")
    # Process per year with overlap
    flag_b_rows = []

    for wi in range(len(years)):
        window_years = years[wi:wi+3]
        frames = []
        for wy in window_years:
            wdf = load_year_std(wy, ["player_hash", "list_date", "type", "rating",
                                      "fed", "k_factor", "birth_year"])
            if len(wdf) > 0:
                frames.append(wdf)
            del wdf

        if not frames:
            continue
        df_w = pl.concat(frames, how="vertical").sort(["player_hash", "list_date"])
        del frames

        # Group by player
        groups = df_w.group_by("player_hash").agg([
            pl.col("list_date").alias("dates"),
            pl.col("rating").alias("ratings"),
            pl.col("fed").last().alias("fed"),
            pl.col("k_factor").last().alias("k_factor"),
            pl.col("birth_year").last().alias("birth_year"),
        ])

        target_year = years[wi]
        already = set()
        for row in groups.iter_rows(named=True):
            ph = row["player_hash"]
            if ph in already: continue
            dates = row["dates"]
            ratings = row["ratings"]
            if len(dates) < 3: continue

            for i in range(len(dates)):
                if not dates[i].startswith(target_year): continue
                ri = ratings[i]
                yi, mi = int(dates[i][:4]), int(dates[i][5:7])
                for j in range(i+1, len(dates)):
                    yj, mj = int(dates[j][:4]), int(dates[j][5:7])
                    if (yj-yi)*12+(mj-mi) > 12: break
                    gain = ratings[j] - ri
                    if gain >= 100:  # lower floor, let stratum decide
                        for k in range(j+1, len(dates)):
                            yk, mk = int(dates[k][:4]), int(dates[k][5:7])
                            if (yk-yj)*12+(mk-mj) > 12: break
                            reversal = ratings[j] - ratings[k]
                            if reversal >= gain * 0.5:
                                flag_b_rows.append({
                                    "player_hash": ph, "list_date": dates[j],
                                    "fed": row["fed"], "rating": ratings[j],
                                    "k_factor": row["k_factor"],
                                    "birth_year": row["birth_year"],
                                    "year": target_year, "gain": gain,
                                })
                                already.add(ph)
                                break
                        if ph in already: break
                if ph in already: break

        del df_w, groups
        gc.collect()

    # Now apply stratum threshold to gains
    if flag_b_rows:
        df_fb = pl.DataFrame(flag_b_rows)
        # Add strata
        df_fb = df_fb.with_columns([
            pl.when(pl.col("birth_year").is_null() | (pl.col("birth_year") == 0))
            .then(pl.lit("unknown"))
            .when(pl.col("year").cast(pl.Int32) - pl.col("birth_year") < 16).then(pl.lit("<16"))
            .when(pl.col("year").cast(pl.Int32) - pl.col("birth_year") <= 20).then(pl.lit("16-20"))
            .when(pl.col("year").cast(pl.Int32) - pl.col("birth_year") <= 40).then(pl.lit("21-40"))
            .otherwise(pl.lit("40+")).alias("age_band"),
            ((pl.col("rating") / 100).floor() * 100).cast(pl.Int32).alias("rband"),
        ])
        strata_b = (
            df_fb.group_by(["age_band", "k_factor", "rband", "year"])
            .agg(pl.col("gain").quantile(0.995).alias("thresh_b"))
        )
        df_fb = df_fb.join(strata_b, on=["age_band", "k_factor", "rband", "year"], how="left")
        flag_b = df_fb.filter(
            pl.col("gain") > pl.col("thresh_b")
        ).select(["player_hash", "list_date", "fed", "rating", "k_factor", "birth_year", "year"])
        flag_b = flag_b.with_columns(pl.lit("b").alias("flag"))
        n_b = len(flag_b)
    else:
        flag_b = pl.DataFrame()
        n_b = 0
    print(f"  Flag (b): {n_b:,}")
    del flag_b_rows
    gc.collect()

    # ===================================================================
    # Combine flags
    # ===================================================================
    print(f"\n=== Combining flags ===")
    schema = {"player_hash": pl.Utf8, "list_date": pl.Utf8, "fed": pl.Utf8,
              "rating": pl.Int32, "k_factor": pl.Int32, "birth_year": pl.Int32,
              "year": pl.Utf8, "flag": pl.Utf8}

    parts = []
    for df_f in [flag_a, flag_b, flag_c, flag_d]:
        if len(df_f) > 0:
            for col, dtype in schema.items():
                if col in df_f.columns:
                    df_f = df_f.with_columns(pl.col(col).cast(dtype))
                else:
                    df_f = df_f.with_columns(pl.lit(None).cast(dtype).alias(col))
            parts.append(df_f.select(list(schema.keys())))
    del flag_a, flag_b, flag_c, flag_d
    gc.collect()

    df_flags = pl.concat(parts) if parts else pl.DataFrame(schema=schema)
    n_total = len(df_flags)
    print(f"Total flags: {n_total:,} (a={n_a}, b={n_b}, c={n_c}, d={n_d})")

    # ===================================================================
    # Gate check
    # ===================================================================
    n_unique_flagged = df_flags.select("player_hash", "list_date").unique().height
    print(f"Unique flagged player-lists: {n_unique_flagged:,}")

    # ===================================================================
    # Aggregation and z-scores (same as v1 but with stratified null)
    # ===================================================================
    print("\nAggregating by federation × year...")

    # Population per (fed, year)
    pop_frames = []
    for pf in sorted(MAIN_DIR.rglob("part.parquet")):
        pp = pf.parts
        tp = [p for p in pp if p.startswith("type=")]
        if not tp or tp[0] != "type=std": continue
        ld = [p for p in pp if p.startswith("list_date=")]
        if not ld: continue
        year = ld[0].split("=", 1)[1][:4]
        try:
            cnt = pl.scan_parquet(pf).group_by("fed").agg(pl.len().alias("n")).collect()
            cnt = cnt.with_columns(pl.lit(year).alias("year"))
            pop_frames.append(cnt)
        except Exception:
            pass
    df_pop = pl.concat(pop_frames).group_by(["fed", "year"]).agg(pl.col("n").sum().alias("n_pop"))
    del pop_frames
    gc.collect()

    df_actual = df_flags.group_by(["fed", "year"]).agg(pl.len().alias("actual"))

    # Strata-expected: similar to v1 but with finer strata
    df_flags_strata = df_flags.with_columns([
        pl.when(pl.col("birth_year").is_null() | (pl.col("birth_year") == 0))
        .then(pl.lit("unknown"))
        .when(pl.col("year").cast(pl.Int32) - pl.col("birth_year") < 16).then(pl.lit("<16"))
        .when(pl.col("year").cast(pl.Int32) - pl.col("birth_year") <= 20).then(pl.lit("16-20"))
        .when(pl.col("year").cast(pl.Int32) - pl.col("birth_year") <= 40).then(pl.lit("21-40"))
        .otherwise(pl.lit("40+")).alias("age_band"),
        ((pl.col("rating") / 100).floor() * 100).cast(pl.Int32).alias("rband"),
    ])

    strata_flag_counts = df_flags_strata.group_by(["age_band", "k_factor", "rband", "year"]).agg(
        pl.len().alias("sf"))

    # Strata population from main data
    sp_frames = []
    for pf in sorted(MAIN_DIR.rglob("part.parquet")):
        pp = pf.parts
        tp = [p for p in pp if p.startswith("type=")]
        if not tp or tp[0] != "type=std": continue
        ld = [p for p in pp if p.startswith("list_date=")]
        if not ld: continue
        year = ld[0].split("=", 1)[1][:4]
        try:
            sp = (pl.scan_parquet(pf)
                .with_columns([
                    pl.when(pl.col("birth_year").is_null() | (pl.col("birth_year") == 0))
                    .then(pl.lit("unknown"))
                    .when(pl.lit(int(year)) - pl.col("birth_year") < 16).then(pl.lit("<16"))
                    .when(pl.lit(int(year)) - pl.col("birth_year") <= 20).then(pl.lit("16-20"))
                    .when(pl.lit(int(year)) - pl.col("birth_year") <= 40).then(pl.lit("21-40"))
                    .otherwise(pl.lit("40+")).alias("age_band"),
                    ((pl.col("rating") / 100).floor() * 100).cast(pl.Int32).alias("rband"),
                    pl.when(pl.col("k_factor") == 40).then(pl.lit(40))
                    .when(pl.col("k_factor") == 20).then(pl.lit(20))
                    .otherwise(pl.lit(10)).alias("k_factor_g"),
                    pl.lit(year).alias("year"),
                ])
                .group_by(["age_band", "k_factor_g", "rband", "year", "fed"])
                .agg(pl.len().alias("n"))
                .collect()
                .rename({"k_factor_g": "k_factor"}))
            sp_frames.append(sp)
        except Exception:
            pass

    df_sp = pl.concat(sp_frames)
    del sp_frames
    gc.collect()

    df_strata_total = df_sp.group_by(["age_band", "k_factor", "rband", "year"]).agg(
        pl.col("n").sum().alias("strata_n"))
    df_strata = strata_flag_counts.join(df_strata_total, on=["age_band", "k_factor", "rband", "year"], how="left")
    df_strata = df_strata.with_columns(
        (pl.col("sf").cast(pl.Float64) / pl.col("strata_n").cast(pl.Float64)).fill_null(0).alias("rate"))

    df_fed_strata = df_sp.join(
        df_strata.select(["age_band", "k_factor", "rband", "year", "rate"]),
        on=["age_band", "k_factor", "rband", "year"], how="left")
    df_fed_strata = df_fed_strata.with_columns(
        (pl.col("n").cast(pl.Float64) * pl.col("rate").fill_null(0)).alias("exp"))

    df_expected = df_fed_strata.group_by(["fed", "year"]).agg(
        pl.col("exp").sum().alias("expected"), pl.col("n").sum().alias("n_pop2"))
    del df_sp, df_fed_strata
    gc.collect()

    df_cmp = df_expected.join(df_actual, on=["fed", "year"], how="left")
    df_cmp = df_cmp.with_columns(pl.col("actual").fill_null(0))
    df_cmp = df_cmp.join(df_pop, on=["fed", "year"], how="left")
    df_cmp = df_cmp.with_columns(
        pl.when(pl.col("expected") > 0.5)
        .then((pl.col("actual").cast(pl.Float64) - pl.col("expected")) / pl.col("expected").sqrt())
        .otherwise(0.0).alias("z_score"))
    df_cmp = df_cmp.with_columns(pl.col("year").is_in(list(FLOOR_CHANGE_YEARS)).alias("floor_yr"))

    df_top30 = (df_cmp.filter(~pl.col("floor_yr") & (pl.col("n_pop").fill_null(0) >= 50))
                .sort("z_score", descending=True).head(30))
    df_floor = (df_cmp.filter(pl.col("floor_yr") & (pl.col("n_pop").fill_null(0) >= 50))
                .sort("z_score", descending=True).head(10))

    # ===================================================================
    # Gate
    # ===================================================================
    # Count priority tournament IDs
    top_fed_years = [(r["fed"], r["year"]) for r in df_top30.iter_rows(named=True)]
    priority_ids = []
    if TOURN_PATH.exists():
        df_tourn = pl.read_parquet(TOURN_PATH)
        tcols = df_tourn.columns
        id_col = "tournament_id" if "tournament_id" in tcols else "id"
        for fed, yr in top_fed_years:
            subset = df_tourn
            for dcol in ["start_date", "date", "end_date", "rating_period"]:
                if dcol in tcols:
                    subset = df_tourn.filter(pl.col(dcol).cast(pl.Utf8).str.starts_with(yr))
                    break
            if len(subset) > 0 and id_col in subset.columns:
                priority_ids.extend(subset[id_col].to_list())
        del df_tourn

    n_priority = len(set(priority_ids))
    gate_flags = n_unique_flagged < 2000
    gate_priority = n_priority < 1000
    gate_pass = gate_flags and gate_priority

    print(f"\n=== GATE ===")
    print(f"  Flagged player-lists: {n_unique_flagged:,} (< 2,000: {'PASS' if gate_flags else 'FAIL'})")
    print(f"  Priority tournament IDs: {n_priority:,} (< 1,000: {'PASS' if gate_priority else 'FAIL'})")
    print(f"  Overall: {'PASS' if gate_pass else 'FAIL'}")

    if gate_pass and priority_ids:
        df_prio = pl.DataFrame({"tournament_id": list(set(priority_ids))})
        df_prio.write_parquet(PRIORITY_OUT, compression="zstd")
        print(f"  Priority IDs written to {PRIORITY_OUT}")
    elif not gate_pass:
        # Report top strata driving flags
        top_strata = (df_flags_strata.group_by(["age_band", "k_factor", "rband", "year"])
                      .agg(pl.len().alias("cnt")).sort("cnt", descending=True).head(10))
        print("  Top strata driving flags:")
        for row in top_strata.iter_rows(named=True):
            print(f"    age={row['age_band']} K={row['k_factor']} r={row['rband']} "
                  f"y={row['year']}: {row['cnt']}")

    # ===================================================================
    # Write report
    # ===================================================================
    print(f"\nWriting report -> {OUT}")

    # Read old report for before/after comparison
    old_counts = "N/A (first run with permutation null)"
    if OUT.exists():
        old_text = OUT.read_text(encoding="utf-8")
        if "**Total**" in old_text:
            import re as _re
            m = _re.search(r"\*\*Total\*\*.*?\*\*([0-9,]+)\*\*", old_text)
            if m:
                old_counts = m.group(1)

    lines = [
        "# FIDE Integrity Screen — Stage 1 (Permutation Null)\n\n",
        f"**Generated**: {time.strftime('%Y-%m-%d %H:%M')}\n",
        f"**Data**: `core/fide_player_month_deltas/` type=std, {years[0]}–{years[-1]}\n",
        f"**Null model**: 99.5th percentile within (age_band × K × 100-pt rating band × year) strata\n\n",
        f"## Before/After Flag Counts\n\n",
        f"| | Fixed cutoffs (v1) | Stratum 99.5th pct (v2) |\n",
        f"|---|---|---|\n",
        f"| Total flags | {old_counts} | {n_total:,} |\n\n",
        "## Flag Summary\n\n",
        "| Flag | Description | Count |\n",
        "|------|-------------|-------|\n",
        f"| a | Gain rate > stratum 99.5th pct, ≥5 games | {n_a:,} |\n",
        f"| b | 12mo gain > stratum 99.5th pct + ≥50% collapse | {n_b:,} |\n",
        f"| c | First-list distance to threshold < stratum 0.5th pct, ≤40 games | {n_c:,} |\n",
        f"| d | K=40 30-game gain > stratum 99.5th pct | {n_d:,} |\n",
        f"| **Total** | | **{n_total:,}** |\n",
        f"| Unique flagged player-lists | | {n_unique_flagged:,} |\n\n",
        f"## Gate\n\n",
        f"| Check | Value | Threshold | Result |\n",
        f"|-------|-------|-----------|--------|\n",
        f"| Flagged player-lists | {n_unique_flagged:,} | < 2,000 | {'PASS' if gate_flags else 'FAIL'} |\n",
        f"| Priority tournament IDs | {n_priority:,} | < 1,000 | {'PASS' if gate_priority else 'FAIL'} |\n",
        f"| **Overall** | | | **{'PASS' if gate_pass else 'FAIL'}** |\n\n",
    ]

    lines.append("## Top 30 Anomalous Federation-Years\n\n")
    lines.append("| # | Fed | Year | Actual | Expected | Z | N players |\n")
    lines.append("|---|-----|------|--------|----------|---|----------|\n")
    for i, row in enumerate(df_top30.iter_rows(named=True)):
        lines.append(f"| {i+1} | {row['fed']} | {row['year']} | {row['actual']} | "
                      f"{row['expected']:.1f} | {row['z_score']:.2f} | {row['n_pop'] or 0:,} |\n")

    lines.append("\n## Floor-Change Periods\n\n")
    lines.append("| Fed | Year | Actual | Expected | Z | N |\n")
    lines.append("|-----|------|--------|----------|---|---|\n")
    for row in df_floor.iter_rows(named=True):
        lines.append(f"| {row['fed']} | {row['year']} | {row['actual']} | "
                      f"{row['expected']:.1f} | {row['z_score']:.2f} | {row['n_pop'] or 0:,} |\n")

    if not gate_pass:
        lines.append("\n## Gate FAIL — Top Strata Driving Flags\n\n")
        lines.append("Priority queue NOT updated. Top strata:\n\n")
        top_strata = (df_flags_strata.group_by(["age_band", "k_factor", "rband", "year"])
                      .agg(pl.len().alias("cnt")).sort("cnt", descending=True).head(10))
        lines.append("| Age | K | Rating band | Year | Flags |\n")
        lines.append("|-----|---|-------------|------|-------|\n")
        for row in top_strata.iter_rows(named=True):
            lines.append(f"| {row['age_band']} | {row['k_factor']} | {row['rband']} | "
                          f"{row['year']} | {row['cnt']} |\n")

    lines.append("\n## What Stage 2 Will Test\n\n")
    lines.append("1. Round-robin events with implausible result patterns\n")
    lines.append("2. Opponent recycling across tournaments\n")
    lines.append("3. Norm-critical defaults or quick draws\n")
    lines.append("4. Rating performance vs. opponent pool strength mismatch\n")

    OUT.write_text("".join(lines), encoding="utf-8")
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s. Report: {OUT}")


if __name__ == "__main__":
    main()
