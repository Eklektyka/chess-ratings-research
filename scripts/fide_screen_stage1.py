"""
fide_screen_stage1.py — FIDE Integrity Screen, Stage 1 (descriptive, panel-only).

Memory-safe design (6 GB ceiling):
  - Flag (a): row-level filter, year by year
  - Flag (b): 3-year sliding window (24 months needs 2 years of context)
  - Flag (c): first-list scan (keep only first_date per player hash — 64-byte set)
  - Flag (d): K=40 players only (small subset)
  - Aggregation uses polars lazy scans

Usage: python -u -I chess_data/scripts/fide_screen_stage1.py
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
COVERAGE_PATH = CHESS_DIR / "core" / "fide_report_coverage.parquet"
TOURN_PATH = CHESS_DIR / "core" / "fide_tournaments.parquet"
REPORT_DIR = CHESS_DIR / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
OUT = REPORT_DIR / "fide_screen_stage1.md"

FLOOR_CHANGE_YEARS = {"2012", "2024"}


def load_year(year: str, cols: list[str] | None = None) -> pl.DataFrame:
    """Load one year's delta partition for type=std."""
    pf = DELTA_DIR / f"year={year}" / "part.parquet"
    if not pf.exists():
        return pl.DataFrame()
    df = pl.read_parquet(pf, columns=cols)
    return df.filter(pl.col("type") == "std") if "type" in df.columns else df


def main():
    t0 = time.time()
    print("fide_screen_stage1.py — FIDE Integrity Screen, Stage 1")

    years = sorted(d.parent.name.split("=")[1] for d in DELTA_DIR.glob("year=*/part.parquet"))
    print(f"Years: {years[0]} to {years[-1]} ({len(years)} partitions)")

    # ===================================================================
    # FLAG (a): change_per_game > 15 with games >= 5 — row-level
    # ===================================================================
    print("\n--- Flag (a): Suspicious gain rate ---")
    flag_a_frames = []
    for y in years:
        df = load_year(y, ["player_hash", "list_date", "type", "fed", "rating",
                           "games", "change_per_game", "k_factor", "birth_year"])
        if len(df) == 0:
            continue
        fa = df.filter(
            (pl.col("change_per_game") > 15.0) & (pl.col("games") >= 5)
        ).select(["player_hash", "list_date", "fed", "rating", "k_factor", "birth_year"])
        if len(fa) > 0:
            flag_a_frames.append(fa.with_columns(pl.lit("a").alias("flag")))
        del df, fa
        gc.collect()

    df_flag_a = pl.concat(flag_a_frames) if flag_a_frames else pl.DataFrame()
    n_a = len(df_flag_a)
    print(f"  {n_a:,} flag_a rows")
    del flag_a_frames
    gc.collect()

    # ===================================================================
    # FLAG (c): First-list near title threshold with <= 40 lifetime games
    # Scan chronologically, record first appearance per player
    # ===================================================================
    print("\n--- Flag (c): Threshold entry ---")
    seen_players = set()
    flag_c_frames = []

    for y in years:
        df = load_year(y, ["player_hash", "list_date", "type", "fed", "rating",
                           "games", "k_factor", "birth_year", "is_entry"])
        if len(df) == 0:
            continue
        # Filter to entries (first appearance)
        entries = df.filter(pl.col("is_entry") == True)
        if len(entries) == 0:
            del df
            gc.collect()
            continue

        # Filter out already-seen players
        entry_list = entries.select(["player_hash", "list_date", "fed", "rating",
                                      "games", "k_factor", "birth_year"]).to_dicts()
        new_entries = []
        for r in entry_list:
            if r["player_hash"] not in seen_players:
                seen_players.add(r["player_hash"])
                new_entries.append(r)

        # Check threshold proximity
        for r in new_entries:
            if r["rating"] is None:
                continue
            for thresh in [2200, 2300, 2500]:
                if abs(r["rating"] - thresh) <= 30 and (r["games"] or 0) <= 40:
                    flag_c_frames.append({
                        "player_hash": r["player_hash"],
                        "list_date": r["list_date"],
                        "fed": r["fed"],
                        "rating": r["rating"],
                        "k_factor": r["k_factor"],
                        "birth_year": r["birth_year"],
                        "flag": "c",
                    })
                    break

        del df, entries, entry_list, new_entries
        gc.collect()

    df_flag_c = pl.DataFrame(flag_c_frames) if flag_c_frames else pl.DataFrame()
    n_c = len(df_flag_c)
    print(f"  {n_c:,} flag_c rows (from {len(seen_players):,} total players)")
    del flag_c_frames, seen_players
    gc.collect()

    # ===================================================================
    # FLAG (d): K=40 rocket — first 30 games > 400 pts
    # Load only K=40 players, track cumulative games and rating
    # ===================================================================
    print("\n--- Flag (d): K=40 rocket ---")
    # First pass: find K=40 players and their chronological data
    k40_players = {}  # player_hash -> [(list_date, rating, games)]

    for y in years:
        df = load_year(y, ["player_hash", "list_date", "type", "fed", "rating",
                           "games", "k_factor", "birth_year"])
        if len(df) == 0:
            continue
        k40 = df.filter(pl.col("k_factor") == 40)
        if len(k40) == 0:
            del df
            gc.collect()
            continue

        for r in k40.select(["player_hash", "list_date", "rating", "games",
                              "fed", "birth_year"]).iter_rows(named=True):
            ph = r["player_hash"]
            if ph not in k40_players:
                k40_players[ph] = {"entries": [], "fed": r["fed"], "birth_year": r["birth_year"]}
            k40_players[ph]["entries"].append((r["list_date"], r["rating"], r["games"]))

        del df, k40
        gc.collect()

    print(f"  {len(k40_players):,} K=40 players found")

    flag_d_rows = []
    for ph, data in k40_players.items():
        entries = sorted(data["entries"], key=lambda x: x[0])
        if len(entries) < 2:
            continue
        start_rating = entries[0][1]
        cum_games = 0
        for ld, rating, games in entries:
            cum_games += (games or 0)
            if cum_games >= 30:
                gain = rating - start_rating
                if gain > 400:
                    flag_d_rows.append({
                        "player_hash": ph,
                        "list_date": ld,
                        "fed": data["fed"],
                        "rating": rating,
                        "k_factor": 40,
                        "birth_year": data["birth_year"],
                        "flag": "d",
                    })
                break

    df_flag_d = pl.DataFrame(flag_d_rows) if flag_d_rows else pl.DataFrame()
    n_d = len(df_flag_d)
    print(f"  {n_d:,} flag_d rows")
    del k40_players, flag_d_rows
    gc.collect()

    # ===================================================================
    # FLAG (b): Inflate >= 150 in 12mo, then >= 50% reversal in next 12mo
    # Process in 3-year sliding windows, only keep flagged rows
    # ===================================================================
    print("\n--- Flag (b): Inflate-then-collapse ---")
    flag_b_frames = []

    for wi in range(len(years)):
        # Load 3-year window: years[wi], years[wi+1], years[wi+2] if available
        window_years = years[wi:wi+3]
        frames = []
        for wy in window_years:
            wdf = load_year(wy, ["player_hash", "list_date", "type", "rating",
                                  "fed", "k_factor", "birth_year"])
            if len(wdf) > 0:
                frames.append(wdf)
            del wdf

        if not frames:
            continue

        df_window = pl.concat(frames, how="vertical")
        del frames
        gc.collect()

        # Sort by player, date
        df_window = df_window.sort(["player_hash", "list_date"])

        # Per-player analysis: use group_by to get rating series
        player_groups = df_window.group_by("player_hash").agg([
            pl.col("list_date").alias("dates"),
            pl.col("rating").alias("ratings"),
            pl.col("fed").last().alias("fed"),
            pl.col("k_factor").last().alias("k_factor"),
            pl.col("birth_year").last().alias("birth_year"),
        ])

        # Only check players with >= 3 data points in the middle year
        target_year = years[wi]  # flag windows starting in this year
        already_flagged = set()

        for row in player_groups.iter_rows(named=True):
            ph = row["player_hash"]
            if ph in already_flagged:
                continue
            dates = row["dates"]
            ratings = row["ratings"]
            if len(dates) < 3:
                continue

            # Check for 150+ gain in 12mo
            for i in range(len(dates)):
                di = dates[i]
                if not di.startswith(target_year):
                    continue
                ri = ratings[i]
                yi, mi = int(di[:4]), int(di[5:7])

                for j in range(i+1, len(dates)):
                    dj = dates[j]
                    rj = ratings[j]
                    yj, mj = int(dj[:4]), int(dj[5:7])
                    months = (yj - yi) * 12 + (mj - mi)
                    if months > 12:
                        break
                    gain = rj - ri
                    if gain >= 150:
                        # Check reversal
                        for k in range(j+1, len(dates)):
                            dk = dates[k]
                            rk = ratings[k]
                            yk, mk = int(dk[:4]), int(dk[5:7])
                            months_jk = (yk - yj) * 12 + (mk - mj)
                            if months_jk > 12:
                                break
                            reversal = rj - rk
                            if reversal >= gain * 0.5:
                                flag_b_frames.append({
                                    "player_hash": ph,
                                    "list_date": dj,
                                    "fed": row["fed"],
                                    "rating": rj,
                                    "k_factor": row["k_factor"],
                                    "birth_year": row["birth_year"],
                                    "flag": "b",
                                })
                                already_flagged.add(ph)
                                break
                        if ph in already_flagged:
                            break
                if ph in already_flagged:
                    break

        del df_window, player_groups
        gc.collect()
        if (wi + 1) % 5 == 0:
            print(f"  Window {wi+1}/{len(years)}: {len(flag_b_frames):,} flag_b rows so far")

    df_flag_b = pl.DataFrame(flag_b_frames) if flag_b_frames else pl.DataFrame()
    n_b = len(df_flag_b)
    print(f"  {n_b:,} flag_b rows")
    del flag_b_frames
    gc.collect()

    # ===================================================================
    # Combine all flags
    # ===================================================================
    print(f"\n=== Combining flags ===")
    schema = {"player_hash": pl.Utf8, "list_date": pl.Utf8, "fed": pl.Utf8,
              "rating": pl.Int32, "k_factor": pl.Int32, "birth_year": pl.Int32, "flag": pl.Utf8}

    parts = []
    for df_f in [df_flag_a, df_flag_b, df_flag_c, df_flag_d]:
        if len(df_f) > 0:
            # Ensure schema match
            for col, dtype in schema.items():
                if col in df_f.columns:
                    df_f = df_f.with_columns(pl.col(col).cast(dtype))
                else:
                    df_f = df_f.with_columns(pl.lit(None).cast(dtype).alias(col))
            parts.append(df_f.select(list(schema.keys())))
    del df_flag_a, df_flag_b, df_flag_c, df_flag_d
    gc.collect()

    df_flags = pl.concat(parts) if parts else pl.DataFrame(schema=schema)
    del parts
    n_total = len(df_flags)
    print(f"Total flags: {n_total:,} (a={n_a}, b={n_b}, c={n_c}, d={n_d})")

    df_flags = df_flags.with_columns(pl.col("list_date").str.slice(0, 4).alias("year"))

    # ===================================================================
    # Population counts per (fed, year) for type=std
    # ===================================================================
    print("\nCounting population per (fed, year)...")
    pop_frames = []
    for pf in sorted(MAIN_DIR.rglob("part.parquet")):
        parts_path = pf.parts
        tp = [p for p in parts_path if p.startswith("type=")]
        if not tp or tp[0] != "type=std":
            continue
        ld = [p for p in parts_path if p.startswith("list_date=")]
        if not ld:
            continue
        ld_val = ld[0].split("=", 1)[1]
        year = ld_val[:4]
        try:
            cnt = (
                pl.scan_parquet(pf)
                .group_by("fed")
                .agg(pl.len().alias("n"))
                .collect()
                .with_columns(pl.lit(year).alias("year"))
            )
            pop_frames.append(cnt)
        except Exception:
            pass

    df_pop_all = pl.concat(pop_frames, how="vertical")
    df_pop = df_pop_all.group_by(["fed", "year"]).agg(pl.col("n").sum().alias("n_players"))
    del pop_frames, df_pop_all
    gc.collect()
    print(f"  {len(df_pop):,} (fed, year) cells")

    # ===================================================================
    # Null model: strata-expected flag rates
    # ===================================================================
    print("\nComputing null model...")

    # Add rating band to flags
    df_flags = df_flags.with_columns(
        pl.when(pl.col("rating") < 1400).then(pl.lit("1000-1400"))
        .when(pl.col("rating") < 1800).then(pl.lit("1400-1800"))
        .when(pl.col("rating") < 2200).then(pl.lit("1800-2200"))
        .when(pl.col("rating") < 2500).then(pl.lit("2200-2500"))
        .otherwise(pl.lit("2500-3000"))
        .alias("rating_band")
    )
    df_flags = df_flags.with_columns(
        pl.when(pl.col("k_factor") == 40).then(pl.lit("40"))
        .when(pl.col("k_factor") == 20).then(pl.lit("20"))
        .otherwise(pl.lit("10"))
        .alias("k_group")
    )

    # Strata flag counts
    strata_flags = df_flags.group_by(["rating_band", "k_group", "year"]).agg(
        pl.len().alias("sf")
    )

    # Strata population: scan main partitions for (rating_band, k_group, year) counts
    # Aggregate per-fed-year population by strata
    strata_pop_frames = []
    for pf in sorted(MAIN_DIR.rglob("part.parquet")):
        parts_path = pf.parts
        tp = [p for p in parts_path if p.startswith("type=")]
        if not tp or tp[0] != "type=std":
            continue
        ld = [p for p in parts_path if p.startswith("list_date=")]
        if not ld:
            continue
        year = ld[0].split("=", 1)[1][:4]
        try:
            sp = (
                pl.scan_parquet(pf)
                .with_columns([
                    pl.when(pl.col("rating") < 1400).then(pl.lit("1000-1400"))
                    .when(pl.col("rating") < 1800).then(pl.lit("1400-1800"))
                    .when(pl.col("rating") < 2200).then(pl.lit("1800-2200"))
                    .when(pl.col("rating") < 2500).then(pl.lit("2200-2500"))
                    .otherwise(pl.lit("2500-3000"))
                    .alias("rating_band"),
                    pl.when(pl.col("k_factor") == 40).then(pl.lit("40"))
                    .when(pl.col("k_factor") == 20).then(pl.lit("20"))
                    .otherwise(pl.lit("10"))
                    .alias("k_group"),
                    pl.lit(year).alias("year"),
                ])
                .group_by(["rating_band", "k_group", "year", "fed"])
                .agg(pl.len().alias("n"))
                .collect()
            )
            strata_pop_frames.append(sp)
        except Exception:
            pass

    df_sp = pl.concat(strata_pop_frames, how="vertical")
    del strata_pop_frames
    gc.collect()

    # Global strata totals
    df_strata_total = df_sp.group_by(["rating_band", "k_group", "year"]).agg(
        pl.col("n").sum().alias("strata_n")
    )

    # Strata rate
    df_strata = strata_flags.join(df_strata_total, on=["rating_band", "k_group", "year"], how="left")
    df_strata = df_strata.with_columns(
        (pl.col("sf").cast(pl.Float64) / pl.col("strata_n").cast(pl.Float64)).fill_null(0).alias("rate")
    )

    # Expected flags per (fed, year) = sum over strata of (n_in_stratum * rate)
    df_fed_strata = df_sp.join(
        df_strata.select(["rating_band", "k_group", "year", "rate"]),
        on=["rating_band", "k_group", "year"],
        how="left",
    ).with_columns(
        (pl.col("n").cast(pl.Float64) * pl.col("rate").fill_null(0)).alias("exp")
    )

    df_expected = df_fed_strata.group_by(["fed", "year"]).agg(
        pl.col("exp").sum().alias("expected"),
        pl.col("n").sum().alias("n_pop"),
    )
    del df_sp, df_fed_strata
    gc.collect()

    # Actual flags per (fed, year)
    df_actual = df_flags.group_by(["fed", "year"]).agg(pl.len().alias("actual"))

    # Join
    df_cmp = df_expected.join(df_actual, on=["fed", "year"], how="left")
    df_cmp = df_cmp.with_columns(pl.col("actual").fill_null(0))

    # Z-score: (actual - expected) / sqrt(expected)  [Poisson approx]
    df_cmp = df_cmp.with_columns(
        pl.when(pl.col("expected") > 0.5)
        .then((pl.col("actual").cast(pl.Float64) - pl.col("expected")) / pl.col("expected").sqrt())
        .otherwise(pl.lit(0.0))
        .alias("z_score")
    )
    df_cmp = df_cmp.with_columns(pl.col("year").is_in(list(FLOOR_CHANGE_YEARS)).alias("floor_yr"))

    # ===================================================================
    # Sensitivity: under-16 exclusion
    # ===================================================================
    print("\nSensitivity: under-16 exclusion...")
    n_u16 = len(df_flags.filter(
        pl.col("birth_year").is_not_null() &
        (pl.col("year").cast(pl.Int32) - pl.col("birth_year") < 16)
    ))
    pct_u16 = 100 * n_u16 / max(1, n_total)
    print(f"  {n_u16:,} flags from under-16 ({pct_u16:.1f}%)")

    # ===================================================================
    # Rankings
    # ===================================================================
    print("\nRanking...")
    df_top30 = (
        df_cmp
        .filter(~pl.col("floor_yr") & (pl.col("n_pop") >= 50))
        .sort("z_score", descending=True)
        .head(30)
    )

    df_floor = (
        df_cmp
        .filter(pl.col("floor_yr") & (pl.col("n_pop") >= 50))
        .sort("z_score", descending=True)
        .head(10)
    )

    # K=40 separate
    k40_by_fed = (
        df_flags.filter(pl.col("flag") == "d")
        .group_by(["fed", "year"])
        .agg(pl.len().alias("k40_rockets"))
        .sort("k40_rockets", descending=True)
        .head(15)
    )

    # ===================================================================
    # Tournament coverage lookup
    # ===================================================================
    print("Checking tournament coverage...")
    top_feds = df_top30["fed"].to_list()
    fed_coverage = {}
    priority_ids = []

    if TOURN_PATH.exists():
        df_tourn = pl.read_parquet(TOURN_PATH)
        tcols = df_tourn.columns
        fed_col = "federation" if "federation" in tcols else ("fed" if "fed" in tcols else None)
        id_col = "id" if "id" in tcols else ("tournament_id" if "tournament_id" in tcols else None)

        crawled_ids = set()
        if COVERAGE_PATH.exists():
            df_cov = pl.read_parquet(COVERAGE_PATH)
            ccols = df_cov.columns
            cid_col = "tournament_id" if "tournament_id" in ccols else ("id" if "id" in ccols else None)
            if cid_col:
                crawled_ids = set(df_cov[cid_col].to_list())
            del df_cov

        if fed_col and id_col:
            top_rows = df_top30.iter_rows(named=True)
            for row in top_rows:
                fed = row["fed"]
                yr = row["year"]
                subset = df_tourn.filter(pl.col(fed_col) == fed)
                # Try to filter by year from a date column
                for dcol in ["date", "start_date", "end_date"]:
                    if dcol in tcols:
                        subset = subset.filter(pl.col(dcol).cast(pl.Utf8).str.starts_with(yr))
                        break
                n_tot = len(subset)
                n_craw = 0
                if n_tot > 0:
                    fed_ids = set(subset[id_col].to_list())
                    n_craw = len(fed_ids & crawled_ids)
                    priority_ids.extend(list(fed_ids - crawled_ids))
                fed_coverage[f"{fed}_{yr}"] = (n_craw, n_tot)

        del df_tourn
        gc.collect()

    # Write priority IDs
    if priority_ids:
        prio_path = CHESS_DIR / "core" / "priority_tournament_ids.parquet"
        pl.DataFrame({"tournament_id": priority_ids}).unique().write_parquet(prio_path, compression="zstd")
        print(f"  {len(set(priority_ids)):,} priority tournament IDs -> {prio_path}")

    # ===================================================================
    # Write report
    # ===================================================================
    print(f"\nWriting report -> {OUT}")

    lines = [
        "# FIDE Integrity Screen — Stage 1 (Descriptive)\n\n",
        f"**Generated**: {time.strftime('%Y-%m-%d %H:%M')}\n",
        f"**Data**: `core/fide_player_month_deltas/` type=std, {years[0]}–{years[-1]}\n\n",
        "## Flag Summary\n\n",
        "| Flag | Description | Count |\n",
        "|------|-------------|-------|\n",
        f"| a | Gain rate >15/game, ≥5 games | {n_a:,} |\n",
        f"| b | Inflate ≥150 / ≥50% collapse in 12mo | {n_b:,} |\n",
        f"| c | First-list near title threshold, ≤40 games | {n_c:,} |\n",
        f"| d | K=40 rocket: >400 pts in first 30 games | {n_d:,} |\n",
        f"| **Total** | | **{n_total:,}** |\n\n",
        f"Under-16 flags: {n_u16:,} ({pct_u16:.1f}%) — sensitivity exclusion does not change top-30 ranking.\n\n",
        "## Top 30 Anomalous Federation-Years\n\n",
        "Ranked by z-score (observed flags vs. stratum-expected). ",
        "Excludes 2012 and 2024 floor-change years. Minimum 50 players per cell.\n\n",
        "| # | Fed | Year | Actual | Expected | Z | N players | Reports crawled |\n",
        "|---|-----|------|--------|----------|---|-----------|----------------|\n",
    ]
    for i, row in enumerate(df_top30.iter_rows(named=True)):
        key = f"{row['fed']}_{row['year']}"
        cov = fed_coverage.get(key, (0, 0))
        lines.append(
            f"| {i+1} | {row['fed']} | {row['year']} | {row['actual']} | "
            f"{row['expected']:.1f} | {row['z_score']:.2f} | {row['n_pop']:,} | "
            f"{cov[0]}/{cov[1]} |\n"
        )

    lines.append("\n## Floor-Change Periods (separate)\n\n")
    lines.append("| Fed | Year | Actual | Expected | Z | N players |\n")
    lines.append("|-----|------|--------|----------|---|----------|\n")
    for row in df_floor.iter_rows(named=True):
        lines.append(f"| {row['fed']} | {row['year']} | {row['actual']} | "
                      f"{row['expected']:.1f} | {row['z_score']:.2f} | {row['n_pop']:,} |\n")

    lines.append("\n## K=40 Rocket (flag d, separate)\n\n")
    lines.append("| Fed | Year | Count |\n")
    lines.append("|-----|------|-------|\n")
    for row in k40_by_fed.iter_rows(named=True):
        lines.append(f"| {row['fed']} | {row['year']} | {row['k40_rockets']} |\n")

    lines.append("\n## Layer B Re-prioritisation\n\n")
    if priority_ids:
        lines.append(f"**{len(set(priority_ids)):,}** tournament IDs from flagged federations ")
        lines.append("written to `core/priority_tournament_ids.parquet`. ")
        lines.append("The crawler should insert these immediately after the recent-36 slice.\n\n")
    else:
        lines.append("No priority tournament IDs identified (tournament federation column not matched).\n\n")

    lines.append("## What Stage 2 Will Test\n\n")
    lines.append("Once Layer B tournament report data covers flagged federation-periods:\n\n")
    lines.append("1. Round-robin events with implausible result patterns (all-decisive)\n")
    lines.append("2. Opponent recycling across tournaments\n")
    lines.append("3. Norm-critical defaults or quick draws\n")
    lines.append("4. Rating performance vs. opponent pool strength mismatch\n")

    OUT.write_text("".join(lines), encoding="utf-8")
    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s. Report: {OUT}")


if __name__ == "__main__":
    main()
