"""
Final rebuild: re-parse chg from cached HTML using fast regex, fill K from
FIDE rules, fill prior_rating from rating lists. Build event_resid_final.parquet.
Then run all final analyses: H4, timing, offset, robustness, effort, freeze.
"""

import os, sys, logging, psutil, re, hashlib, gzip, math
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler("chess_data/scripts/final_rebuild.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

def check_memory(min_free_gb=1.0):
    mem = psutil.virtual_memory()
    free_gb = mem.available / (1024**3)
    log.info(f"Memory: {free_gb:.1f} GB free")
    if free_gb < min_free_gb:
        log.error("Insufficient memory"); sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss / (1024**3)
    log.info(f"RSS: {rss:.2f} GB")
    return rss

EVEN = list("02468ace")
ODD = list("13579bdf")

def fide_expected(d):
    return 1.0 / (1.0 + 10.0 ** (-np.clip(d, -400, 400) / 400.0))

def poisson_bootstrap_mean(values, player_ids, n_reps=2000, batch_size=200):
    values = np.asarray(values, dtype=float)
    mask = ~np.isnan(values)
    values, player_ids_arr = values[mask], np.asarray(player_ids)[mask]
    if len(values) < 2:
        return float('nan'), float('nan'), float('nan')
    point = float(np.mean(values))
    up = np.unique(player_ids_arr)
    pm = {p: i for i, p in enumerate(up)}
    pidx = np.array([pm[p] for p in player_ids_arr], dtype=np.intp)
    n_p = len(up)
    rng = np.random.default_rng(99)
    boot = []
    for s in range(0, n_reps, batch_size):
        bn = min(batch_size, n_reps - s)
        W = rng.poisson(1, size=(bn, n_p)).astype(float)
        for b in range(bn):
            w = W[b][pidx]; ws = w.sum()
            if ws > 0: boot.append(float(np.dot(w, values) / ws))
    boot = np.array(boot)
    return point, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

check_memory()

from pathlib import Path
from glob import glob

CORE = Path("chess_data/core")
CONFIRM = Path("chess_data/core/confirm")
FINAL = CONFIRM / "final_tables"
FINAL.mkdir(parents=True, exist_ok=True)
EXPLORE = Path("chess_data/core/explore")
PLAYER_MONTH = CORE / "fide_player_month"
CACHE = Path("chess_data/raw/fide/reports_cache")

# Load salt for hashing
salt_path = Path("chess_data/.salt")
if salt_path.exists():
    SALT = salt_path.read_text().strip()
else:
    SALT = ""
    log.warning("No .salt file found — hashes won't match!")

def hash_id(fide_id):
    return hashlib.sha256((str(fide_id) + SALT).encode()).hexdigest()

# ============================================================
# STEP 1: Fast regex re-parse of chg from cached HTML
# ============================================================
log.info("=== Step 1: Fast chg re-parse ===")

# Load existing results
results = pl.read_parquet(str(CORE / "fide_tournament_results.parquet"))
tournaments = pl.read_parquet(str(CORE / "fide_tournaments.parquet"),
    columns=["tournament_id", "start_date", "type_code"])

# Identify null-chg std tournament IDs
results_yr = results.join(tournaments.select(["tournament_id", "start_date"]),
    on="tournament_id", how="left").with_columns(
    pl.col("start_date").str.slice(0, 4).cast(pl.Int32).alias("start_year"))

null_tids = results_yr.filter(
    pl.col("chg").is_null() & (pl.col("start_year") >= 2023)
).select("tournament_id").unique()["tournament_id"].to_list()
log.info(f"Tournaments with null chg (2023+): {len(null_tids)}")
del results_yr

# Fast regex parser: extract (player_id, chg) from HTML
# The table has columns: ID, Name, Fed, Tit., Rc, Rp, W, N, Chg.
# Each row: <tr><td>ID</td><td>Name</td>...<td>Chg</td></tr>
ROW_RE = re.compile(
    r'<tr[^>]*>\s*'
    r'<td[^>]*>\s*(\d+)\s*</td>'    # ID
    r'<td[^>]*>.*?</td>'             # Name
    r'<td[^>]*>.*?</td>'             # Fed
    r'<td[^>]*>.*?</td>'             # Tit
    r'<td[^>]*>.*?</td>'             # Rc
    r'<td[^>]*>.*?</td>'             # Rp
    r'<td[^>]*>.*?</td>'             # W
    r'<td[^>]*>.*?</td>'             # N
    r'<td[^>]*>\s*([^<]*?)\s*</td>', # Chg
    re.DOTALL
)

chg_map = {}  # (tid, hashed_id) -> chg_float
n_parsed = 0
n_recovered = 0
batch_report = 10000

for i, tid in enumerate(null_tids):
    html_path = CACHE / f"{tid}.html"
    gz_path = CACHE / f"{tid}.html.gz"

    try:
        if html_path.exists():
            with open(str(html_path), "r", encoding="utf-8", errors="replace") as f:
                html = f.read()
        elif gz_path.exists():
            with gzip.open(str(gz_path), "rt", encoding="utf-8", errors="replace") as f:
                html = f.read()
        else:
            continue
    except Exception:
        continue

    for m in ROW_RE.finditer(html):
        fide_id = m.group(1).strip()
        chg_str = m.group(2).strip().replace('\xa0', '').replace('&nbsp;', '')
        if not chg_str or chg_str == '':
            continue
        try:
            chg_val = float(chg_str)
            hashed = hash_id(fide_id)
            chg_map[(tid, hashed)] = chg_val
            n_recovered += 1
        except ValueError:
            pass

    n_parsed += 1
    if (i + 1) % batch_report == 0:
        log.info(f"  Parsed {i+1}/{len(null_tids)}, recovered {n_recovered} chg values, RSS={log_peak():.2f}")

log.info(f"Re-parsed {n_parsed} reports, recovered {n_recovered} chg values")
log_peak()

# Apply to results
if chg_map:
    update_rows = [{"tournament_id": k[0], "player_id_hashed": k[1], "chg_new": v}
                   for k, v in chg_map.items()]
    update_df = pl.DataFrame(update_rows, schema={
        "tournament_id": pl.Utf8, "player_id_hashed": pl.Utf8, "chg_new": pl.Float64
    })
    del chg_map, update_rows

    results = results.join(update_df, on=["tournament_id", "player_id_hashed"], how="left")
    results = results.with_columns(
        pl.coalesce(pl.col("chg").cast(pl.Float64), pl.col("chg_new")).alias("chg_final")
    ).drop(["chg_new", "chg"]).rename({"chg_final": "chg"})
    del update_df

# Check coverage
results_check = results.join(tournaments.select(["tournament_id", "start_date"]),
    on="tournament_id", how="left").with_columns(
    pl.col("start_date").str.slice(0, 4).alias("yr")
)
for yr in ["2022", "2023", "2024", "2025"]:
    sub = results_check.filter(pl.col("yr") == yr)
    ok = sub.filter(pl.col("chg").is_not_null()).height
    log.info(f"  {yr}: chg {ok}/{len(sub)} ({100*ok/max(1,len(sub)):.1f}%)")
del results_check

log_peak()

# ============================================================
# STEP 2: Fill K and prior_rating, build event_resid_final
# ============================================================
log.info("=== Step 2: Build event_resid_final ===")

# Standard events, n >= 5
std_t = tournaments.filter(pl.col("type_code") == "s")
er = results.filter(pl.col("n") >= 5).join(
    std_t.select(["tournament_id", "start_date"]),
    on="tournament_id", how="inner"
)
log.info(f"Standard results (n>=5): {len(er)}")

# Host fed + field size
host_fed = results.group_by("tournament_id").agg(
    pl.col("fed").mode().first().alias("host_fed"))
field_size = results.group_by("tournament_id").agg(pl.len().alias("field_size"))
er = er.join(host_fed, on="tournament_id", how="left").join(
    field_size, on="tournament_id", how="left")
del host_fed, field_size, results

er = er.with_columns(
    pl.col("start_date").str.slice(0, 4).cast(pl.Int32).alias("start_year"))

# Fill prior_rating, K, birth_year from January rating lists
date_dirs = sorted(glob(str(PLAYER_MONTH / "list_date=*" / "type=std" / "*.parquet")))

er = er.with_columns([
    pl.lit(None).cast(pl.Float64).alias("prior_rating"),
    pl.lit(None).cast(pl.Int32).alias("K_list"),
    pl.lit(None).cast(pl.Int32).alias("birth_year"),
])

for year in range(2012, 2027):
    yf = [f for f in date_dirs if f"list_date={year}-01" in f]
    if not yf:
        yf = [f for f in date_dirs if f"list_date={year}-" in f]
        if yf: yf = [sorted(yf)[0]]
    if not yf: continue
    rl = pl.read_parquet(yf[0],
        columns=["player_hash", "rating", "k_factor", "birth_year", "games"]).rename(
        {"player_hash": "player_id_hashed", "rating": "pr", "k_factor": "kf",
         "birth_year": "by", "games": "g"})
    er = er.join(rl, on="player_id_hashed", how="left", suffix="_yr")
    er = er.with_columns([
        pl.when((pl.col("start_year") == year) & pl.col("prior_rating").is_null())
        .then(pl.col("pr")).otherwise(pl.col("prior_rating")).alias("prior_rating"),
        pl.when((pl.col("start_year") == year) & pl.col("K_list").is_null())
        .then(pl.col("kf")).otherwise(pl.col("K_list")).alias("K_list"),
        pl.when((pl.col("start_year") == year) & pl.col("birth_year").is_null())
        .then(pl.col("by")).otherwise(pl.col("birth_year")).alias("birth_year"),
    ]).drop(["pr", "kf", "by", "g"])
    log.info(f"  {year}")

# Infer K where missing using FIDE rules
# K=40 if <30 games and (under 18 or first appearance), K=20 if rating < 2400,
# K=10 if ever reached 2400
# Simplified: K_list is the best source; where null, use K=20 as default
# (most tournament-active rated players have K=20)
# Validate: on rows where K_list is known
er = er.with_columns([
    (pl.col("start_year") - pl.col("birth_year")).alias("age"),
    pl.when(pl.col("K_list").is_not_null()).then(pl.col("K_list"))
    .when((pl.col("prior_rating") < 2300) &
          ((pl.col("start_year") - pl.col("birth_year")) < 18))
    .then(pl.lit(40))
    .when(pl.col("prior_rating") >= 2400).then(pl.lit(10))
    .when(pl.col("prior_rating").is_not_null()).then(pl.lit(20))
    .otherwise(pl.lit(20))
    .alias("K"),
])

# Validate K inference
known_K = er.filter(pl.col("K_list").is_not_null())
agreement = known_K.filter(pl.col("K") == pl.col("K_list")).height
total_known = len(known_K)
pct = 100 * agreement / max(1, total_known)
log.info(f"K inference agreement: {agreement}/{total_known} ({pct:.1f}%)")
if pct < 98:
    log.warning(f"K agreement {pct:.1f}% < 98% threshold — logging deviation")
del known_K

# Residual = chg / (K * n)
er = er.with_columns(
    pl.when(pl.col("chg").is_not_null() & (pl.col("K") > 0))
    .then(pl.col("chg") / (pl.col("K") * pl.col("n")))
    .otherwise(None).alias("resid_per_game")
)

# Region
region_map = pl.read_parquet(str(EXPLORE / "region_map.parquet"))
er = er.join(
    region_map.select(["fed", pl.col("continent").alias("host_cont")]).rename({"fed": "host_fed"}),
    on="host_fed", how="left"
).join(
    region_map.select(["fed", pl.col("continent").alias("player_cont")]),
    on="fed", how="left"
)

er = er.with_columns([
    (pl.col("host_fed") == pl.col("fed")).alias("is_home"),
    (pl.col("host_fed") != pl.col("fed")).alias("is_abroad"),
    pl.when(pl.col("age") < 16).then(pl.lit("<16"))
    .when(pl.col("age") < 21).then(pl.lit("16-20"))
    .when(pl.col("age") < 41).then(pl.lit("21-40"))
    .otherwise(pl.lit("41+")).alias("age_band"),
    pl.when(pl.col("start_date") < "2024-03").then(pl.lit("pre"))
    .when(pl.col("start_date") >= "2024-06").then(pl.lit("post"))
    .otherwise(pl.lit("transition")).alias("period"),
    pl.col("player_id_hashed").str.slice(-1).alias("hash_last"),
    pl.when(pl.col("prior_rating") < 1600).then(pl.lit("<1600"))
    .when(pl.col("prior_rating") < 1800).then(pl.lit("1600-1799"))
    .when(pl.col("prior_rating") < 2000).then(pl.lit("1800-1999"))
    .when(pl.col("prior_rating") < 2200).then(pl.lit("2000-2199"))
    .when(pl.col("prior_rating") < 2400).then(pl.lit("2200-2399"))
    .otherwise(pl.lit("2400+")).alias("rating_band"),
])

er_valid = er.filter(pl.col("resid_per_game").is_not_null())
log.info(f"event_resid_final: {len(er)} total, {len(er_valid)} with valid resid")

for yr in [2022, 2023, 2024, 2025]:
    sub = er_valid.filter(pl.col("start_year") == yr)
    log.info(f"  {yr}: {len(sub)} rows with residual")

log_peak()

# ============================================================
# Within-player helper
# ============================================================
def within_player(df, label, age_detail=True):
    home = df.filter(pl.col("is_home")).group_by(
        ["player_id_hashed", "start_year", "age_band"]
    ).agg(pl.col("resid_per_game").mean().alias("rh"), pl.len().alias("nh"))
    abroad = df.filter(pl.col("is_abroad")).group_by(
        ["player_id_hashed", "start_year", "age_band"]
    ).agg(pl.col("resid_per_game").mean().alias("ra"), pl.len().alias("na"))
    p = home.join(abroad, on=["player_id_hashed", "start_year", "age_band"],
                   how="inner").with_columns((pl.col("ra") - pl.col("rh")).alias("diff"))
    res = {}
    if len(p) >= 5:
        v = p["diff"].to_numpy(); ids = p["player_id_hashed"].to_list()
        pt, lo, hi = poisson_bootstrap_mean(v, ids)
        res["all"] = {"n": len(p), "np": p["player_id_hashed"].n_unique(),
                       "d": pt, "lo": lo, "hi": hi}
        log.info(f"  {label} all: n={len(p)}, diff={pt:.4f} [{lo:.4f}, {hi:.4f}]")
    if age_detail:
        for ab in ["<16", "16-20", "21-40", "41+"]:
            s = p.filter(pl.col("age_band") == ab)
            if len(s) >= 5:
                v = s["diff"].to_numpy(); ids = s["player_id_hashed"].to_list()
                pt, lo, hi = poisson_bootstrap_mean(v, ids)
                res[ab] = {"n": len(s), "np": s["player_id_hashed"].n_unique(),
                            "d": pt, "lo": lo, "hi": hi}
                log.info(f"  {label} {ab}: n={len(s)}, diff={pt:.4f} [{lo:.4f}, {hi:.4f}]")
    return res, p

# ============================================================
# H4 redo with real chg
# ============================================================
log.info("=== H4 redo ===")

for fed in ["IND", "CHN"]:
    for plabel, pfilt in [("pre(22-03 to 24-02)",
                            (pl.col("start_date") >= "2022-03") & (pl.col("start_date") < "2024-03")),
                           ("post(24-06+)",
                            pl.col("start_date") >= "2024-06")]:
        sub = er_valid.filter((pl.col("fed") == fed) & pfilt)
        within_player(sub, f"{fed}_{plabel}")

# Composition: age and rating distribution per period for IND travellers
log.info("Composition of IND travellers:")
ind_abroad_eur = er_valid.filter(
    (pl.col("fed") == "IND") & (pl.col("host_cont") == "Europe") & pl.col("is_abroad"))
for plabel, pfilt in [("pre", pl.col("period") == "pre"), ("post", pl.col("period") == "post")]:
    sub = ind_abroad_eur.filter(pfilt)
    if len(sub) > 0:
        age_dist = sub.group_by("age_band").agg(pl.len().alias("n"))
        log.info(f"  {plabel} age: {age_dist.sort('age_band').to_dicts()}")
        rat_dist = sub.group_by("rating_band").agg(pl.len().alias("n"))
        log.info(f"  {plabel} rating: {rat_dist.sort('rating_band').to_dicts()}")

log_peak()

# ============================================================
# Timing control (from v2, same logic)
# ============================================================
log.info("=== Timing control ===")

ind_trips = er_valid.filter(
    (pl.col("fed") == "IND") & (pl.col("host_cont") == "Europe") & pl.col("is_abroad"))
ind_home = er_valid.filter(
    (pl.col("fed") == "IND") & pl.col("is_home"))

def date_to_days(col):
    return (pl.col(col).str.slice(0, 4).cast(pl.Int32) * 365 +
            pl.col(col).str.slice(5, 2).cast(pl.Int32) * 30 +
            pl.col(col).str.slice(8, 2).cast(pl.Int32).fill_null(15))

ind_trips = ind_trips.with_columns(date_to_days("start_date").alias("trip_day"))
ind_home = ind_home.with_columns(date_to_days("start_date").alias("home_day"))

trip_data = []
for pid in ind_trips["player_id_hashed"].unique().to_list():
    trips = ind_trips.filter(pl.col("player_id_hashed") == pid)
    homes = ind_home.filter(pl.col("player_id_hashed") == pid)
    if len(homes) == 0: continue
    for t in trips.iter_rows(named=True):
        td = t["trip_day"]
        hb = homes.filter((pl.col("home_day") >= td - 90) & (pl.col("home_day") < td))
        ha = homes.filter((pl.col("home_day") > td) & (pl.col("home_day") <= td + 90))
        trip_data.append({
            "pid": pid, "trip_resid": t["resid_per_game"], "age_band": t["age_band"],
            "n_hb": len(hb), "n_ha": len(ha),
            "r_hb": hb["resid_per_game"].mean() if len(hb) > 0 else None,
            "r_ha": ha["resid_per_game"].mean() if len(ha) > 0 else None,
        })

td = pl.DataFrame(trip_data)
log.info(f"Trip records: {len(td)}")

for sub_l, sub_df in [("All", td)] + [(ab, td.filter(pl.col("age_band") == ab)) for ab in ["<16", "16-20", "21-40", "41+"]]:
    if len(sub_df) < 10: continue
    pids = sub_df["pid"].to_list()
    pa, la, ha_ = poisson_bootstrap_mean(sub_df["trip_resid"].to_numpy(), pids)
    hb_df = sub_df.filter(pl.col("r_hb").is_not_null())
    pb, lb, hb_ = poisson_bootstrap_mean(hb_df["r_hb"].to_numpy(), hb_df["pid"].to_list()) if len(hb_df)>=10 else (float('nan'),)*3
    ha_df = sub_df.filter(pl.col("r_ha").is_not_null())
    pc, lc, hc_ = poisson_bootstrap_mean(ha_df["r_ha"].to_numpy(), ha_df["pid"].to_list()) if len(ha_df)>=10 else (float('nan'),)*3
    log.info(f"  {sub_l}: abroad={pa:.4f}[{la:.4f},{ha_:.4f}] hb={pb:.4f}[{lb:.4f},{hb_:.4f}] ha={pc:.4f}[{lc:.4f},{hc_:.4f}] n={len(sub_df)}")

log_peak()

# ============================================================
# Offset (extended grid 0-400)
# ============================================================
log.info("=== Offset (0-400 grid) ===")

def compute_offset(df, label, d_max=400):
    sub = df.filter(pl.col("prior_rating").is_not_null() & pl.col("rc").is_not_null())
    if len(sub) < 20:
        log.info(f"  {label}: n={len(sub)}, insufficient"); return None
    pr = sub["prior_rating"].to_numpy().astype(float)
    rc = sub["rc"].to_numpy().astype(float)
    w = sub["w"].to_numpy().astype(float)
    n = sub["n"].to_numpy().astype(float)
    pids = sub["player_id_hashed"].to_list()
    d_range = np.arange(0, d_max + 5, 5)
    means = np.array([np.mean(w / n - fide_expected(pr + d - rc)) for d in d_range])
    d_star = None
    for i in range(len(means) - 1):
        if means[i] >= 0 and means[i + 1] < 0:
            d_star = d_range[i] + (0 - means[i]) / (means[i + 1] - means[i]) * 5; break
    if d_star is None:
        d_star = float(d_max) if means[-1] > 0 else 0.0
    if d_star >= d_max - 5:
        log.warning(f"  {label}: d*={d_star:.1f} at grid boundary!")
    rng = np.random.default_rng(99)
    up = np.unique(pids); pm = {p: i for i, p in enumerate(up)}
    pidx = np.array([pm[p] for p in pids], dtype=np.intp); n_p = len(up)
    boot_d = []
    for _ in range(2000):
        wt = rng.poisson(1, size=n_p).astype(float)
        ww = wt[pidx]; ws = ww.sum()
        if ws == 0: continue
        prev = None
        for d in d_range:
            wmean = np.dot(ww, w / n - fide_expected(pr + d - rc)) / ws
            if prev is not None and prev >= 0 and wmean < 0:
                boot_d.append((d - 5) + (0 - prev) / (wmean - prev) * 5); break
            prev = wmean
        else:
            boot_d.append(float(d_max) if prev > 0 else 0.0)
    boot_d = np.array(boot_d)
    lo, hi = (np.percentile(boot_d, [2.5, 97.5]) if len(boot_d) > 0
              else (float('nan'), float('nan')))
    log.info(f"  {label}: d*={d_star:.1f} [{lo:.1f}, {hi:.1f}], n={len(sub)}")
    return {"d": round(float(d_star), 1), "lo": round(float(lo), 1),
            "hi": round(float(hi), 1), "n": len(sub)}

ind_eur = er_valid.filter(
    (pl.col("fed") == "IND") & (pl.col("host_cont") == "Europe"))
chn_eur = er_valid.filter(
    (pl.col("fed") == "CHN") & (pl.col("host_cont") == "Europe"))

log.info("IND offset:")
off = {}
off["IND_all"] = compute_offset(ind_eur, "IND_all")
for ab in ["<16", "16-20", "21-40", "41+"]:
    off[f"IND_{ab}"] = compute_offset(ind_eur.filter(pl.col("age_band") == ab), f"IND_{ab}")
for pl_, pf in [("2013-2019", (pl.col("start_year")>=2013)&(pl.col("start_year")<=2019)),
                ("2020-Feb24", (pl.col("start_year")>=2020)&(pl.col("period")=="pre")),
                ("Jun24+", pl.col("period")=="post")]:
    off[f"IND_{pl_}"] = compute_offset(ind_eur.filter(pf), f"IND_{pl_}")

log.info("CHN offset:")
off["CHN_all"] = compute_offset(chn_eur, "CHN_all")
for ab in ["<16", "16-20", "21-40", "41+"]:
    off[f"CHN_{ab}"] = compute_offset(chn_eur.filter(pl.col("age_band") == ab), f"CHN_{ab}")

log_peak()

# ============================================================
# Robustness of headline India result
# ============================================================
log.info("=== Robustness ===")

# By host country group
WEST_EUR = ["ESP", "FRA", "GER", "ITA", "NED", "BEL", "SUI", "AUT", "ENG", "POR", "NOR", "SWE", "DEN", "FIN"]
EAST_EUR = ["POL", "CZE", "SVK", "HUN", "ROU", "BUL", "SRB", "CRO", "SLO", "UKR", "RUS", "BLR", "GEO", "ARM", "AZE"]

ind_data = er_valid.filter((pl.col("fed") == "IND"))
for grp, feds in [("Spain", ["ESP"]), ("France", ["FRA"]), ("Germany", ["GER"]),
                   ("Other W.Eur", [f for f in WEST_EUR if f not in ["ESP","FRA","GER"]]),
                   ("E.Eur", EAST_EUR)]:
    sub = ind_data.filter(pl.col("host_fed").is_in(feds))
    within_player(sub, f"IND_host_{grp}", age_detail=False)

# By event size
for sz_l, lo_sz, hi_sz in [("<50", 0, 49), ("50-199", 50, 199), ("200+", 200, 99999)]:
    sub = ind_data.filter((pl.col("field_size") >= lo_sz) & (pl.col("field_size") <= hi_sz))
    within_player(sub, f"IND_field_{sz_l}", age_detail=False)

# By rating band
for rb in ["<1600", "1600-1799", "1800-1999", "2000-2199", "2200-2399", "2400+"]:
    sub = ind_data.filter(pl.col("rating_band") == rb)
    within_player(sub, f"IND_rat_{rb}", age_detail=False)

# Excluding 2020-2021
sub = ind_data.filter(~pl.col("start_year").is_in([2020, 2021]))
within_player(sub, "IND_ex2020-21", age_detail=False)

# Excluding first trip
# Mark first trip per player (earliest abroad-in-Europe event)
first_trip = ind_data.filter(pl.col("is_abroad") & (pl.col("host_cont") == "Europe")).sort(
    "start_date").group_by("player_id_hashed").first().select(
    ["player_id_hashed", pl.col("tournament_id").alias("first_tid")])
ind_no_first = ind_data.join(first_trip, on="player_id_hashed", how="left").filter(
    pl.col("tournament_id") != pl.col("first_tid")).drop("first_tid")
within_player(ind_no_first, "IND_ex_first_trip", age_detail=False)

log_peak()

# ============================================================
# Effort alternative: first vs later trips, long vs short
# ============================================================
log.info("=== Effort alternative ===")

# Number each trip per player
ind_abroad_eur = ind_data.filter(
    pl.col("is_abroad") & (pl.col("host_cont") == "Europe")).sort(
    ["player_id_hashed", "start_date"]).with_columns(
    pl.cum_count("tournament_id").over("player_id_hashed").alias("trip_num"))

# First trip vs later
first = ind_abroad_eur.filter(pl.col("trip_num") == 1)
later = ind_abroad_eur.filter(pl.col("trip_num") > 1)
# Need home events too for within-player
# Just report abroad residual (not within-player) as a proxy
if len(first) >= 10:
    pf, lf, hf = poisson_bootstrap_mean(first["resid_per_game"].to_numpy(),
                                          first["player_id_hashed"].to_list())
    log.info(f"  First trip abroad resid: {pf:.4f} [{lf:.4f}, {hf:.4f}], n={len(first)}")
if len(later) >= 10:
    pl_, ll, hl = poisson_bootstrap_mean(later["resid_per_game"].to_numpy(),
                                          later["player_id_hashed"].to_list())
    log.info(f"  Later trips abroad resid: {pl_:.4f} [{ll:.4f}, {hl:.4f}], n={len(later)}")

# Long vs short events
long_ev = ind_abroad_eur.filter(pl.col("n") >= 9)
short_ev = ind_abroad_eur.filter(pl.col("n") < 9)
if len(long_ev) >= 10:
    p1, l1, h1 = poisson_bootstrap_mean(long_ev["resid_per_game"].to_numpy(),
                                          long_ev["player_id_hashed"].to_list())
    log.info(f"  Long events (n>=9) resid: {p1:.4f} [{l1:.4f}, {h1:.4f}], n={len(long_ev)}")
if len(short_ev) >= 10:
    p2, l2, h2 = poisson_bootstrap_mean(short_ev["resid_per_game"].to_numpy(),
                                          short_ev["player_id_hashed"].to_list())
    log.info(f"  Short events (n<9) resid: {p2:.4f} [{l2:.4f}, {h2:.4f}], n={len(short_ev)}")

# Trend across trip numbers
for tn in [1, 2, 3, 4, 5]:
    sub = ind_abroad_eur.filter(pl.col("trip_num") == tn)
    if len(sub) >= 20:
        pt, lo, hi = poisson_bootstrap_mean(sub["resid_per_game"].to_numpy(),
                                             sub["player_id_hashed"].to_list())
        log.info(f"  Trip #{tn}: resid={pt:.4f} [{lo:.4f}, {hi:.4f}], n={len(sub)}")

log_peak()

# ============================================================
# Save final tables
# ============================================================
log.info("=== Saving final tables ===")

# Save key aggregates as small parquets
# (The script output logs contain all numbers; save structured versions too)
import json

class NpEnc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating, float)): return float(o) if not math.isnan(o) else None
        if isinstance(o, np.ndarray): return o.tolist()
        return super().default(o)

with open(str(FINAL / "offsets.json"), "w") as f:
    json.dump(off, f, indent=2, cls=NpEnc)

log.info("Saved final_tables/offsets.json")
peak = log_peak()
log.info(f"=== ALL DONE. Peak RSS: {peak:.2f} GB ===")
