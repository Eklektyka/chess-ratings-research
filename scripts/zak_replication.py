"""
Zak (2021) replication and decomposition — FAST version.
Key optimisations: polars group_by for FE demeaning, pre-computed int index arrays,
batch-vectorised bootstrap (200 reps at a time via matrix multiply).
"""
import os, sys, logging, psutil
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("chess_data/scripts/zak_replication.log", mode="w"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

def log_peak():
    rss = psutil.Process().memory_info().rss/1024**3; log.info(f"RSS: {rss:.2f} GB"); return rss

def fide_expected(d):
    return 1.0/(1.0+10.0**(-np.clip(d,-400,400)/400.0))

def fast_bootstrap_diff(v, w, a, pidx, n_p, n_reps=2000, bs=200):
    """Fast abroad-home difference bootstrap. Per-rep loop but vectorised dot products."""
    wa = w * a; wh = w * (1.0 - a)
    s_a = wa.sum(); s_h = wh.sum()
    if s_a == 0 or s_h == 0: return float('nan'), float('nan'), float('nan')
    point = float(np.dot(wa, v)/s_a - np.dot(wh, v)/s_h)
    # Pre-compute weighted values for fast dot
    v_wa = v * wa; v_wh = v * wh
    rng = np.random.default_rng(42); boot = []
    for s in range(0, n_reps, bs):
        bn = min(bs, n_reps - s)
        P = rng.poisson(1, size=(bn, n_p)).astype(np.float32)
        for b in range(bn):
            pw = P[b][pidx]  # (n_rows,) — gather, not full matrix
            sa = np.dot(pw, wa); sh = np.dot(pw, wh)
            if sa > 0 and sh > 0:
                boot.append(float(np.dot(pw, v_wa)/sa - np.dot(pw, v_wh)/sh))
    boot = np.array(boot)
    return point, float(np.percentile(boot,2.5)), float(np.percentile(boot,97.5))

from pathlib import Path; from glob import glob
CORE = Path("chess_data/core"); EXPLORE = Path("chess_data/core/explore")
PLAYER_MONTH = CORE/"fide_player_month"

# ============================================================
# Load & build
# ============================================================
log.info("Loading...")
results = pl.scan_parquet(str(CORE/"fide_tournament_results.parquet")).select(
    ["tournament_id","player_id_hashed","fed","rc","w","n","chg"]).filter(pl.col("n")>=5).collect()
tournaments = pl.read_parquet(str(CORE/"fide_tournaments.parquet"),
    columns=["tournament_id","start_date","type_code"]).filter(pl.col("type_code")=="s")
er = results.join(tournaments.select(["tournament_id","start_date"]),on="tournament_id",how="inner")
del results

hf = pl.scan_parquet(str(CORE/"fide_tournament_results.parquet")).group_by("tournament_id").agg(
    pl.col("fed").mode().first().alias("host_fed")).collect()
er = er.join(hf,on="tournament_id",how="left"); del hf

# Field composition (share from underrated-6)
UNDERRATED_6 = ["IND","CHN","UZB","KAZ","VIE","SRI"]
fc = pl.scan_parquet(str(CORE/"fide_tournament_results.parquet")).group_by("tournament_id").agg(
    pl.col("fed").is_in(UNDERRATED_6).mean().alias("share_u6")).collect()
er = er.join(fc,on="tournament_id",how="left"); del fc

er = er.with_columns([
    pl.col("start_date").str.slice(0,4).cast(pl.Int32).alias("year"),
    (pl.col("host_fed")!=pl.col("fed")).cast(pl.Float32).alias("abroad"),
])

# Fill K and prior_rating (year by year, fast)
date_dirs = sorted(glob(str(PLAYER_MONTH/"list_date=*"/"type=std"/"*.parquet")))
er = er.with_columns([pl.lit(None).cast(pl.Float64).alias("prior_rating"),
    pl.lit(None).cast(pl.Int32).alias("K")])
for year in range(2001,2027):
    yf = [f for f in date_dirs if f"list_date={year}-01" in f]
    if not yf:
        yf = [f for f in date_dirs if f"list_date={year}-" in f]
        if yf: yf = [sorted(yf)[0]]
    if not yf: continue
    rl = pl.read_parquet(yf[0],columns=["player_hash","rating","k_factor"]).rename(
        {"player_hash":"player_id_hashed","rating":"pr","k_factor":"kf"})
    er = er.join(rl,on="player_id_hashed",how="left",suffix="_yr")
    er = er.with_columns([
        pl.when((pl.col("year")==year)&pl.col("prior_rating").is_null()).then(pl.col("pr")).otherwise(pl.col("prior_rating")).alias("prior_rating"),
        pl.when((pl.col("year")==year)&pl.col("K").is_null()).then(pl.col("kf")).otherwise(pl.col("K")).alias("K"),
    ]).drop(["pr","kf"])

# Residual
er = er.with_columns(
    pl.when(pl.col("chg").is_not_null()&(pl.col("K")>0)).then(pl.col("chg")/(pl.col("K")*pl.col("n"))).otherwise(None).alias("resid_chg"))
pr=er["prior_rating"].to_numpy().astype(float); rc=er["rc"].to_numpy().astype(float)
ww=er["w"].to_numpy().astype(float); nn=er["n"].to_numpy().astype(float)
er = er.with_columns([pl.Series("resid_recon",ww/nn-fide_expected(pr-rc))])
er = er.with_columns(pl.coalesce("resid_chg","resid_recon").alias("resid"))
del pr,rc,ww,nn

# Region/group
region_map = pl.read_parquet(str(EXPLORE/"region_map.parquet"))
er = er.join(region_map.select(["fed",pl.col("continent").alias("player_cont")]),on="fed",how="left")
er = er.join(region_map.select(["fed",pl.col("continent").alias("host_cont")]).rename({"fed":"host_fed"}),on="host_fed",how="left")

ev = er.filter(pl.col("resid").is_not_null() & pl.col("host_fed").is_not_null() & ~pl.col("abroad").is_nan())
log.info(f"Rows with residual and valid abroad: {len(ev):,}")
log_peak()

# Coverage
log.info("=== Coverage ===")
cov = ev.group_by("year").agg([pl.len().alias("n"),
    pl.col("resid_chg").is_not_null().sum().alias("n_chg"),
    pl.col("K").is_not_null().sum().alias("n_K")]).sort("year")
for r in cov.iter_rows(named=True):
    log.info(f"  {r['year']}: n={r['n']:>8,} chg={100*r['n_chg']/r['n']:.0f}% K={100*r['n_K']/r['n']:.0f}%")

# ============================================================
# Prep numpy arrays once
# ============================================================
v_raw = ev["resid"].to_numpy().astype(np.float32)
w_raw = ev["n"].to_numpy().astype(np.float32)
a_raw = ev["abroad"].to_numpy().astype(np.float32)

# Critical: filter out NaN rows that slipped through polars null checks
good = ~np.isnan(v_raw) & ~np.isnan(a_raw) & ~np.isnan(w_raw) & (w_raw > 0)
log.info(f"NaN filter: {good.sum():,} good of {len(v_raw):,} ({100*good.sum()/len(v_raw):.1f}%)")

# Apply filter to polars DataFrame first, then extract
ev = ev.with_columns(pl.Series("_good", good))
ev = ev.filter(pl.col("_good")).drop("_good")

v = ev["resid"].to_numpy().astype(np.float32)
w = ev["n"].to_numpy().astype(np.float32)
a = ev["abroad"].to_numpy().astype(np.float32)
pids = ev["player_id_hashed"].to_list()
feds = ev["fed"].to_list()
years = ev["year"].to_numpy()

# Verify no NaN
assert not np.any(np.isnan(v)), "v still has NaN!"
assert not np.any(np.isnan(a)), "a still has NaN!"
log.info(f"After NaN filter: {len(v):,} rows, abroad={a.sum():.0f} home={(1-a).sum():.0f}")

# Build player index ONCE
up = np.unique(pids); pm = {p:i for i,p in enumerate(up)}
pidx = np.array([pm[p] for p in pids], dtype=np.int32); n_p = len(up)
log.info(f"Unique players: {n_p:,}")

# Player-FE demeaning via polars (vectorised, not a Python loop!)
log.info("Player-FE demeaning...")
ev_fe = ev.with_columns((pl.col("resid")*pl.col("n")).alias("wresid"))
pmeans = ev_fe.group_by("player_id_hashed").agg([
    pl.col("wresid").sum().alias("wr_sum"),
    pl.col("n").sum().cast(pl.Float64).alias("w_sum"),
]).with_columns((pl.col("wr_sum")/pl.col("w_sum")).alias("player_mean"))
ev_fe = ev_fe.join(pmeans.select(["player_id_hashed","player_mean"]),on="player_id_hashed",how="left")
v_fe = (ev_fe["resid"] - ev_fe["player_mean"]).to_numpy().astype(np.float32)
del ev_fe, pmeans
log.info("Player-FE demeaning done")

# Fed-FE demeaning via polars
log.info("Fed-FE demeaning...")
ev_ff = ev.with_columns((pl.col("resid")*pl.col("n")).alias("wresid"))
fmeans = ev_ff.group_by("fed").agg([
    pl.col("wresid").sum().alias("wr_sum"),
    pl.col("n").sum().cast(pl.Float64).alias("w_sum"),
]).with_columns((pl.col("wr_sum")/pl.col("w_sum")).alias("fed_mean"))
ev_ff = ev_ff.join(fmeans.select(["fed","fed_mean"]),on="fed",how="left")
v_ff = (ev_ff["resid"] - ev_ff["fed_mean"]).to_numpy().astype(np.float32)
del ev_ff, fmeans
log.info("Fed-FE demeaning done")
log_peak()

# ============================================================
# Step 2: Zak-style regressions
# ============================================================
log.info("=== Step 2: Regressions ===")

WINDOWS = [("all", None), ("2008-2015", (2008,2015)), ("2013-2023", (2013,2023))]

for wlabel, wrange in WINDOWS:
    if wrange:
        mask = (years >= wrange[0]) & (years <= wrange[1])
    else:
        mask = np.ones(len(v), dtype=bool)
    nm = mask.sum()
    log.info(f"\nWindow {wlabel} (n={nm:,})")

    # Subset arrays
    pidx_m = pidx[mask]; n_p_m = len(np.unique(pidx_m))
    # Reindex for subset
    up_m = np.unique(pidx_m); remap = np.full(n_p+1, -1, dtype=np.int32)
    for new_i, old_i in enumerate(up_m): remap[old_i] = new_i
    pidx_sub = remap[pidx_m]; n_p_sub = len(up_m)

    for spec, vv in [("no_FE", v[mask]), ("fed_FE", v_ff[mask]), ("player_FE", v_fe[mask])]:
        pt, lo, hi = fast_bootstrap_diff(vv, w[mask], a[mask], pidx_sub, n_p_sub)
        log.info(f"  {spec}: coef={pt:.5f} [{lo:.5f}, {hi:.5f}] = {pt:.4f} resid/game")

# Z2: European only
log.info("\n--- Z2: European federation only ---")
eur_mask = np.array([f in region_map.filter(pl.col("continent")=="Europe")["fed"].to_list() for f in feds])
for wlabel, wrange in WINDOWS:
    if wrange:
        mask = eur_mask & (years >= wrange[0]) & (years <= wrange[1])
    else:
        mask = eur_mask
    nm = mask.sum()
    if nm < 100: continue
    log.info(f"\nWindow {wlabel} EUR (n={nm:,})")
    pidx_m = pidx[mask]; up_m = np.unique(pidx_m)
    remap = np.full(n_p+1, -1, dtype=np.int32)
    for new_i, old_i in enumerate(up_m): remap[old_i] = new_i
    pidx_sub = remap[pidx_m]; n_p_sub = len(up_m)
    pt, lo, hi = fast_bootstrap_diff(v_fe[mask], w[mask], a[mask], pidx_sub, n_p_sub)
    log.info(f"  player_FE: coef={pt:.5f} [{lo:.5f}, {hi:.5f}]")

log_peak()

# ============================================================
# Step 3: Decomposition by federation group
# ============================================================
log.info("\n=== Step 3: Decomposition ===")

fed_groups = {}
for r in region_map.iter_rows(named=True):
    f, cont, sub = r["fed"], r["continent"], r["sub_region"]
    if f == "IND": fed_groups[f] = "India"
    elif f == "CHN": fed_groups[f] = "China"
    elif sub in ["South Asia","Central Asia"] and f!="IND": fed_groups[f] = "Other_S/C_Asia"
    elif sub in ["East Asia","Southeast Asia"] and f!="CHN": fed_groups[f] = "E/SE_Asia"
    elif sub == "West Asia": fed_groups[f] = "Middle_East"
    elif cont == "Europe": fed_groups[f] = "Europe"
    elif cont == "Africa": fed_groups[f] = "Africa"
    elif cont == "Americas": fed_groups[f] = "Americas"
    elif cont == "Oceania": fed_groups[f] = "Oceania"
    else: fed_groups[f] = "Other"

groups_arr = np.array([fed_groups.get(f,"Other") for f in feds])
total_abroad = (a==1).sum()

for grp in sorted(set(groups_arr)):
    gmask = groups_arr == grp
    n_abroad_g = int((gmask & (a==1)).sum())
    if n_abroad_g < 100: continue
    share = 100*n_abroad_g/total_abroad
    pidx_g = pidx[gmask]; up_g = np.unique(pidx_g)
    remap = np.full(n_p+1,-1,dtype=np.int32)
    for ni,oi in enumerate(up_g): remap[oi]=ni
    pt,lo,hi = fast_bootstrap_diff(v_fe[gmask],w[gmask],a[gmask],remap[pidx_g],len(up_g))
    log.info(f"  {grp:20s}: coef={pt:+.5f} [{lo:+.5f},{hi:+.5f}] abroad_share={share:.1f}% n_abroad={n_abroad_g:,}")

log_peak()

# ============================================================
# Step 4: Z3 and Z4
# ============================================================
log.info("\n=== Step 4: Z3 & Z4 ===")

# Z3: exclude UNDERRATED_6
u6_mask = np.array([f in UNDERRATED_6 for f in feds])
excl_mask = ~u6_mask
pidx_e = pidx[excl_mask]; up_e = np.unique(pidx_e)
remap = np.full(n_p+1,-1,dtype=np.int32)
for ni,oi in enumerate(up_e): remap[oi]=ni
pt_excl,lo_excl,hi_excl = fast_bootstrap_diff(v_fe[excl_mask],w[excl_mask],a[excl_mask],remap[pidx_e],len(up_e))
log.info(f"Z3 excl U6: coef={pt_excl:.5f} [{lo_excl:.5f},{hi_excl:.5f}]")

# Z4: control for field composition
su6 = ev["share_u6"].to_numpy().astype(np.float32)
su6 = np.nan_to_num(su6)
# Residualize share_u6 from resid: beta = cov(resid,su6)/var(su6) weighted
su6_wm = np.dot(w,su6)/w.sum(); v_wm = np.dot(w,v)/w.sum()
su6_d = su6-su6_wm; v_d = v-v_wm
beta = np.dot(w*su6_d,v_d)/np.dot(w*su6_d,su6_d)
v_ctrl = v - beta*su6
pidx_all = pidx; # reuse full index
pt_z4,lo_z4,hi_z4 = fast_bootstrap_diff(v_ctrl,w,a,pidx,n_p)
log.info(f"Z4 controlled: coef={pt_z4:.5f} [{lo_z4:.5f},{hi_z4:.5f}]")

# EUR players by field U6 share
log.info("\nEuropean players by field U6 share:")
for binl,lo_s,hi_s in [("0%",-0.01,0.001),("0-5%",0.001,0.05),("5%+",0.05,1.01)]:
    mask = eur_mask & (su6>=lo_s) & (su6<hi_s)
    if mask.sum() < 1000: continue
    pidx_m=pidx[mask]; up_m=np.unique(pidx_m)
    remap=np.full(n_p+1,-1,dtype=np.int32)
    for ni,oi in enumerate(up_m): remap[oi]=ni
    pt,lo,hi = fast_bootstrap_diff(v_fe[mask],w[mask],a[mask],remap[pidx_m],len(up_m))
    log.info(f"  {binl}: coef={pt:.5f} [{lo:.5f},{hi:.5f}] n={mask.sum():,}")

log_peak()

# ============================================================
# Step 5: Distance bands (European players)
# ============================================================
log.info("\n=== Step 5: Distance bands (EUR) ===")
host_conts = ev["host_cont"].to_list()
host_conts_arr = np.array(host_conts)

for dist_label, extra_mask_fn in [
    ("home", lambda: eur_mask & (a==0)),
    ("intra-Europe", lambda: eur_mask & (a==1) & (host_conts_arr=="Europe")),
    ("other continent", lambda: eur_mask & (a==1) & (host_conts_arr!="Europe") & (host_conts_arr!=None)),
]:
    mask = extra_mask_fn()
    if mask.sum() < 100: continue
    # For home, there's no abroad coefficient — just report mean resid
    if "home" in dist_label:
        mr = np.dot(w[mask], v_fe[mask])/w[mask].sum()
        log.info(f"  {dist_label}: mean FE resid={mr:.5f}, n={mask.sum():,}")
    else:
        # For abroad subsets we need home too — report mean abroad FE resid
        mr = np.dot(w[mask], v_fe[mask])/w[mask].sum()
        log.info(f"  {dist_label}: mean FE resid={mr:.5f}, n={mask.sum():,}")

log_peak()
log.info("\n=== VERDICTS ===")
# Pooled player-FE coef from "all" window
pt_pooled,_,_ = fast_bootstrap_diff(v_fe,w,a,pidx,n_p)
log.info(f"Z1 pooled player-FE: {pt_pooled:.5f} -> {'PASS' if pt_pooled>0 else 'FAIL'}")

# Z2: EUR player-FE
eur_up = np.unique(pidx[eur_mask])
remap=np.full(n_p+1,-1,dtype=np.int32)
for ni,oi in enumerate(eur_up): remap[oi]=ni
pt_eur,lo_eur,hi_eur = fast_bootstrap_diff(v_fe[eur_mask],w[eur_mask],a[eur_mask],remap[pidx[eur_mask]],len(eur_up))
z2_pass = (lo_eur<=0) or (hi_eur<=0.005)
log.info(f"Z2 EUR player-FE: {pt_eur:.5f} [{lo_eur:.5f},{hi_eur:.5f}] -> {'PASS' if z2_pass else 'FAIL'}")

z3_drop = 1.0 - pt_excl/pt_pooled if pt_pooled != 0 else float('nan')
log.info(f"Z3 drop: {100*z3_drop:.0f}% -> {'PASS' if z3_drop>=0.5 else 'FAIL'}")

z4_drop = 1.0 - pt_z4/pt_pooled if pt_pooled != 0 else float('nan')
log.info(f"Z4 drop: {100*z4_drop:.0f}% -> {'PASS' if z4_drop>=0.5 else 'FAIL'}")

log.info("\n=== DONE ===")
peak = log_peak()
log.info(f"Peak RSS: {peak:.2f} GB")
