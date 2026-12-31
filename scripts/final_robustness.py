"""
Final robustness checks and effort alternative. Uses the v2 data already in memory
pattern: load event_resid from both halves (reconstruct where chg missing).
"""
import os, sys, logging, psutil, math
import polars as pl
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("chess_data/scripts/final_robustness.log", mode="w"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

def check_memory(min_free_gb=1.0):
    mem = psutil.virtual_memory()
    log.info(f"Memory: {mem.available/1024**3:.1f} GB free")
    if mem.available/1024**3 < min_free_gb: log.error("OOM"); sys.exit(1)

def log_peak():
    rss = psutil.Process().memory_info().rss/1024**3
    log.info(f"RSS: {rss:.2f} GB"); return rss

def fide_expected(d):
    return 1.0/(1.0+10.0**(-np.clip(d,-400,400)/400.0))

def pb(values, pids, n_reps=2000, bs=200):
    v = np.asarray(values, dtype=float); m = ~np.isnan(v)
    v, pa = v[m], np.asarray(pids)[m]
    if len(v)<2: return float('nan'),float('nan'),float('nan')
    pt = float(np.mean(v))
    up = np.unique(pa); pm = {p:i for i,p in enumerate(up)}
    idx = np.array([pm[p] for p in pa], dtype=np.intp); n_p = len(up)
    rng = np.random.default_rng(99); boot=[]
    for s in range(0,n_reps,bs):
        bn = min(bs,n_reps-s); W = rng.poisson(1,size=(bn,n_p)).astype(float)
        for b in range(bn):
            w=W[b][idx]; ws=w.sum()
            if ws>0: boot.append(float(np.dot(w,v)/ws))
    boot = np.array(boot)
    return pt, float(np.percentile(boot,2.5)), float(np.percentile(boot,97.5))

check_memory()
from pathlib import Path
from glob import glob

CORE = Path("chess_data/core"); EXPLORE = Path("chess_data/core/explore")
CONFIRM = Path("chess_data/core/confirm"); FINAL = CONFIRM/"final_tables"
FINAL.mkdir(parents=True, exist_ok=True)
PLAYER_MONTH = CORE/"fide_player_month"

# Load results (std, n>=5) with chg
log.info("Loading...")
results = pl.scan_parquet(str(CORE/"fide_tournament_results.parquet")).select(
    ["tournament_id","player_id_hashed","fed","rc","w","n","chg"]).filter(pl.col("n")>=5).collect()
tournaments = pl.read_parquet(str(CORE/"fide_tournaments.parquet"),
    columns=["tournament_id","start_date","type_code","name","city"]).filter(pl.col("type_code")=="s")
er = results.join(tournaments.select(["tournament_id","start_date","name","city"]),
    on="tournament_id",how="inner")
del results

# Host fed + field size
hf = pl.scan_parquet(str(CORE/"fide_tournament_results.parquet")).group_by("tournament_id").agg(
    pl.col("fed").mode().first().alias("host_fed")).collect()
fs = pl.scan_parquet(str(CORE/"fide_tournament_results.parquet")).group_by("tournament_id").agg(
    pl.len().alias("field_size")).collect()
er = er.join(hf,on="tournament_id",how="left").join(fs,on="tournament_id",how="left")
del hf, fs
er = er.with_columns(pl.col("start_date").str.slice(0,4).cast(pl.Int32).alias("start_year"))

# Fill prior_rating and K from Jan lists
date_dirs = sorted(glob(str(PLAYER_MONTH/"list_date=*"/"type=std"/"*.parquet")))
er = er.with_columns([pl.lit(None).cast(pl.Float64).alias("prior_rating"),
    pl.lit(None).cast(pl.Int32).alias("K"), pl.lit(None).cast(pl.Int32).alias("birth_year")])
for year in range(2012,2027):
    yf = [f for f in date_dirs if f"list_date={year}-01" in f]
    if not yf:
        yf = [f for f in date_dirs if f"list_date={year}-" in f]
        if yf: yf = [sorted(yf)[0]]
    if not yf: continue
    rl = pl.read_parquet(yf[0],columns=["player_hash","rating","k_factor","birth_year"]).rename(
        {"player_hash":"player_id_hashed","rating":"pr","k_factor":"kf","birth_year":"by"})
    er = er.join(rl,on="player_id_hashed",how="left",suffix="_yr")
    er = er.with_columns([
        pl.when((pl.col("start_year")==year)&pl.col("prior_rating").is_null()).then(pl.col("pr")).otherwise(pl.col("prior_rating")).alias("prior_rating"),
        pl.when((pl.col("start_year")==year)&pl.col("K").is_null()).then(pl.col("kf")).otherwise(pl.col("K")).alias("K"),
        pl.when((pl.col("start_year")==year)&pl.col("birth_year").is_null()).then(pl.col("by")).otherwise(pl.col("birth_year")).alias("birth_year"),
    ]).drop(["pr","kf","by"])

er = er.with_columns([
    (pl.col("start_year")-pl.col("birth_year")).alias("age"),
    pl.when(pl.col("K").is_not_null()).then(pl.col("K"))
    .when((pl.col("prior_rating")<2300)&((pl.col("start_year")-pl.col("birth_year"))<18)).then(40)
    .when(pl.col("prior_rating")>=2400).then(10)
    .otherwise(20).alias("K_inf"),
])
# Residual: chg/(K*n) where chg exists, else w/n - E(pr-rc)
er = er.with_columns([
    pl.when(pl.col("chg").is_not_null()&(pl.col("K_inf")>0))
    .then(pl.col("chg")/(pl.col("K_inf")*pl.col("n")))
    .otherwise(None).alias("resid_chg"),
])
pr_np=er["prior_rating"].to_numpy().astype(float)
rc_np=er["rc"].to_numpy().astype(float)
w_np=er["w"].to_numpy().astype(float)
n_np=er["n"].to_numpy().astype(float)
resid_r = w_np/n_np - fide_expected(pr_np - rc_np)
er = er.with_columns(pl.Series("resid_recon",resid_r))
er = er.with_columns(pl.coalesce("resid_chg","resid_recon").alias("resid_per_game"))

rm = pl.read_parquet(str(EXPLORE/"region_map.parquet"))
er = er.join(rm.select(["fed",pl.col("continent").alias("host_cont")]).rename({"fed":"host_fed"}),
    on="host_fed",how="left")
er = er.with_columns([
    (pl.col("host_fed")==pl.col("fed")).alias("is_home"),
    (pl.col("host_fed")!=pl.col("fed")).alias("is_abroad"),
    pl.when(pl.col("age")<16).then(pl.lit("<16")).when(pl.col("age")<21).then(pl.lit("16-20"))
    .when(pl.col("age")<41).then(pl.lit("21-40")).otherwise(pl.lit("41+")).alias("age_band"),
    pl.when(pl.col("prior_rating")<1600).then(pl.lit("<1600")).when(pl.col("prior_rating")<1800).then(pl.lit("1600-1799"))
    .when(pl.col("prior_rating")<2000).then(pl.lit("1800-1999")).when(pl.col("prior_rating")<2200).then(pl.lit("2000-2199"))
    .when(pl.col("prior_rating")<2400).then(pl.lit("2200-2399")).otherwise(pl.lit("2400+")).alias("rating_band"),
])

ev = er.filter(pl.col("resid_per_game").is_not_null())
log.info(f"Event resid: {len(ev)} valid rows")
log_peak()

# Within-player helper
def wp(df, label, age_detail=False):
    h = df.filter(pl.col("is_home")).group_by(["player_id_hashed","start_year","age_band"]).agg(
        pl.col("resid_per_game").mean().alias("rh"))
    a = df.filter(pl.col("is_abroad")).group_by(["player_id_hashed","start_year","age_band"]).agg(
        pl.col("resid_per_game").mean().alias("ra"))
    p = h.join(a,on=["player_id_hashed","start_year","age_band"],how="inner").with_columns(
        (pl.col("ra")-pl.col("rh")).alias("diff"))
    if len(p)<5: log.info(f"  {label}: n={len(p)} insufficient"); return {}
    v=p["diff"].to_numpy(); ids=p["player_id_hashed"].to_list()
    pt,lo,hi = pb(v,ids)
    log.info(f"  {label}: n={len(p)}, diff={pt:.4f} [{lo:.4f}, {hi:.4f}]")
    return {"n":len(p),"d":pt,"lo":lo,"hi":hi}

# ============================================================
# Robustness of headline India result
# ============================================================
log.info("=== Robustness ===")
ind = ev.filter(pl.col("fed")=="IND")

WEST=["ESP","FRA","GER","ITA","NED","BEL","SUI","AUT","ENG","POR","NOR","SWE","DEN","FIN"]
EAST=["POL","CZE","SVK","HUN","ROU","BUL","SRB","CRO","SLO","UKR","RUS","BLR","GEO","ARM","AZE","MNE","MKD","BIH"]

for g,feds in [("Spain",["ESP"]),("France",["FRA"]),("Germany",["GER"]),
    ("Other_W_Eur",[f for f in WEST if f not in ["ESP","FRA","GER"]]),("E_Eur",EAST)]:
    wp(ind.filter(pl.col("host_fed").is_in(feds)), f"host_{g}")

for sl,lo_,hi_ in [("<50",0,49),("50-199",50,199),("200+",200,99999)]:
    wp(ind.filter((pl.col("field_size")>=lo_)&(pl.col("field_size")<=hi_)), f"field_{sl}")

for rb in ["<1600","1600-1799","1800-1999","2000-2199","2200-2399","2400+"]:
    wp(ind.filter(pl.col("rating_band")==rb), f"rat_{rb}")

wp(ind.filter(~pl.col("start_year").is_in([2020,2021])), "ex_2020-21")

# Excluding first trip
ft = ind.filter(pl.col("is_abroad")&(pl.col("host_cont")=="Europe")).sort("start_date").group_by(
    "player_id_hashed").first().select(["player_id_hashed",pl.col("tournament_id").alias("ft")])
ind_nf = ind.join(ft,on="player_id_hashed",how="left").filter(
    pl.col("tournament_id")!=pl.col("ft")).drop("ft")
wp(ind_nf, "ex_first_trip")

log_peak()

# ============================================================
# Effort alternative
# ============================================================
log.info("=== Effort alternative ===")
ind_abroad_eur = ind.filter(pl.col("is_abroad")&(pl.col("host_cont")=="Europe")).sort(
    ["player_id_hashed","start_date"]).with_columns(
    pl.cum_count("tournament_id").over("player_id_hashed").alias("trip_num"))

first_t = ind_abroad_eur.filter(pl.col("trip_num")==1)
later_t = ind_abroad_eur.filter(pl.col("trip_num")>1)
if len(first_t)>=10:
    pt,lo,hi = pb(first_t["resid_per_game"].to_numpy(), first_t["player_id_hashed"].to_list())
    log.info(f"  First trip: resid={pt:.4f} [{lo:.4f}, {hi:.4f}], n={len(first_t)}")
if len(later_t)>=10:
    pt,lo,hi = pb(later_t["resid_per_game"].to_numpy(), later_t["player_id_hashed"].to_list())
    log.info(f"  Later trips: resid={pt:.4f} [{lo:.4f}, {hi:.4f}], n={len(later_t)}")

for tn in [1,2,3,4,5]:
    sub = ind_abroad_eur.filter(pl.col("trip_num")==tn)
    if len(sub)>=20:
        pt,lo,hi = pb(sub["resid_per_game"].to_numpy(), sub["player_id_hashed"].to_list())
        log.info(f"  Trip #{tn}: resid={pt:.4f} [{lo:.4f}, {hi:.4f}], n={len(sub)}")

# Long vs short
for label, filt in [("long(n>=9)", pl.col("n")>=9), ("short(n<9)", pl.col("n")<9)]:
    sub = ind_abroad_eur.filter(filt)
    if len(sub)>=10:
        pt,lo,hi = pb(sub["resid_per_game"].to_numpy(), sub["player_id_hashed"].to_list())
        log.info(f"  {label}: resid={pt:.4f} [{lo:.4f}, {hi:.4f}], n={len(sub)}")

# Extended offset grid 0-400
log.info("=== Extended offset ===")
def offset(df, label):
    sub = df.filter(pl.col("prior_rating").is_not_null()&pl.col("rc").is_not_null())
    if len(sub)<20: log.info(f"  {label}: insufficient"); return
    pr=sub["prior_rating"].to_numpy().astype(float)
    rc=sub["rc"].to_numpy().astype(float)
    w=sub["w"].to_numpy().astype(float)
    n=sub["n"].to_numpy().astype(float)
    pids=sub["player_id_hashed"].to_list()
    d_range=np.arange(0,405,5)
    means=np.array([np.mean(w/n-fide_expected(pr+d-rc)) for d in d_range])
    d_star=None
    for i in range(len(means)-1):
        if means[i]>=0 and means[i+1]<0:
            d_star=d_range[i]+(0-means[i])/(means[i+1]-means[i])*5; break
    if d_star is None: d_star=400.0 if means[-1]>0 else 0.0
    if d_star>=395: log.warning(f"  {label}: at boundary {d_star:.1f}!")
    rng=np.random.default_rng(99)
    up=np.unique(pids); pm={p:i for i,p in enumerate(up)}
    idx=np.array([pm[p] for p in pids],dtype=np.intp); n_p=len(up)
    boot_d=[]
    for _ in range(2000):
        wt=rng.poisson(1,size=n_p).astype(float); ww=wt[idx]; ws=ww.sum()
        if ws==0: continue
        prev=None
        for d in d_range:
            wmean=np.dot(ww,w/n-fide_expected(pr+d-rc))/ws
            if prev is not None and prev>=0 and wmean<0:
                boot_d.append((d-5)+(0-prev)/(wmean-prev)*5); break
            prev=wmean
        else: boot_d.append(400.0 if prev>0 else 0.0)
    boot_d=np.array(boot_d)
    lo,hi=(np.percentile(boot_d,[2.5,97.5]) if len(boot_d)>0 else (float('nan'),float('nan')))
    log.info(f"  {label}: d*={d_star:.1f} [{lo:.1f}, {hi:.1f}], n={len(sub)}")

ind_eur = ev.filter((pl.col("fed")=="IND")&(pl.col("host_cont")=="Europe"))
chn_eur = ev.filter((pl.col("fed")=="CHN")&(pl.col("host_cont")=="Europe"))
for ab in ["<16","16-20"]:
    offset(ind_eur.filter(pl.col("age_band")==ab), f"IND_{ab}")
    offset(chn_eur.filter(pl.col("age_band")==ab), f"CHN_{ab}")

log_peak()
log.info("=== ALL DONE ===")
