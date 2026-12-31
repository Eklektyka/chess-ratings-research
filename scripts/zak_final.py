"""
Zak final checks: colour-aware curve, scale table, period tension.
"""
import os, sys, logging, psutil
import pandas as pd
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("chess_data/scripts/zak_final.log", mode="w"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

def log_peak():
    rss = psutil.Process().memory_info().rss/1024**3; log.info(f"RSS: {rss:.2f} GB"); return rss

def demean_fe(y, X, gids):
    if not isinstance(gids[0], (str, np.str_)): gids = np.array([str(g) for g in gids])
    ug = np.unique(gids); gm = {g:i for i,g in enumerate(ug)}
    gi = np.array([gm[g] for g in gids]); ng = len(ug); k = X.shape[1]
    c = np.zeros(ng); ys = np.zeros(ng); xs = np.zeros((ng,k))
    np.add.at(c, gi, 1); np.add.at(ys, gi, y)
    for j in range(k): np.add.at(xs[:,j], gi, X[:,j])
    return y-ys[gi]/c[gi], X-xs[gi]/c[gi][:,None]

def ols_boot(y, X, cidx, n_p, n_reps=2000, bs=200):
    beta = np.linalg.solve(X.T@X, X.T@y)
    rng = np.random.default_rng(42); betas = []
    for s in range(0, n_reps, bs):
        bn = min(bs, n_reps-s); P = rng.poisson(1,(bn,n_p)).astype(np.float32)
        for b in range(bn):
            sw = np.sqrt(np.maximum(P[b][cidx].astype(float),0))
            Xs = X*sw[:,None]; ys = y*sw
            try: betas.append(np.linalg.solve(Xs.T@Xs, Xs.T@ys))
            except: pass
    betas = np.array(betas)
    if len(betas)==0: return beta, np.full(len(beta),np.nan), np.full(len(beta),np.nan)
    return beta, np.percentile(betas,2.5,0), np.percentile(betas,97.5,0)

def run(data, y_col, x_cols, fe_col=None, cluster_col='id', label=''):
    cols = list(set([y_col]+x_cols+[cluster_col]+([fe_col] if fe_col else [])))
    sub = data[cols].dropna()
    y = sub[y_col].values.astype(float); X = sub[x_cols].values.astype(float)
    if fe_col is None: X = np.column_stack([X, np.ones(len(y))])
    else: y, X = demean_fe(y, X, sub[fe_col].values)
    cids = sub[cluster_col].values
    if isinstance(cids[0],(float,np.floating)): cids = cids.astype(int).astype(str)
    elif not isinstance(cids[0],(str,np.str_)): cids = np.array([str(c) for c in cids])
    up = np.unique(cids); pm = {p:i for i,p in enumerate(up)}
    ci = np.array([pm[c] for c in cids], dtype=np.intp)
    beta,lo,hi = ols_boot(y, X, ci, len(up))
    idx = x_cols.index('away') if 'away' in x_cols else 0
    log.info(f"  {label}: Abroad={beta[idx]:.5f} [{lo[idx]:.5f}, {hi[idx]:.5f}] n={len(sub)}")
    return beta[idx], lo[idx], hi[idx], len(sub)

def compute_t(cs, resid_col, thresholds=[100,50,30]):
    """Compute symmetry t at given thresholds."""
    vis = cs[cs['away']==1].groupby(['visitor_fed','local_fed']).agg(
        mr=(resid_col,'mean'), n=(resid_col,'size')).reset_index()
    AB = vis.rename(columns={'visitor_fed':'A','local_fed':'B','mr':'m_AB','n':'n_AB'})
    BA = vis.rename(columns={'visitor_fed':'B','local_fed':'A','mr':'m_BA','n':'n_BA'})
    results = {}
    for th in thresholds:
        mg = AB.merge(BA, on=['A','B']).query(f'n_AB>={th} and n_BA>={th}')
        if len(mg)==0: results[th] = (np.nan, np.nan, np.nan, 0); continue
        mg['t'] = (mg['m_AB']+mg['m_BA'])/2
        mg['hn'] = 2*mg['n_AB']*mg['n_BA']/(mg['n_AB']+mg['n_BA'])
        wt = np.average(mg['t'], weights=mg['hn'])
        rng2 = np.random.default_rng(42); bt = []
        for _ in range(2000):
            idx = rng2.choice(len(mg), size=len(mg), replace=True)
            bt.append(np.average(mg['t'].iloc[idx], weights=mg['hn'].iloc[idx]))
        bt = np.array(bt); tlo,thi = np.percentile(bt,[2.5,97.5])
        results[th] = (wt, tlo, thi, len(mg))
    return results

# ============================================================
# Load & build
# ============================================================
log.info("Loading...")
import datetime
df = pd.read_stata('chess_data/raw/zak_osf/Traveling_Sample.dta')
df['whiteAtHome'] = (df['whiteCountry']==df['tourCountry']).astype(int)
df['blackAtHome'] = (df['blackCountry']==df['tourCountry']).astype(int)
df['localPlayers'] = df['whiteAtHome']+df['blackAtHome']
epoch = datetime.date(1960,1,1)
df['year'] = df['date'].apply(lambda d: (epoch+datetime.timedelta(days=int(d))).year if not np.isnan(d) else np.nan)

main = df[df['localPlayers']==1].copy()
rng = np.random.default_rng(42)
main['white_focal'] = (rng.random(len(main))<0.5).astype(int)
for var,wv,bv in [('Elo','whiteElo','blackElo'),('Age','whiteAge','blackAge'),
    ('Female','whiteFemale','blackFemale'),('AtHome','whiteAtHome','blackAtHome'),
    ('PrevGames','whitePrevGamesAtCountry','blackPrevGamesAtCountry'),
    ('Practice','whitePractice','blackPractice'),('EloTrend','whiteEloTrend','blackEloTrend')]:
    main[var] = np.where(main['white_focal']==1, main[wv], main[bv])
    main[f'opp{var}'] = np.where(main['white_focal']==1, main[bv], main[wv])
main['away'] = 1-main['AtHome']
main['result'] = np.where(main['white_focal']==1, main['whiteResult'], 1-main['whiteResult'])
main['eloDiff'] = main['Elo']-main['oppElo']
main['id'] = main.apply(lambda r: str(int(r['wid'])) if r['white_focal']==1 else str(int(r['bid'])), axis=1)
main['fed'] = np.where(main['white_focal']==1, main['whiteCountry'], main['blackCountry'])
main['opp_fed'] = np.where(main['white_focal']==1, main['blackCountry'], main['whiteCountry'])
main['fed_pair_ord'] = main['fed']+'>'+main['opp_fed']
main['visitor_fed'] = np.where(main['away']==1, main['fed'], main['opp_fed'])
main['local_fed'] = np.where(main['away']==1, main['opp_fed'], main['fed'])

# White-perspective Elo difference (always white − black, regardless of focal)
main['ediff_white'] = main['whiteElo'] - main['blackElo']
main['ebin_white'] = (main['ediff_white'].clip(-800,800)/25).round()*25

# ============================================================
# Build curves on split-half local-vs-local
# ============================================================
log.info("Building curves...")
ll = df[df['localPlayers']==2].copy()
ll['ediff'] = ll['whiteElo']-ll['blackElo']
ll = ll.dropna(subset=['ediff','whiteResult'])
ll['ebin'] = (ll['ediff'].clip(-800,800)/25).round()*25
rng_split = np.random.default_rng(123)
ll['half'] = rng_split.choice([0,1], size=len(ll))
fit = ll[ll['half']==0]

# (a) Raw curve (white perspective)
curve_raw = fit.groupby('ebin')['whiteResult'].mean().to_dict()

# (b) Symmetrised: curve_sym(d) = (curve(d) + 1-curve(-d))/2
curve_sym = {}
for d in range(-800,825,25):
    sp = curve_raw.get(d, 0.5); sm = curve_raw.get(-d, 0.5)
    curve_sym[d] = (sp+(1-sm))/2

# (c) Colour-aware: use curve_raw directly (white perspective).
# focal-white: expected = curve_raw(ediff_white)
# focal-black: expected = 1 - curve_raw(ediff_white)  [since focal result = 1-whiteResult]
# This is the SAME as the symmetrised curve if curve_raw is used from white's perspective!
# No — colour-aware means: when focal=white, use curve_raw(d_white);
# when focal=black, use 1-curve_raw(d_white). This does NOT require symmetry of curve_raw.
# It uses the actual empirical curve for white's score, then flips for black.

# ============================================================
# Compute residuals
# ============================================================

# Symmetrised (v2e approach)
main['exp_sym'] = np.where(main['white_focal']==1,
    main['ebin_white'].map(curve_sym).fillna(0.5),
    1 - main['ebin_white'].map(curve_sym).fillna(0.5))
main['y_sym'] = main['result'] - main['exp_sym']

# Colour-aware (uses raw curve from white perspective)
main['exp_colour'] = np.where(main['white_focal']==1,
    main['ebin_white'].map(curve_raw).fillna(0.5),
    1 - main['ebin_white'].map(curve_raw).fillna(0.5))
main['y_colour'] = main['result'] - main['exp_colour']

# Check: is colour-aware = symmetrised?
diff_check = (main['y_colour'] - main['y_sym']).abs()
log.info(f"Max |y_colour - y_sym|: {diff_check.max():.6f}")
log.info(f"Mean |y_colour - y_sym|: {diff_check.mean():.6f}")

# They differ when curve_raw is asymmetric. For white focal:
# exp_sym_white = curve_sym(d) = (curve_raw(d)+1-curve_raw(-d))/2
# exp_colour_white = curve_raw(d)
# diff = curve_raw(d) - (curve_raw(d)+1-curve_raw(-d))/2 = (curve_raw(d)-1+curve_raw(-d))/2
# For black focal:
# exp_sym_black = 1-curve_sym(d) = 1-(curve_raw(d)+1-curve_raw(-d))/2 = (1-curve_raw(d)+curve_raw(-d))/2
# exp_colour_black = 1-curve_raw(d)
# diff = (1-curve_raw(d)) - (1-curve_raw(d)+curve_raw(-d))/2 = (1-curve_raw(d)-curve_raw(-d))/2

log_peak()

# ============================================================
# Common sample
# ============================================================
ps = main.groupby(['visitor_fed','local_fed']).size().reset_index(name='n')
AB = ps.rename(columns={'visitor_fed':'A','local_fed':'B','n':'n_AB'})
BA = ps.rename(columns={'visitor_fed':'B','local_fed':'A','n':'n_BA'})
mg = AB.merge(BA, on=['A','B'])
pairs_30 = mg[(mg['n_AB']>=30)&(mg['n_BA']>=30)]
valid = set()
for _,r in pairs_30.iterrows(): valid.add((r['A'],r['B'])); valid.add((r['B'],r['A']))
main['in_common'] = main.apply(lambda r: (r['visitor_fed'],r['local_fed']) in valid, axis=1)
cs = main[main['in_common']].copy()
log.info(f"Common sample: {len(cs)}")

# ============================================================
# Step 1: Colour-aware identity check and t
# ============================================================
log.info("\n=== Step 1: Colour-aware vs symmetrised ===")

for label, resid_col in [('symmetrised','y_sym'), ('colour-aware','y_colour')]:
    log.info(f"\n--- {label} ---")

    # Ord-pair FE, no controls
    b,lo,hi,_ = run(cs, resid_col, ['away'], fe_col='fed_pair_ord', label=f'{label} ord-pair')
    coef_half = b/2

    # Symmetry t
    t_res = compute_t(cs, resid_col)
    for th in [100,50,30]:
        wt,tlo,thi,np_ = t_res[th]
        log.info(f"  t (thresh {th}): {wt:.5f} [{tlo:.5f}, {thi:.5f}] ({np_} pairs)")

    # Identity check at thresh 30
    t30 = t_res[30][0]
    gap = abs(coef_half - t30)
    log.info(f"  Coef/2={coef_half:.5f}, t30={t30:.5f}, gap={gap:.5f} {'PASS' if gap<0.002 else 'FAIL'}")

log_peak()

# ============================================================
# Step 2: Scale table
# ============================================================
log.info("\n=== Step 2: Scale table ===")

# Use colour-aware t (the most correct)
t_colour = compute_t(cs, 'y_colour')
t30_val = t_colour[30][0]; t30_lo = t_colour[30][1]; t30_hi = t_colour[30][2]

log.info(f"{'Measure':40s} {'Per-visitor':>12s} {'Zak scale (≈2×)':>15s}")
log.info(f"{'Symmetric travel effect t':40s} {t30_val:+12.4f} {2*t30_val:+15.4f}")
log.info(f"{'   95% CI':40s} [{t30_lo:+.4f},{t30_hi:+.4f}] [{2*t30_lo:+.4f},{2*t30_hi:+.4f}]")
log.info(f"{'Zak Table 2A col 4 (published)':40s} {'—':>12s} {'+0.0210':>15s}")
log.info(f"{'Zak abstract (~2%)':40s} {'—':>12s} {'+0.0200':>15s}")
log.info(f"{'India within-player (full)':40s} {'+0.1050':>12s} {'+0.2100':>15s}")
log.info(f"{'India within-player (|Δ|<150)':40s} {'+0.0830':>12s} {'+0.1660':>15s}")

log_peak()

# ============================================================
# Step 3: Period tension
# ============================================================
log.info("\n=== Step 3: Period tension ===")

# OSF subset: t by half-period
for label, yr_lo, yr_hi in [('2008-2011',2008,2011), ('2012-2015',2012,2015)]:
    sub = cs[cs['year'].between(yr_lo, yr_hi)]
    if len(sub) < 1000:
        log.info(f"  {label}: n={len(sub)}, too few")
        continue
    t_res = compute_t(sub, 'y_colour', thresholds=[30])
    t30 = t_res[30]
    log.info(f"  {label}: t={t30[0]:.5f} [{t30[1]:.5f},{t30[2]:.5f}] ({t30[3]} pairs, n={len(sub)})")

# Our event-level data: within-Europe abroad-home by period
log.info("\nEvent-level within-Europe (from confirm_v2):")
import polars as pl
er = pl.read_parquet('chess_data/core/explore/event_resid.parquet')
rm = pl.read_parquet('chess_data/core/explore/region_map.parquet')
eur_feds = rm.filter(pl.col('continent')=='Europe')['fed'].to_list()

er_eur = er.filter(
    pl.col('fed').is_in(eur_feds) &
    pl.col('resid_per_game').is_not_null()
).join(
    rm.select(['fed',pl.col('continent').alias('hc')]).rename({'fed':'host_fed'}),
    on='host_fed', how='left'
).filter(pl.col('hc')=='Europe')

for label, yr_lo, yr_hi in [('2013-2015',2013,2015), ('2016-2023',2016,2023)]:
    sub = er_eur.filter((pl.col('start_year')>=yr_lo)&(pl.col('start_year')<=yr_hi))
    home = sub.filter(pl.col('host_fed')==pl.col('fed'))
    abroad = sub.filter(pl.col('host_fed')!=pl.col('fed'))
    if home.height > 100 and abroad.height > 100:
        h_mean = home['resid_per_game'].mean()
        a_mean = abroad['resid_per_game'].mean()
        diff = a_mean - h_mean
        log.info(f"  {label}: abroad resid={a_mean:.5f}, home={h_mean:.5f}, diff={diff:.5f} "
                 f"(n_abroad={abroad.height}, n_home={home.height})")

# Share of visitor games against locals (to convert t to event-level)
n_vis = cs[cs['away']==1].shape[0]
n_total = len(cs)
log.info(f"\nOSF: visitor share = {n_vis/n_total:.3f}")
log.info(f"Event-level implied by t={t30_val:.4f}: abroad resid ≈ t = {t30_val:.4f} per game")

log_peak()
log.info("\n=== DONE ===")
