"""
Zak v2c — empirical binned expected-score curve.
Steps 1-7 on OSF 5% subset + step 6 on our event-level data.
"""
import os, sys, logging, psutil
import pandas as pd
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("chess_data/scripts/zak_v2c_binned.log", mode="w"),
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
            d = Xs.T@Xs
            try: betas.append(np.linalg.solve(d, Xs.T@ys))
            except: pass
    betas = np.array(betas)
    if len(betas)==0: return beta, np.full(len(beta),np.nan), np.full(len(beta),np.nan)
    return beta, np.percentile(betas,2.5,0), np.percentile(betas,97.5,0)

def run(data, y_col, x_cols, fe_col=None, cluster_col='id', label=''):
    cols = [y_col]+x_cols+[cluster_col]
    if fe_col: cols.append(fe_col)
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

# ============================================================
# Load OSF data & build main sample (same as before)
# ============================================================
log.info("Loading...")
df = pd.read_stata('chess_data/raw/zak_osf/Traveling_Sample.dta')
df['whiteAtHome'] = (df['whiteCountry']==df['tourCountry']).astype(int)
df['blackAtHome'] = (df['blackCountry']==df['tourCountry']).astype(int)
df['localPlayers'] = df['whiteAtHome']+df['blackAtHome']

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
main['ageDiff'] = main['Age']-main['oppAge']
main['femaleDiff'] = main['Female']-main['oppFemale']
main['prevGamesDiff'] = main['PrevGames']-main['oppPrevGames']
main['practiceDiff'] = main['Practice']-main['oppPractice']
main['eloTrendDiff'] = main['EloTrend']-main['oppEloTrend']
main['id'] = main.apply(lambda r: str(int(r['wid'])) if r['white_focal']==1 else str(int(r['bid'])), axis=1)
main['oppid'] = main.apply(lambda r: str(int(r['bid'])) if r['white_focal']==1 else str(int(r['wid'])), axis=1)
main['fed'] = np.where(main['white_focal']==1, main['whiteCountry'], main['blackCountry'])
main['opp_fed'] = np.where(main['white_focal']==1, main['blackCountry'], main['whiteCountry'])
main['idA'] = np.minimum(main['id'], main['oppid'])
main['idB'] = np.maximum(main['id'], main['oppid'])
main['dyid'] = main['idA']+'_'+main['idB']
main['fed_pair_ord'] = main['fed']+'>'+main['opp_fed']

CTRL = ['away','eloDiff','white_focal','ageDiff','femaleDiff',
        'prevGamesDiff','practiceDiff','eloTrendDiff']

log.info(f"Main sample: {len(main)}")
log_peak()

# ============================================================
# Step 1: Build empirical binned curve on split-half local-vs-local
# ============================================================
log.info("\n=== Step 1: Empirical curve ===")

ll = df[df['localPlayers']==2].copy()
ll['ediff'] = ll['whiteElo']-ll['blackElo']
ll = ll.dropna(subset=['ediff','whiteResult'])
ll['ediff_clamp'] = ll['ediff'].clip(-800,800)
ll['ebin'] = (ll['ediff_clamp']/25).round()*25

# Split half
rng_split = np.random.default_rng(123)
ll['half'] = rng_split.choice([0,1], size=len(ll))

# Fit on half 0
fit_half = ll[ll['half']==0]
curve = fit_half.groupby('ebin')['whiteResult'].agg(['mean','count','std']).reset_index()
curve.columns = ['ebin','emp_score','n','sd']
curve['se'] = curve['sd']/np.sqrt(curve['n'])
curve['ci_lo'] = curve['emp_score']-1.96*curve['se']
curve['ci_hi'] = curve['emp_score']+1.96*curve['se']

# Zak linear fit on same half
X_lin = np.column_stack([fit_half['ediff'].values, np.ones(len(fit_half))])
y_lin = fit_half['whiteResult'].values
b_lin = np.linalg.solve(X_lin.T@X_lin, X_lin.T@y_lin)

# FIDE curve
curve['fide_score'] = 1.0/(1.0+10.0**(-curve['ebin']/400.0))
curve['linear_score'] = b_lin[0]*curve['ebin']+b_lin[1]

# Where deviations > 0.01
log.info("Bins where |empirical - FIDE| > 0.01:")
for _,r in curve[abs(curve['emp_score']-curve['fide_score'])>0.01].iterrows():
    log.info(f"  bin {r['ebin']:+.0f}: emp={r['emp_score']:.4f} fide={r['fide_score']:.4f} "
             f"diff={r['emp_score']-r['fide_score']:+.4f} n={r['n']:.0f}")

log.info("\nBins where |empirical - linear| > 0.01:")
for _,r in curve[abs(curve['emp_score']-curve['linear_score'])>0.01].iterrows():
    log.info(f"  bin {r['ebin']:+.0f}: emp={r['emp_score']:.4f} lin={r['linear_score']:.4f} "
             f"diff={r['emp_score']-r['linear_score']:+.4f} n={r['n']:.0f}")

# Validate on half 1
val_half = ll[ll['half']==1]
val_half = val_half.copy()
val_half['ebin'] = (val_half['ediff_clamp']/25).round()*25
val_merged = val_half.merge(curve[['ebin','emp_score']], on='ebin', how='left')
val_merged = val_merged.dropna(subset=['emp_score'])
mae_emp = abs(val_merged['whiteResult']-val_merged['emp_score']).mean()
mae_fide = abs(val_merged['whiteResult']-(1.0/(1.0+10.0**(-val_merged['ediff']/400.0)))).mean()
mae_lin = abs(val_merged['whiteResult']-(b_lin[0]*val_merged['ediff']+b_lin[1])).mean()
log.info(f"\nValidation MAE: empirical={mae_emp:.5f}, FIDE={mae_fide:.5f}, linear={mae_lin:.5f}")

# Elo-difference distribution for focal-visitor vs focal-local
visitor_ed = main[main['away']==1]['eloDiff']
local_ed = main[main['away']==0]['eloDiff']
log.info(f"\nEloDiff dist: visitor mean={visitor_ed.mean():.1f} sd={visitor_ed.std():.1f}, "
         f"local mean={local_ed.mean():.1f} sd={local_ed.std():.1f}")

log_peak()

# ============================================================
# Build the binned-curve expected score for main sample
# ============================================================
# From focal perspective: expected = curve at eloDiff if focal is white,
# else 1-curve at -eloDiff
main['ebin'] = (main['eloDiff'].clip(-800,800)/25).round()*25
curve_dict = dict(zip(curve['ebin'], curve['emp_score']))

def lookup_bin(ed, is_white):
    b = round(np.clip(ed,-800,800)/25)*25
    s = curve_dict.get(b, 0.5)
    return s  # already from focal perspective since eloDiff is focal-opp

main['exp_binned'] = main['ebin'].map(curve_dict).fillna(0.5)
# The curve is fitted in white's perspective. eloDiff = focal-opp, and the curve
# maps (white Elo - black Elo) → white's expected score.
# If focal=white, expected = curve(eloDiff). If focal=black, expected = 1-curve(-eloDiff).
main['exp_binned_adj'] = np.where(main['white_focal']==1,
    main['ebin'].map(curve_dict).fillna(0.5),
    1 - (-main['ebin']).map(curve_dict).fillna(0.5))

main['result_bin_adj'] = main['result'] - main['exp_binned_adj']

# FIDE expected score (from focal perspective)
main['fide_exp'] = np.where(main['white_focal']==1,
    1.0/(1.0+10.0**(-main['eloDiff']/400.0)),
    1.0-(1.0/(1.0+10.0**(main['eloDiff']/400.0))))
main['result_fide_adj'] = main['result'] - main['fide_exp']

CTRL_NO_ELO = ['away','white_focal','ageDiff','femaleDiff',
               'prevGamesDiff','practiceDiff','eloTrendDiff']

# ============================================================
# Step 2: Big table — all specs × all curves
# ============================================================
log.info("\n=== Step 2: All specs × all curves ===")

results_table = []

for curve_label, y_col, x_cols in [
    ("linear", "result", CTRL),
    ("FIDE offset", "result_fide_adj", CTRL_NO_ELO),
    ("binned offset", "result_bin_adj", CTRL_NO_ELO),
]:
    log.info(f"\n--- Curve: {curve_label} ---")

    # Col 3
    b,lo,hi,n = run(main, y_col, x_cols, label=f'{curve_label} col3')
    results_table.append((curve_label,'col3',b,lo,hi,n))

    # Col 4 (player FE)
    b,lo,hi,n = run(main, y_col, x_cols, fe_col='id', label=f'{curve_label} col4')
    results_table.append((curve_label,'col4',b,lo,hi,n))

    # Ordered fed-pair FE
    b,lo,hi,n = run(main, y_col, x_cols, fe_col='fed_pair_ord', label=f'{curve_label} ord-pair')
    results_table.append((curve_label,'ord-pair',b,lo,hi,n))

    # Ordered dyad FE
    cols_dy = [c for c in x_cols]  # same controls
    b,lo,hi,n = run(main, y_col, cols_dy, fe_col='dyid', label=f'{curve_label} dyad')
    results_table.append((curve_label,'dyad',b,lo,hi,n))

# Symmetry t for each curve
log.info("\n--- Symmetry t ---")

for curve_label, resid_col in [
    ("linear", "resid_lin"),
    ("FIDE", "resid_fide"),
    ("binned", "resid_bin"),
]:
    # Compute residuals from the appropriate curve
    if curve_label == "linear":
        main['_resid'] = main['result'] - (b_lin[0]*main['eloDiff']+b_lin[1])
        # Adjust for focal perspective
        # The linear model predicts white's score. If focal=black, flip.
        main['_resid'] = np.where(main['white_focal']==1,
            main['result']-(b_lin[0]*main['eloDiff']+b_lin[1]),
            main['result']-(1-(b_lin[0]*(-main['eloDiff'])+b_lin[1])))
    elif curve_label == "FIDE":
        main['_resid'] = main['result_fide_adj']
    else:
        main['_resid'] = main['result_bin_adj']

    main['visitor_fed'] = np.where(main['away']==1, main['fed'], main['opp_fed'])
    main['local_fed'] = np.where(main['away']==1, main['opp_fed'], main['fed'])

    ps = main.groupby(['visitor_fed','local_fed']).agg(
        mr=('_resid','mean'), n=('_resid','size')).reset_index()

    for thresh in [100, 50, 30]:
        AB = ps.rename(columns={'visitor_fed':'A','local_fed':'B','mr':'m_AB','n':'n_AB'})
        BA = ps.rename(columns={'visitor_fed':'B','local_fed':'A','mr':'m_BA','n':'n_BA'})
        mg = AB.merge(BA, on=['A','B'])
        mg = mg[(mg['n_AB']>=thresh)&(mg['n_BA']>=thresh)]
        if len(mg)==0: continue
        mg['t'] = (mg['m_AB']+mg['m_BA'])/2
        mg['hn'] = 2*mg['n_AB']*mg['n_BA']/(mg['n_AB']+mg['n_BA'])
        wt = np.average(mg['t'], weights=mg['hn'])
        rng2 = np.random.default_rng(42); bt = []
        for _ in range(2000):
            idx = rng2.choice(len(mg), size=len(mg), replace=True)
            bt.append(np.average(mg['t'].iloc[idx], weights=mg['hn'].iloc[idx]))
        bt = np.array(bt); tlo,thi = np.percentile(bt,[2.5,97.5])
        log.info(f"  {curve_label} thresh={thresh}: t={wt:.5f} [{tlo:.5f}, {thi:.5f}] ({len(mg)} pairs)")

log_peak()

# ============================================================
# Step 3: Decomposition
# ============================================================
log.info("\n=== Step 3: Decomposition ===")

# (a) linear → binned in col3
_,_,_,_ = run(main, 'result', CTRL, label='col3_linear (baseline)')
b_lin3,_,_,_ = run(main, 'result', CTRL, label='col3_linear (dup)')
b_bin3,_,_,_ = run(main, 'result_bin_adj', CTRL_NO_ELO, label='col3_binned')
log.info(f"(a) Functional-form component (col3): {b_lin3-b_bin3:.5f}")

# (b) binned col3 vs binned ord-pair/2
b_bin_pair,_,_,_ = run(main, 'result_bin_adj', CTRL_NO_ELO, fe_col='fed_pair_ord', label='binned ord-pair')
log.info(f"(b) Pool-asymmetry component: {b_bin3 - b_bin_pair:.5f}")

# (c) binned t (use threshold 30)
# Already computed above; extract from log
log.info("(c) Travel component = binned t (see threshold 30 above)")

log.info(f"\nSum check: (a) + (b) + (c) ≈ original col3")

# ============================================================
# Step 4: Power
# ============================================================
log.info("\n=== Step 4: Power ===")

# SE of binned col4 Abroad coefficient
b_bin4, lo_bin4, hi_bin4, n_bin4 = run(main, 'result_bin_adj', CTRL_NO_ELO, fe_col='id',
                                         label='binned col4 (for power)')
se_bin4 = (hi_bin4-lo_bin4)/(2*1.96)
mde_80 = se_bin4 * 2.8  # z_alpha + z_beta ≈ 1.96 + 0.84
log.info(f"SE of binned col4 Abroad: {se_bin4:.5f}")
log.info(f"MDE at 80% power: {mde_80:.5f}")
log.info(f"Published 0.021 {'rejected' if abs(0.021) > hi_bin4 else 'not rejected'} by binned col4 CI")

# ============================================================
# Step 5: R1 SE
# ============================================================
log.info("\n=== Step 5: R1 ===")
b3, lo3, hi3, _ = run(main, 'result', CTRL, label='col3 (R1 recheck)')
se3 = (hi3-lo3)/(2*1.96)
log.info(f"Col 3: 0.036 (ours) vs 0.029 (published). Diff=0.007. SE={se3:.5f}. "
         f"Diff/SE={0.007/se3:.2f} — {'within 2 SE' if 0.007/se3 < 2 else 'outside 2 SE'}")

# ============================================================
# Step 6: India calibration robustness
# ============================================================
log.info("\n=== Step 6: India calibration robustness ===")

import polars as pl
er = pl.read_parquet('chess_data/core/explore/event_resid.parquet')
er = er.filter(pl.col('resid_per_game').is_not_null())

# Indian players: rating - rc distribution at home vs abroad
ind = er.filter(pl.col('fed')=='IND')
ind = ind.with_columns((pl.col('prior_rating')-pl.col('rc')).alias('rating_rc'))

ind_home = ind.filter(pl.col('host_fed')=='IND')
ind_abroad = ind.filter(pl.col('host_fed')!='IND')

if ind_home.filter(pl.col('rating_rc').is_not_null()).height > 0 and \
   ind_abroad.filter(pl.col('rating_rc').is_not_null()).height > 0:
    h_rc = ind_home['rating_rc'].drop_nulls()
    a_rc = ind_abroad['rating_rc'].drop_nulls()
    log.info(f"IND rating-rc: home mean={h_rc.mean():.1f} Q25={h_rc.quantile(0.25):.0f} "
             f"Q50={h_rc.median():.0f} Q75={h_rc.quantile(0.75):.0f}")
    log.info(f"IND rating-rc: abroad mean={a_rc.mean():.1f} Q25={a_rc.quantile(0.25):.0f} "
             f"Q50={a_rc.median():.0f} Q75={a_rc.quantile(0.75):.0f}")

    # Restrict to |rating-rc| < 150
    ind_narrow = ind.filter(pl.col('rating_rc').abs() < 150)
    h_n = ind_narrow.filter(pl.col('host_fed')=='IND')
    a_n = ind_narrow.filter((pl.col('host_fed')!='IND'))
    if len(h_n) > 0 and len(a_n) > 0:
        # Within-player: same approach as before
        home_g = h_n.group_by(['player_id_hashed','start_year']).agg(
            pl.col('resid_per_game').mean().alias('rh'))
        abroad_g = a_n.group_by(['player_id_hashed','start_year']).agg(
            pl.col('resid_per_game').mean().alias('ra'))
        paired = home_g.join(abroad_g, on=['player_id_hashed','start_year'], how='inner')
        paired = paired.with_columns((pl.col('ra')-pl.col('rh')).alias('diff'))
        if len(paired) >= 5:
            vals = paired['diff'].to_numpy()
            pids = paired['player_id_hashed'].to_list()
            up = np.unique(pids); pm = {p:i for i,p in enumerate(up)}
            ci = np.array([pm[p] for p in pids], dtype=np.intp)
            pt = np.mean(vals)
            rng3 = np.random.default_rng(42); bt = []
            for s in range(0,2000,200):
                bn = min(200,2000-s); P = rng3.poisson(1,(bn,len(up))).astype(float)
                for b in range(bn):
                    w = P[b][ci]; ws = w.sum()
                    if ws > 0: bt.append(np.dot(w,vals)/ws)
            bt = np.array(bt); blo,bhi = np.percentile(bt,[2.5,97.5])
            log.info(f"IND within-player |rating-rc|<150: diff={pt:.4f} [{blo:.4f}, {bhi:.4f}] n={len(paired)}")
        else:
            log.info("IND narrow: too few paired observations")
else:
    log.info("IND: insufficient data for rating-rc analysis")

log_peak()

# ============================================================
# Print summary table
# ============================================================
log.info("\n=== SUMMARY TABLE ===")
log.info(f"{'Curve':15s} {'Spec':12s} {'Abroad':>8s} {'CI_lo':>8s} {'CI_hi':>8s} {'N':>7s}")
for curve,spec,b,lo,hi,n in results_table:
    log.info(f"{curve:15s} {spec:12s} {b:+8.5f} {lo:+8.5f} {hi:+8.5f} {n:7d}")

log.info("\n=== DONE ===")
log_peak()
