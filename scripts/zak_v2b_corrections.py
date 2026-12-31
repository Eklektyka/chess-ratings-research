"""
Zak v2b — corrections to v2. Steps 1-5 on the OSF 5% subset.
Ordered fed pairs, ordered dyads, symmetry coverage, functional form, consistency.
"""
import os, sys, logging, psutil
import pandas as pd
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("chess_data/scripts/zak_v2b_corrections.log", mode="w"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

def log_peak():
    rss = psutil.Process().memory_info().rss/1024**3; log.info(f"RSS: {rss:.2f} GB"); return rss

def demean_fe(y, X, group_ids):
    """Within-group demeaning."""
    if not isinstance(group_ids[0], (str, np.str_)):
        group_ids = np.array([str(g) for g in group_ids])
    ug = np.unique(group_ids); gm = {g:i for i,g in enumerate(ug)}
    gidx = np.array([gm[g] for g in group_ids])
    ng = len(ug); k = X.shape[1]
    cnt = np.zeros(ng); ys = np.zeros(ng); xs = np.zeros((ng, k))
    np.add.at(cnt, gidx, 1); np.add.at(ys, gidx, y)
    for j in range(k): np.add.at(xs[:,j], gidx, X[:,j])
    return y - ys[gidx]/cnt[gidx], X - xs[gidx]/cnt[gidx][:,None]

def fast_ols_boot(y, X, cidx, n_p, n_reps=2000, bs=200):
    """OLS + player-clustered Poisson bootstrap. Returns beta, ci_lo, ci_hi."""
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    rng = np.random.default_rng(42); betas = []
    for s in range(0, n_reps, bs):
        bn = min(bs, n_reps - s)
        P = rng.poisson(1, size=(bn, n_p)).astype(np.float32)
        for b in range(bn):
            sw = np.sqrt(np.maximum(P[b][cidx].astype(float), 0))
            Xs = X*sw[:,None]; ys = y*sw
            d = np.linalg.det(Xs.T @ Xs)
            if abs(d) > 1e-10:
                betas.append(np.linalg.solve(Xs.T @ Xs, Xs.T @ ys))
    betas = np.array(betas)
    if len(betas) == 0: return beta, np.full(len(beta), np.nan), np.full(len(beta), np.nan)
    return beta, np.percentile(betas,2.5,axis=0), np.percentile(betas,97.5,axis=0)

def run_ols(data, y_col, x_cols, fe_col=None, cluster_col='id', label=''):
    cols = [y_col]+x_cols+[cluster_col]
    if fe_col: cols.append(fe_col)
    sub = data[cols].dropna()
    y = sub[y_col].values.astype(float)
    X = sub[x_cols].values.astype(float)
    if fe_col is None:
        X = np.column_stack([X, np.ones(len(y))])
    else:
        y, X = demean_fe(y, X, sub[fe_col].values)
    cids = sub[cluster_col].values
    if isinstance(cids[0], (float, np.floating)): cids = cids.astype(int).astype(str)
    elif not isinstance(cids[0], (str, np.str_)): cids = np.array([str(c) for c in cids])
    up = np.unique(cids); pm = {p:i for i,p in enumerate(up)}
    cidx = np.array([pm[c] for c in cids], dtype=np.intp)
    beta, lo, hi = fast_ols_boot(y, X, cidx, len(up))
    idx = x_cols.index('away') if 'away' in x_cols else 0
    log.info(f"  {label}: Abroad={beta[idx]:.5f} [{lo[idx]:.5f}, {hi[idx]:.5f}] n={len(sub)}")
    return beta[idx], lo[idx], hi[idx], len(sub)

# ============================================================
# Load & prep (same as v2)
# ============================================================
log.info("Loading OSF data...")
df = pd.read_stata('chess_data/raw/zak_osf/Traveling_Sample.dta')
df['whiteAtHome'] = (df['whiteCountry']==df['tourCountry']).astype(int)
df['blackAtHome'] = (df['blackCountry']==df['tourCountry']).astype(int)
df['localPlayers'] = df['whiteAtHome']+df['blackAtHome']
main = df[df['localPlayers']==1].copy()
log.info(f"Main sample: {len(main)}")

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

# Focal and opp federation
main['fed'] = np.where(main['white_focal']==1, main['whiteCountry'], main['blackCountry'])
main['opp_fed'] = np.where(main['white_focal']==1, main['blackCountry'], main['whiteCountry'])

FULL_CONTROLS = ['away','eloDiff','white_focal','ageDiff','femaleDiff',
                  'prevGamesDiff','practiceDiff','eloTrendDiff']

EUR = ['ENG','GER','FRA','ESP','ITA','NED','POL','CZE','SVK','HUN','ROU','BUL','SRB',
       'CRO','SLO','AUT','SUI','NOR','SWE','DEN','FIN','BEL','GRE','TUR','UKR','RUS',
       'BLR','LTU','LAT','EST','ISR','GEO','ARM','AZE','MNE','MKD','BIH','POR','IRL',
       'SCO','WLS','ICE','LUX','AND','MLT','CYP','ALB','KOS','MDA','FAI','MNC','LIE','SMR']
U6_PLUS = ['IND','CHN','UZB','KAZ','VIE','SRI','POL','SVK','AUT']

log_peak()

# ============================================================
# Step 1: Ordered federation pairs
# ============================================================
log.info("\n=== Step 1: Ordered (focal-fed, opp-fed) FE ===")

# FE = ordered pair (fed, opp_fed): within a cell, Abroad varies only by venue
main['fed_pair_ord'] = main['fed'] + '>' + main['opp_fed']

log.info("(a) Overall:")
run_ols(main, 'result', FULL_CONTROLS, fe_col='fed_pair_ord', label='Ord fed-pair FE, all')

log.info("(b) EUR-EUR only:")
eur = main[main['fed'].isin(EUR) & main['opp_fed'].isin(EUR)]
run_ols(eur, 'result', FULL_CONTROLS, fe_col='fed_pair_ord', label='Ord fed-pair FE, EUR-EUR')

log.info("(c) Excl U6+POL+SVK+AUT:")
excl = main[~main['fed'].isin(U6_PLUS) & ~main['opp_fed'].isin(U6_PLUS)]
run_ols(excl, 'result', FULL_CONTROLS, fe_col='fed_pair_ord', label='Ord fed-pair FE, excl')

log_peak()

# ============================================================
# Step 2: Ordered player dyads
# ============================================================
log.info("\n=== Step 2: Ordered player dyads ===")

main['idA'] = np.minimum(main['id'], main['oppid'])
main['idB'] = np.maximum(main['id'], main['oppid'])
main['dyid'] = main['idA']+'_'+main['idB']
# Abroad for the lower-ID player
main['away_ordered'] = np.where(main['id']==main['idA'], main['away'], 1-main['away'])

# How many dyads met in both countries?
dg = main.groupby('dyid').agg(
    n=('result','size'),
    n_away_A=('away_ordered','sum'),
    n_home_A=('away_ordered', lambda x: (1-x).sum())
).reset_index()
both = dg[(dg['n_away_A']>0)&(dg['n_home_A']>0)]
identifying = main[main['dyid'].isin(both['dyid'])]
log.info(f"Dyads with both directions: {len(both)}, identifying games: {len(identifying)}")

cols_ord = ['away_ordered','eloDiff','white_focal','ageDiff','femaleDiff',
            'prevGamesDiff','practiceDiff','eloTrendDiff']
run_ols(main, 'result', cols_ord, fe_col='dyid', label='Ordered dyad FE')

log_peak()

# ============================================================
# Step 3: Symmetry decomposition coverage
# ============================================================
log.info("\n=== Step 3: Symmetry decomposition ===")

# Expected score from local-vs-local
ll = df[df['localPlayers']==2].copy()
ll['ediff'] = ll['whiteElo']-ll['blackElo']
mask = ll[['ediff','whiteResult']].dropna().index
X_ll = np.column_stack([ll.loc[mask,'ediff'].values, np.ones(len(mask))])
y_ll = ll.loc[mask,'whiteResult'].values
b_ll = np.linalg.solve(X_ll.T@X_ll, X_ll.T@y_ll)
log.info(f"Local-local model: Elo coef={b_ll[0]:.6f}, intercept={b_ll[1]:.4f}")

# Residual for local-vs-visitor
main['expected'] = np.where(main['white_focal']==1,
    b_ll[0]*main['eloDiff']+b_ll[1],
    1-(b_ll[0]*(-main['eloDiff'])+b_ll[1]))
main['resid'] = main['result']-main['expected']

# Visitor/local federations
main['visitor_fed'] = np.where(main['away']==1, main['fed'], main['opp_fed'])
main['local_fed'] = np.where(main['away']==1, main['opp_fed'], main['fed'])

ps = main.groupby(['visitor_fed','local_fed']).agg(
    mr=('resid','mean'), n=('resid','size')).reset_index()

# Zak's coefficient ≈ 2 × visitor residual
overall_visitor_resid = main[main['away']==1]['resid'].mean()
log.info(f"Mean visitor residual: {overall_visitor_resid:.5f} (× 2 ≈ {2*overall_visitor_resid:.5f}, "
         f"cf Zak col 3 ≈ 0.036)")

for thresh in [100, 50, 30]:
    AB = ps.rename(columns={'visitor_fed':'A','local_fed':'B','mr':'m_AB','n':'n_AB'})
    BA = ps.rename(columns={'visitor_fed':'B','local_fed':'A','mr':'m_BA','n':'n_BA'})
    mg = AB.merge(BA, on=['A','B'])
    mg = mg[(mg['n_AB']>=thresh)&(mg['n_BA']>=thresh)]
    mg['t'] = (mg['m_AB']+mg['m_BA'])/2
    mg['d'] = (mg['m_AB']-mg['m_BA'])/2
    mg['hn'] = 2*mg['n_AB']*mg['n_BA']/(mg['n_AB']+mg['n_BA'])
    n_pairs = len(mg)
    total_games = int((mg['n_AB']+mg['n_BA']).sum())
    share = 100*total_games/len(main)
    if n_pairs > 0:
        wt = np.average(mg['t'], weights=mg['hn'])
        # Bootstrap
        rng2 = np.random.default_rng(42); bt = []
        for _ in range(2000):
            idx = rng2.choice(n_pairs, size=n_pairs, replace=True)
            bt.append(np.average(mg['t'].iloc[idx], weights=mg['hn'].iloc[idx]))
        bt = np.array(bt)
        lo, hi = np.percentile(bt, [2.5, 97.5])
        log.info(f"  Thresh {thresh}: {n_pairs} pairs, {total_games} games ({share:.1f}%), "
                 f"t={wt:.5f} [{lo:.5f}, {hi:.5f}]")

        # EUR-EUR only
        eur_mg = mg[mg['A'].isin(EUR) & mg['B'].isin(EUR)]
        if len(eur_mg) > 0:
            wt_e = np.average(eur_mg['t'], weights=eur_mg['hn'])
            bt_e = []
            for _ in range(2000):
                idx = rng2.choice(len(eur_mg), size=len(eur_mg), replace=True)
                bt_e.append(np.average(eur_mg['t'].iloc[idx], weights=eur_mg['hn'].iloc[idx]))
            bt_e = np.array(bt_e)
            lo_e, hi_e = np.percentile(bt_e, [2.5, 97.5])
            log.info(f"    EUR-EUR: {len(eur_mg)} pairs, t={wt_e:.5f} [{lo_e:.5f}, {hi_e:.5f}]")
    else:
        log.info(f"  Thresh {thresh}: 0 pairs")

log_peak()

# ============================================================
# Step 4: Functional form
# ============================================================
log.info("\n=== Step 4: Functional form ===")

# (a) FIDE expected score as offset
main['fide_exp'] = 1.0/(1.0+10.0**(-np.clip(main['eloDiff'],-400,400)/400.0))
main['result_adj'] = main['result'] - main['fide_exp']  # expected-score offset

# Col 3 with FIDE expected-score offset (drop eloDiff, add fide_exp residual)
cols_fide = ['away','white_focal','ageDiff','femaleDiff',
             'prevGamesDiff','practiceDiff','eloTrendDiff']
log.info("(a) FIDE expected-score offset:")
run_ols(main, 'result_adj', cols_fide, label='Col 3, FIDE offset')
run_ols(main, 'result_adj', cols_fide, fe_col='id', label='Col 4, FIDE offset + player FE')

# (b) 25-point bins of Elo difference
main['elo_bin'] = (main['eloDiff']/25).round()*25
main['elo_bin_str'] = main['elo_bin'].astype(str)
# Col 3 with elo-bin FE instead of linear eloDiff
cols_bin = ['away','white_focal','ageDiff','femaleDiff',
            'prevGamesDiff','practiceDiff','eloTrendDiff']
log.info("(b) 25-pt Elo bins (as FE):")
# Two-way FE: elo_bin and nothing else, or just absorb elo_bin
main['elo_bin_fe'] = main['elo_bin_str']
run_ols(main, 'result', cols_bin, fe_col='elo_bin_fe', label='Col 3, Elo-bin FE')

# Also with player FE: joint player + elo_bin FE
# This requires two-way demeaning which is complex; approximate by residualizing on elo_bin first
main_binresid = main.copy()
# Demean by elo_bin
for col in ['result']+cols_bin:
    if col in main_binresid.columns:
        gm = main_binresid.groupby('elo_bin_str')[col].transform('mean')
        main_binresid[col] = main_binresid[col] - gm
# Then run player FE on the bin-residualized data
run_ols(main_binresid, 'result', cols_bin, fe_col='id', label='Col 4, Elo-bin + player FE')

log_peak()

# ============================================================
# Step 5: Consistency check
# ============================================================
log.info("\n=== Step 5: Consistency ===")

# Ordered-pair coef / 2 should ≈ weighted t
# Get ordered-pair coef from step 1
coef_ord, _, _, _ = run_ols(main, 'result', FULL_CONTROLS, fe_col='fed_pair_ord',
                             label='Ord fed-pair (recheck)')

# Get weighted t from step 3 (threshold 30, all pairs)
AB = ps.rename(columns={'visitor_fed':'A','local_fed':'B','mr':'m_AB','n':'n_AB'})
BA = ps.rename(columns={'visitor_fed':'B','local_fed':'A','mr':'m_BA','n':'n_BA'})
mg30 = AB.merge(BA, on=['A','B'])
mg30 = mg30[(mg30['n_AB']>=30)&(mg30['n_BA']>=30)]
mg30['t'] = (mg30['m_AB']+mg30['m_BA'])/2
mg30['hn'] = 2*mg30['n_AB']*mg30['n_BA']/(mg30['n_AB']+mg30['n_BA'])
wt30 = np.average(mg30['t'], weights=mg30['hn'])

log.info(f"Ordered-pair coef / 2 = {coef_ord/2:.5f}")
log.info(f"Weighted t (thresh 30) = {wt30:.5f}")
log.info(f"Difference: {abs(coef_ord/2 - wt30):.5f}")

log_peak()
log.info("\n=== DONE ===")
