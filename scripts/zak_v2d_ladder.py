"""
Zak v2d — identity check, control ladder, familiarity diagnostic, sequential decomposition.
All on the common sample: 154 fed pairs with ≥30 games each direction.
Expected score from registered empirical binned curve (split-half local-vs-local).
"""
import os, sys, logging, psutil
import pandas as pd
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("chess_data/scripts/zak_v2d_ladder.log", mode="w"),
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

# ============================================================
# Load & build main sample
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
main['fed_pair_ord'] = main['fed']+'>'+main['opp_fed']
main['idA'] = np.minimum(main['id'], main['oppid'])
main['idB'] = np.maximum(main['id'], main['oppid'])
main['dyid'] = main['idA']+'_'+main['idB']

# Empirical binned curve (same as v2c)
ll = df[df['localPlayers']==2].copy()
ll['ediff'] = ll['whiteElo']-ll['blackElo']
ll = ll.dropna(subset=['ediff','whiteResult'])
ll['ebin'] = (ll['ediff'].clip(-800,800)/25).round()*25
rng_split = np.random.default_rng(123)
ll['half'] = rng_split.choice([0,1], size=len(ll))
curve = ll[ll['half']==0].groupby('ebin')['whiteResult'].mean().to_dict()

main['ebin'] = (main['eloDiff'].clip(-800,800)/25).round()*25
main['exp_bin'] = np.where(main['white_focal']==1,
    main['ebin'].map(curve).fillna(0.5),
    1-(-main['ebin']).map(curve).fillna(0.5))
main['y_bin'] = main['result'] - main['exp_bin']

log.info(f"Full main: {len(main)}")

# ============================================================
# Step 1: Common sample
# ============================================================
log.info("\n=== Step 1: Common sample ===")

main['visitor_fed'] = np.where(main['away']==1, main['fed'], main['opp_fed'])
main['local_fed'] = np.where(main['away']==1, main['opp_fed'], main['fed'])

ps = main.groupby(['visitor_fed','local_fed']).size().reset_index(name='n')
AB = ps.rename(columns={'visitor_fed':'A','local_fed':'B','n':'n_AB'})
BA = ps.rename(columns={'visitor_fed':'B','local_fed':'A','n':'n_BA'})
mg = AB.merge(BA, on=['A','B'])
pairs_30 = mg[(mg['n_AB']>=30)&(mg['n_BA']>=30)]
log.info(f"Fed pairs with ≥30 each direction: {len(pairs_30)}")

# Build set of valid (fed, opp_fed) in both directions
valid_pairs = set()
for _,r in pairs_30.iterrows():
    valid_pairs.add((r['A'],r['B'])); valid_pairs.add((r['B'],r['A']))

main['in_common'] = main.apply(lambda r: (r['visitor_fed'],r['local_fed']) in valid_pairs, axis=1)
cs = main[main['in_common']].copy()
log.info(f"Common sample: {len(cs)} games ({100*len(cs)/len(main):.1f}%)")

log_peak()

# ============================================================
# Step 2: Identity check
# ============================================================
log.info("\n=== Step 2: Identity check ===")

# (a) Ordered-pair FE, binned offset, NO controls
b_id, lo_id, hi_id, _ = run(cs, 'y_bin', ['away'], fe_col='fed_pair_ord', label='Ord-pair FE, no controls')
coef_half = b_id / 2

# (b) Symmetry t on the same 154 pairs
ps_cs = cs.groupby(['visitor_fed','local_fed']).agg(mr=('y_bin','mean'), n=('y_bin','size')).reset_index()
AB2 = ps_cs.rename(columns={'visitor_fed':'A','local_fed':'B','mr':'m_AB','n':'n_AB'})
BA2 = ps_cs.rename(columns={'visitor_fed':'B','local_fed':'A','mr':'m_BA','n':'n_BA'})
mg2 = AB2.merge(BA2, on=['A','B']).query('n_AB>=30 and n_BA>=30')
mg2['t'] = (mg2['m_AB']+mg2['m_BA'])/2
mg2['hn'] = 2*mg2['n_AB']*mg2['n_BA']/(mg2['n_AB']+mg2['n_BA'])
t_sym = np.average(mg2['t'], weights=mg2['hn'])

log.info(f"Ord-pair coef / 2 = {coef_half:.5f}")
log.info(f"Symmetry t        = {t_sym:.5f}")
log.info(f"Difference         = {abs(coef_half - t_sym):.5f}")
if abs(coef_half - t_sym) > 0.002:
    log.error(f"IDENTITY CHECK FAILED: gap {abs(coef_half - t_sym):.5f} > 0.002")
    # Don't exit — report it
else:
    log.info("IDENTITY CHECK PASSED")

log_peak()

# ============================================================
# Step 3: Control ladder
# ============================================================
log.info("\n=== Step 3: Control ladder ===")

control_steps = [
    ('away_only', ['away']),
    ('+colour', ['away','white_focal']),
    ('+age', ['away','white_focal','ageDiff']),
    ('+sex', ['away','white_focal','ageDiff','femaleDiff']),
    ('+practice', ['away','white_focal','ageDiff','femaleDiff','practiceDiff']),
    ('+momentum', ['away','white_focal','ageDiff','femaleDiff','practiceDiff','eloTrendDiff']),
    ('+prevGames', ['away','white_focal','ageDiff','femaleDiff','practiceDiff','eloTrendDiff','prevGamesDiff']),
]

for fe_label, fe_col in [('No FE', None), ('Player FE', 'id'), ('Ord-pair FE', 'fed_pair_ord')]:
    log.info(f"\n--- {fe_label} ---")
    for step_label, x_cols in control_steps:
        run(cs, 'y_bin', x_cols, fe_col=fe_col, label=f'{fe_label} {step_label}')

log_peak()

# ============================================================
# Step 4: Familiarity diagnostic
# ============================================================
log.info("\n=== Step 4: Familiarity diagnostic ===")

# Correlation between Abroad and prevGamesDiff
valid = cs[['away','prevGamesDiff']].dropna()
corr = valid['away'].corr(valid['prevGamesDiff'])
log.info(f"Corr(Abroad, prevGamesDiff) = {corr:.4f}")

# prevGamesDiff for visitors vs locals
visitors = cs[cs['away']==1]['prevGamesDiff'].dropna()
locals_ = cs[cs['away']==0]['prevGamesDiff'].dropna()
log.info(f"prevGamesDiff: visitors mean={visitors.mean():.2f} med={visitors.median():.0f}, "
         f"locals mean={locals_.mean():.2f} med={locals_.median():.0f}")

# Abroad coef within strata of similar prevGames
for label, filt in [
    ('|prevGamesDiff| < 10', cs['prevGamesDiff'].abs() < 10),
    ('visitor prevGames > 50', cs.apply(lambda r: r['PrevGames']>50 if r['away']==1 else r['oppPrevGames']>50, axis=1)),
]:
    sub = cs[filt]
    if len(sub) >= 500:
        log.info(f"\n  Stratum: {label} (n={len(sub)})")
        run(sub, 'y_bin', ['away'], fe_col='fed_pair_ord', label=f'  Ord-pair {label}')

log_peak()

# ============================================================
# Step 5: Sequential decomposition
# ============================================================
log.info("\n=== Step 5: Sequential decomposition ===")

# (A) Linear col3 on common sample
b_lin, _, _, _ = run(cs, 'result', ['away','eloDiff','white_focal','ageDiff','femaleDiff',
    'prevGamesDiff','practiceDiff','eloTrendDiff'], label='(A) linear col3')

# (B) Binned col3
b_bin, _, _, _ = run(cs, 'y_bin', ['away','white_focal','ageDiff','femaleDiff',
    'prevGamesDiff','practiceDiff','eloTrendDiff'], label='(B) binned col3')
func_form = b_lin - b_bin

# (C) Binned + ordered-pair FE
b_pair, _, _, _ = run(cs, 'y_bin', ['away','white_focal','ageDiff','femaleDiff',
    'prevGamesDiff','practiceDiff','eloTrendDiff'], fe_col='fed_pair_ord', label='(C) binned + ord-pair FE')
pool_asym = b_bin - b_pair

# (D) Binned + ordered-pair FE, no controls (= 2t from identity check)
b_noctl, _, _, _ = run(cs, 'y_bin', ['away'], fe_col='fed_pair_ord', label='(D) binned + ord-pair, no controls')
ctrl_effect = b_pair - b_noctl

# (E) Residual = binned t ≈ b_noctl / 2
travel = b_noctl  # This is ≈ 2t

log.info(f"\n--- Sequential decomposition ---")
log.info(f"(A) Linear col3:          {b_lin:.5f}")
log.info(f"(B) Binned col3:          {b_bin:.5f}  → functional form: {func_form:+.5f} ({100*func_form/b_lin:+.0f}%)")
log.info(f"(C) + ord-pair FE:        {b_pair:.5f}  → pool asymmetry:  {pool_asym:+.5f} ({100*pool_asym/b_lin:+.0f}%)")
log.info(f"(D) − controls:           {b_noctl:.5f}  → controls:        {ctrl_effect:+.5f} ({100*ctrl_effect/b_lin:+.0f}%)")
log.info(f"(E) Travel (≈2t):         {b_noctl:.5f}  ({100*b_noctl/b_lin:+.0f}%)")
log.info(f"Sum: {func_form + pool_asym + ctrl_effect + b_noctl:.5f} vs original {b_lin:.5f}")

log_peak()
log.info("\n=== DONE ===")
