"""
Zak v2e — reconcile identity check pair by pair.
Steps 1-5: find source of gap between OLS ordered-pair/2 and symmetry t.
"""
import os, sys, logging, psutil
import pandas as pd
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("chess_data/scripts/zak_v2e_reconcile.log", mode="w"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

def log_peak():
    rss = psutil.Process().memory_info().rss/1024**3; log.info(f"RSS: {rss:.2f} GB"); return rss

# ============================================================
# Load & build (identical to v2d)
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
main['id'] = main.apply(lambda r: str(int(r['wid'])) if r['white_focal']==1 else str(int(r['bid'])), axis=1)
main['fed'] = np.where(main['white_focal']==1, main['whiteCountry'], main['blackCountry'])
main['opp_fed'] = np.where(main['white_focal']==1, main['blackCountry'], main['whiteCountry'])
main['fed_pair_ord'] = main['fed']+'>'+main['opp_fed']
main['ageDiff'] = main['Age']-main['oppAge']
main['femaleDiff'] = main['Female']-main['oppFemale']
main['prevGamesDiff'] = main['PrevGames']-main['oppPrevGames']
main['practiceDiff'] = main['Practice']-main['oppPractice']
main['eloTrendDiff'] = main['EloTrend']-main['oppEloTrend']

# Empirical binned curve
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

# Common sample: 154 pairs ≥30 each direction
main['visitor_fed'] = np.where(main['away']==1, main['fed'], main['opp_fed'])
main['local_fed'] = np.where(main['away']==1, main['opp_fed'], main['fed'])

ps = main.groupby(['visitor_fed','local_fed']).size().reset_index(name='n')
AB = ps.rename(columns={'visitor_fed':'A','local_fed':'B','n':'n_AB'})
BA = ps.rename(columns={'visitor_fed':'B','local_fed':'A','n':'n_BA'})
mg = AB.merge(BA, on=['A','B'])
pairs_30 = mg[(mg['n_AB']>=30)&(mg['n_BA']>=30)]
valid = set()
for _,r in pairs_30.iterrows():
    valid.add((r['A'],r['B'])); valid.add((r['B'],r['A']))
main['in_common'] = main.apply(lambda r: (r['visitor_fed'],r['local_fed']) in valid, axis=1)
cs = main[main['in_common']].copy()
log.info(f"Common sample: {len(cs)}")

# ============================================================
# Step 1: Pair-by-pair reconciliation
# ============================================================
log.info("\n=== Step 1: Pair-by-pair ===")

# OLS path: for each ordered pair (A>B), the within-pair Abroad coefficient
# with no controls is simply: mean(y_bin | away=1) - mean(y_bin | away=0)
# within the cell where fed=A and opp_fed=B.

ols_pairs = {}
for pair, grp in cs.groupby('fed_pair_ord'):
    n = len(grp)
    if n < 2: continue
    abroad = grp[grp['away']==1]['y_bin']
    home = grp[grp['away']==0]['y_bin']
    if len(abroad)==0 or len(home)==0:
        ols_pairs[pair] = {'coef': np.nan, 'n': n, 'n_abroad': len(abroad), 'n_home': len(home)}
    else:
        ols_pairs[pair] = {'coef': abroad.mean()-home.mean(), 'n': n,
                           'n_abroad': len(abroad), 'n_home': len(home)}

# Symmetry path: for A>B, the visitor residual when A visits B = m_AB
# and when B visits A = m_BA (B visiting A's country, with A as local).
# In the symmetry code: visitor_fed=A, local_fed=B → A visits B's country.
# coef_AB (from OLS) should relate to m_AB and m_BA how?
#
# In the OLS (fed=A, opp_fed=B): "away" means A is the visitor (A plays in B's country).
# So: mean(y_bin | away=1, A>B) = mean resid when A visits B = related to m_AB.
# And: mean(y_bin | away=0, A>B) = mean resid when A is at home facing B = related to m_BA
#   (because if A is home and B is visiting, that's the B→A direction).
# BUT: the y_bin residual includes the binned expected score from the FOCAL player's
# perspective. When A is focal and abroad, focal=visitor. When A is focal and home,
# focal=local. The expected score is computed differently!
#
# The symmetry code computes m_AB from the VISITOR's raw residual only (not the local's).
# The OLS computes the coefficient from the FOCAL player's residual for both away=1 and away=0.
# When away=0 (focal is local), the OLS residual is from the LOCAL player's perspective,
# which is NOT the same as m_BA (which is from the visitor's perspective).
#
# This is the source of the identity-check failure!

# Let's verify by computing both paths explicitly for each pair.

sym_pairs = {}
for (vf, lf), grp in cs.groupby(['visitor_fed','local_fed']):
    # This group has: vf visiting lf's country.
    # The visitor's residual: when focal=visitor, y_bin is from visitor's perspective.
    # When focal=local, y_bin is from LOCAL's perspective, which is 1-visitor's.
    # To get the visitor's residual regardless of focal draw:
    visitor_resid = np.where(grp['away']==1, grp['y_bin'], -grp['y_bin'])
    # Actually: when away=1, focal IS the visitor, y_bin = visitor resid.
    # When away=0, focal is the LOCAL (facing the visitor), y_bin = local resid.
    # visitor resid = -local_resid (zero-sum per game). So visitor resid = -y_bin when away=0.
    # But wait: within this (vf, lf) group, away=1 means focal.fed=vf and opp_fed=lf.
    # This means focal is visiting lf's country. focal IS the visitor.
    # away=0 means focal.fed=lf and opp_fed=vf (focal is local in lf's country).
    # In this case the visitor is the opponent (vf), not the focal.
    # So visitor_resid when away=0 = -y_bin (opponent's residual = -focal's residual).

    # For the symmetry t, we only want the visitor's mean residual:
    vis_only = grp[grp['away']==1]['y_bin']
    sym_pairs[(vf,lf)] = {'m': vis_only.mean() if len(vis_only)>0 else np.nan,
                           'n_vis': len(vis_only),
                           'n_total': len(grp)}

# Now compare: for OLS pair "A>B":
# OLS coef_AB = mean(y_bin|away=1, fed=A, opp_fed=B) - mean(y_bin|away=0, fed=A, opp_fed=B)
#
# In the OLS cell (fed=A, opp_fed=B):
#   away=1: focal=A, A is visitor, game is in B's country. y_bin = A's visitor resid.
#   away=0: focal=A, A is at home, game is in A's country. y_bin = A's home resid facing B.
#
# In symmetry:
#   m_AB: A visits B → mean y_bin when A is visitor = matches OLS away=1 part.
#   m_BA: B visits A → this is a different set of games (in A's country, B visiting).
#          These games appear in OLS cell "B>A" (fed=B, opp_fed=A), NOT in "A>B".
#
# So OLS coef_AB uses games in cell A>B only (A as focal).
# Symmetry m_AB uses the SAME games (A visiting B, focal=A).
# But symmetry m_BA uses games from cell B>A (B visiting A, focal=B).
#
# Therefore: OLS coef_AB = m_AB (from away=1) - [A's home resid facing B] (from away=0)
# And: t_AB = (m_AB + m_BA) / 2
#
# These are DIFFERENT quantities! OLS coef_AB ≠ m_AB + m_BA.
# OLS coef_AB = m_AB - (A's home resid against B)
# While 2*t_AB = m_AB + m_BA
#
# For identity: sum_pairs(coef_AB * weight) ≈ sum_pairs(m_AB + m_BA) only if
# "A's home resid against B" ≈ -m_BA. That would hold if the game is zero-sum
# AND the focal draw doesn't affect the expected score.
# But the focal draw DOES affect the expected score (the binned offset is from
# focal perspective), so the residuals are not zero-sum per game.

# Let's check: for a single game, is y_bin(focal=white) + y_bin(focal=black) = 0?
# result_white + result_black = 1 (zero-sum outcome).
# exp_white + exp_black should = 1 if the binned curve is symmetric.
# Check: curve(d) + (1-curve(-d)) = curve(d) + 1 - curve(-d).
# For the curve to be symmetric: curve(-d) = 1-curve(d), i.e. curve(d)+curve(-d)=1.
# Empirical curve may not be exactly symmetric!

# Check curve symmetry
log.info("\nCurve symmetry check:")
asymmetry = []
for d in range(-800, 825, 25):
    s_plus = curve.get(d, 0.5)
    s_minus = curve.get(-d, 0.5)
    gap = s_plus + s_minus - 1.0
    if abs(gap) > 0.001:
        asymmetry.append((d, s_plus, s_minus, gap))
log.info(f"Bins with |curve(d)+curve(-d)-1| > 0.001: {len(asymmetry)}")
for d, sp, sm, gap in asymmetry[:10]:
    log.info(f"  bin {d:+4d}: curve({d:+d})={sp:.4f}, curve({-d:+d})={sm:.4f}, sum-1={gap:+.4f}")

# Total asymmetry: mean |gap| weighted by frequency
all_gaps = []
for d in range(-800, 825, 25):
    sp = curve.get(d, 0.5); sm = curve.get(-d, 0.5)
    all_gaps.append(sp + sm - 1.0)
log.info(f"Mean |asymmetry|: {np.mean(np.abs(all_gaps)):.5f}")

log_peak()

# ============================================================
# Step 2: Recompute with SYMMETRISED curve
# ============================================================
log.info("\n=== Step 2: Symmetrised curve ===")

# Force symmetry: curve_sym(d) = (curve(d) + 1 - curve(-d)) / 2
curve_sym = {}
for d in range(-800, 825, 25):
    sp = curve.get(d, 0.5); sm = curve.get(-d, 0.5)
    curve_sym[d] = (sp + (1-sm)) / 2

# Recompute expected score with symmetrised curve
cs['exp_sym'] = np.where(cs['white_focal']==1,
    cs['ebin'].map(curve_sym).fillna(0.5),
    1-(-cs['ebin']).map(curve_sym).fillna(0.5))
cs['y_sym'] = cs['result'] - cs['exp_sym']

# Check zero-sum: for each game, y_sym(focal) + y_sym(opponent) should = 0
# Since opponent's y_sym = (1-result) - curve_sym(-eloDiff) [from opp perspective],
# and focal's y_sym = result - curve_sym(eloDiff),
# sum = result - curve_sym(d) + (1-result) - (1-curve_sym(d)) = 0. QED.
log.info("Zero-sum verified by construction (symmetric curve)")

# Recompute OLS ordered-pair FE on symmetrised residual
def demean_fe2(y, X, gids):
    if not isinstance(gids[0], (str, np.str_)): gids = np.array([str(g) for g in gids])
    ug = np.unique(gids); gm = {g:i for i,g in enumerate(ug)}
    gi = np.array([gm[g] for g in gids]); ng = len(ug); k = X.shape[1]
    c = np.zeros(ng); ys = np.zeros(ng); xs = np.zeros((ng,k))
    np.add.at(c, gi, 1); np.add.at(ys, gi, y)
    for j in range(k): np.add.at(xs[:,j], gi, X[:,j])
    return y-ys[gi]/c[gi], X-xs[gi]/c[gi][:,None]

def ols_boot2(y, X, cidx, n_p, n_reps=2000, bs=200):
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

def run_simple(data, y_col, x_cols, fe_col=None, cluster_col='id', label=''):
    cols = list(set([y_col]+x_cols+[cluster_col]+([fe_col] if fe_col else [])))
    sub = data[cols].dropna()
    y = sub[y_col].values.astype(float); X = sub[x_cols].values.astype(float)
    if fe_col is None: X = np.column_stack([X, np.ones(len(y))])
    else: y, X = demean_fe2(y, X, sub[fe_col].values)
    cids = sub[cluster_col].values
    if isinstance(cids[0],(float,np.floating)): cids = cids.astype(int).astype(str)
    elif not isinstance(cids[0],(str,np.str_)): cids = np.array([str(c) for c in cids])
    up = np.unique(cids); pm = {p:i for i,p in enumerate(up)}
    ci = np.array([pm[c] for c in cids], dtype=np.intp)
    beta,lo,hi = ols_boot2(y, X, ci, len(up))
    idx = x_cols.index('away') if 'away' in x_cols else 0
    log.info(f"  {label}: Abroad={beta[idx]:.5f} [{lo[idx]:.5f}, {hi[idx]:.5f}] n={len(sub)}")
    return beta[idx], lo[idx], hi[idx], len(sub)

# Ordered-pair FE, no controls, symmetrised curve
b_sym, lo_sym, hi_sym, _ = run_simple(cs, 'y_sym', ['away'], fe_col='fed_pair_ord', label='Ord-pair, sym curve')
coef_half_sym = b_sym / 2

# Symmetry t with symmetrised residual
ps_sym = cs.groupby(['visitor_fed','local_fed']).agg(
    mr=('y_sym','mean'), n=('y_sym','size')).reset_index()
# Only visitor games for symmetry
vis_sym = cs[cs['away']==1].groupby(['visitor_fed','local_fed']).agg(
    mr=('y_sym','mean'), n=('y_sym','size')).reset_index()

AB_s = vis_sym.rename(columns={'visitor_fed':'A','local_fed':'B','mr':'m_AB','n':'n_AB'})
BA_s = vis_sym.rename(columns={'visitor_fed':'B','local_fed':'A','mr':'m_BA','n':'n_BA'})
mg_s = AB_s.merge(BA_s, on=['A','B']).query('n_AB>=30 and n_BA>=30')
mg_s['t'] = (mg_s['m_AB']+mg_s['m_BA'])/2
mg_s['hn'] = 2*mg_s['n_AB']*mg_s['n_BA']/(mg_s['n_AB']+mg_s['n_BA'])
t_sym_val = np.average(mg_s['t'], weights=mg_s['hn'])

log.info(f"\nSymmetrised curve:")
log.info(f"  Ord-pair coef / 2 = {coef_half_sym:.5f}")
log.info(f"  Symmetry t        = {t_sym_val:.5f}")
log.info(f"  Gap               = {abs(coef_half_sym - t_sym_val):.5f}")
if abs(coef_half_sym - t_sym_val) <= 0.002:
    log.info("  IDENTITY CHECK PASSED")
else:
    log.info(f"  IDENTITY CHECK STILL FAILS (gap {abs(coef_half_sym - t_sym_val):.5f})")

log_peak()

# ============================================================
# Step 3: If identity passes, rerun decomposition
# ============================================================
if abs(coef_half_sym - t_sym_val) <= 0.002:
    log.info("\n=== Rerunning decomposition with symmetrised curve ===")

    # Full controls
    CTRL = ['away','white_focal','ageDiff','femaleDiff','prevGamesDiff','practiceDiff','eloTrendDiff']
    CTRL_NO_PREV = ['away','white_focal','ageDiff','femaleDiff','practiceDiff','eloTrendDiff']

    # (A) Linear col3 on common sample
    b_lin,_,_,_ = run_simple(cs, 'result', ['away','eloDiff']+CTRL[1:], label='(A) linear col3')

    # (B) Sym-binned col3
    b_sbin,_,_,_ = run_simple(cs, 'y_sym', CTRL, label='(B) sym-binned col3')
    func_form = b_lin - b_sbin

    # (C) Sym-binned + ord-pair FE, with controls
    b_pair_ctrl,_,_,_ = run_simple(cs, 'y_sym', CTRL, fe_col='fed_pair_ord', label='(C) sym-binned + ord-pair + controls')
    pool_asym = b_sbin - b_pair_ctrl

    # (D) Sym-binned + ord-pair FE, without prevGames
    b_pair_noprev,_,_,_ = run_simple(cs, 'y_sym', CTRL_NO_PREV, fe_col='fed_pair_ord', label='(D) sym-binned + ord-pair, no prevGames')
    prevgames_effect = b_pair_ctrl - b_pair_noprev

    # (E) Sym-binned + ord-pair FE, no controls = ≈2t
    b_noctl,_,_,_ = run_simple(cs, 'y_sym', ['away'], fe_col='fed_pair_ord', label='(E) sym-binned + ord-pair, no controls')
    other_ctrl = b_pair_noprev - b_noctl

    # (F) Travel = coef/2 ≈ t
    travel = b_noctl

    log.info(f"\n--- Sequential decomposition (sym curve) ---")
    log.info(f"(A) Linear col3:          {b_lin:.5f}")
    log.info(f"(B) Sym-binned col3:      {b_sbin:.5f}  → func form:   {func_form:+.5f} ({100*func_form/b_lin:+.0f}%)")
    log.info(f"(C) + ord-pair + controls:{b_pair_ctrl:.5f}  → pool asym:   {pool_asym:+.5f} ({100*pool_asym/b_lin:+.0f}%)")
    log.info(f"(D) − prevGames:          {b_pair_noprev:.5f}  → prevGames:   {prevgames_effect:+.5f} ({100*prevgames_effect/b_lin:+.0f}%)")
    log.info(f"(E) − other controls:     {b_noctl:.5f}  → other ctrl:  {other_ctrl:+.5f} ({100*other_ctrl/b_lin:+.0f}%)")
    log.info(f"(F) Travel (≈2t):         {b_noctl:.5f}  ({100*b_noctl/b_lin:+.0f}%)")
    total = func_form + pool_asym + prevgames_effect + other_ctrl + b_noctl
    log.info(f"Sum: {total:.5f} vs original {b_lin:.5f}")

    # Symmetry t with CI
    rng2 = np.random.default_rng(42); bt = []
    for _ in range(2000):
        idx = rng2.choice(len(mg_s), size=len(mg_s), replace=True)
        bt.append(np.average(mg_s['t'].iloc[idx], weights=mg_s['hn'].iloc[idx]))
    bt = np.array(bt); tlo,thi = np.percentile(bt,[2.5,97.5])
    log.info(f"\nSymmetry t: {t_sym_val:.5f} [{tlo:.5f}, {thi:.5f}]")

    # Verdict
    log.info(f"\n=== VERDICT ===")
    log.info(f"Identity check: PASSED (gap {abs(coef_half_sym-t_sym_val):.5f})")
    log.info(f"Symmetry t: {'ZERO' if thi < 0.005 else 'POSITIVE'} ({t_sym_val:.5f} [{tlo:.5f},{thi:.5f}])")
    log.info(f"prevGames confound: {prevgames_effect:+.5f} of {b_lin:.5f} = {100*prevgames_effect/b_lin:.0f}%")

else:
    log.info("\nIdentity check still fails. Investigating further...")

    # Step 3 fallback: check individual game residuals
    log.info("\n=== Step 3: Individual game check ===")
    sample_games = cs.head(10)
    for i, (_, g) in enumerate(sample_games.iterrows()):
        log.info(f"Game {i}: white_focal={g['white_focal']}, away={g['away']}, "
                 f"eloDiff={g['eloDiff']:.0f}, ebin={g['ebin']}, "
                 f"exp_bin={g['exp_bin']:.4f}, exp_sym={g['exp_sym']:.4f}, "
                 f"y_bin={g['y_bin']:.4f}, y_sym={g['y_sym']:.4f}, "
                 f"result={g['result']}")

log_peak()
log.info("\n=== DONE ===")
