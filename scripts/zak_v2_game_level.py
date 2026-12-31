"""
Zak (2021) game-level replication v2.
OSF 5% subset: Traveling_Sample.dta (275K games, 38K with 1 local player).
Registered R1-R4 committed before this script runs.
"""

import os, sys, logging, psutil, hashlib
import pandas as pd
import numpy as np

os.chdir(r"C:\Users\micha\OneDrive\Pulpit\Kalshi\Prediction_Markets_Public")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler("chess_data/scripts/zak_v2_game_level.log", mode="w"),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)

def log_peak():
    rss = psutil.Process().memory_info().rss/1024**3; log.info(f"RSS: {rss:.2f} GB"); return rss

def player_clustered_bootstrap(y, X, cluster_ids, n_reps=2000, bs=200):
    """OLS with player-clustered Poisson bootstrap. Returns coefs and CIs for each X column."""
    n, k = X.shape
    # Point estimate via weighted least squares (weights=1)
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)

    up = np.unique(cluster_ids); pm = {p:i for i,p in enumerate(up)}
    cidx = np.array([pm[c] for c in cluster_ids], dtype=np.intp); n_p = len(up)
    rng = np.random.default_rng(42)
    boot_betas = []
    for s in range(0, n_reps, bs):
        bn = min(bs, n_reps - s)
        P = rng.poisson(1, size=(bn, n_p)).astype(float)
        for b in range(bn):
            w = P[b][cidx]
            Xw = X * w[:, np.newaxis]; yw = y * w
            try:
                bb = np.linalg.solve(Xw.T @ X, Xw.T @ y * 1.0)
                # Actually: weighted OLS = (X'WX)^-1 X'Wy
                W = np.diag(w) if n < 5000 else None  # too big for diag
                # Use element-wise: X'WX = (X*sqrt(w))' (X*sqrt(w))
                sw = np.sqrt(w)
                Xs = X * sw[:, np.newaxis]; ys = y * sw
                bb = np.linalg.solve(Xs.T @ Xs, Xs.T @ ys)
                boot_betas.append(bb)
            except np.linalg.LinAlgError:
                pass
    boot_betas = np.array(boot_betas)
    cis = np.percentile(boot_betas, [2.5, 97.5], axis=0)
    return beta, cis[0], cis[1]

def fast_ols_cluster_boot(y, X, cidx, n_p, n_reps=2000, bs=200):
    """Fast OLS with clustered bootstrap. cidx is int array into unique players."""
    n, k = X.shape
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    rng = np.random.default_rng(42)
    boot_betas = []
    for s in range(0, n_reps, bs):
        bn = min(bs, n_reps - s)
        P = rng.poisson(1, size=(bn, n_p)).astype(np.float32)
        for b in range(bn):
            w = P[b][cidx].astype(float)
            sw = np.sqrt(np.maximum(w, 0))
            Xs = X * sw[:, np.newaxis]; ys = y * sw
            XtX = Xs.T @ Xs
            if np.linalg.det(XtX) > 1e-10:
                bb = np.linalg.solve(XtX, Xs.T @ ys)
                boot_betas.append(bb)
    boot_betas = np.array(boot_betas)
    if len(boot_betas) == 0:
        return beta, np.full(k, np.nan), np.full(k, np.nan)
    cis = np.percentile(boot_betas, [2.5, 97.5], axis=0)
    return beta, cis[0], cis[1]

def demean_fe(y, X, group_ids):
    """Within-group demeaning for fixed effects."""
    # Ensure group_ids are hashable scalars
    if hasattr(group_ids[0], '__len__'):
        group_ids = np.array([str(g) for g in group_ids])
    unique_g = np.unique(group_ids)
    gmap = {g:i for i,g in enumerate(unique_g)}
    gidx = np.array([gmap[g] for g in group_ids])
    # Compute group means using scatter
    n_g = len(unique_g)
    k = X.shape[1]
    # Group sums and counts
    counts = np.zeros(n_g)
    y_sums = np.zeros(n_g)
    X_sums = np.zeros((n_g, k))
    np.add.at(counts, gidx, 1)
    np.add.at(y_sums, gidx, y)
    for j in range(k):
        np.add.at(X_sums[:, j], gidx, X[:, j])
    # Demean
    y_dm = y - y_sums[gidx] / counts[gidx]
    X_dm = X - X_sums[gidx] / counts[gidx][:, np.newaxis]
    return y_dm, X_dm

log.info("=== PART A: Reproduce ===")

# ============================================================
# Step 1: Load and describe
# ============================================================
log.info("Step 1: Load OSF data")
df = pd.read_stata('chess_data/raw/zak_osf/Traveling_Sample.dta')
log.info(f"Rows: {len(df)}, Columns: {list(df.columns)}")

# Hash player IDs for privacy
salt = open("chess_data/.salt").read().strip() if os.path.exists("chess_data/.salt") else ""

# Classify
df['whiteAtHome'] = (df['whiteCountry'] == df['tourCountry']).astype(int)
df['blackAtHome'] = (df['blackCountry'] == df['tourCountry']).astype(int)
df['localPlayers'] = df['whiteAtHome'] + df['blackAtHome']

log.info(f"localPlayers: {df['localPlayers'].value_counts().to_dict()}")

# Main sample: exactly one local player
main = df[df['localPlayers'] == 1].copy()
log.info(f"Main sample (1 local): {len(main)}")

# ============================================================
# Step 2: Re-implement Table 2A
# ============================================================
log.info("\nStep 2: Table 2A reproduction")

# Random focal player (Zak uses runiform; we fix seed for reproducibility)
rng = np.random.default_rng(42)
main['white_focal'] = (rng.random(len(main)) < 0.5).astype(int)

# Generate variables exactly as in Stata code
main['id'] = np.where(main['white_focal'] == 1, main['wid'], main['bid'])
main['oppid'] = np.where(main['white_focal'] == 1, main['bid'], main['wid'])

for var, wvar, bvar in [
    ('Elo', 'whiteElo', 'blackElo'), ('Age', 'whiteAge', 'blackAge'),
    ('Female', 'whiteFemale', 'blackFemale'), ('AtHome', 'whiteAtHome', 'blackAtHome'),
    ('PrevGames', 'whitePrevGamesAtCountry', 'blackPrevGamesAtCountry'),
    ('Practice', 'whitePractice', 'blackPractice'),
    ('EloTrend', 'whiteEloTrend', 'blackEloTrend'),
]:
    main[var] = np.where(main['white_focal'] == 1, main[wvar], main[bvar])
    main[f'opp{var}'] = np.where(main['white_focal'] == 1, main[bvar], main[wvar])

main['away'] = 1 - main['AtHome']
main['result'] = np.where(main['white_focal'] == 1, main['whiteResult'], 1 - main['whiteResult'])
main['eloDiff'] = main['Elo'] - main['oppElo']
main['ageDiff'] = main['Age'] - main['oppAge']
main['femaleDiff'] = main['Female'] - main['oppFemale']
main['prevGamesDiff'] = main['PrevGames'] - main['oppPrevGames']
main['practiceDiff'] = main['Practice'] - main['oppPractice']
main['eloTrendDiff'] = main['EloTrend'] - main['oppEloTrend']

# Dyad ID (ordered)
main['idA'] = np.minimum(main['id'], main['oppid'])
main['idB'] = np.maximum(main['id'], main['oppid'])
main['dyid'] = main['idA'].astype(str) + '_' + main['idB'].astype(str)

# Drop NaN rows for each spec
def run_spec(data, y_col, x_cols, fe_col=None, cluster_col='id', label=''):
    """Run OLS with optional FE, clustered bootstrap."""
    cols = [y_col] + x_cols + [cluster_col]
    if fe_col: cols.append(fe_col)
    sub = data[cols].dropna()
    y = sub[y_col].values.astype(float)
    X = sub[x_cols].values.astype(float)
    # Add constant if no FE
    if fe_col is None:
        X = np.column_stack([X, np.ones(len(y))])
        x_names = x_cols + ['_cons']
    else:
        x_names = x_cols
        y, X = demean_fe(y, X, sub[fe_col].values)

    # Cluster index — ensure hashable
    cids = sub[cluster_col].values
    if isinstance(cids[0], (float, np.floating)):
        cids = cids.astype(int).astype(str)
    elif not isinstance(cids[0], str):
        cids = np.array([str(c) for c in cids])
    up = np.unique(cids); pm = {p:i for i,p in enumerate(up)}
    cidx = np.array([pm[c] for c in cids], dtype=np.intp)

    beta, ci_lo, ci_hi = fast_ols_cluster_boot(y, X, cidx, len(up))

    # Find away coefficient
    if 'away' in x_cols:
        idx = x_cols.index('away')
    elif 'u_away' in x_cols:
        idx = x_cols.index('u_away')
    else:
        idx = 0

    log.info(f"  {label}: Abroad={beta[idx]:.5f} [{ci_lo[idx]:.5f}, {ci_hi[idx]:.5f}], "
             f"eloDiff={beta[x_cols.index('eloDiff') if 'eloDiff' in x_cols else 1]:.5f}, n={len(sub)}")
    return beta, ci_lo, ci_hi, len(sub)

# Col 1: result ~ away + eloDiff, cluster(id)
run_spec(main, 'result', ['away', 'eloDiff'], label='Col 1 (no controls)')

# Col 2: + white ageDiff femaleDiff prevGamesDiff
run_spec(main, 'result', ['away', 'eloDiff', 'white_focal', 'ageDiff', 'femaleDiff', 'prevGamesDiff'],
         label='Col 2 (+controls)')

# Col 3: + practiceDiff eloTrendDiff
run_spec(main, 'result', ['away', 'eloDiff', 'white_focal', 'ageDiff', 'femaleDiff',
                           'prevGamesDiff', 'practiceDiff', 'eloTrendDiff'],
         label='Col 3 (+practice/momentum)')

# Col 4: + focal-player FE
run_spec(main, 'result', ['away', 'eloDiff', 'white_focal', 'ageDiff', 'femaleDiff',
                           'prevGamesDiff', 'practiceDiff', 'eloTrendDiff'],
         fe_col='id', label='Col 4 (player FE)')

# Col 5: + dyad FE
run_spec(main, 'result', ['away', 'eloDiff', 'white_focal', 'ageDiff', 'femaleDiff',
                           'prevGamesDiff', 'practiceDiff', 'eloTrendDiff'],
         fe_col='dyid', label='Col 5 (dyad FE)')

log.info(f"\nPublished (Table 2A): Col1=0.026, Col2=0.038, Col3=0.029, Col4=0.021, Col5=0.021")
log_peak()

# ============================================================
# Step 3: Ordered dyad
# ============================================================
log.info("\nStep 3: Ordered dyad")

# How many dyads have games in both players' countries?
dyad_locs = main.groupby('dyid').agg(
    n_games=('result', 'size'),
    n_away=('away', 'sum'),
    n_home=('away', lambda x: (1-x).sum()),
).reset_index()
both = dyad_locs[(dyad_locs['n_away'] > 0) & (dyad_locs['n_home'] > 0)]
log.info(f"Dyads with games in both directions: {len(both)} of {len(dyad_locs)}")

# For ordered dyad: Abroad is always for the lower-ID player (idA)
main['away_ordered'] = np.where(main['id'] == main['idA'], main['away'], 1 - main['away'])
run_spec(main, 'result', ['away_ordered', 'eloDiff', 'white_focal', 'ageDiff', 'femaleDiff',
                           'prevGamesDiff', 'practiceDiff', 'eloTrendDiff'],
         fe_col='dyid', label='Col 5 ordered dyad')

log_peak()

# ============================================================
# PART B: Decompose at game level
# ============================================================
log.info("\n=== PART B: Decompose ===")

# Step 4: Federation-pair FE
log.info("Step 4: Federation-pair FE")

# Unordered federation pair
main['fedA'] = np.minimum(main['whiteCountry'].values, main['blackCountry'].values)
main['fedB'] = np.maximum(main['whiteCountry'].values, main['blackCountry'].values)
main['fed_pair'] = main['fedA'] + '_' + main['fedB']

# Focal player's federation and opponent's
main['fed'] = np.where(main['white_focal'] == 1, main['whiteCountry'], main['blackCountry'])
main['opp_fed'] = np.where(main['white_focal'] == 1, main['blackCountry'], main['whiteCountry'])

run_spec(main, 'result', ['away', 'eloDiff', 'white_focal', 'ageDiff', 'femaleDiff',
                           'prevGamesDiff', 'practiceDiff', 'eloTrendDiff'],
         fe_col='fed_pair', label='Col 3 + fed-pair FE')

# ============================================================
# Step 5: Symmetry decomposition
# ============================================================
log.info("\nStep 5: Symmetry decomposition")

# Fit expected score from local-vs-local games
local_local = df[df['localPlayers'] == 2].copy()
local_local['eloDiff_wh'] = local_local['whiteElo'] - local_local['blackElo']
# OLS: whiteResult ~ eloDiff + white_plays_white (colour advantage)
X_ll = np.column_stack([local_local['eloDiff_wh'].values, np.ones(len(local_local))])
y_ll = local_local['whiteResult'].values
mask_ll = ~np.isnan(X_ll).any(axis=1) & ~np.isnan(y_ll)
X_ll, y_ll = X_ll[mask_ll], y_ll[mask_ll]
beta_ll = np.linalg.solve(X_ll.T @ X_ll, X_ll.T @ y_ll)
log.info(f"Local-vs-local model: eloDiff_coef={beta_ll[0]:.6f}, intercept={beta_ll[1]:.4f}")

# For local-vs-visitor games, compute residual
# Need to identify: for each game, which player is the visitor, which is local
# In main sample (1 local), focal player may be visitor or local
# Residual = result - expected (from focal player's perspective)
main['expected'] = beta_ll[0] * main['eloDiff'] + beta_ll[1]
# Adjust for colour: focal player might be white or black
# The model predicts white's score. Focal-as-white: expected as above.
# Focal-as-black: expected = 1 - (beta0 * (-eloDiff) + beta1) = 1 - beta1 + beta0*eloDiff
# Simplification: eloDiff already accounts for perspective, and beta_ll[1] is the white advantage
main['expected_adj'] = np.where(main['white_focal'] == 1,
                                 beta_ll[0] * main['eloDiff'] + beta_ll[1],
                                 1 - (beta_ll[0] * (-main['eloDiff']) + beta_ll[1]))
main['resid'] = main['result'] - main['expected_adj']

# For each federation pair with >= 100 games in each direction:
# visitor_fed = fed of the away player, host = tourCountry
main['visitor_fed'] = np.where(main['away'] == 1, main['fed'], main['opp_fed'])
main['local_fed'] = np.where(main['away'] == 1, main['opp_fed'], main['fed'])

# m_AB = mean resid when A visits B's country (A is visitor, B is local)
# Group by (visitor_fed, local_fed)
pair_stats = main.groupby(['visitor_fed', 'local_fed']).agg(
    mean_resid=('resid', 'mean'),
    n=('resid', 'size'),
).reset_index()

# For pairs with games in both directions
pairs_AB = pair_stats.rename(columns={'visitor_fed': 'A', 'local_fed': 'B',
                                       'mean_resid': 'm_AB', 'n': 'n_AB'})
pairs_BA = pair_stats.rename(columns={'visitor_fed': 'B', 'local_fed': 'A',
                                       'mean_resid': 'm_BA', 'n': 'n_BA'})
merged = pairs_AB.merge(pairs_BA, on=['A', 'B'])
merged = merged[(merged['n_AB'] >= 100) & (merged['n_BA'] >= 100)]

log.info(f"Federation pairs with >= 100 games each direction: {len(merged)}")

if len(merged) > 0:
    merged['t'] = (merged['m_AB'] + merged['m_BA']) / 2
    merged['d'] = (merged['m_AB'] - merged['m_BA']) / 2
    merged['harm_n'] = 2 * merged['n_AB'] * merged['n_BA'] / (merged['n_AB'] + merged['n_BA'])

    # Weighted mean of t
    wt_mean_t = np.average(merged['t'], weights=merged['harm_n'])
    # Bootstrap CI for weighted mean t (simple, not player-clustered since these are pair-level)
    rng = np.random.default_rng(42)
    boot_t = []
    for _ in range(2000):
        idx = rng.choice(len(merged), size=len(merged), replace=True)
        boot_t.append(np.average(merged['t'].iloc[idx], weights=merged['harm_n'].iloc[idx]))
    boot_t = np.array(boot_t)
    t_lo, t_hi = np.percentile(boot_t, [2.5, 97.5])
    log.info(f"Weighted mean travel effect t = {wt_mean_t:.5f} [{t_lo:.5f}, {t_hi:.5f}]")

    # Distribution of t
    log.info(f"t distribution: mean={merged['t'].mean():.5f}, median={merged['t'].median():.5f}, "
             f"std={merged['t'].std():.5f}")

    # 20 largest |d|
    merged_sorted = merged.reindex(merged['d'].abs().sort_values(ascending=False).index)
    log.info(f"\n20 largest |d| (rating gap):")
    for _, r in merged_sorted.head(20).iterrows():
        log.info(f"  {r['A']:3s} vs {r['B']:3s}: d={r['d']:+.4f} t={r['t']:+.4f} "
                 f"(n_AB={r['n_AB']:.0f}, n_BA={r['n_BA']:.0f})")
else:
    log.info("WARNING: not enough pairs for symmetry decomposition on 5% sample")
    # With only 38K main-sample games, 100 games per direction is demanding
    # Try with lower threshold
    for threshold in [50, 30, 10]:
        merged_low = pairs_AB.merge(pairs_BA, on=['A', 'B'])
        merged_low = merged_low[(merged_low['n_AB'] >= threshold) & (merged_low['n_BA'] >= threshold)]
        if len(merged_low) > 0:
            log.info(f"  Threshold {threshold}: {len(merged_low)} pairs")
            merged_low['t'] = (merged_low['m_AB'] + merged_low['m_BA']) / 2
            merged_low['d'] = (merged_low['m_AB'] - merged_low['m_BA']) / 2
            merged_low['harm_n'] = 2 * merged_low['n_AB'] * merged_low['n_BA'] / (merged_low['n_AB'] + merged_low['n_BA'])
            wt_mean_t = np.average(merged_low['t'], weights=merged_low['harm_n'])
            log.info(f"  Weighted mean t = {wt_mean_t:.5f}")
            # Top |d|
            ms = merged_low.reindex(merged_low['d'].abs().sort_values(ascending=False).index)
            for _, r in ms.head(10).iterrows():
                log.info(f"    {r['A']:3s} vs {r['B']:3s}: d={r['d']:+.4f} t={r['t']:+.4f}")
            break

log_peak()

# ============================================================
# Step 6: Subsets
# ============================================================
log.info("\n=== Step 6: Subsets ===")

# European federations
EUR_FEDS = ['ENG','GER','FRA','ESP','ITA','NED','POL','CZE','SVK','HUN','ROU','BUL','SRB',
            'CRO','SLO','AUT','SUI','NOR','SWE','DEN','FIN','BEL','GRE','TUR','UKR','RUS',
            'BLR','LTU','LAT','EST','ISR','GEO','ARM','AZE','MNE','MKD','BIH','POR','IRL',
            'SCO','WLS','ICE','LUX','AND','MLT','CYP','FID','ALB','KOS','MDA','FAI','MNC',
            'LIE','SMR','JCI','GCI']

# (a) European-only pairs (R4)
eur_main = main[(main['fed'].isin(EUR_FEDS)) & (main['opp_fed'].isin(EUR_FEDS))]
log.info(f"\n(a) European-only: {len(eur_main)} games")
if len(eur_main) >= 100:
    run_spec(eur_main, 'result', ['away', 'eloDiff', 'white_focal', 'ageDiff', 'femaleDiff',
                                   'prevGamesDiff', 'practiceDiff', 'eloTrendDiff'],
             label='R4: EUR-EUR col 3')

# (b) Excluding IND, POL, SVK, AUT (Zak's noted outliers)
excl_zak = main[~main['fed'].isin(['IND','POL','SVK','AUT']) &
                ~main['opp_fed'].isin(['IND','POL','SVK','AUT'])]
log.info(f"\n(b) Excl IND/POL/SVK/AUT: {len(excl_zak)} games")
run_spec(excl_zak, 'result', ['away', 'eloDiff', 'white_focal', 'ageDiff', 'femaleDiff',
                               'prevGamesDiff', 'practiceDiff', 'eloTrendDiff'],
         label='Excl Zak outliers')

# (c) Excluding underrated-6
excl_u6 = main[~main['fed'].isin(['IND','CHN','UZB','KAZ','VIE','SRI']) &
               ~main['opp_fed'].isin(['IND','CHN','UZB','KAZ','VIE','SRI'])]
log.info(f"\n(c) Excl underrated-6: {len(excl_u6)} games")
run_spec(excl_u6, 'result', ['away', 'eloDiff', 'white_focal', 'ageDiff', 'femaleDiff',
                              'prevGamesDiff', 'practiceDiff', 'eloTrendDiff'],
         label='Excl underrated-6')

log_peak()

# ============================================================
# Verdicts
# ============================================================
log.info("\n=== VERDICTS ===")
log.info("R1: Check Col 3 above vs published 0.029")
log.info("R2: Check t above vs threshold 0.005")
log.info("R3: Check d for IND/CHN pairs above")
log.info("R4: Check EUR-EUR col 3 above")

log.info("\n=== DONE ===")
peak = log_peak()
log.info(f"Peak RSS: {peak:.2f} GB")
