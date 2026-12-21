"""Shared code for notebooks 03 and 04: data, causal features, folds, models, metrics and tests.

Rules built in:
- Only the 1990-2023 file is opened. 2024-2026 is the held-out test period.
- Every feature at row t uses rows <= t only (tested by truncation in `check_causal`).
- Scalers, quantile cut-offs and model coefficients are estimated on each fold's training rows only.
"""
from pathlib import Path
import numpy as np, pandas as pd, scipy.linalg as sla
from scipy.stats import norm, rankdata

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'data' / 'raw' / 'par-yield-curve-rates-1990-2023.csv'
RES, FIG = HERE / 'results', HERE / 'figures'
MATS = ['1 mo', '3 mo', '6 mo', '1 yr', '2 yr', '3 yr', '5 yr', '7 yr', '10 yr', '20 yr', '30 yr']
YRS = np.array([1 / 12, .25, .5, 1, 2, 3, 5, 7, 10, 20, 30])
M = len(MATS)
IX = {m: i for i, m in enumerate(MATS)}
WARM, START = '2009-01-02', '2010-10-12'          # rows before START only warm up the rolling windows
BASE_W = [1, 3, 5, 10, 30]
TRAIN, VAL, FOLDS = 2000, 252, 5
EPS = 1e-9
NBR = [(1, 2)] + [(i - 1, i + 1) for i in range(1, M - 1)] + [(M - 3, M - 2)]     # neighbours (the two nearest at the ends)
SPREADS = [('3 mo', '1 mo'), ('2 yr', '3 mo'), ('10 yr', '2 yr'), ('30 yr', '10 yr')]


def load_rates():
    d = pd.read_csv(DATA)
    d['date'] = pd.to_datetime(d['date'], format='%m/%d/%Y')
    r = d.set_index('date').sort_index()[MATS].dropna(how='all')
    r = r.loc[WARM:'2023-12-31']
    assert not r.isna().any().any() and r.index.max() < pd.Timestamp('2024-01-01')
    return r


# ---------- rolling helpers (row t uses rows t-w+1 .. t) ----------
def rsum(a, w):
    c = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a]), 0)
    out = np.full(a.shape, np.nan)
    out[w - 1:] = c[w:] - c[:-w]
    return out


def rmean(a, w): return rsum(a, w) / w


def rstd(a, w):
    a = a - np.nanmean(a[:w], 0)                                    # shift by a constant for precision
    return np.sqrt(np.clip(rmean(a * a, w) - rmean(a, w) ** 2, 0, None))


def skipna(f, a, w):
    """Rolling function on an array whose first rows are NaN."""
    k = int(np.isnan(a).any(1).sum())
    out = np.full(a.shape, np.nan)
    out[k:] = f(a[k:], w)
    return out


def zscore(a, w, floor):
    s = skipna(rstd, a, w)
    return (a - skipna(rmean, a, w)) / np.maximum(s, floor)


def neighbour_reg(Y, w=252):
    """Each yield regressed on its two neighbours over rows t-w .. t-1; residual at t. Returns residual, rmse, weights."""
    T = len(Y)
    res, rm, B = np.full((T, M), np.nan), np.full((T, M), np.nan), np.full((T, M, 2), np.nan)
    Z = Y - Y[0]
    lag = lambda a: np.vstack([np.full((1, a.shape[1]), np.nan), a[:-1]])
    for m, (a, b) in enumerate(NBR):
        c = Z[:, [a, b, m]]
        mu = lag(rmean(c, w))
        P = np.stack([c[:, 0] ** 2, c[:, 1] ** 2, c[:, 0] * c[:, 1], c[:, 0] * c[:, 2], c[:, 1] * c[:, 2], c[:, 2] ** 2], 1)
        q = lag(rmean(P, w))
        saa, sbb, sab = q[:, 0] - mu[:, 0] ** 2, q[:, 1] - mu[:, 1] ** 2, q[:, 2] - mu[:, 0] * mu[:, 1]
        say, sby, syy = q[:, 3] - mu[:, 0] * mu[:, 2], q[:, 4] - mu[:, 1] * mu[:, 2], q[:, 5] - mu[:, 2] ** 2
        saa, sbb = saa + 1.0, sbb + 1.0                              # 1 bp^2 of ridge: keeps the fit stable when neighbours are almost collinear
        det = saa * sbb - sab ** 2
        b1, b2 = (say * sbb - sby * sab) / det, (sby * saa - say * sab) / det
        res[:, m] = c[:, 2] - mu[:, 2] - b1 * (c[:, 0] - mu[:, 0]) - b2 * (c[:, 1] - mu[:, 1])
        rm[:, m] = np.sqrt(np.clip(syy - b1 * say - b2 * sby, 0, None))
        B[:, m, 0], B[:, m, 1] = b1, b2
    return res, rm, B


def interp_weights():
    W = np.zeros((M, M))                                             # row m: weights on the other maturities
    for m, (a, b) in enumerate(NBR):
        wb = (YRS[m] - YRS[a]) / (YRS[b] - YRS[a])
        W[m, a], W[m, b] = 1 - wb, wb
    return W                                                         # ends are linear extrapolations (used only as 'edge' cases)


TEMPL = np.stack([np.ones(M), np.linspace(-1, 1, M), 1 - 3 * np.linspace(-1, 1, M) ** 2], 1)


def rolling_pca(D, w=252, step=21, k=3):
    """Loadings (T x M x k) from the covariance of the last w daily changes, refit every `step` rows, held in between."""
    T, L, V = len(D), np.full((len(D), M, k), np.nan), np.full((len(D), k), np.nan)
    cur = None
    for t in range(w, T):
        if (t - w) % step == 0:
            x = D[t - w + 1:t + 1]
            ev, U = np.linalg.eigh(np.cov(x.T))
            U = U[:, ::-1][:, :k]
            cur = U * np.where((U * TEMPL).sum(0) >= 0, 1, -1), ev[::-1][:k] / ev.sum()
        L[t], V[t] = cur
    return L, V


def build(Y):
    """All features from yields Y in bp (T x M, from WARM on). Values are T x M (own maturity) or T x 1 (same for every maturity)."""
    T = len(Y)
    D = np.vstack([np.full((1, M), np.nan), np.diff(Y, axis=0)])
    S = {w: np.vstack([np.full((1, M), np.nan), rsum(D[1:], w)]) for w in [1, 3, 5, 10, 21, 30, 63]}
    vol = {w: np.vstack([np.full((1, M), np.nan), np.sqrt(rmean(D[1:] ** 2, w))]) for w in [5, 21, 63, 252]}
    F, fam = {}, {}
    def add(f, name, a):
        F[name] = a if a.ndim == 2 else a[:, None]
        fam[name] = f
    # Baseline returns (own maturity). The full 55-column matrix is `base`.
    for w in BASE_W + [21, 63]:
        F[f'chg_{w}d'] = S[w]; fam[f'chg_{w}d'] = 'returns'
    base = np.concatenate([S[w] for w in BASE_W], 1)
    # 1. Curve state
    y = lambda m: Y[:, IX[m]]
    add('curve', 'own_level', Y)
    add('curve', 'level', (y('3 mo') + y('2 yr') + y('10 yr')) / 3)
    add('curve', 'slope', y('10 yr') - y('3 mo'))
    add('curve', 'curvature', 2 * y('2 yr') - y('3 mo') - y('10 yr'))
    for a, b in SPREADS:
        s, n = (y(a) - y(b))[:, None], f"{a}-{b}".replace(' ', '')
        ds = {w: np.vstack([np.full((w, 1), np.nan), s[w:] - s[:-w]]) for w in (5, 21)}
        add('curve', f'sp_{n}_chg5', ds[5]); add('curve', f'sp_{n}_chg21', ds[21])
        add('curve', f'sp_{n}_z63', zscore(s, 63, 1.0)); add('curve', f'sp_{n}_z252', zscore(s, 252, 1.0))
    # 2. Relative value
    W = interp_weights()
    ir = Y - Y @ W.T
    rr, rmse, B = neighbour_reg(Y)
    add('relval', 'interp_res', ir)
    add('relval', 'interp_z63', zscore(ir, 63, .5)); add('relval', 'interp_z252', zscore(ir, 252, .5))
    add('relval', 'nbr_res', rr); add('relval', 'nbr_t', rr / np.maximum(rmse, .5))
    add('relval', 'nbr_z63', zscore(rr, 63, .5))
    # 3. Volatility and regimes
    for w in (5, 21, 63): add('vol', f'vol_{w}', vol[w])
    r1, r2 = np.log((vol[5] + .5) / (vol[63] + .5)), np.log((vol[21] + .5) / (vol[252] + .5))
    add('vol', 'volratio_5_63', r1); add('vol', 'volratio_21_252', r2)
    disp = np.vstack([np.full((1, 1), np.nan), (D[1:] / np.maximum(vol[63][1:], .5)).std(1, keepdims=True)])
    add('vol', 'dispersion', disp); add('vol', 'dispersion_21', skipna(rmean, disp, 21))
    inv = (F['slope'] < 0).astype(float)
    add('vol', 'inverted', inv)
    for w in (1, 5, 21):
        mom = S[w] / (np.maximum(vol[63], .5) * np.sqrt(w))
        add('vol', f'mom{w}_x_volratio', mom * r2); add('vol', f'mom{w}_x_inverted', mom * inv)
        add('vol', f'mom{w}_x_disp', mom * (disp - 1))
    # 4. PCA
    L, ev = rolling_pca(D)
    sc = {w: np.einsum('tmk,tm->tk', L, S[w]) for w in (1, 5, 21, 63)}
    for w in (1, 5, 21, 63):
        for k in range(3): add('pca', f'pc{k+1}_{w}d', sc[w][:, k])
    f21 = np.sqrt(skipna(rmean, sc[1] ** 2, 21))
    for k in range(3): add('pca', f'pc{k+1}_vol21', f21[:, k])
    for w in (1, 5, 21): add('pca', f'pcres_{w}d', S[w] - np.einsum('tmk,tk->tm', L, sc[w]))
    # 5. Normalised momentum and mean reversion
    for w in (5, 21, 63): add('normmom', f'nmom_{w}', S[w] / (np.maximum(vol[63], .5) * np.sqrt(w)))
    for w in (21, 63, 252): add('normmom', f'dev_{w}', Y - rmean(Y, w))
    for w in (21, 63, 252): add('normmom', f'z_{w}', zscore(Y, w, .5))
    # Forward one-day targets, with weights known at t
    fwd = np.vstack([D[1:], np.full((1, M), np.nan)])
    fpc = np.einsum('tmk,tm->tk', L, fwd)
    tg = {'yield': fwd, 'pc': fpc, 'pcres': fwd - np.einsum('tmk,tk->tm', L, fpc), 'interp': fwd - fwd @ W.T,
          'nbr': fwd - np.stack([B[:, m, 0] * fwd[:, a] + B[:, m, 1] * fwd[:, b] for m, (a, b) in enumerate(NBR)], 1)}
    return dict(F=F, fam=fam, base=base, targets=tg, vol=vol, S=S, D=D, L=L, ev=ev)


def analysis_rows(index):
    """Rows START .. last row with a next-day target: the same rows as X_rf / Y_rf in notebook 02."""
    return np.flatnonzero((index >= START) & (np.arange(len(index)) < len(index) - 1))


def cut(B, rows):
    c = lambda a: a[rows]
    return dict(F={k: c(v) for k, v in B['F'].items()}, fam=B['fam'], base=c(B['base']), targets={k: c(v) for k, v in B['targets'].items()},
                vol={k: c(v) for k, v in B['vol'].items()}, S={k: c(v) for k, v in B['S'].items()}, D=c(B['D']), L=c(B['L']), ev=c(B['ev']))


def load():
    return prepare(load_rates())


def prepare(r):
    """Features, targets and dates from a table of yields (rows = days, columns = MATS)."""
    rows = analysis_rows(r.index)
    d = cut(build(r.to_numpy() * 100), rows)
    d['dates'], d['next'], d['Y'], d['levels'] = r.index[rows], r.index[rows + 1], d['targets']['yield'], r.to_numpy()[rows]
    for k, v in d['F'].items(): assert np.isfinite(v).all(), k
    return d


def make_folds(n, train=TRAIN, val=VAL, folds=FOLDS):
    first = n - folds * val
    return [(np.arange(first + k * val - 1 - train, first + k * val - 1), np.arange(first + k * val, first + (k + 1) * val)) for k in range(folds)]


def check_causal(n_cuts=6, seed=0):
    """Feature values at row t must not change when every later row is replaced by noise."""
    r = load_rates(); Y = r.to_numpy() * 100
    full, rows, g = build(Y), analysis_rows(r.index), np.random.default_rng(seed)
    for t in g.choice(rows, n_cuts, replace=False):
        Z = Y.copy(); Z[t + 1:] += np.cumsum(g.normal(0, 20, Z[t + 1:].shape), 0)
        b = build(Z)
        for k in full['F']:
            assert np.allclose(full['F'][k][:t + 1], b['F'][k][:t + 1], atol=1e-6, equal_nan=True), k
        assert np.allclose(full['base'][:t + 1], b['base'][:t + 1], equal_nan=True) and np.allclose(full['L'][:t + 1], b['L'][:t + 1], equal_nan=True)
    return len(full['F'])


# ---------- models ----------
LAM = np.logspace(-6, 2, 33)                                         # same penalty grid as notebook 02


def ridge(Xa, y, Xb, clip=None, w=None, ols=False, return_coef=False):
    """Ridge with intercept on training-standardised inputs; penalty by GCV on the training rows (as in notebook 02).
    y: rows or rows x targets. w: optional observation weights (GLS), mean 1."""
    y2 = y if y.ndim == 2 else y[:, None]
    mu, sd = Xa.mean(0), Xa.std(0); sd = np.where(sd > EPS, sd, 1)
    A, Bv = (Xa - mu) / sd, (Xb - mu) / sd
    if clip: A, Bv = np.clip(A, -clip, clip), np.clip(Bv, -clip, clip)
    n = len(A)
    if w is None:
        mA, mY = A.mean(0), y2.mean(0); Z, Yc = A - mA, y2 - mY
    else:
        w = w / w.mean(); mA, mY = (w[:, None] * A).mean(0), (w[:, None] * y2).mean(0)
        q = np.sqrt(w)[:, None]; Z, Yc = (A - mA) * q, (y2 - mY) * q
    U, s, Vt = sla.svd(Z, full_matrices=False, check_finite=False)
    k = s > s[0] * max(Z.shape) * np.finfo(float).eps
    U, s, Vt = U[:, k], s[k], Vt[k]
    c = U.T @ Yc
    if ols: f = np.ones((len(s), Yc.shape[1]))
    else:
        lam = LAM * s[0] ** 2
        G = s[:, None] ** 2 / (s[:, None] ** 2 + lam)
        rss = ((1 - G) ** 2).T @ c ** 2 + np.clip((Yc ** 2).sum(0) - (c ** 2).sum(0), 0, None)
        gcv = rss / (n - 1 - G.sum(0))[:, None] ** 2
        f = G[:, gcv.argmin(0)]
    coef = Vt.T @ (f * c / s[:, None])
    p = mY + (Bv - mA) @ coef
    p = p if y.ndim == 2 else p[:, 0]
    return (p, coef) if return_coef else p


def xcols(d, names, m):
    """Columns for maturity m: own-maturity features take column m, shared features their only column."""
    return np.column_stack([d['F'][n][:, m if d['F'][n].shape[1] == M else 0] for n in names]) if names else np.empty((len(d['Y']), 0))


def cv_ridge(d, names=(), folds=None, base=True, clip=None, Y=None, ols=False, scale=None):
    """Out-of-sample predictions (days x targets). base=True adds the 55 trailing returns. scale: T x M volatility known at t;
    then inputs that are own/base bp changes stay as given but observations are weighted by 1/scale^2."""
    folds = folds or make_folds(len(d['Y'])); Y = d['Y'] if Y is None else Y
    out = []
    for tr, va in folds:
        if not names and scale is None:
            out.append(ridge(d['base'][tr], Y[tr], d['base'][va], clip, ols=ols)); continue
        P = np.empty((len(va), Y.shape[1]))
        for m in range(Y.shape[1]):
            X = xcols(d, names, min(m, M - 1))
            if base: X = np.hstack([d['base'], X])
            P[:, m] = ridge(X[tr], Y[tr, m], X[va], clip, None if scale is None else scale[tr, m] ** -2., ols=ols)
        out.append(P)
    return np.vstack(out)


# ---------- metrics and tests ----------
def nw_t(x, L=10):
    """t-stat of the mean of x (rows x series) with Newey-West standard errors."""
    x = np.asarray(x, float); one = x.ndim == 1
    x = x[:, None] if one else x
    n, mu = len(x), x.mean(0); e = x - mu
    v = (e * e).mean(0)
    for l in range(1, L + 1): v = v + 2 * (1 - l / (L + 1)) * (e[l:] * e[:-l]).sum(0) / n
    with np.errstate(divide='ignore', invalid='ignore'): t = mu / np.sqrt(v / n)
    return float(t[0]) if one else t


def metrics(Y, P):
    """Per column: mse, zero-mean R2, IC, demeaned t and Newey-West t of prediction x outcome."""
    pnl, a, b = P * Y, P - P.mean(0), Y - Y.mean(0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return pd.DataFrame({'mse': ((Y - P) ** 2).mean(0), 'r2': 1 - ((Y - P) ** 2).sum(0) / (Y ** 2).sum(0),
                             'ic': (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0)),
                             't_dm': np.sqrt(len(Y)) * pnl.mean(0) / pnl.std(0, ddof=1), 't_hac': nw_t(pnl)})


def rel_loss(Y, P):
    """Daily squared error relative to predicting zero, averaged over targets (1 - its mean = mean R2)."""
    return ((Y - P) ** 2 / (Y ** 2).mean(0)).mean(1)


def dm(Y, A, B=None): return nw_t(rel_loss(Y, A) - rel_loss(Y, B if B is not None else 0 * Y))


def bh(p, q=.1):
    """Benjamini-Hochberg: boolean mask of discoveries at false discovery rate q."""
    p = np.asarray(p); o = np.argsort(p); ok = p[o] <= q * np.arange(1, len(p) + 1) / len(p)
    out = np.zeros(len(p), bool)
    if ok.any(): out[o[:np.flatnonzero(ok)[-1] + 1]] = True
    return out


def signals(d, name, stats):
    """Feature standardised with means and stds from the rows in `stats` (T x M)."""
    f = np.broadcast_to(d['F'][name], (len(d['Y']), M))
    s = f[stats].std(0)
    return (f - f[stats].mean(0)) / np.where(s > EPS, s, 1)


def save_rows(exp, rows):
    """Add or replace the rows of experiment `exp` in results/experiments.csv."""
    f = RES / 'experiments.csv'
    new = pd.DataFrame(rows); new.insert(0, 'exp', exp); new.insert(1, 'saved', pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'))
    if f.exists():
        old = pd.read_csv(f); new = pd.concat([old[old['exp'] != exp], new], ignore_index=True)
    new.to_csv(f, index=False, float_format='%.6g')


def result_rows(Y, P, model, folds_n=VAL, ref=None, names=MATS, **cfg):
    """One row per target plus the mean over targets, with DM tests and per-fold R2."""
    e = metrics(Y, P); rows = []
    fr = [1 - ((Y[i:i + folds_n] - P[i:i + folds_n]) ** 2).sum(0) / (Y[i:i + folds_n] ** 2).sum(0) for i in range(0, len(Y), folds_n)]
    for j in [-1, *range(Y.shape[1])]:
        s = slice(None) if j < 0 else [j]
        r = dict(model=model, target='mean' if j < 0 else names[j], n_days=len(Y), **cfg, **(e.mean() if j < 0 else e.iloc[j]).to_dict())
        r['dm_vs_zero'] = dm(Y[:, s], P[:, s])
        if ref is not None: r['dm_vs_ridge'] = dm(Y[:, s], P[:, s], ref[:, s])
        r |= {f'r2_fold{k + 1}': (f.mean() if j < 0 else f[j]) for k, f in enumerate(fr)}
        rows.append(r)
    return rows


# ---------- added for notebook 04 ----------
def early_folds(n, train=1000, val=252, k=4):
    """Four folds that end the day before the first usual validation day: December 2014 to December 2018."""
    first = make_folds(n)[0][1][0]
    return [(np.arange(a - 1 - train, a - 1), np.arange(a, a + val)) for a in range(first - k * val, first, val)]


def run_cv(fn, folds):
    """fn(train rows, validation rows) -> predictions. Returns them stacked over folds."""
    return np.vstack([fn(a, b) for a, b in folds])


def vscale(d, w=63):
    """Volatility known at t, floored at 0.5 bp."""
    return np.maximum(d['vol'][w], .5)


def norm_base(d):
    """The 55 trailing changes, each divided by its own 63-day volatility x sqrt(window)."""
    return np.hstack([d['S'][w] / (vscale(d) * np.sqrt(w)) for w in BASE_W])


def drop_level(P, Ytr, k=1):
    """Remove the part of a forecast that lies along the first k principal components of the training targets."""
    U = np.linalg.eigh(np.cov(Ytr.T))[1][:, ::-1][:, :k]
    return P - P @ U @ U.T


def calendar(d):
    """Facts about the next trading day (the target day), all known in advance, and curve slopes in bp per day of maturity."""
    nxt, L = d['next'], d['levels'] * 100
    wk = np.array([p.ordinal for p in nxt.to_period('W')]); dow = nxt.dayofweek.to_numpy()
    first_day = np.r_[True, np.diff(wk) != 0]
    to_end = pd.Series(range(len(nxt))).groupby(np.asarray(nxt.to_period('M').astype(str))).cumcount(ascending=False).to_numpy()
    c = dict(next=nxt, dow=dow, week=wk, first_day=first_day, to_end=to_end, DU=np.column_stack([np.eye(5)[dow], first_day]))
    c['slope'] = np.column_stack([(L[:, 1] - L[:, 0]) / 61, (L[:, 2] - L[:, 1]) / 91, (L[:, 3] - L[:, 2]) / 183, (L[:, 4] - L[:, 3]) / 365])
    # Day the 4-week bill is auctioned: Tuesday, then Thursday from December 2018 (schedule change known from outside this data set)
    c['ev1'] = np.where(nxt < '2018-12-01', dow == 1, dow == 3)
    return c


def auction_formula(c):
    """Expected jump when the published yield switches to a new bill that matures 7 days later. No fitted parameters."""
    f = np.zeros((len(c['dow']), M))
    f[:, 0], f[:, 1], f[:, 2] = 7 * c['slope'][:, 0] * c['ev1'], 7 * c['slope'][:, 1] * c['first_day'], 7 * c['slope'][:, 2] * c['first_day']
    return f


def formula_52w(d, c, tr):
    """1 yr: a new 52-week bill every 4 weeks, on a Tuesday, matures 28 days later. The week of the cycle is found on training rows."""
    tue = c['dow'] == 1; ph = c['week'] % 4
    k = np.argmax([d['Y'][tr][tue[tr] & (ph[tr] == j), 3].mean() for j in range(4)])
    f = np.zeros((len(tue), M)); f[:, 3] = 28 * c['slope'][:, 3] * (tue & (ph == k))
    return f


def stationary_bootstrap(n, reps, block, rng):
    """Row indices (reps x n) with geometric block lengths."""
    new, start = rng.random((reps, n)) < 1 / block, rng.integers(n, size=(reps, n))
    out = np.empty((reps, n), int); out[:, 0] = start[:, 0]
    for t in range(1, n): out[:, t] = np.where(new[:, t], start[:, t], (out[:, t - 1] + 1) % n)
    return out


def spa(gain, reps=5000, block=10, seed=0):
    """Hansen's test that the best of many models does not beat the benchmark. gain: days x models, benchmark loss minus model loss.
    Returns the best studentized gain, its p-value adjusted for the search, and all studentized gains."""
    n, mu = len(gain), gain.mean(0)
    ix = stationary_bootstrap(n, reps, block, np.random.default_rng(seed))
    bm = np.stack([gain[i].mean(0) for i in ix]); se = bm.std(0)
    z = mu / se
    keep = np.where(z > -np.sqrt(2 * np.log(np.log(n))), mu, 0)                 # clearly bad models do not affect the null
    boot = np.maximum(((bm - keep) / se).max(1), 0)
    return z.max(), (boot >= max(z.max(), 0)).mean(), z
