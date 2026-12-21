"""Every linear configuration tried for yields in the overnight work, as name -> (group, function(train rows, validation rows) -> forecasts)."""
from lab import *

CORE = ['nbr_res', 'nbr_z63', 'pcres_1d']
COMPACT = ['chg_1d', 'chg_5d', 'chg_63d', *CORE, 'curvature', 'sp_3mo-1mo_z63']


def registry(d, c):
    Y, F, B, S, n = d['Y'], d['F'], d['base'], d['S'], len(d['Y'])
    V, NB, DU, form = vscale(d), norm_base(d), c['DU'], auction_formula(c)
    bills = [i + M * k for k in range(5) for i in range(5)]
    own = lambda nm: np.stack([np.broadcast_to(F[q], (n, M)) for q in nm], 2)
    sh = lambda X, clip=3., ols=False: (lambda a, b: ridge(X[a], Y[a], X[b], clip, ols=ols))
    def per(names=(), X=None, g=None, clip=3., ols=False, f52=False):
        """Shared inputs X plus the target maturity's own features, fitted to what the formula g leaves over."""
        O = own(names) if names else np.empty((n, M, 0)); X_ = X if X is not None else np.empty((n, 0)); g0 = np.zeros((n, M)) if g is None else g
        def f(a, b):
            G = g0 + (formula_52w(d, c, a) if f52 else 0)
            if not names: return G[b] + ridge(X_[a], Y[a] - G[a], X_[b], clip, ols=ols)
            return G[b] + np.column_stack([ridge(np.hstack([X_[a], O[a, m]]), Y[a, m] - G[a, m], np.hstack([X_[b], O[b, m]]), clip, ols=ols) for m in range(M)])
        return f
    wins = lambda q: (lambda a, b: ridge(B[a], np.clip(Y[a], -q * Y[a].std(0), q * Y[a].std(0)), B[b], 3.))
    vn = lambda X, clip=3.: (lambda a, b: V[b] * ridge(X[a], Y[a] / V[a], X[b], clip))
    gls = lambda X: (lambda a, b: np.column_stack([ridge(X[a], Y[a, m], X[b], 3., w=V[a, m] ** -2.) for m in range(M)]))
    clip3 = sh(B)
    def wmeans(win, w=1., rest=True):
        def f(a, b):
            s = a if win is None else a[-win:]; mu = np.stack([Y[s][c['dow'][s] == k].mean(0) for k in range(5)]); dm_ = mu - Y[s].mean(0)
            return w * dm_[c['dow'][b]] + ridge(B[a], Y[a] - w * dm_[c['dow'][a]], B[b], 3.) if rest else mu[c['dow'][b]]
        return f
    full, H = np.hstack([B, DU]), np.hstack
    ME = (c['to_end'] == 0).astype(float)[:, None]
    phys = np.column_stack([c['first_day'] * 7 * c['slope'][:, 1], c['first_day'] * 7 * c['slope'][:, 2], (c['dow'] == 1) * 7 * c['slope'][:, 0], (c['dow'] == 3) * 7 * c['slope'][:, 0]])
    R = {
        'baseline': {'zero': lambda a, b: np.zeros((len(b), M)), 'OLS': sh(B, None, True), 'ridge (raw)': sh(B, None), 'ridge (clipped)': clip3},
        'clip level': {f'ridge, clip {q}': sh(B, q) for q in (1.5, 2., 4., 5.)},
        'estimator': {'winsorized target 3': wins(3), 'winsorized target 5': wins(5), 'vol-scaled inputs': sh(NB), 'vol-scaled inputs and target': vn(NB), 'vol-scaled, no clip': vn(NB, None), 'vol-scaled target only': vn(B),
                      'weighted by 1/vol^2': gls(B), 'weighted, vol-scaled inputs': gls(NB), 'no PC1 in forecast': lambda a, b: drop_level(clip3(a, b), Y[a]), 'no PC1-2 in forecast': lambda a, b: drop_level(clip3(a, b), Y[a], 2),
                      'vol-scaled, no PC1': lambda a, b: drop_level(vn(NB)(a, b), Y[a]), 'half forecast': lambda a, b: .5 * clip3(a, b)},
        'inputs': {'maturities up to 2 yr': sh(B[:, bills]), 'windows 1-5 days': sh(B[:, :33]), 'window 1 day': sh(B[:, :11]), 'compact 8': per(COMPACT), 'compact 8, OLS': per(COMPACT, ols=True), 'neighbor residual, OLS': per(['nbr_res'], ols=True),
                   'three residual features, OLS': per(CORE, ols=True), 'own returns only': per([f'chg_{w}d' for w in BASE_W]), 'returns + 63d change': sh(H([B, S[63]])), 'returns + neighbor residual': per(['nbr_res'], B), 'returns + residual features': per(CORE, B)},
        'calendar': {'returns + weekday': sh(H([B, c['DU'][:, :5]])), 'returns + weekday, first day': sh(full), 'returns + weekday x slopes': sh(H([full, phys])), 'weekday means only': wmeans(None, rest=False), 'weekday means 1 yr + returns': wmeans(252),
                     'weekday means 2 yr + returns': wmeans(500), 'weekday means + returns': wmeans(None), 'half weekday means + returns': wmeans(None, .5)},
        'auction formula': {'formula': lambda a, b: form[b], 'formula + returns': per(X=B, g=form), 'formula + half returns': lambda a, b: form[b] + .5 * (per(X=B, g=form)(a, b) - form[b]), 'formula + weekday': per(X=DU, g=form), 'formula + returns + weekday': per(X=full, g=form),
                            'formula + 52w': lambda a, b: (form + formula_52w(d, c, a))[b], 'formula + 52w + weekday': per(X=DU, g=form, f52=True), 'formula + 52w + returns + weekday': per(X=full, g=form, f52=True)},
        'combined': {'full': per(CORE, full, form), 'full - formula': per(CORE, full), 'full - weekday': per(CORE, B, form), 'full - returns': per(CORE, DU, form), 'full + month end': per(CORE, H([full, ME]), form), 'full + 63d change': per(CORE, H([full, S[63]]), form),
                     'full + curvature, spread z': per(CORE, H([full, F['curvature'], F['sp_3mo-1mo_z63']]), form), 'full, windows 1-5 days': per(CORE, H([B[:, :33], DU]), form), 'full, maturities up to 2 yr': per(CORE, H([B[:, bills], DU]), form),
                     'full, formula x 2': per(CORE, full, 2 * form), 'full + 52w': per(CORE, full, form, f52=True), 'full + 52w - returns': per(CORE, DU, form, f52=True)}}
    return {k: (g, f) for g, x in R.items() for k, f in x.items()}
