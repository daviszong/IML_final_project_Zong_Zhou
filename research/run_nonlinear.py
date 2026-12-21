"""Trees and small MLPs. Usage: python run_nonlinear.py. Writes results/nonlinear.npz (forecasts) for notebook 04. About 6 minutes on 14 processes."""
import sys, time
from lab import *
import lightgbm as lgb
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from mlp import train_mlps
from models import CORE, COMPACT

d = load(); c = calendar(d); Y, F, B, n = d['Y'], d['F'], d['base'], len(d['Y'])
BLOCKS = {'2014-18': early_folds(n), '2018-23': make_folds(n)}
form = auction_formula(c); AUX = np.column_stack([c['DU'], c['ev1'], c['slope'][:, :3]])
TARGET = {'yield': Y, 'yield after formula': Y - form, 'neighbor residual': d['targets']['nbr']}
CFG = [(dep, nt) for dep in (1, 2, 3) for nt in (50, 100, 200)]


def inputs(kind, m):
    own = lambda nm: xcols(d, nm, m)
    return {'returns': lambda: B, 'compact 8': lambda: own(COMPACT), 'returns + compact 8': lambda: np.hstack([B, own(COMPACT)]),
            'returns + auction + residual': lambda: np.hstack([B, AUX, own(CORE)]), 'auction + residual': lambda: np.hstack([AUX, own(CORE)])}[kind]()


def std_clip(X, a, b):
    mu, sd = X[a].mean(0), X[a].std(0); sd = np.where(sd > EPS, sd, 1)
    return np.clip((X[a] - mu) / sd, -3, 3), np.clip((X[b] - mu) / sd, -3, 3)


def gbt(A, y, Bv, depth, nt):
    s = y.std(); p = dict(objective='regression', max_depth=depth, num_leaves=2 ** depth, learning_rate=.03, min_data_in_leaf=50, lambda_l2=10, max_bin=63, num_threads=1, deterministic=True, force_row_wise=True, seed=0, verbosity=-1)
    return s * lgb.train(p, lgb.Dataset(A, y / s, params=p), nt).predict(Bv)


def job(model, target, kind, a, b):
    """One fold. Settings are chosen on the last 252 training rows, then the model is refit on all of them."""
    with threadpool_limits(1):
        T, inner, es = TARGET[target], a[:-253], a[-252:]
        if model == 'ridge': return np.column_stack([ridge(inputs(kind, m)[a], T[a, m], inputs(kind, m)[b], 3.) for m in range(M)])[None]
        if model == 'GBT':
            L = np.zeros(len(CFG))
            for m in range(M):
                A, Bv = std_clip(inputs(kind, m), inner, es)
                L += [((T[es, m] - gbt(A, T[inner, m], Bv, *q)) ** 2).mean() / (T[es, m] ** 2).mean() for q in CFG]
            q = CFG[L.argmin()]
            return np.column_stack([gbt(*(lambda z: (z[0], T[a, m], z[1]))(std_clip(inputs(kind, m), a, b)), *q) for m in range(M)])[None]
        hidden, act = {'MLP 4 tanh': ((4,), 'tanh'), 'MLP 4 no activation': ((4,), 'linear'), 'MLP 8 tanh': ((8,), 'tanh')}[model]; out = np.empty((10, len(b), M))
        for m in range(M):
            ks, X = [[s, m] for s in range(10)], inputs(kind, m)
            f32 = lambda z: [v.astype(np.float32) for v in z]
            def yy(i, r): return np.repeat(((T[i, m] - T[r, m].mean()) / T[r, m].std()).astype(np.float32)[None, :, None], 10, 0)
            A, Bv = f32(std_clip(X, inner, es))
            ep, _ = train_mlps(A, yy(inner, inner), hidden, act, ks, .003, .01, 64, 0, Bv, yy(es, inner))
            A, Bv = f32(std_clip(X, a, b))
            out[:, :, m] = T[a, m].mean() + T[a, m].std() * train_mlps(A, yy(a, a), hidden, act, ks, .003, .01, 64, 0, epochs=ep, X_out=[Bv])[1][0][:, :, 0]
        return out


if __name__ == '__main__':
    t = time.time()
    combos = [(mo, tg, k) for tg in ('yield', 'neighbor residual') for k in ('returns', 'compact 8', 'returns + compact 8') for mo in ('ridge', 'GBT', 'MLP 4 tanh', 'MLP 4 no activation', 'MLP 8 tanh')]
    combos += [(mo, tg, k) for tg in ('yield', 'yield after formula') for k in ('returns + auction + residual', 'auction + residual') for mo in ('ridge', 'GBT', 'MLP 4 tanh')]
    jobs = [(q, bl, a, b) for q in combos for bl, fo in BLOCKS.items() for a, b in fo]
    res = Parallel(14)(delayed(job)(*q, a, b) for q, _, a, b in jobs); out = {}
    for (q, bl, _, _), p in zip(jobs, res): out.setdefault('|'.join((*q, bl)), []).append(p)
    np.savez_compressed(RES / 'nonlinear.npz', **{k: np.concatenate(v, 1).astype(np.float32) for k, v in out.items()})
    print(f'{len(out)} forecasts saved, {time.time() - t:.0f}s')
