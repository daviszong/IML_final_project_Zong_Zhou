"""Small-network engine copied from notebook 02 (checked there against finite differences and PyTorch); the number of inputs is now an argument."""
import numpy as np

MAX_EPOCHS, PATIENCE = 200, 15


def n_params(hidden, n_out, n_in):
    s = [n_in, *hidden, n_out]
    return sum((a + 1) * b for a, b in zip(s[:-1], s[1:]))


def act_fn(kind, z):
    return np.tanh(z) if kind == 'tanh' else np.maximum(z, 0) if kind == 'relu' else z


def act_grad(kind, z, h):
    return 1 - h * h if kind == 'tanh' else (z > 0).astype(z.dtype) if kind == 'relu' else np.ones_like(z)


def init_params(hidden, act, n_out, keys, n_in, dtype=np.float32):
    """Weights ~ N(0, gain^2 / fan_in), gain^2 = 2 for ReLU (He), 1 otherwise. The output layer is scaled by 0.1, so every network starts
    close to predicting the training mean. One independent draw per key. Shapes: (models, inputs, units)."""
    s, out = [n_in, *hidden, n_out], []
    gens = [np.random.default_rng(k) for k in keys]
    for l, (a, b) in enumerate(zip(s[:-1], s[1:])):
        sd = 0.1 / np.sqrt(a) if l == len(s) - 2 else np.sqrt((2 if act == 'relu' else 1) / a)
        out += [np.stack([g.standard_normal((a, b)) for g in gens]).astype(dtype) * dtype(sd), np.zeros((len(keys), 1, b), dtype)]
    return out


def forward(P, X, act):
    """X: rows x inputs, shared by all models. Returns the predictions (models x rows x outputs) and the cached layers."""
    M, d, h = P[0].shape
    z = (X @ P[0].transpose(1, 0, 2).reshape(d, M * h)).reshape(len(X), M, h).transpose(1, 0, 2) + P[1]     # one big product for all models
    cache = []
    for W, b in zip(P[2::2], P[3::2]):
        a = act_fn(act, z)
        cache.append((z, a))
        z = a @ W + b
    return z, cache


def loss_grads(P, X, Y, act):
    """Gradients of each model's squared error, averaged over rows and outputs. Y: models x rows x outputs."""
    pred, cache = forward(P, X, act)
    M, n, K = pred.shape
    delta, G = (pred - Y) * pred.dtype.type(2 / (n * K)), [None] * len(P)
    for l in range(len(P) // 2 - 1, 0, -1):
        z, a = cache[l - 1]
        G[2 * l], G[2 * l + 1] = a.transpose(0, 2, 1) @ delta, delta.sum(1, keepdims=True)
        delta = (delta @ P[2 * l].transpose(0, 2, 1)) * act_grad(act, z, a)
    h = delta.shape[2]
    G[0] = (X.T @ delta.transpose(1, 0, 2).reshape(n, M * h)).reshape(-1, M, h).transpose(1, 0, 2)
    G[1] = delta.sum(1, keepdims=True)
    return G


def train_mlps(X, Y, hidden, act, keys, lr, wd, batch, shuffle_seed, X_es=None, Y_es=None, epochs=None, X_out=(), max_epochs=MAX_EPOCHS):
    """AdamW (betas 0.9 / 0.999, decoupled weight decay on weights, not biases). Y: models x rows x outputs, already standardized.
    With X_es: early stopping on that block, keeping each model's best epoch (epoch 0 = untrained, i.e. about the training mean, is allowed).
    With epochs: each model is trained for its own fixed number of epochs and no block is monitored.
    Returns the epoch kept for each model and its predictions for every matrix in X_out."""
    M, n, K = Y.shape
    P = init_params(hidden, act, K, keys, X.shape[1], X.dtype.type)
    lr, wd = [np.asarray(v, X.dtype).reshape(-1, 1, 1) * np.ones((M, 1, 1), X.dtype) for v in (lr, wd)]
    m, v = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    live, best_ep, best_loss = np.arange(M), np.zeros(M, int), np.full(M, np.inf)
    final = [p.copy() for p in P]
    order, step = np.random.default_rng([shuffle_seed, 7]), 0
    for ep in range(max_epochs + 1):
        if ep:
            perm = order.permutation(n)
            for i in range(0, n, batch):
                ix, step = perm[i:i + batch], step + 1
                G = loss_grads(P, X[ix], Y[:, ix], act)
                c1, c2 = 1 - 0.9 ** step, 1 - 0.999 ** step
                for j, g in enumerate(G):
                    if j % 2 == 0:
                        P[j] = P[j] * (1 - lr * wd)
                    m[j] = 0.9 * m[j] + X.dtype.type(0.1) * g
                    v[j] = 0.999 * v[j] + X.dtype.type(0.001) * g * g
                    P[j] = P[j] - lr * (m[j] / X.dtype.type(c1)) / (np.sqrt(v[j] / X.dtype.type(c2)) + X.dtype.type(1e-8))
        if epochs is None:
            loss = ((forward(P, X_es, act)[0] - Y_es[live]) ** 2).mean((1, 2))
            better = loss < best_loss[live]
            best_loss[live[better]] = loss[better]
            stop = ep - np.where(better, ep, best_ep[live]) >= PATIENCE
        else:
            better = np.asarray(epochs)[live] == ep
            stop = better
        best_ep[live[better]] = ep
        for f, p in zip(final, P):
            f[live[better]] = p[better]
        if stop.any():                                     # drop finished models
            k = ~stop
            live, Y, lr, wd = live[k], Y[k], lr[k], wd[k]
            P, m, v = [[p[k] for p in L] for L in (P, m, v)]
            if not len(live):
                break
    return best_ep, [forward(final, Z, act)[0] for Z in X_out]
