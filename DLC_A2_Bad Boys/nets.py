# NumPy versions of the two PyTorch models (same layers, default initialisation, loss and Adam).
import numpy as np

F = np.float32
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -60, 60)))


class CharCNN:
    """Embedding(V,32) -> Conv1d(32,128,5) -> ReLU -> global max pool -> dropout 0.3 -> Linear(128,1)"""

    def __init__(s, V, E=32, K=5, H=128, p=0.3, seed=42, dt=F):
        r = np.random.default_rng(seed)
        s.K, s.p, s.r = K, p, r
        b = 1 / np.sqrt(E * K)
        c = 1 / np.sqrt(H)
        s.P = {
            "emb": r.normal(size=(V, E)),
            "cw": r.uniform(-b, b, (E * K, H)),
            "cb": r.uniform(-b, b, H),
            "lw": r.uniform(-c, c, H),
            "lb": r.uniform(-c, c, 1),
        }
        # row 0 is padding
        s.P = {k: v.astype(dt) for k, v in s.P.items()}
        s.P["emb"][0] = 0

    def forward(s, X, train=False):
        P = s.P
        n, L = X.shape
        e = P["emb"][X]
        K = s.K
        # all 5-char windows
        w = (
            np.lib.stride_tricks.sliding_window_view(e, K, axis=1)
            .transpose(0, 1, 3, 2)
            .reshape(n * (L - K + 1), -1)
        )
        a = (w @ P["cw"] + P["cb"]).reshape(n, L - K + 1, -1)
        # ReLU + global max pooling
        i = a.argmax(1)
        m = np.maximum(np.take_along_axis(a, i[:, None], 1)[:, 0], 0)
        d = ((s.r.random(m.shape) >= s.p) / (1 - s.p)).astype(m.dtype) if train else 1
        s.c = (X, w.reshape(n, L - K + 1, -1), i, m, d)
        return (m * d) @ P["lw"] + P["lb"][0]

    def backward(s, g):
        # only the winning window of each filter receives a gradient
        X, w, i, m, d = s.c
        P = s.P
        n = len(X)
        G = {"lw": (m * d).T @ g, "lb": g.sum(keepdims=True)}
        gm = g[:, None] * P["lw"] * d * (m > 0)
        G["cb"] = gm.sum(0)
        r = np.arange(n)[:, None]
        G["cw"] = np.einsum("nhk,nh->kh", w[r, i], gm, optimize=True)
        ge = (gm[:, :, None] * P["cw"].T).reshape(-1, P["emb"].shape[1])
        idx = X[r[:, :, None], i[:, :, None] + np.arange(s.K)].ravel()
        G["emb"] = np.zeros_like(P["emb"])
        for k in range(ge.shape[1]):
            G["emb"][:, k] = np.bincount(idx, ge[:, k], len(P["emb"]))
        G["emb"][0] = 0
        return G


class LSTMNet:
    """Embedding(E,16) -> LSTM(16,64), packed -> last hidden state -> Linear(64,1)"""

    def __init__(s, V, E=16, H=64, seed=42, dt=F):
        r = np.random.default_rng(seed)
        b = 1 / np.sqrt(H)
        s.H = H
        u = lambda *z: r.uniform(-b, b, z)
        s.P = {
            "emb": r.normal(size=(V, E)),
            "wi": u(E, 4 * H),
            "wh": u(H, 4 * H),
            "bi": u(4 * H),
            "bh": u(4 * H),
            "lw": u(H),
            "lb": u(1),
        }
        s.P = {k: v.astype(dt) for k, v in s.P.items()}
        s.P["emb"][0] = 0

    def forward(s, X, train=False):
        # sort by length = packing
        P = s.P
        H = s.H
        s.o = np.argsort(-(X > 0).sum(1), kind="stable")
        X = X[s.o]
        ln = (X > 0).sum(1)
        n = len(X)
        h = np.zeros((n, H), P["wi"].dtype)
        c = h.copy()
        s.X = X
        s.t = []
        for t in range(ln[0]):
            # only sequences still running
            k = int((ln > t).sum())
            x = P["emb"][X[:k, t]]
            h0, c0 = h[:k].copy(), c[:k].copy()
            z = x @ P["wi"] + h0 @ P["wh"] + P["bi"] + P["bh"]
            i, f, o = [sig(z[:, j * H : (j + 1) * H]) for j in (0, 1, 3)]
            g = np.tanh(z[:, 2 * H : 3 * H])
            c1 = f * c0 + i * g
            tc = np.tanh(c1)
            h[:k] = o * tc
            c[:k] = c1
            if train:
                s.t.append((k, x, h0, c0, i, f, g, o, tc))
        s.h = h
        y = np.empty(n, h.dtype)
        y[s.o] = h @ P["lw"] + P["lb"][0]
        return y

    def backward(s, gy):
        P = s.P
        H = s.H
        g_ = gy[s.o]
        G = {k: np.zeros_like(v) for k, v in P.items()}
        G["lw"] = s.h.T @ g_
        G["lb"][0] = g_.sum()
        dh = g_[:, None] * P["lw"]
        dc = np.zeros_like(dh)
        for t in range(len(s.t) - 1, -1, -1):
            k, x, h0, c0, i, f, g, o, tc = s.t[t]
            d = dh[:k]
            q = dc[:k] + d * o * (1 - tc**2)
            z = np.concatenate(
                [
                    q * g * i * (1 - i),
                    q * c0 * f * (1 - f),
                    q * i * (1 - g * g),
                    d * tc * o * (1 - o),
                ],
                1,
            )
            G["wi"] += x.T @ z
            G["wh"] += h0.T @ z
            G["bi"] += z.sum(0)
            np.add.at(G["emb"], s.X[:k, t], z @ P["wi"].T)
            dh[:k] = z @ P["wh"].T
            dc[:k] = q * f
        G["bh"] = G["bi"].copy()
        G["emb"][0] = 0
        return G


def bce(z, y, pw):
    """BCEWithLogitsLoss(pos_weight): mean loss and gradient for the logits"""
    w = np.where(y == 1, pw, 1).astype(z.dtype)
    l = w * np.logaddexp(0, np.where(y == 1, -z, z))
    return l.mean(), (w * (sig(z) - y) / len(y)).astype(z.dtype)


class Adam:
    def __init__(s, P, lr=1e-3):
        s.P, s.lr, s.t = P, lr, 0
        s.m = {k: np.zeros_like(v) for k, v in P.items()}
        s.v = {k: np.zeros_like(v) for k, v in P.items()}

    def step(s, G):
        s.t += 1
        for k, g in G.items():
            s.m[k] += 0.1 * (g - s.m[k])
            s.v[k] += 0.001 * (g * g - s.v[k])
            s.P[k] -= s.lr * (s.m[k] / (1 - 0.9**s.t)) / (np.sqrt(s.v[k] / (1 - 0.999**s.t)) + 1e-8)


def predict(m, X, bs=512):
    return np.concatenate([m.forward(X[i : i + bs]) for i in range(0, len(X), bs)])


def nparams(m):
    return sum(v.size for v in m.P.values())


def train(m, X, y, Xv, yv, epochs=10, bs=256, patience=2, seed=42):
    """Adam training with class weighting and early stopping on validation PR-AUC"""
    import time
    from sklearn.metrics import average_precision_score as ap

    pw = (y == 0).sum() / (y == 1).sum()
    opt = Adam(m.P)
    r = np.random.default_rng(seed)
    best = -1
    hist = []
    for ep in range(1, epochs + 1):
        t = time.time()
        q = r.permutation(len(y))
        tot = 0
        for a in range(0, len(q), bs):
            j = q[a : a + bs]
            l, g = bce(m.forward(X[j], True), y[j], pw)
            opt.step(m.backward(g))
            tot += l * len(j)
        z = predict(m, Xv)
        h = dict(
            epoch=ep,
            train=float(tot / len(y)),
            val=float(bce(z, yv, pw)[0]),
            prauc=float(ap(yv, z)),
        )
        hist.append(h)
        print(h, round(time.time() - t), "s", flush=True)
        if h["prauc"] > best:
            best = h["prauc"]
            keep = {k: v.copy() for k, v in m.P.items()}
            wait = 0
            be = ep
        else:
            wait += 1
            if wait == patience:
                break
    # best checkpoint
    m.P = keep
    return hist, be, pw


# numerical gradient check in float64
if __name__ == "__main__":
    r = np.random.default_rng(0)
    y = r.integers(0, 2, 6)
    for m in (CharCNN(9, H=7, p=0, dt=float), LSTMNet(9, H=6, dt=float)):
        X = r.integers(1, 9, (6, 11))
        for i in range(6):
            X[i, 5 + i :] = 0
        l, g = bce(m.forward(X, True), y, 2.0)
        G = m.backward(g)
        w = 0
        for k, p in m.P.items():
            for _ in range(12):
                i = tuple(r.integers(0, q) for q in p.shape)
                if k == "emb" and i[0] == 0:
                    continue
                o = p[i]
                p[i] = o + 1e-6
                a = bce(m.forward(X), y, 2.0)[0]
                p[i] = o - 1e-6
                b = bce(m.forward(X), y, 2.0)[0]
                p[i] = o
                w = max(w, abs((a - b) / 2e-6 - G[k][i]))
        print(type(m).__name__, "max gradient error", w)
