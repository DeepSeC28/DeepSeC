import copy, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

from common import set_seed

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ResidualBlock(nn.Module):
    """x + Dropout(GELU(LayerNorm(Linear(x)))): adds depth while the identity path keeps
    the signal and the gradient flowing (explicit architectural choice)."""
    def __init__(self, dim: int, p_drop: float):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(p_drop))

    def forward(self, x):
        return x + self.body(x)


class SpamMLP(nn.Module):
    """Two hidden layers (512 -> 128 bottleneck) + one residual block + one output logit."""
    def __init__(self, in_dim: int, h1: int = 512, h2: int = 128, p_drop: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1), nn.LayerNorm(h1), nn.GELU(), nn.Dropout(p_drop),
            nn.Linear(h1, h2), nn.LayerNorm(h2), nn.GELU(), nn.Dropout(p_drop),
            ResidualBlock(h2, p_drop),
            nn.Linear(h2, 1),                 # sigmoid is applied inside the loss
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def batches(X, y=None, batch_size: int = 256, shuffle: bool = False, seed: int = 0):
    """Yield dense torch batches from a sparse CSR matrix (keeps memory use low)."""
    idx = np.arange(X.shape[0])
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        xb = torch.from_numpy(X[b].toarray()).to(DEVICE)
        yb = None if y is None else torch.from_numpy(y[b].astype(np.float32)).to(DEVICE)
        yield xb, yb


@torch.no_grad()
def mlp_predict(model: nn.Module, X) -> np.ndarray:
    """Spam probabilities for every row of X."""
    model.eval()
    return np.concatenate([torch.sigmoid(model(xb)).cpu().numpy()
                           for xb, _ in batches(X, batch_size=1024)])


def train_mlp(X_train, y_train, X_val, y_val, seed: int, lr: float, wd: float,
              max_epochs: int = 30, patience: int = 4, verbose: bool = False):
    """Train one MLP. Returns (model with the best weights restored, history DataFrame,
    training time in seconds, best validation PR-AUC)."""
    set_seed(seed)
    model = SpamMLP(X_train.shape[1]).to(DEVICE)
    pos_weight = torch.tensor([(y_train == 0).sum() / max((y_train == 1).sum(), 1)],
                              dtype=torch.float32, device=DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)           # class-weighted loss
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    best_ap, best_state, wait = -1.0, None, 0
    hist = {"epoch": [], "train_loss": [], "val_loss": [], "val_pr_auc": []}
    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in batches(X_train, y_train, shuffle=True, seed=seed + epoch):
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb); n += len(yb)
        sched.step()

        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for xb, yb in batches(X_val, y_val, batch_size=1024):
                vl += loss_fn(model(xb), yb).item() * len(yb); vn += len(yb)
        ap = average_precision_score(y_val, mlp_predict(model, X_val))
        for k, v in zip(hist, [epoch, total / n, vl / vn, ap]):
            hist[k].append(v)
        if verbose:
            print(f"epoch {epoch:2d} | train loss {total / n:.4f} | val loss {vl / vn:.4f} | val PR-AUC {ap:.4f}")

        if ap > best_ap + 1e-4:                       # improvement -> save a checkpoint
            best_ap, best_state, wait = ap, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:                      # early stopping
                break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)                 # restore the best checkpoint
    return model, pd.DataFrame(hist), train_time, best_ap
