import json, time, random, pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

# ----------------------------------------------------------------------------
# Paths and global settings
# ----------------------------------------------------------------------------
DATA_DIR = Path("data/enron-spam")      # data/enron-spam/enron1/{ham,spam}/*.txt ... enron6
MAIN_SUBSETS = ["enron1", "enron2", "enron3", "enron4", "enron5"]   # Train / Val / Test
SHIFT_SUBSETS = ["enron6"]                                          # unseen mailbox (Part D)
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)      # figures + tables used in the report
ART = Path("artifacts"); ART.mkdir(exist_ok=True)    # data passed from one part to the next
SEEDS = [42, 1024, 2026]                             # seeds for the multi-seed evaluation
MAX_FPR = 0.01                                       # at most 1 % of legitimate mail may be flagged

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10})


def set_seed(seed: int) -> None:
    """Fix every random number generator we use so that runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_table(df: pd.DataFrame, name: str) -> None:
    """Save a result table to outputs/<name>.csv and print it."""
    df.to_csv(OUT / f"{name}.csv", index=True)
    print(f"\n=== {name} ===")
    print(df.to_string())


def save_fig(name: str) -> None:
    """Save the current matplotlib figure to outputs/<name>.png and show it."""
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png")
    plt.show()
    plt.close()


# ----------------------------------------------------------------------------
# Hand-over between parts: parameters (JSON) and data (sparse matrices + pickles)
# ----------------------------------------------------------------------------
PARAMS_FILE = ART / "params.json"


def update_params(**kwargs) -> None:
    """Merge new values (best C, best lr, ...) into artifacts/params.json."""
    params = read_params()
    params.update(kwargs)
    PARAMS_FILE.write_text(json.dumps(params, indent=2, default=float))


def read_params() -> dict:
    return json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}


def save_data(X, y, frames, feature_names) -> None:
    """Called once at the end of Part A."""
    for split, M in X.items():
        sp.save_npz(ART / f"X_{split}.npz", M)
        np.save(ART / f"y_{split}.npy", y[split])
    with open(ART / "frames.pkl", "wb") as f:
        pickle.dump(frames, f)
    (ART / "feature_names.json").write_text(json.dumps(list(feature_names)))


def load_data():
    """Called at the start of Parts B, C and D. Returns X, y, frames, feature_names."""
    splits = ["train", "val", "test", "shift"]
    X = {s: sp.load_npz(ART / f"X_{s}.npz").tocsr().astype(np.float32) for s in splits}
    y = {s: np.load(ART / f"y_{s}.npy") for s in splits}
    with open(ART / "frames.pkl", "rb") as f:
        frames = pickle.load(f)
    feature_names = json.loads((ART / "feature_names.json").read_text())
    return X, y, frames, feature_names


# ----------------------------------------------------------------------------
# Baseline model factories (settings come from Part B)
# ----------------------------------------------------------------------------
def make_lr(C: float, seed: int = 42) -> LogisticRegression:
    """Linear model: L2 Logistic Regression, class-balanced, regularisation strength 1/C."""
    return LogisticRegression(C=C, class_weight="balanced", solver="liblinear",
                              max_iter=2000, random_state=seed)


def make_rf(max_depth, min_samples_leaf: int, seed: int = 42) -> RandomForestClassifier:
    """Tree ensemble: Random Forest with balanced class weights per bootstrap sample."""
    return RandomForestClassifier(n_estimators=200, max_depth=max_depth,
                                  min_samples_leaf=min_samples_leaf, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


# ----------------------------------------------------------------------------
# Metrics, threshold selection, timing
# ----------------------------------------------------------------------------
def choose_threshold(y, p, max_fpr: float = MAX_FPR) -> float:
    """Sweep thresholds on VALIDATION scores: highest recall with FPR <= max_fpr.
    Falls back to the max-F1 threshold if no threshold satisfies the constraint."""
    cand = np.unique(np.quantile(p, np.linspace(0, 1, 1001)))
    neg, pos = max((y == 0).sum(), 1), max((y == 1).sum(), 1)
    best_t, best_r, f1_t, best_f1 = 0.5, -1.0, 0.5, -1.0
    for t in cand:
        pred = p >= t
        tp = (pred & (y == 1)).sum()
        fpr = (pred & (y == 0)).sum() / neg
        rec = tp / pos
        prec = tp / max(pred.sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        if fpr <= max_fpr and rec > best_r:
            best_t, best_r = t, rec
        if f1 > best_f1:
            f1_t, best_f1 = t, f1
    return float(best_t if best_r >= 0 else f1_t)


def evaluate(y, p, t) -> dict:
    """Threshold-free PR-AUC plus all threshold-dependent metrics at threshold t."""
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"PR-AUC": average_precision_score(y, p),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "Macro F1": f1_score(y, pred, average="macro", zero_division=0),
            "Weighted F1": f1_score(y, pred, average="weighted", zero_division=0),
            "FPR": float(fp / max(fp + tn, 1))}


def inference_ms_per_1000(predict_fn, X, repeats: int = 3) -> float:
    """Median wall-clock time to score X, expressed in milliseconds per 1,000 e-mails."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        times.append(time.perf_counter() - t0)
    return 1e6 * float(np.median(times)) / X.shape[0]
