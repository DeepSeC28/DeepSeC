# %% [markdown]
# # DLC Assignment 1: Data preparation and MLP-based intrusion detection
# **Dataset:** CIC-IDS2017 (GeneratedLabelledFlows, 8 offline CSV files in `data/`)
#
# **Task:** binary detection, 0 = BENIGN and 1 = ATTACK. Monday to Thursday is split in time order into train, validation and test. Friday is held out completely as the shift test.
#
# Run the cells from top to bottom. The full run takes about 30 minutes on 2 CPU cores and needs about 7 GB of RAM.
# %%
# --- Imports and global settings ---
import gc, json, time, copy, platform, os
import numpy as np
import pandas as pd
import sklearn, joblib
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, confusion_matrix)

# PyTorch is the intended framework. If it is missing, an equivalent NumPy network is used instead.
try:
    import torch
    from torch import nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

import warnings
warnings.filterwarnings("ignore")          # hides convergence warnings; iteration counts are printed instead
SEED = 42                                  # seed for tuning and sampling
SEEDS = [42, 1024, 2026]                   # seeds for the final MLP runs
RES = {}                                   # every number used in the report is collected here
os.makedirs("figures", exist_ok=True); os.makedirs("models", exist_ok=True)
print("Python", platform.python_version(), "| pandas", pd.__version__, "| NumPy", np.__version__, "| scikit-learn", sklearn.__version__)
print("CPU cores:", os.cpu_count(), "| MLP back end:", "PyTorch " + torch.__version__ if HAS_TORCH else "NumPy (PyTorch not installed)")
# %% [markdown]
# ## Part A. Data preparation and split audit
# ### A.1 Loading
# Each file is read on its own to limit memory. While reading we derive the capture minute, a session key and a hash of the full record. IPs are kept only for splitting and error analysis.
# %%
FILES = [("Monday", "Monday-WorkingHours"), ("Tuesday", "Tuesday-WorkingHours"),
         ("Wednesday", "Wednesday-workingHours"),
         ("Thursday", "Thursday-WorkingHours-Morning-WebAttacks"),
         ("Thursday", "Thursday-WorkingHours-Afternoon-Infilteration"),
         ("Friday", "Friday-WorkingHours-Morning"),
         ("Friday", "Friday-WorkingHours-Afternoon-PortScan"),
         ("Friday", "Friday-WorkingHours-Afternoon-DDos")]
TEXT_COLS = ["Flow ID", "Source IP", "Destination IP", "Timestamp", "Label"]
MIX = np.uint64(1099511628211)             # multiplier used to combine column hashes into one row hash

def row_hash(columns):
    """Combine several columns into one 64-bit hash per row (used to find identical rows)."""
    h = np.zeros(len(columns[0]), dtype=np.uint64)
    for col in columns:
        h = h * MIX + pd.util.hash_array(np.asarray(col))
    return h

def load_file(day, name):
    """Read one CSV, remove empty rows and add minute, session key and record hash."""
    d = pd.read_csv(f"data/{name}.pcap_ISCX.csv", encoding="cp1252", skipinitialspace=True, low_memory=False)
    d.columns = d.columns.str.strip()                        # headers contain stray spaces
    n_read, n_cols = len(d), d.shape[1]
    d = d[d["Label"].notna()].copy()                         # the Thursday-morning file has empty rows
    for c in TEXT_COLS:
        d[c] = d[c].astype(str).str.strip().astype(object)
    num_cols = [c for c in d.columns if c not in TEXT_COLS]
    for c in num_cols:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("float32")
    # Timestamps have no AM/PM. Captures ran 08:42-17:10, so hours 1-7 are afternoon.
    hm = d["Timestamp"].str.split(" ", n=1).str[1].str.split(":", expand=True)
    hour, minute = hm[0].astype(int), hm[1].astype(int)
    d["minute"] = ((hour + 12 * (hour < 8)) * 60 + minute).astype("int32")
    # Session key: day + both endpoints (sorted, so direction does not matter) + protocol.
    a = d["Source IP"] + ":" + d["Source Port"].astype(int).astype(str)
    b = d["Destination IP"] + ":" + d["Destination Port"].astype(int).astype(str)
    lo, hi = np.where(a > b, b, a), np.where(a > b, a, b)
    d["endpoints"] = pd.util.hash_array((day + "|" + pd.Series(lo) + "|" + pd.Series(hi) + "|"
                                         + pd.Series(d["Protocol"].astype(int).astype(str).values)).values.astype(object))
    d["record"] = row_hash([d[c].values for c in TEXT_COLS + num_cols])
    d["day"] = day
    print(f"{name:48s} rows read {n_read:>8,}  empty {n_read - len(d):>8,}  flows {len(d):>8,}  columns {n_cols}")
    return d.drop(columns=["Flow ID", "Timestamp"])

parts = [load_file(day, name) for day, name in FILES]
df = pd.concat(parts, ignore_index=True)
del parts; gc.collect()
for c in ["Source IP", "Destination IP", "Label", "day"]:
    df[c] = df[c].astype("category")                         # categories save memory
df["y"] = (df["Label"] != "BENIGN").astype("int8")           # 1 = attack, 0 = benign
print("\nDataset shape (flows, original columns):", (len(df), 85))
# %% [markdown]
# ### A.2 Exploratory checks
# Class counts, NaN, infinities, impossible negative values, constant columns and duplicate records.
# %%
META = ["Source IP", "Destination IP", "Label", "minute", "endpoints", "record", "day", "y"]
NUM = [c for c in df.columns if c not in META]               # all numeric columns, ports included
counts = df["Label"].value_counts()
RES["raw_counts"] = counts.to_dict()
print(counts.to_string(), "\n")

nan = {c: int(df[c].isna().sum()) for c in NUM if df[c].isna().any()}
pinf = {c: int(np.isposinf(df[c]).sum()) for c in NUM if np.isposinf(df[c]).any()}
ninf = {c: int(np.isneginf(df[c]).sum()) for c in NUM if np.isneginf(df[c]).any()}
RES.update(nan=nan, pinf=pinf, ninf=ninf, exact_duplicates=int(df["record"].duplicated().sum()))
print("NaN  :", nan); print("+Inf :", pinf); print("-Inf :", ninf or "none")
print("Exact duplicate records:", RES["exact_duplicates"])

# Class counts on a log scale, because the largest and smallest class differ by five orders of magnitude
fig, ax = plt.subplots(figsize=(7.2, 3.9))
c = counts[::-1]
ax.barh(c.index.astype(str), c.values, color=["#257de0" if i == "BENIGN" else "#f47230" for i in c.index], height=.7)
for i, v in enumerate(c.values):
    ax.text(v * 1.15, i, f"{v:,}", va="center", fontsize=8.5, color="#333")
ax.set_xscale("log"); ax.set_xlim(5, 2e7); ax.set_xlabel("Number of flows (log scale)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/class_counts.png", dpi=200); plt.show()
# %%
# --- Exact counts per capture day, and rows affected by NaN or infinity ---
by_day = pd.crosstab(df["Label"], df["day"])[["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]].loc[counts.index]
print(by_day.to_string(), "\n")
is_nan = df[NUM].isna().any(axis=1); is_inf = np.zeros(len(df), bool)
for c in pinf: is_inf |= np.isinf(df[c].to_numpy())
zero_time = df["Flow Duration"] == 0
RES.update(by_day=by_day.to_dict(), nan_rows=int(is_nan.sum()), inf_rows=int(is_inf.sum()), bad_rows=int((is_nan | is_inf).sum()),
           bad_zero_duration=int(((is_nan | is_inf) & zero_time).sum()), bad_labels=df.loc[is_nan | is_inf, "Label"].value_counts().loc[lambda v: v > 0].to_dict())
print("Rows with NaN:", RES["nan_rows"], "| rows with Inf:", RES["inf_rows"], "| rows with either:", RES["bad_rows"],
      "| of these with zero duration:", RES["bad_zero_duration"])
print("Classes of these rows:", RES["bad_labels"])
dup = df.loc[df["record"].duplicated(), "Label"].value_counts(); RES["dup_labels"] = dup[dup > 0].to_dict()
print("Classes of the duplicate records:", RES["dup_labels"])
del is_nan, is_inf, zero_time; gc.collect();
# %%
# --- Cleaning: remove exact duplicates and turn corrupt values into missing values ---
df = df[~df["record"].duplicated()].drop(columns="record").reset_index(drop=True); gc.collect()
FEATURES = [c for c in NUM if c not in ("Source Port", "Destination Port")]
neg_cells, neg_rows = 0, np.zeros(len(df), bool)
for c in FEATURES:
    v = df[c].to_numpy(copy=True)
    v[~np.isfinite(v)] = np.nan                              # NaN and infinities become missing
    if not c.startswith("Init_Win"):                         # -1 is a valid "no window" code only in Init_Win
        bad = v < 0                                          # durations, rates and sizes cannot be negative
        neg_cells += int(bad.sum()); neg_rows |= bad
        v[bad] = np.nan
    df[c] = v
RES.update(neg_cells=neg_cells, neg_rows=int(neg_rows.sum()))
print(f"Impossible negative values: {neg_cells:,} cells in {int(neg_rows.sum()):,} rows, set to missing")
print("Flows left:", f"{len(df):,}")
# %% [markdown]
# ### A.3 Chronological split
# Every capture day is cut into consecutive time segments and each segment goes whole to one split. Attack campaigns are cut in time order: beginning to train, end to test. After every switch the first two minutes are thrown away, because CICFlowMeter closes a flow after 120 seconds and a longer flow could otherwise touch two splits.
# %%
# (start time, split) for every segment; a segment lasts until the next start time
SCHEDULE = {
 "Monday":    "08:55 train, 14:18 val, 15:45 test",
 "Tuesday":   "08:53 train, 10:02 val, 10:11 test, 10:31 train, 12:52 val, 13:35 test, 14:07 train, 14:50 val, 15:00 test, "
              "15:12 train, 16:20 val, 16:42 test",
 "Wednesday": "08:42 train, 10:03 val, 10:07 test, 10:13 train, 10:30 val, 10:34 test, 10:40 train, 10:53 val, 10:57 test, "
              "11:08 train, 11:15 test, 11:30 train, 13:05 val, 13:52 test, 14:22 train, 15:25 val, 15:29 test, 15:45 train, 16:30 val, 16:54 test",
 "Thursday":  "08:59 train, 09:45 val, 09:52 test, 10:08 train, 10:28 val, 10:32 test, 10:46 train, 11:52 val, 12:32 test, "
              "13:00 train, 15:14 val, 15:27 test, 15:50 train, 16:30 val, 16:50 test"}
EMBARGO = 2                                                  # minutes dropped after every switch
split = np.full(len(df), "friday", dtype=object)             # Friday stays outside the 70/15/15 split
segment = np.full(len(df), "Friday", dtype=object)
day, minute = df["day"].astype(str).to_numpy(), df["minute"].to_numpy()
n_segments = 0
for d, text in SCHEDULE.items():
    items = [s.split() for s in text.split(", ")]
    starts = [int(t[:2]) * 60 + int(t[3:]) for t, _ in items] + [10**6]
    for i, (_, name) in enumerate(items):
        inside = (day == d) & (minute >= starts[i]) & (minute < starts[i + 1])
        split[inside], segment[inside] = name, f"{d}-{i}"
        if i > 0:
            split[inside & (minute < starts[i] + EMBARGO)] = "embargo"
        n_segments += 1
df["split"], df["segment"] = split, segment
RES.update(schedule=SCHEDULE, n_segments=n_segments, embargo=int((split == "embargo").sum()))
df = df[df["split"] != "embargo"].reset_index(drop=True); gc.collect()

# A session is a run of flows with the same endpoints and less than one minute of silence between flows
order = np.lexsort((df["minute"].to_numpy(), df["endpoints"].to_numpy()))
key, start = df["endpoints"].to_numpy()[order], df["minute"].to_numpy()[order].astype(float)
end = start + np.nan_to_num(df["Flow Duration"].to_numpy()[order]) / 6e7      # duration is in microseconds
new = np.r_[True, (key[1:] != key[:-1]) | (start[1:] - end[:-1] >= 1 - 1e-6)]
session = np.empty(len(df), np.int64); session[order] = np.cumsum(new); df["session"] = session
print(n_segments, "segments; embargo removed", f"{RES['embargo']:,}", "flows")
print(df["split"].value_counts().to_string())
# %% [markdown]
# ### A.4 Feature audit (training split only)
# We look for constant, near-constant and copied columns. Then we test each remaining feature alone: how well does it separate attacks, and how well does it reveal the capture day of benign traffic? A feature that reveals the day would be a leak.
# %%
train = df[df["split"] == "train"]
constant, near, copies = [], [], {}
for c in FEATURES:
    top = train[c].value_counts(normalize=True, dropna=False).iloc[0]          # share of the most common value
    if top == 1: constant.append(c)
    elif top > .999: near.append(c)
left = [c for c in FEATURES if c not in constant + near]
values, unique = {c: train[c].fillna(-99).to_numpy() for c in left}, []
for c in left:                                                                 # find columns that repeat another one
    twin = next((k for k in unique if np.mean(np.isclose(values[c], values[k], rtol=1e-4)) > .9999), None)
    if twin: copies[c] = twin
    else: unique.append(c)
del values; gc.collect()

STACK = ["Init_Win_bytes_forward", "Init_Win_bytes_backward", "min_seg_size_forward"]   # describe the sender's TCP stack
sample = train.sample(300_000, random_state=0)
benign = train[train["y"] == 0].sample(200_000, random_state=0)
audit = {}
for c in unique:
    x = sample[c].fillna(sample[c].median()); auc = roc_auc_score(sample["y"], x)
    z = benign[c].fillna(benign[c].median())
    day_auc = [roc_auc_score(benign["day"].astype(str) == d, z) for d in SCHEDULE]
    audit[c] = [max(auc, 1 - auc), max(max(a, 1 - a) for a in day_auc)]
audit = pd.DataFrame(audit, index=["AUC attack", "AUC capture day"]).T.sort_values("AUC attack", ascending=False)
KEPT = [c for c in unique if c not in STACK + ["Protocol"]]                    # Protocol becomes two flags
RES.update(constant=constant, near=near, copies=copies, stack=STACK, kept=KEPT, audit=audit.to_dict("index"))
print("Constant     :", constant); print("Near-constant:", near); print("Copies       :", copies)
print("Kept         :", len(KEPT), "features + 2 protocol flags\n"); print(audit.round(3).head(10).to_string())
print("\nHighest capture-day AUC of any feature:", round(audit["AUC capture day"].max(), 3))
del train, sample, benign; gc.collect()
# %%
# --- Burst audit: can one kept feature alone recognise one attack campaign? ---
# Each training campaign is compared with benign training flows of the same day. AUC 0.5 = no signal, 1.0 = perfect separation.
train = df[df["split"] == "train"]; bursts = {}
for label in train["Label"].astype(str).unique():
    flows = train[train["Label"] == label]
    if label == "BENIGN" or len(flows) < 20: continue        # too few flows for a stable value
    same_day = train[(train["y"] == 0) & (train["day"] == flows["day"].iloc[0])]
    same_day = same_day.sample(min(100_000, len(same_day)), random_state=0); flows = flows.sample(min(50_000, len(flows)), random_state=0)
    target = np.r_[np.ones(len(flows)), np.zeros(len(same_day))]; bursts[label] = {}
    for c in KEPT:
        x = np.r_[flows[c].to_numpy(), same_day[c].to_numpy()]; x = np.where(np.isnan(x), np.nanmedian(x), x)
        a = roc_auc_score(target, x); bursts[label][c] = max(a, 1 - a)
bursts = pd.DataFrame(bursts); RES["bursts"] = bursts.to_dict()
WATCH = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Flow Packets/s"]
print(bursts.loc[WATCH].T.round(3).to_string(), "\n")
print(pd.DataFrame({"best single feature": bursts.idxmax(), "AUC": bursts.max().round(4), "features above 0.95": (bursts > .95).sum()}).to_string())
RES["near_share"] = {c: float(train[c].value_counts(normalize=True, dropna=False).iloc[0]) for c in near}
RES["constant_value"] = {c: float(train[c].iloc[0]) for c in constant}
print("\nShare of the most common value:", {c: round(v, 6) for c, v in RES["near_share"].items()}); print("Constant values:", RES["constant_value"])
del train; gc.collect();
# %% [markdown]
# ### A.5 Removing repeated feature vectors
# Two flows can be different records and still look identical to the model. If one is in train and the other in test, the model has already seen the answer. We therefore compare rows on the model's own input columns and remove repeats inside and across the three splits. Friday is not deduplicated, to keep it close to real traffic.
# %%
MODEL_COLS = KEPT + ["Protocol"]
df["vector"] = row_hash([df[c].to_numpy() for c in MODEL_COLS])
g = df.groupby("vector")["y"].agg(["min", "max", "size"]); mixed = g["min"] != g["max"]
RES.update(repeated=int(len(df) - len(g)), mixed_vectors=int(mixed.sum()), mixed_rows=int(g.loc[mixed, "size"].sum()))
print(f"Rows that repeat an earlier vector: {RES['repeated']:,}; vectors with both labels: {RES['mixed_vectors']:,} ({RES['mixed_rows']:,} rows)")
before = pd.crosstab(df["Label"], df["split"])

def drop_seen(df, col):
    """Remove validation rows seen in train, and test rows seen in train or validation."""
    tr, va = set(df.loc[df["split"] == "train", col]), set(df.loc[df["split"] == "val", col])
    seen = (df["split"].isin(["val", "test"]) & df[col].isin(tr)) | ((df["split"] == "test") & df[col].isin(va))
    print(f"removed because {col} was seen in an earlier split:", df.loc[seen, "split"].value_counts().to_dict())
    return df[~seen]

df = drop_seen(df, "session")
df = drop_seen(df, "vector")
df["times"] = df.groupby(["split", "vector", "y"])["vector"].transform("size")    # how often each vector occurred (used in D.4)
df = df[~(df.duplicated(["split", "vector", "y"]) & (df["split"] != "friday"))].reset_index(drop=True); gc.collect()
# %% [markdown]
# ### A.6 Preprocessing, fitted on train only
# Signed log1p shrinks the long tails, the median fills missing values, StandardScaler centres and scales, and values are clipped to ±10.
# %%
def raw_matrix(cols):
    """Signed log1p of the chosen columns plus two protocol flags."""
    X = np.empty((len(df), len(cols) + 2), np.float32)
    for i, c in enumerate(cols):
        v = df[c].to_numpy(); X[:, i] = np.sign(v) * np.log1p(np.abs(v))
    X[:, -2], X[:, -1] = df["Protocol"] == 6, df["Protocol"] == 17             # TCP and UDP
    return X

def fit_transform_on_train(cols):
    """Fit imputer and scaler on the training rows, then transform every row."""
    X, tr = raw_matrix(cols), (df["split"] == "train").to_numpy()
    imputer = SimpleImputer(strategy="median").fit(X[tr]); X = imputer.transform(X).astype(np.float32)
    scaler = StandardScaler().fit(X[tr])
    return np.clip(scaler.transform(X), -10, 10).astype(np.float32), imputer, scaler

X, imputer, scaler = fit_transform_on_train(KEPT)
# Final check on the exact numbers the models receive; imputing and clipping can create a few new matches
df["vector"] = row_hash([X[:, i] for i in range(X.shape[1])])
n = len(df); keep_index = drop_seen(df, "vector").index
RES["removed_after_scaling"] = n - len(keep_index)
X, df = X[keep_index], df.loc[keep_index].reset_index(drop=True); gc.collect()

final = pd.crosstab(df["Label"], df["split"])[["train", "val", "test", "friday"]]
RES["before"], RES["final"] = before.to_dict(), final.to_dict()
print(final.to_string()); share = final[["train", "val", "test"]].sum()
print("\nShare of rows:", (share / share.sum()).round(3).to_dict())

# Zero-overlap proof for every pair of splits
overlap = {}
for col in ["segment", "session", "vector", "endpoints"]:
    S = {s: set(df.loc[df["split"] == s, col]) for s in ["train", "val", "test"]}
    overlap[col] = {f"{a}/{b}": len(S[a] & S[b]) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
RES["overlap"] = overlap
print("\nShared keys between splits"); print(pd.DataFrame(overlap).T.to_string())
assert all(v == 0 for col in ["segment", "session", "vector"] for v in overlap[col].values())

idx = {s: np.flatnonzero(df["split"] == s) for s in ["train", "val", "test", "friday"]}
y = df["y"].to_numpy().astype(np.int64)
Xtr, Xva, Xte, Xfr = (X[idx[s]] for s in ["train", "val", "test", "friday"])
ytr, yva, yte, yfr = (y[idx[s]] for s in ["train", "val", "test", "friday"])
del X; gc.collect(); print("\nInputs per flow:", Xtr.shape[1])
# %% [markdown]
# ## Part B. Classical baselines
# Both baselines use `class_weight="balanced"`, the same inputs and the same splits. The setting with the best validation PR-AUC wins.
# %%
PRED = {}                                                    # attack probabilities of every model on every split
def evaluate_model(name, predict, train_seconds, **extra):
    """Store predictions and measure inference time (median of three passes over the test split)."""
    predict(Xte[:1000])                                      # warm-up call
    ms = []
    for _ in range(3):
        t = time.time(); p_test = predict(Xte); ms.append((time.time() - t) / len(Xte) * 1e6)
    PRED[name] = {"val": np.asarray(predict(Xva), float), "test": np.asarray(p_test, float), "friday": np.asarray(predict(Xfr), float)}
    RES.setdefault("cost", {})[name] = dict(train_s=train_seconds, ms_per_1000=float(np.median(ms)), **extra)
    print(f"{name}: training {train_seconds:.1f} s, inference {np.median(ms):.3f} ms per 1,000 flows")

best, RES["tune_lr"] = None, []
for C in [0.001, 0.01, 0.1, 1.0, 10.0]:                      # smaller C means stronger regularization
    t = time.time()
    model = LogisticRegression(C=C, class_weight="balanced", max_iter=400).fit(Xtr, ytr)
    sec = time.time() - t; ap = average_precision_score(yva, model.predict_proba(Xva)[:, 1])
    RES["tune_lr"].append([C, ap, int(model.n_iter_[0])])
    print(f"C={C:<6} validation PR-AUC {ap:.4f}  iterations {model.n_iter_[0]:>3}  {sec:.1f} s")
    if best is None or ap > best[0]: best = (ap, C, model, sec)
lr = best[2]; RES["best_C"] = best[1]; print("Best C:", best[1])
evaluate_model("LR", lambda Z: lr.predict_proba(Z)[:, 1], best[3])
# %%
def make_hgb(depth, rate, leaf):
    """Gradient boosting with 200 trees and balanced class weights."""
    return HistGradientBoostingClassifier(max_iter=200, max_depth=depth, learning_rate=rate, min_samples_leaf=leaf,
                                          l2_regularization=1.0, class_weight="balanced", early_stopping=False, random_state=SEED)
best, RES["tune_hgb"] = None, []
for depth, rate, leaf in [(4, .1, 20), (8, .1, 20), (8, .05, 20), (8, .05, 200), (None, .05, 200), (None, .1, 200)]:
    t = time.time(); model = make_hgb(depth, rate, leaf).fit(Xtr, ytr); sec = time.time() - t
    ap = average_precision_score(yva, model.predict_proba(Xva)[:, 1]); RES["tune_hgb"].append([depth, rate, leaf, ap])
    print(f"max_depth={depth}, learning_rate={rate}, min_samples_leaf={leaf}: validation PR-AUC {ap:.5f}  {sec:.1f} s")
    if best is None or ap > best[0]: best = (ap, (depth, rate, leaf), model, sec)
hgb = best[2]; RES["best_hgb"] = best[1]; print("Best:", best[1])
evaluate_model("HGB", lambda Z: hgb.predict_proba(Z)[:, 1], best[3])
joblib.dump({"imputer": imputer, "scaler": scaler, "lr": lr, "hgb": hgb, "columns": KEPT}, "models/baselines.joblib", compress=3);
# %% [markdown]
# ## Part C. MLP
# ### C.1 Architecture
# `Linear(56,128) → LayerNorm → SiLU → Dropout`, then two residual bottleneck blocks (128 → 64 → 128), then `LayerNorm → Linear(128,1)`.
#
# The PyTorch class is used when PyTorch is installed. The NumPy class below it computes the same forward pass with hand-written gradients, so the notebook also runs without PyTorch.
# %%
WIDTH, NECK, BLOCKS = 128, 64, 2                             # layer width, bottleneck width, number of residual blocks

if HAS_TORCH:
    class ResidualBlock(nn.Module):
        """x + f(x), where f squeezes to 64 units and expands back to 128."""
        def __init__(self, p):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(WIDTH, NECK), nn.LayerNorm(NECK), nn.SiLU(),
                                   nn.Linear(NECK, WIDTH), nn.Dropout(p))
        def forward(self, x):
            return x + self.f(x)                             # the skip connection keeps the input signal

    class FlowMLP(nn.Module):
        """MLP for flow features that returns one logit per flow."""
        def __init__(self, n_inputs, p=0.1):
            super().__init__()
            self.stem = nn.Sequential(nn.Linear(n_inputs, WIDTH), nn.LayerNorm(WIDTH), nn.SiLU(), nn.Dropout(p))
            self.blocks = nn.Sequential(*[ResidualBlock(p) for _ in range(BLOCKS)])
            self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 1))
        def forward(self, x):
            return self.head(self.blocks(self.stem(x))).squeeze(1)
# %%
def sigmoid(z):
    """Turn logits into probabilities without overflow."""
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))

class NumpyMLP:
    """The same network as FlowMLP, written in NumPy with manual backpropagation."""
    def __init__(self, n_inputs, p=0.1, seed=0, dtype=np.float32):
        self.p, self.rng, self.W = p, np.random.default_rng(seed), {}
        def linear(name, a, b):                              # same uniform initialisation as torch.nn.Linear
            k = 1 / np.sqrt(a)
            self.W[name + ".w"] = self.rng.uniform(-k, k, (a, b)).astype(dtype)
            self.W[name + ".b"] = self.rng.uniform(-k, k, b).astype(dtype)
        def norm(name, a):                                   # LayerNorm starts with scale 1 and shift 0
            self.W[name + ".g"], self.W[name + ".o"] = np.ones(a, dtype), np.zeros(a, dtype)
        linear("stem", n_inputs, WIDTH); norm("stem_n", WIDTH)
        for i in range(BLOCKS):
            linear(f"down{i}", WIDTH, NECK); norm(f"norm{i}", NECK); linear(f"up{i}", NECK, WIDTH)
        norm("head_n", WIDTH); linear("head", WIDTH, 1)

    # Each layer saves what its backward step needs in the list `mem`
    def _linear(self, name, x, mem):
        mem.append(("linear", name, x)); return x @ self.W[name + ".w"] + self.W[name + ".b"]
    def _norm(self, name, x, mem):
        c = x - x.mean(1, keepdims=True); s = 1 / np.sqrt((c * c).mean(1, keepdims=True) + 1e-5)
        mem.append(("norm", name, c * s, s)); return c * s * self.W[name + ".g"] + self.W[name + ".o"]
    def _silu(self, x, mem):
        q = 1 / (1 + np.exp(-x)); mem.append(("scale", q + x * q * (1 - q))); return x * q
    def _dropout(self, x, mem, training):
        if not training or self.p == 0: return x
        m = (self.rng.random(x.shape, dtype=np.float32) >= self.p).astype(x.dtype) / (1 - self.p)
        mem.append(("scale", m)); return x * m

    def forward(self, x, training=False):
        """Return logits and the saved values of every stage."""
        mem = []; h = self._dropout(self._silu(self._norm("stem_n", self._linear("stem", x, mem), mem), mem), mem, training)
        saved = [mem]
        for i in range(BLOCKS):                              # residual blocks: h + f(h)
            mem = []; f = self._silu(self._norm(f"norm{i}", self._linear(f"down{i}", h, mem), mem), mem)
            h = h + self._dropout(self._linear(f"up{i}", f, mem), mem, training); saved.append(mem)
        mem = []; z = self._linear("head", self._norm("head_n", h, mem), mem); saved.append(mem)
        return z[:, 0], saved

    def _backward(self, mem, g, G):
        """Push gradient g backwards through one stage and store parameter gradients in G."""
        for step in reversed(mem):
            if step[0] == "linear":
                _, name, x = step
                G[name + ".w"], G[name + ".b"] = x.T @ g, g.sum(0); g = g @ self.W[name + ".w"].T
            elif step[0] == "norm":
                _, name, u, s = step
                G[name + ".g"], G[name + ".o"] = (g * u).sum(0), g.sum(0); g = g * self.W[name + ".g"]
                g = (g - g.mean(1, keepdims=True) - u * (g * u).mean(1, keepdims=True)) * s
            else: g = g * step[1]                            # SiLU derivative or dropout mask
        return g

    def loss_and_grad(self, x, t, pos_weight, training=True):
        """Weighted BCE-with-logits loss and its gradient for one batch."""
        z, saved = self.forward(x, training); w = np.where(t > 0, pos_weight, 1).astype(x.dtype)
        loss = float((w * (np.logaddexp(0, z) - t * z)).mean()); G = {}
        g = self._backward(saved[-1], ((w * (sigmoid(z) - t)) / len(t)).astype(x.dtype)[:, None], G)
        for i in reversed(range(BLOCKS)): g = g + self._backward(saved[i + 1], g, G)   # skip path + block path
        self._backward(saved[0], g, G); return loss, G

    def predict(self, X, size=16384):
        """Attack probability for every row, computed in chunks."""
        return np.concatenate([sigmoid(self.forward(X[i:i + size])[0]) for i in range(0, len(X), size)])

# Gradient check: compare manual gradients with numerical ones on a tiny network
r = np.random.default_rng(1); xs, ts = r.normal(size=(12, 9)), (r.random(12) > .5).astype(float)
net = NumpyMLP(9, 0, 3, np.float64); _, G = net.loss_and_grad(xs, ts, 2.5); worst = 0
for name, v in net.W.items():
    for j in r.integers(0, v.size, 6):
        old = v.flat[j]; v.flat[j] = old + 1e-6; up = net.loss_and_grad(xs, ts, 2.5)[0]
        v.flat[j] = old - 1e-6; down = net.loss_and_grad(xs, ts, 2.5)[0]; v.flat[j] = old
        worst = max(worst, abs((up - down) / 2e-6 - G[name].flat[j]))
RES["grad_error"] = worst; print("Largest gradient error:", worst)
# %% [markdown]
# ### C.2 Training
# AdamW with cosine learning-rate decay, weighted BCE loss and early stopping on validation PR-AUC. The best checkpoint is restored at the end.
# %%
def train_mlp(rate, decay, pos_weight, seed, epochs=20, patience=6, batch=4096, p=0.1, verbose=True):
    """Train one MLP and return its predict function, its history and its weights."""
    rng, steps = np.random.default_rng(seed), len(Xtr) // batch
    total, k, best, history, t0 = epochs * steps, 0, (-1, None, 0), [], time.time()
    if HAS_TORCH:
        torch.manual_seed(seed); net = FlowMLP(Xtr.shape[1], p)
        opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=decay)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)))
        Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
        def predict(Z):
            net.eval()                                       # switches dropout off
            with torch.inference_mode():
                return np.concatenate([torch.sigmoid(net(torch.from_numpy(Z[i:i + 16384]))).numpy() for i in range(0, len(Z), 16384)])
        n_params = sum(w.numel() for w in net.parameters())
    else:
        net = NumpyMLP(Xtr.shape[1], p, seed); predict = net.predict
        m1 = {n: np.zeros_like(w) for n, w in net.W.items()}; m2 = {n: np.zeros_like(w) for n, w in net.W.items()}
        n_params = sum(w.size for w in net.W.values())
    for epoch in range(1, epochs + 1):
        perm, running = rng.permutation(len(Xtr)), 0.0       # shuffling happens only inside the training split
        if HAS_TORCH: net.train()
        for b in range(steps):
            j = perm[b * batch:(b + 1) * batch]
            if HAS_TORCH:
                opt.zero_grad(set_to_none=True); loss = loss_fn(net(Xt[j]), yt[j]); loss.backward()
                opt.step(); schedule.step(); running += loss.item()
            else:
                loss, G = net.loss_and_grad(Xtr[j], ytr[j], pos_weight); running += loss
                lr_now = rate * .5 * (1 + np.cos(np.pi * k / total)); k += 1            # cosine decay
                for n, w in net.W.items():                                              # AdamW update
                    m1[n] += .1 * (G[n] - m1[n]); m2[n] += .001 * (G[n] ** 2 - m2[n])   # running mean and variance
                    w *= np.float32(1 - lr_now * decay)                                 # decoupled weight decay
                    w -= np.float32(lr_now / (1 - .9 ** k)) * m1[n] / (np.sqrt(m2[n] / np.float32(1 - .999 ** k)) + 1e-8)
        pv = np.clip(predict(Xva).astype(float), 1e-7, 1 - 1e-7); ap = average_precision_score(yva, pv)
        val_loss = float((np.where(yva > 0, pos_weight, 1) * -(yva * np.log(pv) + (1 - yva) * np.log(1 - pv))).mean())
        history.append([running / steps, val_loss, ap])
        if verbose: print(f"  epoch {epoch:>2}  train loss {running/steps:.4f}  val loss {val_loss:.4f}  val PR-AUC {ap:.5f}")
        if ap > best[0]: best = (ap, copy.deepcopy(net.state_dict() if HAS_TORCH else net.W), epoch)
        elif epoch - best[2] >= patience: break              # early stopping
    if HAS_TORCH: net.load_state_dict(best[1])               # restore the best checkpoint
    else: net.W = best[1]
    return predict, dict(best_ap=best[0], best_epoch=best[2], history=history, seconds=time.time() - t0, n_params=int(n_params)), best[1]

ratio = float((ytr == 0).sum() / ytr.sum()); RES["ratio"] = ratio
print(f"Benign flows per attack flow in train: {ratio:.2f}\n")
best, RES["tune_mlp"] = None, []
for rate, decay, pw in [(1e-3, 1e-2, 1.0), (1e-3, 1e-2, ratio ** .5), (1e-3, 1e-2, ratio), (3e-3, 1e-2, ratio ** .5),
                        (3e-4, 1e-2, ratio ** .5), (1e-3, 1e-1, ratio ** .5), (1e-3, 1e-4, ratio ** .5)]:
    _, info, _ = train_mlp(rate, decay, pw, SEED, epochs=6, verbose=False)
    RES["tune_mlp"].append([rate, decay, pw, info["best_ap"]])
    print(f"lr={rate}, weight_decay={decay}, pos_weight={pw:.2f}: validation PR-AUC {info['best_ap']:.5f}")
    if best is None or info["best_ap"] > best[0]: best = (info["best_ap"], rate, decay, pw)
RES["best_mlp"] = best[1:]; print("Best:", best[1:])
# %%
MLPS = [f"MLP-{s}" for s in SEEDS]
for s in SEEDS:                                              # final models: three seeds, same settings
    print("Seed", s); predict, info, weights = train_mlp(*RES["best_mlp"], seed=s)
    evaluate_model(f"MLP-{s}", predict, info["seconds"], n_params=info["n_params"], best_epoch=info["best_epoch"], history=info["history"])
    if HAS_TORCH: torch.save(weights, f"models/mlp_seed{s}.pt")
    else: np.savez(f"models/mlp_seed{s}.npz", **weights)
np.savez_compressed("predictions.npz", **{f"{m}|{s}": v.astype(np.float32) for m, d in PRED.items() for s, v in d.items()})
# %% [markdown]
# ### C.3 Operating threshold
# For every model we take the highest validation recall whose false positive rate is at most 0.1%. The threshold is then locked for test and Friday.
# %%
Y = {"val": yva, "test": yte, "friday": yfr}
def pick_threshold(t, p, cap=1e-3):
    """Lowest threshold that keeps the validation false positive rate at or below `cap`."""
    benign = np.sort(p[t == 0])[::-1]; return float(np.nextafter(benign[int(cap * len(benign))], 2))

def metrics(t, p, threshold):
    """All metrics required by the assignment for one model on one split."""
    h = (p >= threshold).astype(int); tn, fp, fn, tp = (int(v) for v in confusion_matrix(t, h).ravel())
    return dict(ap=average_precision_score(t, p), roc=roc_auc_score(t, p), precision=precision_score(t, h, zero_division=0),
                recall=recall_score(t, h), macro=f1_score(t, h, average="macro"), weighted=f1_score(t, h, average="weighted"),
                fpr=fp / (fp + tn), tn=tn, fp=fp, fn=fn, tp=tp)

THR = {m: pick_threshold(yva, PRED[m]["val"]) for m in PRED}; RES["thresholds"] = THR
print("Thresholds:", {m: round(t, 4) for m, t in THR.items()}, "\n")
sweep = []
for cap in [1e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2]:             # what other false-alarm budgets would give (validation)
    t = pick_threshold(yva, PRED["MLP-42"]["val"], cap); m = metrics(yva, PRED["MLP-42"]["val"], t)
    sweep.append([cap, t, m["precision"], m["recall"], m["macro"]])
RES["sweep"] = sweep
print(pd.DataFrame(sweep, columns=["max FPR", "threshold", "precision", "recall", "macro F1"]).round(4).to_string(index=False))
# %%
# --- Learning curves and threshold sweep for seed 42 ---
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececea",
                     "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False, "font.size": 10})
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
h = np.array(RES["cost"]["MLP-42"]["history"]); e = np.arange(1, len(h) + 1); be = RES["cost"]["MLP-42"]["best_epoch"]
fig, ax = plt.subplots(1, 2, figsize=(8, 3.1))
ax[0].plot(e, h[:, 0], color=BLUE, lw=2, label="Train"); ax[0].plot(e, h[:, 1], color=ORANGE, lw=2, label="Validation")
ax[0].set(title="Weighted BCE loss", xlabel="Epoch", ylim=(0, None)); ax[0].legend()
ax[1].plot(e, h[:, 2], color=ORANGE, lw=2); ax[1].plot(be, h[be - 1, 2], "o", color=ORANGE, ms=8)
ax[1].set(title=f"Validation PR-AUC (restored: epoch {be})", xlabel="Epoch"); ax[1].ticklabel_format(useOffset=False)
for a in ax: a.set_xticks(range(2, len(h) + 1, 2))
plt.tight_layout(); plt.savefig("figures/learning_curves.png", dpi=200); plt.show()

p = PRED["MLP-42"]["val"]; grid = np.linspace(.02, .998, 200)
pos, neg = np.sort(p[yva == 1]), np.sort(p[yva == 0])
tp, fp = len(pos) - np.searchsorted(pos, grid), len(neg) - np.searchsorted(neg, grid)
fig, ax = plt.subplots(1, 2, figsize=(8, 3.1))
ax[0].plot(grid, tp / len(pos), color=BLUE, lw=2, label="Recall"); ax[0].plot(grid, tp / (tp + fp), color=GREEN, lw=2, label="Precision")
ax[0].set(title="Recall and precision", xlabel="Threshold", ylim=(.6, 1.01)); ax[0].legend(loc="lower left")
ax[1].plot(grid, 100 * fp / len(neg), color=ORANGE, lw=2); ax[1].axhline(.1, color="#777", lw=1, ls=":")
ax[1].text(.02, .115, "limit 0.1%", fontsize=9, color="#555"); ax[1].set(title="False positive rate, %", xlabel="Threshold", yscale="log")
for a in ax: a.axvline(THR["MLP-42"], color="#444", lw=1, ls="--")
plt.tight_layout(); plt.savefig("figures/threshold.png", dpi=200); plt.show()
# %% [markdown]
# ## Part D. Benchmark, shift test and error analysis
# ### D.1 Test results
# The test split is used here for the first time, with the locked thresholds.
# %%
NAMES = {"ap": "PR-AUC", "roc": "ROC-AUC", "precision": "Precision", "recall": "Recall", "macro": "Macro F1", "weighted": "Weighted F1", "fpr": "FPR"}
RES["scores"] = {s: {m: metrics(Y[s], PRED[m][s], THR[m]) for m in PRED} for s in Y}
RES["scores"]["test_at_0.5"] = {m: metrics(yte, PRED[m]["test"], .5) for m in PRED}

def table(split):
    """Baselines next to MLP mean ± std over the three seeds."""
    S = RES["scores"][split]; rows = {}
    for k, label in NAMES.items():
        v = [S[m][k] for m in MLPS]
        rows[label] = [f"{S['LR'][k]:.4f}", f"{S['HGB'][k]:.4f}", f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}"]
    return pd.DataFrame(rows, index=["Logistic Regression", "HistGradientBoosting", "MLP (3 seeds)"]).T

print("VALIDATION\n", table("val").to_string(), "\n\nTEST\n", table("test").to_string(), sep="")
cost = RES["cost"]; tr_s, ms = ([cost[m][k] for m in MLPS] for k in ("train_s", "ms_per_1000"))
print(f"\nMLP training {np.mean(tr_s):.0f} ± {np.std(tr_s, ddof=1):.0f} s, inference {np.mean(ms):.2f} ± {np.std(ms, ddof=1):.2f} ms per 1,000 flows, {cost['MLP-42']['n_params']:,} parameters")
# %% [markdown]
# ### D.2 Shift test: Friday
# Same models, same thresholds, all Friday flows. Bot, PortScan and DDoS never appear in training.
# %%
print("FRIDAY\n", table("friday").to_string(), "\n", sep="")
def recall_by_class(split):
    """Share of flows of each class that raise an alarm, for every model."""
    lab = df["Label"].astype(str).to_numpy()[idx[split]]
    return {c: {"n": int((lab == c).sum()), **{m: float((PRED[m][split][lab == c] >= THR[m]).mean()) for m in PRED}} for c in np.unique(lab)}
RES["by_class"] = {s: recall_by_class(s) for s in ("test", "friday")}
print(pd.DataFrame(RES["by_class"]["friday"]).T.round(4).to_string())

fig, ax = plt.subplots(1, 2, figsize=(8, 3.4))
for a, s, title in ((ax[0], "test", "Test (Monday-Thursday)"), (ax[1], "friday", "Friday (unseen attacks)")):
    for m, col, lab in (("HGB", ORANGE, "Gradient boosting"), ("MLP-42", BLUE, "MLP (seed 42)"), ("LR", GREEN, "Logistic Regression")):
        pr, rc, _ = precision_recall_curve(Y[s], PRED[m][s]); j = np.unique(np.linspace(0, len(pr) - 1, 50000).astype(int))
        a.plot(rc[j], pr[j], color=col, lw=2, label=lab); q = RES["scores"][s][m]
        a.plot(q["recall"], q["precision"], "o", color=col, ms=8, mec="white", mew=1.5)          # locked threshold
    a.axhline(Y[s].mean(), color="#888", lw=1, ls=":"); a.set(title=title, xlabel="Recall", ylabel="Precision", ylim=(0, 1.04))
ax[0].legend(loc="lower center", bbox_to_anchor=(.45, .1), fontsize=9)
plt.tight_layout(); plt.savefig("figures/pr_curves.png", dpi=200); plt.show()
# %% [markdown]
# ### D.3 Error analysis
# %%
print(pd.DataFrame(RES["by_class"]["test"]).T.round(3).to_string())
fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.9))
for a, (m, title) in zip(ax, (("LR", "Logistic Regression"), ("HGB", "Gradient boosting"), ("MLP-42", "MLP (seed 42)"))):
    q = RES["scores"]["test"][m]; M = np.array([[q["tn"], q["fp"]], [q["fn"], q["tp"]]]); N = M / M.sum(1, keepdims=True)
    a.imshow(N, cmap="Blues", vmin=0, vmax=1.25); a.grid(False)
    for i in (0, 1):
        for j in (0, 1): a.text(j, i, f"{M[i, j]:,}\n{N[i, j]:.2%}", ha="center", va="center", color="white" if N[i, j] > .7 else "#222")
    a.set(title=title, xticks=[0, 1], yticks=[0, 1], xticklabels=["BENIGN", "ATTACK"], xlabel="Predicted")
    a.set_yticklabels(["BENIGN", "ATTACK"] if a is ax[0] else ["", ""]); a.tick_params(length=0); [v.set_visible(False) for v in a.spines.values()]
ax[0].set_ylabel("Actual"); plt.tight_layout(); plt.savefig("figures/confusion.png", dpi=200); plt.show()
# %%
# --- Case 1: DoS Hulk missed as BENIGN. Compare the shape of Hulk flows in each split ---
def shape(d):
    """Describe a flow by 'did the server answer' and 'was it longer than one second'."""
    return np.where(d["Total Length of Bwd Packets"] == 0, "no reply", "reply") + np.where(d["Flow Duration"] > 1e6, ", long", ", short").astype(object)
hulk = df["Label"] == "DoS Hulk"; RES["hulk"] = {}
for s in ("train", "val", "test"):
    d = df[hulk & (df["split"] == s)]
    RES["hulk"][s] = dict(n=len(d), no_reply=float((d["Total Length of Bwd Packets"] == 0).mean()), median_ms=float(d["Flow Duration"].median() / 1e3),
                          median_reply=float(d["Total Length of Bwd Packets"].median()))
print(pd.DataFrame(RES["hulk"]).round(3).to_string(), "\n")
T = df.iloc[idx["test"]].copy()
for m in PRED: T[m] = PRED[m]["test"]; T["alarm " + m] = T[m] >= THR[m]
H = T[T["Label"] == "DoS Hulk"]; k = shape(H)
hs = H.groupby(k)[["alarm " + m for m in PRED]].mean().assign(flows=H.groupby(k).size()); print(hs.round(3).to_string(), "\n")
tr = df[df["split"] == "train"]; corner = tr[shape(tr) == "no reply, short"]
RES["hulk_shapes"] = hs.to_dict("index"); RES["hulk_corner"] = dict(benign=int((corner["y"] == 0).sum()), hulk=int((corner["Label"] == "DoS Hulk").sum()))
missed = {m: float((~H["alarm " + m]).sum() / ((T["y"] == 1) & ~T["alarm " + m]).sum()) for m in PRED}; RES["hulk_share_of_misses"] = missed
print("Training flows that are short and unanswered:", RES["hulk_corner"]); print("Hulk share of all missed attacks:", {m: round(v, 3) for m, v in missed.items()})
# %%
# --- Case 2 (rare attack missed) and case 3 (trees and MLP disagree) ---
COLS = ["Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets", "Total Length of Bwd Packets"]
for label in ("Web Attack – Sql Injection", "Infiltration"):
    d = T[T["Label"] == label]; RES["case_" + label[:3]] = d[COLS + list(PRED)].to_dict("records")
    print(label); print(d[COLS + list(PRED)].round(3).to_string(index=False), "\n")
a, b = T["alarm HGB"], T["alarm MLP-42"]
print("Attacks:  both alarm", int((a & b & (T.y == 1)).sum()), "| only trees", int((a & ~b & (T.y == 1)).sum()), "| only MLP", int((~a & b & (T.y == 1)).sum()), "| none", int((~a & ~b & (T.y == 1)).sum()))
# %%
# --- Case 4: benign flows that raise an alarm (MLP seed 42) ---
F = T[(T["y"] == 0) & T["alarm MLP-42"]]; ports = F["Destination Port"].astype(int).value_counts()
RES["fp"] = dict(n=len(F), ports=ports.head(4).to_dict(), no_reply=float((F["Total Length of Bwd Packets"] == 0).mean()),
                 both=int((F["alarm HGB"]).sum()))
pair = (F["Source IP"] == "192.168.10.51") & (F["Destination IP"] == "172.16.0.1") & (F["day"] == "Wednesday"); RES["fp"]["victim_to_attacker"] = int(pair.sum())
print("False alarms:", len(F), "| top destination ports:", ports.head(4).to_dict(), "| from Heartbleed victim to attacker host:", int(pair.sum()))
print(F[F["alarm HGB"]][["Source IP", "Destination IP"] + COLS + ["HGB", "MLP-42"]].head(8).round(3).to_string(index=False))
# %%
# --- Case 5: PortScan on Friday. How many scan flows are identical to a benign training flow? ---
fr = df.iloc[idx["friday"]]; tr = df[df["split"] == "train"]; benign_vectors = set(tr.loc[tr["y"] == 0, "vector"])
RES["friday_twins"] = {c: [int(fr.loc[fr["Label"] == c, "vector"].isin(benign_vectors).sum()), int((fr["Label"] == c).sum())] for c in ("PortScan", "DDoS", "Bot")}
print("Friday flows identical to a benign training flow [identical, total]:", RES["friday_twins"])
# %%
# --- Case 6: benign Friday flows that raise an alarm. Were their feature vectors seen in training, and with which label? ---
attack_vectors = set(tr.loc[tr["y"] == 1, "vector"]); RES["friday_fp"] = {}
for m in ("HGB", "MLP-42"):
    q = fr[(fr["y"] == 0) & (PRED[m]["friday"] >= THR[m])]; as_b, as_a = q["vector"].isin(benign_vectors), q["vector"].isin(attack_vectors)
    RES["friday_fp"][m] = dict(n=len(q), distinct=int(q["vector"].nunique()), seen_benign=int(as_b.sum()), seen_attack=int(as_a.sum()), seen_both=int((as_a & as_b).sum()),
                               empty=float(((q["Total Length of Fwd Packets"] + q["Total Length of Bwd Packets"]) == 0).mean()), median_packets=float((q["Total Fwd Packets"] + q["Total Backward Packets"]).median()))
print(pd.DataFrame(RES["friday_fp"]).round(3).to_string())
# %% [markdown]
# ### D.4 Three control experiments with the tree model
# 1. Put the three TCP-stack columns back. Do they help on Friday or only on the familiar days?
# 2. Remove Thursday's internal scan (host 192.168.10.8 to internal machines, labelled BENIGN) from train and validation. Is that label the reason PortScan is missed?
# 3. Weight each training flow by how often its vector really occurred. Does this reduce Friday's false alarms?
# %%
def control(name, cols, keep, weighted=False):
    """Refit preprocessing and the best tree model, then score test and Friday."""
    Z, _, _ = fit_transform_on_train(cols); tr_i, va_i = (idx[s][keep[idx[s]]] for s in ("train", "val"))
    weights = df["times"].to_numpy()[tr_i].astype(float) if weighted else None
    model = make_hgb(*RES["best_hgb"]).fit(Z[tr_i], y[tr_i], sample_weight=weights); prob = lambda i: model.predict_proba(Z[i])[:, 1]
    t = pick_threshold(y[va_i], prob(va_i)); pf = prob(idx["friday"]); lab = df["Label"].astype(str).to_numpy()[idx["friday"]]
    out = dict(train_rows_removed=int(len(idx["train"]) - len(tr_i)), test=metrics(yte, prob(idx["test"]), t), friday=metrics(yfr, pf, t),
               **{c: float((pf[lab == c] >= t).mean()) for c in ("PortScan", "DDoS", "Bot")})
    RES.setdefault("control", {})[name] = out
    print(f"{name}: test PR-AUC {out['test']['ap']:.4f}, test recall {out['test']['recall']:.4f}, Friday recall {out['friday']['recall']:.4f}, Friday FPR {out['friday']['fpr']:.4f}, DDoS {out['DDoS']:.4f}, PortScan {out['PortScan']:.4f}, removed {out['train_rows_removed']:,}")
everything = np.ones(len(df), bool)
control("with TCP-stack columns", KEPT + STACK, everything)
scan = ((df["day"] == "Thursday") & (df["minute"] >= 780) & (df["Source IP"] == "192.168.10.8") & df["Destination IP"].astype(str).str.startswith("192.168.10.")).to_numpy()
control("without Thursday scan", KEPT, ~scan)
control("weighted by frequency", KEPT, everything, weighted=True)
# %%
# --- Save every number used in the report ---
json.dump(RES, open("results.json", "w"), indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
print("Saved results.json with", len(RES), "entries")
# %% [markdown]
# ## References
# 1. Arp, D., Quiring, E., Pendlebury, F., Warnecke, A., Pierazzi, F., Wressnegger, C., Cavallaro, L., & Rieck, K. (2022). Dos and don'ts of machine learning in computer security. 31st USENIX Security Symposium, 3971–3988. https://www.usenix.org/conference/usenixsecurity22/presentation/arp
# 2. Ansel, J., Yang, E., He, H., et al. (2024). PyTorch 2: Faster machine learning through dynamic Python bytecode transformation and graph compilation. Proceedings of ASPLOS ’24, Volume 2. https://doi.org/10.1145/3620665.3640366
# 3. Liu, L., Engelen, G., Lynar, T., Essam, D., & Joosen, W. (2022). Error prevalence in NIDS datasets: A case study on CIC-IDS-2017 and CSE-CIC-IDS-2018. 2022 IEEE Conference on Communications and Network Security (CNS), 254–262. https://doi.org/10.1109/CNS56114.2022.9947235
# 4. Lanvin, M., Gimenez, P.-F., Han, Y., Majorczyk, F., Mé, L., & Totel, E. (2022). Errors in the CICIDS2017 dataset and the significant differences in detection performances it makes. Risks and Security of Internet and Systems (CRiSIS 2022), 18–33. https://doi.org/10.1007/978-3-031-31108-6_2
# 5. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? Advances in Neural Information Processing Systems 35, Datasets and Benchmarks Track. https://arxiv.org/abs/2207.08815
#
# Dataset: CIC-IDS2017, Canadian Institute for Cybersecurity, University of New Brunswick, https://www.unb.ca/cic/datasets/ids-2017.html
