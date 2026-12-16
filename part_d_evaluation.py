import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import confusion_matrix, precision_recall_curve, average_precision_score

from common import (load_data, read_params, make_lr, make_rf, choose_threshold, evaluate,
                    inference_ms_per_1000, save_table, save_fig, set_seed, SEEDS, OUT, MAX_FPR)
from mlp import train_mlp, mlp_predict, count_params

X, y, frames, FEATURE_NAMES = load_data()
P = read_params()
test_df = frames["test"]
print("Settings from Parts B and C:", {k: P[k] for k in ["lr_C", "rf_max_depth", "rf_min_samples_leaf", "mlp_lr", "mlp_wd"]})

# %% [markdown]
# ## D.1 Multi-seed evaluation (3 seeds × 3 models)

# %%
MODELS = ["LogReg", "RandomForest", "MLP"]
records, store = [], {}
for seed in SEEDS:
    for name in MODELS:
        set_seed(seed)
        if name == "MLP":
            model, _, train_time, _ = train_mlp(X["train"], y["train"], X["val"], y["val"],
                                                seed=seed, lr=P["mlp_lr"], wd=P["mlp_wd"])
            score = lambda M, m=model: mlp_predict(m, M)
            params = count_params(model)
        else:
            model = (make_lr(P["lr_C"], seed) if name == "LogReg"
                     else make_rf(P["rf_max_depth"], P["rf_min_samples_leaf"], seed))
            t0 = time.perf_counter()
            model.fit(X["train"], y["train"])
            train_time = time.perf_counter() - t0
            score = lambda M, m=model: m.predict_proba(M)[:, 1]
            params = np.nan
        thr = choose_threshold(y["val"], score(X["val"]))         # locked before looking at Test
        p_test, p_shift = score(X["test"]), score(X["shift"])
        ms = inference_ms_per_1000(score, X["test"])
        for split, y_, p_ in [("Test", y["test"], p_test), ("Shift (enron6)", y["shift"], p_shift)]:
            records.append({"model": name, "seed": seed, "split": split, "threshold": thr,
                            **evaluate(y_, p_, thr), "Train time (s)": train_time,
                            "Inference (ms/1k)": ms, "Params": params})
        print(f"seed {seed} | {name:12s} | test PR-AUC {records[-2]['PR-AUC']:.4f} | train {train_time:.1f} s")
        if seed == 42:
            store[name] = {"model": model, "thr": thr, "p_test": p_test, "p_shift": p_shift}

res = pd.DataFrame(records)
res.to_csv(OUT / "all_runs.csv", index=False)

METRICS = ["PR-AUC", "Precision", "Recall", "Macro F1", "Weighted F1", "FPR",
           "Train time (s)", "Inference (ms/1k)", "Params"]


def mean_std(frame: pd.DataFrame) -> pd.DataFrame:
    """Format every metric as 'mean ± std' over the three seeds."""
    agg = frame.groupby("model")[METRICS].agg(["mean", "std"])
    out = pd.DataFrame(index=agg.index)
    for m in METRICS:
        if m == "Params":
            out[m] = agg[(m, "mean")].map(lambda v: "-" if np.isnan(v) else f"{int(v):,}")
        else:
            d = 2 if ("time" in m.lower() or "ms" in m) else 4
            out[m] = [f"{a:.{d}f} ± {s:.{d}f}" for a, s in zip(agg[(m, "mean")], agg[(m, "std")].fillna(0))]
    return out.loc[MODELS]


save_table(mean_std(res[res.split == "Test"]), "table6_multiseed_test")

# Figure 6: precision-recall curves on Test (seed 42)
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for name in MODELS:
    pr, rc, _ = precision_recall_curve(y["test"], store[name]["p_test"])
    ax.plot(rc, pr, label=f"{name} (AP = {average_precision_score(y['test'], store[name]['p_test']):.4f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0.8, 1.005); ax.legend(fontsize=8)
ax.set_title("Precision-recall curves on Test (seed 42)")
save_fig("figure6_pr_curves")

# %% [markdown]
# ## D.2 Regime-shift stress test on the unseen `enron6` mailbox
# Same fitted preprocessing, same models, same locked thresholds.

# %%
cols = ["PR-AUC", "Recall", "Macro F1", "FPR"]
test_m = res[res.split == "Test"].groupby("model")[cols].mean()
shift_m = res[res.split == "Shift (enron6)"].groupby("model")[cols].mean()
shift_tbl = pd.concat({"Test": test_m, "Shift": shift_m, "Change": shift_m - test_m}, axis=1).loc[MODELS]
save_table(shift_tbl.round(4), "table7_regime_shift")
save_table(mean_std(res[res.split == "Shift (enron6)"]), "table7b_multiseed_shift")

fig, ax = plt.subplots(figsize=(6.5, 3.0))
shift_tbl["Change"][["PR-AUC", "Recall", "Macro F1"]].plot(kind="bar", ax=ax)
ax.axhline(0, c="k", lw=0.8); ax.set_ylabel("Shift − Test (mean of 3 seeds)"); ax.set_xlabel("")
ax.set_title("Performance change on the unseen enron6 mailbox"); plt.xticks(rotation=0)
save_fig("figure7_shift_change")

# %% [markdown]
# ## D.3 Error analysis
# Confusion matrices (Figure 8), concrete error cases (table 8), error rate by length (table 9)
# and the 2-D geometry of the errors (Figure 9). Seed-42 models, thresholds from Validation.

# %%
fig, axes = plt.subplots(1, 3, figsize=(8, 2.8))
cms = {}
for ax, name in zip(axes, MODELS):
    cm = confusion_matrix(y["test"], (store[name]["p_test"] >= store[name]["thr"]).astype(int))
    cms[name] = cm.tolist()
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["ham", "spam"]); ax.set_yticks([0, 1], ["ham", "spam"])
    ax.set_xlabel("Predicted"); ax.set_title(name, fontsize=9)
axes[0].set_ylabel("True")
fig.suptitle("Confusion matrices on Test at validation-selected thresholds (seed 42)")
save_fig("figure8_confusion_matrices")

# %%
y_test = y["test"]
p_lr, p_rf, p_mlp = (store[n]["p_test"] for n in MODELS)
pred_lr, pred_rf, pred_mlp = (p >= store[n]["thr"] for p, n in zip([p_lr, p_rf, p_mlp], MODELS))
lr_coef = store["LogReg"]["model"].coef_.ravel()


def top_terms(i, k=6):
    """Words/features that pushed e-mail i towards spam (+) or ham (-) in the linear model."""
    contrib = X["test"][i].multiply(lr_coef).tocsr()
    order = np.argsort(contrib.data)
    up = [FEATURE_NAMES[contrib.indices[j]] for j in order[::-1][:k] if contrib.data[j] > 0]
    down = [FEATURE_NAMES[contrib.indices[j]] for j in order[:k] if contrib.data[j] < 0]
    return ", ".join(up), ", ".join(down)


fn_mlp = np.where((y_test == 1) & ~pred_mlp)[0]
fp_mlp = np.where((y_test == 0) & pred_mlp)[0]
fn_rf = np.where((y_test == 1) & ~pred_rf)[0]
fp_rf = np.where((y_test == 0) & pred_rf)[0]
dis = np.where(pred_mlp != pred_rf)[0]
picks = [("1a. Missed spam (MLP)", fn_mlp[np.argsort(p_mlp[fn_mlp])][:3]),
         ("1b. Missed spam (RF)", fn_rf[np.argsort(p_rf[fn_rf])][:3]),
         ("2a. False alarm (MLP)", fp_mlp[np.argsort(-p_mlp[fp_mlp])][:3]),
         ("2b. False alarm (RF)", fp_rf[np.argsort(-p_rf[fp_rf])][:3]),
         ("3. MLP vs RF disagree", dis[np.argsort(-np.abs(p_mlp - p_rf)[dis])][:3])]
cases = []
for case, idxs in picks:
    for i in idxs:
        up, down = top_terms(i)
        cases.append({"case": case, "true": "spam" if y_test[i] else "ham",
                      "p_MLP": round(float(p_mlp[i]), 3), "p_RF": round(float(p_rf[i]), 3),
                      "p_LR": round(float(p_lr[i]), 3), "words": len(test_df.text[i].split()),
                      "snippet": test_df.text[i][:160], "pushes to spam": up, "pushes to ham": down})
save_table(pd.DataFrame(cases), "table8_error_cases")
print(f"MLP FN {len(fn_mlp)} | MLP FP {len(fp_mlp)} | RF FN {len(fn_rf)} | RF FP {len(fp_rf)} | MLP/RF disagree {len(dis)}")

# All seed-42 Test scores with the text, so any e-mail can be looked up later
pd.DataFrame({"text": test_df.text, "label": y_test, "p_LR": p_lr, "p_RF": p_rf, "p_MLP": p_mlp}
             ).to_csv(OUT / "test_predictions_seed42.csv", index=False)

# %%
length = test_df.text.str.split().str.len()
bins = pd.cut(length, [0, 20, 50, 150, 500, np.inf], labels=["≤20", "21-50", "51-150", "151-500", ">500"],
              include_lowest=True)
err = lambda pred: (100 * pd.Series(pred.astype(int) != y_test).groupby(bins, observed=False).mean()).round(2)
err_by_len = pd.DataFrame({"n": bins.value_counts().sort_index(),
                           "LR error %": err(pred_lr), "RF error %": err(pred_rf), "MLP error %": err(pred_mlp)})
save_table(err_by_len, "table9_error_rate_by_length")

# Figure 9: Test e-mails in 2-D (SVD fitted on Train) with the MLP's errors
svd = TruncatedSVD(n_components=2, random_state=42).fit(X["train"])
Z = svd.transform(X["test"])
fig, ax = plt.subplots(figsize=(6.0, 4.0))
ax.scatter(Z[y_test == 0, 0], Z[y_test == 0, 1], s=3, alpha=0.25, c="#4C72B0", label="ham")
ax.scatter(Z[y_test == 1, 0], Z[y_test == 1, 1], s=3, alpha=0.25, c="#DD8452", label="spam")
ax.scatter(Z[fn_mlp, 0], Z[fn_mlp, 1], s=25, marker="x", c="red", label="MLP missed spam")
ax.scatter(Z[fp_mlp, 0], Z[fp_mlp, 1], s=25, marker="^", facecolors="none", edgecolors="k", label="MLP false alarm")
ax.set_xlabel("SVD component 1"); ax.set_ylabel("SVD component 2"); ax.legend(fontsize=7, markerscale=1.5)
ax.set_title("Test e-mails in 2-D TF-IDF space with MLP errors")
save_fig("figure9_error_geometry")

# %% [markdown]
# ## D.4 Summary file used by `fill_report.py`

# %%
summary = {
    "thresholds_seed42": {n: store[n]["thr"] for n in MODELS},
    "confusion_seed42": cms,
    "counts": {"mlp_fn": int(len(fn_mlp)), "mlp_fp": int(len(fp_mlp)), "rf_fn": int(len(fn_rf)),
               "rf_fp": int(len(fp_rf)), "mlp_rf_disagree": int(len(dis))},
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
json.dump({**P, "seeds": SEEDS, "max_fpr": MAX_FPR}, open(OUT / "run_config.json", "w"), indent=2)
print("Part D done. Now run: python fill_report.py")
