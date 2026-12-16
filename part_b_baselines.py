import time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from common import (load_data, make_lr, make_rf, save_table, update_params,
                    inference_ms_per_1000, set_seed)

set_seed(42)
X, y, frames, feature_names = load_data()
print("Train", X["train"].shape, "| Val", X["val"].shape)

# %% [markdown]
# ## B.1 Linear model: Logistic Regression with validation-tuned regularisation (C)
# C is the inverse of the L2 penalty strength: small C = strong regularisation.

# %%
lr_rows = []
for C in [0.01, 0.1, 1, 10, 100, 1000]:
    model = make_lr(C)
    t0 = time.perf_counter()
    model.fit(X["train"], y["train"])                       # fit on Train only
    train_time = time.perf_counter() - t0
    val_ap = average_precision_score(y["val"], model.predict_proba(X["val"])[:, 1])
    lr_rows.append({"C": C, "val PR-AUC": val_ap, "train time (s)": train_time,
                    "inference (ms/1k)": inference_ms_per_1000(model.predict_proba, X["val"])})
lr_tune = pd.DataFrame(lr_rows).set_index("C")
save_table(lr_tune.round(4), "table4a_logreg_tuning")

BEST_C = float(lr_tune["val PR-AUC"].idxmax())
print(f"Selected C = {BEST_C}  (validation PR-AUC {lr_tune['val PR-AUC'].max():.4f})")

# %% [markdown]
# ## B.2 Tree ensemble: Random Forest with validation-tuned depth and leaf size

# %%
rf_rows = []
for depth in [None, 40, 80]:
    for leaf in [1, 3, 10]:
        model = make_rf(depth, leaf)
        t0 = time.perf_counter()
        model.fit(X["train"], y["train"])
        train_time = time.perf_counter() - t0
        val_ap = average_precision_score(y["val"], model.predict_proba(X["val"])[:, 1])
        rf_rows.append({"max_depth": str(depth), "min_samples_leaf": leaf,
                        "val PR-AUC": val_ap, "train time (s)": train_time})
        print(f"depth={depth}, leaf={leaf}: val PR-AUC {val_ap:.4f}, {train_time:.1f} s")
rf_tune = pd.DataFrame(rf_rows)
save_table(rf_tune.round(4), "table4b_rf_tuning")

best = rf_tune.loc[rf_tune["val PR-AUC"].idxmax()]
BEST_DEPTH = None if best["max_depth"] == "None" else int(best["max_depth"])
BEST_LEAF = int(best["min_samples_leaf"])
print(f"Selected Random Forest: max_depth={BEST_DEPTH}, min_samples_leaf={BEST_LEAF}")

# %% [markdown]
# ## B.3 Save the selected settings for Part D
# Final training time and inference latency (3 seeds, Test set) are measured in Part D,
# together with the MLP, so that all three models are timed on the same hardware in one run.

# %%
update_params(lr_C=BEST_C, rf_max_depth=BEST_DEPTH, rf_min_samples_leaf=BEST_LEAF)
print("Part B done.")
