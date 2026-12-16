import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from common import (load_data, save_table, save_fig, update_params, choose_threshold,
                    evaluate, set_seed)
from mlp import train_mlp, mlp_predict, count_params, DEVICE

set_seed(42)
X, y, frames, feature_names = load_data()
print("Device:", DEVICE, "| PyTorch", torch.__version__, "| input features:", X["train"].shape[1])
pos_weight = (y["train"] == 0).sum() / (y["train"] == 1).sum()
print(f"pos_weight = #ham / #spam on Train = {pos_weight:.3f}")

# %% [markdown]
# ## C.1 Tune AdamW learning rate and weight decay on Validation (seed 42)

# %%
rows = []
for lr in [1e-3, 3e-4]:
    for wd in [1e-4, 1e-2]:
        _, hist, train_time, best_ap = train_mlp(X["train"], y["train"], X["val"], y["val"],
                                                 seed=42, lr=lr, wd=wd)
        rows.append({"lr": lr, "weight_decay": wd, "best val PR-AUC": best_ap,
                     "epochs run": int(hist.epoch.max()), "train time (s)": train_time})
        print(f"lr={lr:g}, wd={wd:g}: best val PR-AUC {best_ap:.4f} after {int(hist.epoch.max())} epochs")
tune = pd.DataFrame(rows)
save_table(tune.round(5), "table5_mlp_tuning")
best = tune.loc[tune["best val PR-AUC"].idxmax()]
BEST_LR, BEST_WD = float(best["lr"]), float(best["weight_decay"])
print(f"Selected lr = {BEST_LR:g}, weight_decay = {BEST_WD:g}")

# %% [markdown]
# ## C.2 Final seed-42 model and learning curves (Figure 4)

# %%
model, hist, train_time, best_ap = train_mlp(X["train"], y["train"], X["val"], y["val"],
                                             seed=42, lr=BEST_LR, wd=BEST_WD, verbose=True)
hist.to_csv("outputs/mlp_history_seed42.csv", index=False)
n_params = count_params(model)
best_epoch = int(hist.epoch[hist.val_pr_auc.idxmax()])
print(f"Trainable parameters: {n_params:,} | best epoch {best_epoch} | epochs run {int(hist.epoch.max())}")

fig, ax = plt.subplots(1, 2, figsize=(7, 2.9))
ax[0].plot(hist.epoch, hist.train_loss, label="train")
ax[0].plot(hist.epoch, hist.val_loss, label="validation")
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Weighted BCE loss"); ax[0].legend()
ax[1].plot(hist.epoch, hist.val_pr_auc, color="green")
ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Validation PR-AUC")
for a in ax:
    a.axvline(best_epoch, ls="--", c="grey")
fig.suptitle("MLP learning curves (seed 42); dashed line = restored checkpoint")
save_fig("figure4_learning_curves")

# %% [markdown]
# ## C.3 Threshold sweep on Validation (no blind 0.5 cut-off) — Figure 5

# %%
p_val = mlp_predict(model, X["val"])
T_STAR = choose_threshold(y["val"], p_val)              # max recall with FPR <= 1 %
sweep = pd.DataFrame([{"threshold": t, **evaluate(y["val"], p_val, t)} for t in np.linspace(0.01, 0.99, 99)])

fig, ax = plt.subplots(figsize=(6.5, 3.2))
for col in ["Precision", "Recall", "FPR"]:
    ax.plot(sweep.threshold, sweep[col], label=col)
ax.axvline(T_STAR, ls="--", c="k", label=f"chosen t* = {T_STAR:.3f}")
ax.axvline(0.5, ls=":", c="grey", label="default 0.5")
ax.set_xlabel("Decision threshold"); ax.set_ylabel("Score"); ax.legend(fontsize=8)
ax.set_title("Validation threshold sweep for the MLP (seed 42)")
save_fig("figure5_threshold_sweep")

thr = pd.DataFrame([{"threshold": "0.5 (default)", **evaluate(y["val"], p_val, 0.5)},
                    {"threshold": f"{T_STAR:.3f} (selected)", **evaluate(y["val"], p_val, T_STAR)}]
                   ).set_index("threshold").round(4)
save_table(thr, "table5b_threshold_default_vs_selected_val")

# %%
update_params(mlp_lr=BEST_LR, mlp_wd=BEST_WD, mlp_params=n_params, mlp_pos_weight=float(pos_weight),
              mlp_t_star_seed42=T_STAR, mlp_best_epoch=best_epoch, mlp_epochs_run=int(hist.epoch.max()),
              torch_version=torch.__version__)
print("Part C done.")
