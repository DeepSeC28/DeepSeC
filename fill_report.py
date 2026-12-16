import json, os, platform, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches
from docx.table import Table
from docx.oxml.ns import qn

OUT = Path("outputs")
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "DLC_Assignment1_Spam_Report.docx")
DST = SRC.with_name(SRC.stem + "_filled.docx")

# ---------------------------------------------------------------------------
# 1. EDIT THESE TWO TEXTS IF NEEDED
# ---------------------------------------------------------------------------
HARDWARE = ""   # e.g. "Intel Core i5-1135G7 (4 cores), 16 GB RAM, no GPU". Empty = detect automatically.
AI_DISCLOSURE = ("Claude (Anthropic) was used to help draft the code and parts of the report text. "
                 "We ran all code ourselves on our own machine, checked every number in this report "
                 "against the files in outputs/, and can explain every step during the defence.")


# ---------------------------------------------------------------------------
# 2. Load all results
# ---------------------------------------------------------------------------
def need(path):
    if not path.exists():
        sys.exit(f"Missing {path}. Run Parts A, B, C and D first.")
    return path


runs = pd.read_csv(need(OUT / "all_runs.csv"))
params = json.loads(need(OUT / "run_config.json").read_text())
summary = json.loads(need(OUT / "summary.json").read_text())
lr_tune = pd.read_csv(need(OUT / "table4a_logreg_tuning.csv"))
rf_tune = pd.read_csv(need(OUT / "table4b_rf_tuning.csv"))
mlp_tune = pd.read_csv(need(OUT / "table5_mlp_tuning.csv"))
thr_tab = pd.read_csv(need(OUT / "table5b_threshold_default_vs_selected_val.csv"))
hist = pd.read_csv(need(OUT / "mlp_history_seed42.csv"))
cases = pd.read_csv(need(OUT / "table8_error_cases.csv"))
by_len = pd.read_csv(need(OUT / "table9_error_rate_by_length.csv"))
preds = pd.read_csv(need(OUT / "test_predictions_seed42.csv"))

MODELS = ["LogReg", "RandomForest", "MLP"]
test = runs[runs.split == "Test"].groupby("model")
shift = runs[runs.split == "Shift (enron6)"].groupby("model")
M, S = test.mean(numeric_only=True), test.std(numeric_only=True).fillna(0)
SH = shift.mean(numeric_only=True)


def ms(model, metric, d=4):
    return f"{M.loc[model, metric]:.{d}f} ± {S.loc[model, metric]:.{d}f}"


def pct(x, d=2):
    return f"{100 * x:.{d}f} %"


# ---------------------------------------------------------------------------
# 3. Small helpers for editing the .docx
# ---------------------------------------------------------------------------
def replace_in_paragraph(p, pattern, new):
    """Replace the first regex match in a paragraph, even if Word split it over several runs."""
    full = "".join(r.text for r in p.runs)
    m = re.search(pattern, full)
    if not m:
        return False
    i, j = m.span()
    pos, first, last = 0, None, None
    for k, r in enumerate(p.runs):
        L = len(r.text)
        if first is None and i < pos + L:
            first, s_off = k, i - pos
        if first is not None and j <= pos + L:
            last, e_off = k, j - pos
            break
        pos += L
    runs_ = p.runs
    if first == last:
        runs_[first].text = runs_[first].text[:s_off] + new + runs_[first].text[e_off:]
    else:
        runs_[first].text = runs_[first].text[:s_off] + new
        for k in range(first + 1, last):
            runs_[k].text = ""
        runs_[last].text = runs_[last].text[e_off:]
    runs_[first].font.highlight_color = None
    return True


def all_paragraphs(doc):
    for p in doc.paragraphs:
        yield p
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                yield from c.paragraphs


def replace_everywhere(doc, pattern, new, label):
    for p in all_paragraphs(doc):
        if replace_in_paragraph(p, pattern, new):
            return True
    print(f"  ! not found in the document: {label}")
    return False


def set_cell(cell, text, bold=None):
    """Write text into a table cell, keep its font size, remove the yellow highlight."""
    p = cell.paragraphs[0]
    if not p.runs:
        p.add_run("")
    p.runs[0].text = str(text)
    p.runs[0].font.highlight_color = None
    if bold is not None:
        p.runs[0].font.bold = bold
    for r in p.runs[1:]:
        r.text = ""


def tables_by_caption(doc):
    """Map 'Table N' -> docx Table, using the caption paragraph printed just above each table."""
    found, last_caption = {}, None
    for el in doc.element.body.iterchildren():
        if el.tag == qn("w:p"):
            text = "".join(t.text or "" for t in el.iter(qn("w:t")))
            m = re.match(r"Table (\d+)\.", text)
            if m:
                last_caption = int(m.group(1))
        elif el.tag == qn("w:tbl") and last_caption is not None:
            found[last_caption] = Table(el, doc)
            last_caption = None
    return found


def insert_figure(doc, file):
    path = OUT / file
    for p in doc.paragraphs:
        if p.text.startswith(f"Insert outputs/{file}"):
            if not path.exists():
                print(f"  ! figure file missing: {path}")
                return
            for r in p.runs:
                r.text = ""
            ppr = p._p.pPr
            if ppr is not None and ppr.find(qn("w:pBdr")) is not None:
                ppr.remove(ppr.find(qn("w:pBdr")))          # remove the dashed placeholder frame
            p.runs[0].add_picture(str(path), width=Inches(5.9))
            return
    print(f"  ! placeholder for {file} not found (already filled?)")


def detect_hardware():
    if HARDWARE:
        return HARDWARE
    cpu = platform.processor() or platform.machine()
    try:
        import psutil
        ram = f"{psutil.virtual_memory().total / 2**30:.1f} GB RAM"
        cores = f"{psutil.cpu_count(logical=False) or os.cpu_count()} cores"
    except ImportError:
        ram, cores = "RAM: [fill]", f"{os.cpu_count()} logical cores"
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    except ImportError:
        gpu = "no GPU"
    return f"{cpu} ({cores}), {ram}, {gpu}; Python {platform.python_version()}"


# ---------------------------------------------------------------------------
# 4. Fill the document
# ---------------------------------------------------------------------------
doc = Document(SRC)
T = tables_by_caption(doc)
print(f"Filling {SRC} ...")

# --- Table 1: library versions + hardware line ------------------------------------------
import sklearn, scipy, matplotlib
try:
    import torch
    torch_v = torch.__version__
except ImportError:
    torch_v = params.get("torch_version", "[fill]")
for row in T[1].rows[1:]:
    lib = row.cells[0].text
    if lib.startswith("PyTorch"):
        set_cell(row.cells[1], torch_v)
    elif lib.startswith("scikit-learn"):
        set_cell(row.cells[1], sklearn.__version__)
    elif lib.startswith("pandas"):
        set_cell(row.cells[1], f"{pd.__version__} / {np.__version__} / {scipy.__version__}")
    elif lib.startswith("matplotlib"):
        set_cell(row.cells[1], matplotlib.__version__)
replace_everywhere(doc, r"Hardware: .*?; Python \d+\.\d+(?:\.\d+)?\.", f"Hardware: {detect_hardware()}.", "hardware line")

# --- Table 6: baseline tuning -----------------------------------------------------------
rows6 = T[6].rows[1:]
best_C = lr_tune.loc[lr_tune["val PR-AUC"].idxmax(), "C"]
best_rf = rf_tune["val PR-AUC"].idxmax()
for k, (_, r) in enumerate(lr_tune.iterrows()):
    b = r["C"] == best_C
    set_cell(rows6[k].cells[1], f"C = {r['C']:g}", b)
    set_cell(rows6[k].cells[2], f"{r['val PR-AUC']:.4f}", b)
    set_cell(rows6[k].cells[3], f"{r['train time (s)']:.2f}", b)
for k, (idx, r) in enumerate(rf_tune.iterrows()):
    row = rows6[len(lr_tune) + k]
    b = idx == best_rf
    depth = "None" if pd.isna(r["max_depth"]) or str(r["max_depth"]) == "None" else int(float(r["max_depth"]))
    set_cell(row.cells[1], f"depth {depth}, leaf {int(r['min_samples_leaf'])}", b)
    set_cell(row.cells[2], f"{r['val PR-AUC']:.4f}", b)
    set_cell(row.cells[3], f"{r['train time (s)']:.2f}", b)

# --- Table 7: MLP architecture ------------------------------------------------------------
for row in T[7].rows[1:]:
    if row.cells[0].text == "Input":
        set_cell(row.cells[1], f"{params['n_features']:,}")
    if row.cells[0].text == "Trainable parameters":
        set_cell(row.cells[1], f"{params['mlp_params']:,}")

# --- Table 8: MLP tuning ------------------------------------------------------------------
for row in T[8].rows[1:]:
    lr_, wd_ = float(row.cells[0].text), float(row.cells[1].text)
    r = mlp_tune[(np.isclose(mlp_tune.lr, lr_)) & (np.isclose(mlp_tune.weight_decay, wd_))].iloc[0]
    b = np.isclose(lr_, params["mlp_lr"]) and np.isclose(wd_, params["mlp_wd"])
    set_cell(row.cells[2], f"{r['best val PR-AUC']:.4f}", b)
    set_cell(row.cells[3], f"{int(r['epochs run'])}", b)
    set_cell(row.cells[4], f"{r['train time (s)']:.1f}", b)

# --- Learning-curve sentence (Figure 4) ---------------------------------------------------
be, er = int(params["mlp_best_epoch"]), int(params["mlp_epochs_run"])
vl_ep = int(hist.epoch[hist.val_loss.idxmin()])
txt = (f"training loss falls from {hist.train_loss.iloc[0]:.3f} to {hist.train_loss.iloc[-1]:.3f}, "
       f"validation loss is lowest at epoch {vl_ep} ({hist.val_loss.min():.3f}), validation PR-AUC peaks at "
       f"{hist.val_pr_auc.max():.4f} in epoch {be}, early stopping ended training after epoch {er}, "
       f"and the weights from epoch {be} were restored")
replace_everywhere(doc, r"\[describe, e\.g\. validation loss[^\]]*\]", txt, "learning-curve sentence")

# --- Table 9 + threshold sentence ---------------------------------------------------------
d, s_ = thr_tab.iloc[0], thr_tab.iloc[1]
t_star = float(params["mlp_t_star_seed42"])
for row, r, label in [(T[9].rows[1], d, None), (T[9].rows[2], s_, f"{t_star:.3f} (selected)")]:
    if label:
        set_cell(row.cells[0], label)
    for c, col in zip(row.cells[1:], ["Precision", "Recall", "Macro F1", "FPR"]):
        set_cell(c, f"{r[col]:.4f}")
limit = ("so the operating point now meets the 1 % false-alarm limit" if s_["FPR"] <= 0.01 else
         "but no threshold met the 1 % limit, so the best-F1 threshold was used")
txt = (f"Moving from the default 0.5 to the selected t* = {t_star:.3f} changes the validation FPR from "
       f"{pct(d['FPR'])} to {pct(s_['FPR'])} and recall from {pct(d['Recall'])} to {pct(s_['Recall'])}, {limit}.")
replace_everywhere(doc, r"\[One sentence, e\.g\.[^\]]*\]", txt, "threshold sentence")

# --- Table 10: multi-seed Test results ----------------------------------------------------
fmt = {"PR-AUC": 4, "Precision": 4, "Recall": 4, "Macro F1": 4, "Weighted F1": 4, "FPR at t*": 4,
       "Train time (s)": 2, "Inference (ms / 1,000 e-mails)": 2}
col = {"FPR at t*": "FPR", "Inference (ms / 1,000 e-mails)": "Inference (ms/1k)"}
for row in T[10].rows[1:]:
    metric = row.cells[0].text
    if metric in fmt:
        for c, model in zip(row.cells[1:], MODELS):
            set_cell(c, ms(model, col.get(metric, metric), fmt[metric]))
    elif metric == "Trainable parameters":
        set_cell(row.cells[3], f"{params['mlp_params']:,}")

ap_m, sd_m, ap_lr = M.loc["MLP", "PR-AUC"], S.loc["MLP", "PR-AUC"], M.loc["LogReg", "PR-AUC"]
diff = ap_m - ap_lr
if abs(diff) <= max(2 * sd_m, 0.0005):
    verdict = f"on par with Logistic Regression (difference {diff:+.4f}, within the seed spread)"
elif diff > 0:
    verdict = f"slightly above Logistic Regression ({diff:+.4f})"
else:
    verdict = f"below Logistic Regression ({diff:+.4f})"
tt = {m: M.loc[m, "Train time (s)"] for m in MODELS}
inf = {m: M.loc[m, "Inference (ms/1k)"] for m in MODELS}
txt = (f"The MLP reaches a PR-AUC of {ms('MLP', 'PR-AUC')} and recall of {pct(M.loc['MLP', 'Recall'], 1)} at "
       f"{pct(M.loc['MLP', 'FPR'])} FPR, which is {verdict}. With {params['mlp_params'] / 1e6:.1f} M parameters it needs "
       f"{tt['MLP']:.0f} s to train, about {tt['MLP'] / tt['LogReg']:.1f} times as long as Logistic Regression and "
       f"{tt['MLP'] / tt['RandomForest']:.1f} times as long as the Random Forest, and it scores 1,000 e-mails in "
       f"{inf['MLP']:.1f} ms.")
replace_everywhere(doc, r"\[MLP: compare its PR-AUC[^\]]*\]", txt, "MLP comparison sentence")

# timing sentences that quote the baselines (re-written with YOUR timings)
replace_everywhere(doc, r"Logistic Regression trains in about .*?\d+ times slower at inference\.",
                   f"Logistic Regression trains in about {tt['LogReg']:.1f} s and scores 1,000 e-mails in "
                   f"{inf['LogReg']:.2f} ms, while the Random Forest needs about {tt['RandomForest']:.0f} s to train and "
                   f"{inf['RandomForest']:.0f} ms per 1,000 e-mails, roughly {inf['RandomForest'] / inf['LogReg']:.0f} "
                   f"times slower at inference.", "timing sentence in 4.2.3")
replace_everywhere(doc, r"The forest is also about \d+ times slower to train and \d+ times slower at inference\.",
                   f"The forest is also about {tt['RandomForest'] / tt['LogReg']:.0f} times slower to train and "
                   f"{inf['RandomForest'] / inf['LogReg']:.0f} times slower at inference.", "timing sentence in 4.4.1")
replace_everywhere(doc, r"while training in \d+ s and scoring 1,000 e-mails in under 1 ms",
                   f"while training in {tt['LogReg']:.1f} s and scoring 1,000 e-mails in {inf['LogReg']:.2f} ms",
                   "timing in the conclusion")

# --- Table 11: regime shift + sentence ----------------------------------------------------
for row, model in zip(T[11].rows[1:], MODELS):
    set_cell(row.cells[1], f"{M.loc[model, 'PR-AUC']:.4f} → {SH.loc[model, 'PR-AUC']:.4f}")
    set_cell(row.cells[2], f"{M.loc[model, 'Recall']:.4f} → {SH.loc[model, 'Recall']:.4f}")
    set_cell(row.cells[3], f"{M.loc[model, 'Macro F1']:.4f} → {SH.loc[model, 'Macro F1']:.4f}")
    set_cell(row.cells[4], f"{pct(M.loc[model, 'FPR'])} → {pct(SH.loc[model, 'FPR'])}")
dF1 = {m: SH.loc[m, "Macro F1"] - M.loc[m, "Macro F1"] for m in MODELS}
names = {"LogReg": "Logistic Regression", "RandomForest": "Random Forest", "MLP": "MLP"}
order = sorted(MODELS, key=lambda m: dF1[m], reverse=True)
txt = (f"For the MLP, PR-AUC changes by {SH.loc['MLP', 'PR-AUC'] - M.loc['MLP', 'PR-AUC']:+.4f} and FPR goes from "
       f"{pct(M.loc['MLP', 'FPR'])} to {pct(SH.loc['MLP', 'FPR'])}. Ranked by the change in macro F1, the models degrade "
       f"from most to least gracefully in this order: " +
       ", ".join(f"{names[m]} ({dF1[m]:+.4f})" for m in order) + ".")
replace_everywhere(doc, r"\[MLP: state whether its PR-AUC and FPR[^\]]*\]", txt, "MLP shift sentence")

# --- Error analysis counts, cases, Table 12 -----------------------------------------------
c = summary["counts"]
replace_everywhere(doc, r"\[FN\]", str(c["mlp_fn"]), "[FN]")
replace_everywhere(doc, r"\[FP\]", str(c["mlp_fp"]), "[FP]")
replace_everywhere(doc, r"\[n\]", str(c["mlp_rf_disagree"]), "[n]")
for key in ["tiumrfshyw", "all eta s link"]:          # the e-mails used in Case 1 and Case 2
    hit = preds[preds.text.str.contains(key, regex=False)]
    val = f"p_MLP = {hit.p_MLP.iloc[0]:.2f}" if len(hit) else "p_MLP: e-mail not in this Test split"
    replace_everywhere(doc, r"\[p_MLP = …\]", val, f"p_MLP for '{key}'")
c3 = cases[cases.case.str.startswith("3.")]
if len(c3):
    r = c3.iloc[0]
    t_mlp = summary["thresholds_seed42"]["MLP"]
    mlp_right = (r.p_MLP >= t_mlp) == (r.true == "spam")
    txt = (f"For example, the {r.true} e-mail “{str(r.snippet)[:110]}…” got p_MLP = {r.p_MLP:.2f} and "
           f"p_RF = {r.p_RF:.2f}; the {'MLP' if mlp_right else 'Random Forest'} was right.")
else:
    txt = "In our run the MLP and the Random Forest made the same decision on every Test e-mail."
replace_everywhere(doc, r"\[Paste one e-mail from table8[^\]]*\]", txt, "Case 3 example")

for row, (_, r) in zip(T[12].rows[1:], by_len.iterrows()):
    set_cell(row.cells[1], f"{int(r['n']):,}")
    set_cell(row.cells[2], f"{r['LR error %']:.2f}")
    set_cell(row.cells[3], f"{r['RF error %']:.2f}")
    set_cell(row.cells[4], f"{r['MLP error %']:.2f}")

# --- Conclusion + AI disclosure -----------------------------------------------------------
judgement = (f"which is slightly better than Logistic Regression, although it trains about "
             f"{tt['MLP'] / tt['LogReg']:.0f} times longer" if diff > max(2 * sd_m, 0.0005) else
             "which does not beat Logistic Regression, so the far cheaper linear model is the better choice for this data")
replace_everywhere(doc, r"\[x ± y\] \[one sentence on whether[^\]]*\]", f"{ms('MLP', 'PR-AUC')}, {judgement}",
                   "conclusion sentence")
replace_everywhere(doc, r"\[state honestly which tool[^\]]*\]", AI_DISCLOSURE, "AI disclosure")

# --- Figures 4-9 ----------------------------------------------------------------------------
for f in ["figure4_learning_curves.png", "figure5_threshold_sweep.png", "figure6_pr_curves.png",
          "figure7_shift_change.png", "figure8_confusion_matrices.png", "figure9_error_geometry.png"]:
    insert_figure(doc, f)

# ---------------------------------------------------------------------------
# 5. Check: prose numbers for the baselines must match this run
# ---------------------------------------------------------------------------
report_values = {("LogReg", "PR-AUC"): 0.9994, ("RandomForest", "PR-AUC"): 0.9958,
                 ("LogReg", "Recall"): 0.9814, ("RandomForest", "Recall"): 0.8973}
for (m, k), v in report_values.items():
    if abs(M.loc[m, k] - v) > 0.001:
        print(f"  ! {m} {k} is {M.loc[m, k]:.4f} in your run but {v} in the report text "
              f"(sections 4.2, 4.4.1, 4.4.2, 5): update those sentences by hand.")

doc.save(DST)
print(f"\nSaved {DST}")
remaining = [p.text for p in all_paragraphs(doc) if "[fill]" in p.text]
for p in all_paragraphs(doc):
    for r in p.runs:
        if r.font.highlight_color is not None and r.text.strip():
            remaining.append(r.text)
print("Still highlighted / to check:" if remaining else "All yellow fields are filled.")
for t in dict.fromkeys(remaining):
    print("  -", t[:120])
