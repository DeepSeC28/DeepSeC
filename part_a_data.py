import re, hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedGroupKFold

from common import (DATA_DIR, MAIN_SUBSETS, SHIFT_SUBSETS, OUT, set_seed, save_table,
                    save_data, update_params)

set_seed(42)

# %% [markdown]
# ### A.1 Loading the corpus
# Each file name looks like `0001.1999-12-10.farmer.ham.txt`: index, date, mailbox owner, label.
# We keep date, owner and mailbox only for auditing and splitting. They are never given to a model.

# %%
FNAME_RE = re.compile(r"^\d+\.(\d{4}-\d{2}-\d{2})\.([^.]+)\.(ham|spam)\.txt$")


def load_subsets(subsets):
    """Read every e-mail in the given Enron-Spam subsets into one DataFrame."""
    rows = []
    for subset in subsets:
        for label_name in ("ham", "spam"):
            for path in sorted((DATA_DIR / subset / label_name).glob("*.txt")):
                raw = path.read_text(encoding="latin-1", errors="replace")
                lines = raw.splitlines()
                # The first line is "Subject: ..." and everything after it is the body
                subject = lines[0][len("Subject:"):].strip() if lines and lines[0].startswith("Subject:") else ""
                body = "\n".join(lines[1:]) if subject or (lines and lines[0].startswith("Subject:")) else raw
                m = FNAME_RE.match(path.name)
                rows.append({
                    "file": path.name,
                    "mailbox": subset,
                    "owner": m.group(2) if m else None,
                    "date": pd.to_datetime(m.group(1), errors="coerce") if m else pd.NaT,
                    "subject": subject,
                    "body": body,
                    "label": 1 if label_name == "spam" else 0,   # 1 = spam (positive class)
                })
    return pd.DataFrame(rows)


df_raw = load_subsets(MAIN_SUBSETS)
df_shift_raw = load_subsets(SHIFT_SUBSETS)
print("Main corpus shape:", df_raw.shape, "| Shift slice shape:", df_shift_raw.shape)

# %% [markdown]
# ### A.2 Exploratory audit: class counts, missing values, ±Inf, constant columns, duplicates
# Text has no NaN in the usual sense, so we audit empty fields, unparsable dates and the
# numeric features we derive from text (ratios become NaN or ±Inf when a field is empty).

# %%
URL_RE = re.compile(r"(https?://\S+|www\.\S+|\bhttp\b)")
EMAIL_RE = re.compile(r"\S+@\S+")
HTML_RE = re.compile(r"<[^>]+>|&nbsp;|\bhtml\b|\bfont\b")


def numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hand-crafted structural features. Ratios are computed with plain division on
    purpose, so empty texts produce NaN/±Inf which we then audit and impute."""
    body, subj = df["body"].fillna(""), df["subject"].fillna("")
    n_chars = body.str.len().astype(float)
    n_words = body.str.split().str.len().astype(float)
    letters = body.str.count(r"[A-Za-z]").astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        feats = pd.DataFrame({
            "n_chars": n_chars,
            "n_words": n_words,
            "n_lines": body.str.count("\n").astype(float) + 1,
            "n_urls": body.str.count(URL_RE).astype(float),
            "n_emails": body.str.count(EMAIL_RE).astype(float),
            "n_html": body.str.count(HTML_RE).astype(float),
            "n_exclaim": body.str.count("!").astype(float),
            "n_dollar": body.str.count(r"\$").astype(float),
            "digit_ratio": body.str.count(r"\d").astype(float) / n_chars,         # NaN if empty
            "upper_ratio": body.str.count(r"[A-Z]").astype(float) / letters,      # NaN/Inf if no letters
            "avg_word_len": letters / n_words,                                     # NaN/Inf if no words
            "url_per_word": body.str.count(URL_RE).astype(float) / n_words,        # Inf if 0 words but URL present
            "subj_len": subj.str.len().astype(float),
            "subj_exclaim": subj.str.count("!").astype(float),
        })
    return feats


num_raw = numeric_features(df_raw)

# Duplicate detection on normalised content (whitespace collapsed, lower-cased)
def content_hash(subject, body):
    norm = re.sub(r"\s+", " ", f"{subject} || {body}".lower()).strip()
    return hashlib.md5(norm.encode("utf-8")).hexdigest()

df_raw["hash"] = [content_hash(s, b) for s, b in zip(df_raw["subject"], df_raw["body"])]
dup_mask = df_raw.duplicated("hash", keep="first")
# Same content but different labels = label conflict (must be removed entirely)
conflict_hashes = df_raw.groupby("hash")["label"].nunique()
conflict_hashes = set(conflict_hashes[conflict_hashes > 1].index)

variances = num_raw.replace([np.inf, -np.inf], np.nan).var()
near_const = [c for c in num_raw.columns
              if num_raw[c].value_counts(normalize=True, dropna=False).iloc[0] > 0.99]

audit = pd.DataFrame({
    "value": [
        f"{df_raw.shape[0]} rows x {df_raw.shape[1]} columns",
        int((df_raw.label == 0).sum()), int((df_raw.label == 1).sum()),
        round((df_raw.label == 0).sum() / max((df_raw.label == 1).sum(), 1), 2),
        int((df_raw.subject.str.strip() == "").sum()), int((df_raw.body.str.strip() == "").sum()),
        int(df_raw.date.isna().sum()),
        int(num_raw.isna().sum().sum()), int(np.isposinf(num_raw.values).sum()),
        int(np.isneginf(num_raw.values).sum()),
        ", ".join(variances[variances == 0].index) or "none",
        ", ".join(near_const) or "none",
        int(dup_mask.sum()), len(conflict_hashes),
    ]},
    index=["Shape", "Ham (0)", "Spam (1)", "Ham:Spam ratio", "Empty subject", "Empty body",
           "Unparsable date", "NaN in numeric features", "+Inf in numeric features",
           "-Inf in numeric features", "Zero-variance features", "Near-constant (>99% one value)",
           "Exact duplicate e-mails", "Duplicates with conflicting labels"])
save_table(audit, "table1_dataset_audit")

# Per-mailbox class counts (the imbalance changes a lot between mailboxes)
per_box = pd.crosstab(df_raw.mailbox, df_raw.label.map({0: "ham", 1: "spam"}))
per_box["spam_share_%"] = (100 * per_box["spam"] / per_box.sum(axis=1)).round(1)
save_table(per_box, "table1b_class_counts_per_mailbox")

# Figure 1: class counts per mailbox
ax = per_box[["ham", "spam"]].plot(kind="bar", figsize=(6.5, 3.2), color=["#4C72B0", "#DD8452"])
ax.set_xlabel("Mailbox subset"); ax.set_ylabel("Number of e-mails")
ax.set_ylim(0, per_box[["ham", "spam"]].values.max() * 1.25)
ax.legend(title=None, ncol=2, loc="upper center")
ax.set_title("Class counts per mailbox (enron1–enron5)")
plt.xticks(rotation=0); plt.tight_layout(); plt.savefig(OUT / "figure1_class_counts.png"); plt.show()

# Figure 2: body length by class (log scale) — spam and ham differ in length
fig, ax = plt.subplots(figsize=(6.5, 3.2))
for lab, name, col in [(0, "ham", "#4C72B0"), (1, "spam", "#DD8452")]:
    ax.hist(np.log10(num_raw.loc[df_raw.label == lab, "n_chars"] + 1), bins=60, alpha=0.6,
            label=name, color=col)
ax.set_xlabel("log10(body length in characters + 1)"); ax.set_ylabel("Count"); ax.legend()
ax.set_title("Body length distribution by class")
plt.tight_layout(); plt.savefig(OUT / "figure2_length_distribution.png"); plt.show()

# %% [markdown]
# ### A.3 Cleaning and leakage audit
# Two kinds of leakage are typical for Enron-Spam:
# 1. **Identifier leakage.** File name, mailbox owner, mailbox id and date identify the source.
#    In Enron-Spam, ham comes from Enron employees (1999–2002) and spam from spam traps
#    (2003–2005), so the date alone almost separates the classes. All of these are dropped.
# 2. **Token leakage inside the text.** Words like `enron`, `ect`, `hou`, employee names and
#    year numbers appear almost only in ham because of *where* the ham was collected, not
#    because the message is legitimate. A model that learns them will fail on any other
#    organisation. We remove them and verify the result with a token purity check on Train only.

# %%
# Identity / organisation tokens tied to the data source (not to spam behaviour)
LEAK_TOKENS = {
    "enron", "ect", "hou", "corp", "na", "enronxgate", "kaminski", "vince", "farmer", "daren",
    "kitchen", "louise", "williams", "beck", "sally", "lokay", "michelle", "shirley", "crenshaw",
    "stinson", "gibner", "vkaminski", "dfarmer", "aol", "houston", "ees", "ena", "lavorato",
    # found by the token purity check on Train (employee IDs/names and Enron-internal systems)
    "vkamins", "zimin", "vasant", "calger", "belden", "enrononline", "sitara", "hpl", "eol",
    "westdesk", "ebs", "teco",
}
LEAK_RE = re.compile(r"\b(" + "|".join(sorted(LEAK_TOKENS)) + r")\b")


def clean_text(subject: str, body: str) -> str:
    """Normalise one e-mail and remove leakage-prone tokens."""
    t = f"{subject} {body}".lower()
    t = URL_RE.sub(" urltoken ", t)          # keep the fact that a URL exists, not the URL itself
    t = EMAIL_RE.sub(" emailtoken ", t)      # e-mail addresses reveal the organisation
    t = re.sub(r"\b(19|20)\d{2}\b", " ", t)  # year numbers encode collection period -> remove
    t = re.sub(r"\d+", " numtoken ", t)      # other numbers -> one placeholder
    t = LEAK_RE.sub(" ", t)                  # organisation and employee names
    t = re.sub(r"[^a-z_ ]+", " ", t)         # drop punctuation
    return re.sub(r"\s+", " ", t).strip()


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Remove label conflicts and duplicates, build the clean text column."""
    df = df.copy()
    df["hash"] = [content_hash(s, b) for s, b in zip(df["subject"], df["body"])]
    df = df[~df["hash"].isin(conflict_hashes)]
    df = df.drop_duplicates("hash", keep="first").reset_index(drop=True)
    df["text"] = [clean_text(s, b) for s, b in zip(df["subject"], df["body"])]
    return df


df = prepare(df_raw)
print("After removing duplicates and label conflicts:", df.shape)

feature_log = pd.DataFrame([
    ("file", "Dropped", "Unique identifier, encodes label in its name"),
    ("mailbox", "Dropped (used for audit only)", "Identifies data source; enron6 used as shift slice"),
    ("owner", "Dropped", "Mailbox owner name = source identifier"),
    ("date", "Dropped (used for audit only)", "Ham 1999-2002 vs spam 2003-2005 -> near-perfect leak"),
    ("hash", "Dropped (used for dedup/grouping)", "Technical key"),
    ("subject + body tokens", "Retained after cleaning", "Main signal; TF-IDF fitted on Train only"),
    ("organisation/employee tokens", "Removed from text", "Source leakage (ham-only by construction)"),
    ("year numbers", "Removed from text", "Collection-period leakage"),
    ("URLs, e-mails, numbers", "Replaced by placeholders", "Keep behaviour, drop identity"),
    ("14 numeric structural features", "Retained (after zero-variance check)",
     "Length, URLs, HTML, punctuation ratios; imputed+scaled on Train only"),
], columns=["Field", "Decision", "Reason"]).set_index("Field")
save_table(feature_log, "table2_feature_decisions")

# %% [markdown]
# ### A.4 Group-aware 70/15/15 split (no row shuffling across threads or campaigns)
# Random row splitting would put replies of one thread, or copies of one spam campaign,
# into both Train and Test. We build **group keys** so that related e-mails always land in
# the same split:
# * e-mails with the same normalised subject (≥ 3 words, `re:`/`fw:` removed) share a group;
# * e-mails with the same first 200 characters of body (spam templates) share a group;
# * the two rules are merged with union-find.
#
# `StratifiedGroupKFold` with 20 folds gives 5% chunks: 14 chunks → Train (70%),
# 3 → Validation (15%), 3 → Test (15%), stratified by label and with zero group overlap.

# %%
class UnionFind:
    """Minimal union-find to merge e-mails that share a subject key or a body template."""
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def build_groups(df: pd.DataFrame) -> np.ndarray:
    uf = UnionFind(len(df))
    first_seen = {}
    for i, (subj, body) in enumerate(zip(df["subject"], df["body"])):
        keys = []
        s = re.sub(r"^((re|fw|fwd)\s*:\s*)+", "", subj.lower().strip())
        s = re.sub(r"[^a-z ]", " ", s); s = re.sub(r"\s+", " ", s).strip()
        if len(s.split()) >= 3:                     # short subjects ("hello", "re :") are too generic
            keys.append("S:" + s)
        b = re.sub(r"\s+", " ", body.lower()).strip()[:200]
        if len(b) >= 50:                            # body template key
            keys.append("B:" + b)
        for k in keys:
            if k in first_seen: uf.union(i, first_seen[k])
            else: first_seen[k] = i
    return np.array([uf.find(i) for i in range(len(df))])


df["group"] = build_groups(df)
print("Number of groups:", df.group.nunique(), "| largest group size:", df.group.value_counts().max())

sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
fold_id = np.empty(len(df), dtype=int)
for f, (_, idx) in enumerate(sgkf.split(df, df["label"], df["group"])):
    fold_id[idx] = f
df["split"] = np.where(fold_id < 14, "train", np.where(fold_id < 17, "val", "test"))

# Proof of zero overlap: group keys and exact content hashes
g = {s: set(df.loc[df.split == s, "group"]) for s in ["train", "val", "test"]}
h = {s: set(df.loc[df.split == s, "hash"]) for s in ["train", "val", "test"]}
overlap = pd.DataFrame({
    "shared groups": [len(g["train"] & g["val"]), len(g["train"] & g["test"]), len(g["val"] & g["test"])],
    "shared content hashes": [len(h["train"] & h["val"]), len(h["train"] & h["test"]), len(h["val"] & h["test"])],
}, index=["Train-Val", "Train-Test", "Val-Test"])
save_table(overlap, "table3a_split_overlap")
assert overlap.values.sum() == 0, "Leakage: some groups appear in more than one split!"

split_dist = pd.crosstab(df.split, df.label.map({0: "ham", 1: "spam"})).loc[["train", "val", "test"]]
split_dist["total"] = split_dist.sum(axis=1)
split_dist["share_of_data_%"] = (100 * split_dist["total"] / len(df)).round(1)
split_dist["spam_%"] = (100 * split_dist["spam"] / split_dist["total"]).round(2)
# Shift check inside the split: how each mailbox is represented per split
mailbox_mix = (pd.crosstab(df.split, df.mailbox, normalize="index") * 100).round(1).loc[["train", "val", "test"]]
save_table(split_dist, "table3b_split_class_distribution")
save_table(mailbox_mix, "table3c_split_mailbox_mix_percent")

fig, ax = plt.subplots(figsize=(6.5, 3.4))
mailbox_mix.plot(kind="barh", stacked=True, ax=ax, colormap="tab10")
ax.set_xlabel("% of split"); ax.set_ylabel(""); ax.set_title("Mailbox composition of Train / Validation / Test")
ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
plt.tight_layout(); plt.savefig(OUT / "figure3_split_composition.png"); plt.show()

# %% [markdown]
# ### A.5 Train-only fitting of vectoriser, imputer and scaler
# TF-IDF vocabulary/IDF, the median imputer and the RobustScaler are fitted **on Train only**
# and then applied unchanged to Validation, Test and the enron6 shift slice.

# %%
train_df = df[df.split == "train"].reset_index(drop=True)
val_df = df[df.split == "val"].reset_index(drop=True)
test_df = df[df.split == "test"].reset_index(drop=True)

# Token purity check on TRAIN: tokens that are almost 100% one class and very frequent are
# printed so we can confirm no source identifiers survived cleaning.
cv = CountVectorizer(min_df=20, binary=True).fit(train_df.text)
Xc = cv.transform(train_df.text)
ham_cnt = np.asarray(Xc[train_df.label.values == 0].sum(0)).ravel()
spam_cnt = np.asarray(Xc[train_df.label.values == 1].sum(0)).ravel()
purity = pd.DataFrame({"token": cv.get_feature_names_out(), "ham_docs": ham_cnt, "spam_docs": spam_cnt})
purity["ham_share"] = purity.ham_docs / (purity.ham_docs + purity.spam_docs)
# Ham in Enron-Spam comes from ONE company, so a word that is frequent in Train ham but never
# appears in Train spam is almost always company-specific (employee names, internal systems,
# trading jargon). Rule (computed on TRAIN only): >= 20 ham documents and 0 spam documents.
ORG_TOKENS = set(purity.loc[(purity.spam_docs == 0) & (purity.ham_docs >= 20), "token"])
print(f"Organisation-specific tokens removed by the Train-only rule: {len(ORG_TOKENS)}")
top_removed = purity[purity.token.isin(ORG_TOKENS)].sort_values("ham_docs", ascending=False).head(25)
save_table(top_removed.set_index("token"), "table_A_org_tokens_removed_top25")

# What is left after the rule: the most class-pure tokens that the models are allowed to use
kept = purity[~purity.token.isin(ORG_TOKENS)]
top_pure = kept[(kept.ham_share > 0.98) | (kept.ham_share < 0.02)].sort_values(
    ["ham_docs", "spam_docs"], ascending=False).head(25).set_index("token")
save_table(top_pure, "table_A_token_purity_check")   # inspect: remaining tokens should be "behavioural"

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.95, max_features=30000,
                        sublinear_tf=True, dtype=np.float32, stop_words=sorted(ORG_TOKENS))
imputer = SimpleImputer(strategy="median")
scaler = RobustScaler()


def numeric_block(frame, fit=False):
    """Numeric features: ±Inf -> NaN -> median impute -> robust scale (fit only on Train)."""
    X = numeric_features(frame).replace([np.inf, -np.inf], np.nan)
    X = X.drop(columns=[c for c in DROP_NUMERIC if c in X.columns])
    if fit:
        return scaler.fit_transform(imputer.fit_transform(X))
    return scaler.transform(imputer.transform(X))


# Zero-variance / near-constant numeric columns are decided on TRAIN only
_tr_num = numeric_features(train_df).replace([np.inf, -np.inf], np.nan)
DROP_NUMERIC = [c for c in _tr_num.columns
                if _tr_num[c].nunique(dropna=True) <= 1
                or _tr_num[c].value_counts(normalize=True).iloc[0] > 0.99]
print("Numeric columns dropped as (near-)constant on Train:", DROP_NUMERIC or "none")
NUMERIC_NAMES = [c for c in _tr_num.columns if c not in DROP_NUMERIC]


def build_matrix(frame, fit=False):
    """Sparse feature matrix = [TF-IDF | scaled numeric features]."""
    T = tfidf.fit_transform(frame.text) if fit else tfidf.transform(frame.text)
    N = numeric_block(frame, fit=fit).astype(np.float32)
    return sp.hstack([T, sp.csr_matrix(N)], format="csr")


X_train = build_matrix(train_df, fit=True)     # the only place where .fit happens
X_val, X_test = build_matrix(val_df), build_matrix(test_df)
y_train, y_val, y_test = train_df.label.values, val_df.label.values, test_df.label.values

shift_df = prepare(df_shift_raw)
# remove any shift e-mail that also exists in the main corpus (keeps the shift slice truly unseen)
shift_df = shift_df[~shift_df["hash"].isin(set(df["hash"]))].reset_index(drop=True)
X_shift, y_shift = build_matrix(shift_df), shift_df.label.values
FEATURE_NAMES = list(tfidf.get_feature_names_out()) + NUMERIC_NAMES
print("Feature matrix:", X_train.shape, "| val", X_val.shape, "| test", X_test.shape, "| shift", X_shift.shape)


# %% [markdown]
# ### A.6 Save everything for Parts B, C and D

# %%
save_data(X={"train": X_train, "val": X_val, "test": X_test, "shift": X_shift},
          y={"train": y_train, "val": y_val, "test": y_test, "shift": y_shift},
          frames={"train": train_df, "val": val_df, "test": test_df, "shift": shift_df},
          feature_names=FEATURE_NAMES)
update_params(n_features=int(X_train.shape[1]), dropped_numeric=DROP_NUMERIC,
              n_org_tokens_removed=len(ORG_TOKENS),
              n_train=int(len(y_train)), n_train_ham=int((y_train == 0).sum()),
              n_train_spam=int((y_train == 1).sum()))
print("Part A done. Artifacts saved to ./artifacts, figures/tables to ./outputs")
