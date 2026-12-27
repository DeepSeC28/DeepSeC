"""Usage: python predict.py input.csv output.csv
Input has a column 'url' or 'events'; output is the same rows plus score (0-1) and alert (0/1)."""

import sys, os, json, re, numpy as np, pandas as pd
from nets import CharCNN, LSTMNet, predict, sig

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    """load saved weights, vocabulary, maximum length and validation threshold"""
    d = next(
        p
        for p in (os.path.join(HERE, "models"), os.path.join(HERE, "..", "models"))
        if os.path.isdir(p)
    )
    c = json.load(open(f"{d}/{name}.json"))
    m = (CharCNN if name == "cnn" else LSTMNet)(len(c["voc"]) + 2)
    w = np.load(f"{d}/{name}.npz")
    m.P = {k: w[k] for k in w.files}
    return m, c


def score(name, seqs):
    m, c = load(name)
    X = np.zeros((len(seqs), c["L"]), np.int32)
    for i, q in enumerate(seqs):
        v = [c["voc"].get(t, 1) for t in q[: c["L"]]]
        X[i, : len(v)] = v  # 0 = padding, 1 = unknown
    return sig(predict(m, X)).astype(float), c["thr"]


if __name__ == "__main__":
    d = pd.read_csv(sys.argv[1])  # URLs are only read as text, never opened
    if "url" in d:
        s, t = score("cnn", d.url.fillna("").astype(str).tolist())
    elif "events" in d:
        s, t = score("rnn", [re.findall(r"E\d+", str(x)) for x in d.events])
    else:
        sys.exit("need a column 'url' or 'events'")
    d["score"] = s.round(4)
    d["alert"] = (s >= t).astype(int)
    d.to_csv(sys.argv[2], index=False)
    print(d.head(10).to_string())
