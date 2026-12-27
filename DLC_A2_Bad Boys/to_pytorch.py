"""Loads the trained NumPy weights into the same models in PyTorch and saves .pt checkpoints.
NOTE: written without access to PyTorch, so run it once and check that the last lines say OK."""
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from predict import score

class CharCNN(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size=5)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        h = torch.relu(self.conv(self.emb(x).transpose(1, 2)))
        return self.fc(self.drop(h.max(dim=2).values)).squeeze(1)  # global max pooling

class LogLSTM(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, 16, padding_idx=0)
        self.lstm = nn.LSTM(16, 64, batch_first=True)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        lengths = (x > 0).sum(1).cpu()
        packed = pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.fc(h[-1]).squeeze(1)  # last hidden state

def convert(name, model, mapping):
    w = np.load(f"models/{name}.npz")
    model.load_state_dict({k: torch.tensor(f(w)) for k, f in mapping.items()})
    torch.save(model.state_dict(), f"models/{name}.pt")
    return model.eval()

def check(name, model, seqs):
    c = json.load(open(f"models/{name}.json"))
    x = torch.zeros(len(seqs), c["L"], dtype=torch.long)
    for i, q in enumerate(seqs):
        ids = [c["voc"].get(t, 1) for t in q[: c["L"]]]
        x[i, : len(ids)] = torch.tensor(ids)
    with torch.no_grad():
        p = torch.sigmoid(model(x)).numpy()
    print(name, "OK" if np.allclose(p, score(name, seqs)[0], atol=1e-3) else "MISMATCH")

fc = {"fc.weight": lambda w: w["lw"][None, :], "fc.bias": lambda w: w["lb"]}
emb = {"emb.weight": lambda w: w["emb"]}
cnn = convert("cnn", CharCNN(np.load("models/cnn.npz")["emb"].shape[0]), {
    **emb, **fc,
    "conv.weight": lambda w: w["cw"].reshape(5, 32, 128).transpose(2, 1, 0).copy(),
    "conv.bias": lambda w: w["cb"]})
rnn = convert("rnn", LogLSTM(np.load("models/rnn.npz")["emb"].shape[0]), {
    **emb, **fc,
    "lstm.weight_ih_l0": lambda w: w["wi"].T.copy(), "lstm.weight_hh_l0": lambda w: w["wh"].T.copy(),
    "lstm.bias_ih_l0": lambda w: w["bi"], "lstm.bias_hh_l0": lambda w: w["bh"]})
check("cnn", cnn, pd.read_csv("results/redteam_urls.csv").url.tolist())
check("rnn", rnn, [e.split() for e in pd.read_csv("results/blocks20.csv").events])
