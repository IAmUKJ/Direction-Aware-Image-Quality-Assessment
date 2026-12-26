"""Can a content-cancelling pairwise comparator tell 'test better than reference?' better than NR?

Antisymmetric model: logit(t > r) = g(h_t - h_r, h_t + h_r, s) - g(h_r - h_t, h_t + h_r, s)
with h = PCA of A-FINE's naturalness descriptor and s = symmetric similarity stats (A, B).
Trained on training contents, evaluated on test contents (all distorted ref/test pairs).
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(__file__))
from terms import Terms  # noqa: E402

torch.set_num_threads(2)
run = sys.argv[1]
T = Terms(run)
tab = T.table
rng = np.random.default_rng(0)


def sample_pairs(datasets, split, n_per_content):
    rows = []
    for ds in datasets:
        sub = tab[(tab.dataset == ds) & (tab.split == split) & tab.q.notna()]
        for c, g in sub.groupby("content"):
            idx = g.index.values
            a = rng.choice(idx, n_per_content)
            b = rng.choice(idx, n_per_content)
            m = (a != b) & (T.q[a] != T.q[b])
            rows.append(pd.DataFrame(dict(dataset=ds, content=c, ref=a[m], test=b[m])))
    return pd.concat(rows, ignore_index=True)


TR = ["KADID10K", "TID2013", "PIPAL"]
ALL = ["KADID10K", "TID2013", "PIPAL", "CSIQ", "LIVE", "SRIQA"]
TRAIN_SPLIT = os.environ.get("TRAIN_SPLIT", "train")
tr = sample_pairs(TR, TRAIN_SPLIT, 3000)
te = sample_pairs(ALL, "test", 4000)
print("train pairs", len(tr), "test pairs", len(te))

# PCA on training images' descriptors
tr_rows = tab[(tab.split == TRAIN_SPLIT) & tab.dataset.isin(TR)].index.values
X = T.desc[tr_rows]
mu, sd = X.mean(0), X.std(0) + 1e-6
U, S, Vt = np.linalg.svd((X[rng.choice(len(X), min(len(X), 8000), replace=False)] - mu) / sd, full_matrices=False)
NPC = int(os.environ.get("NPC", 64))
W = Vt[:NPC].T.astype(np.float32)


def feats(pk):
    h = ((T.desc - mu) / sd) @ W
    A, B = T.stage_stats(pk)
    s = np.concatenate([A / np.array(T.p["mass_a"], np.float32), B / np.array(T.p["mass_b"], np.float32)], 1)
    r, t = pk.ref.values, pk.test.values
    y = (T.q[t] > T.q[r]).astype(np.float32)
    return (torch.tensor(h[t]), torch.tensor(h[r]), torch.tensor(s, dtype=torch.float32),
            torch.tensor(-T.ns[t] + T.ns[r], dtype=torch.float32), torch.tensor(y))


class Comp(nn.Module):
    def __init__(self, dh=256, ds=26, hid=int(os.environ.get("HID", 64))):
        super().__init__()
        self.g = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * dh + ds + 1, hid), nn.GELU(), nn.Dropout(0.2),
                               nn.Linear(hid, 1))
        self.k = nn.Parameter(torch.tensor(4.0))

    def forward(self, ht, hr, s, dq):
        a = self.g(torch.cat([ht - hr, ht + hr, s, dq[:, None]], 1))
        b = self.g(torch.cat([hr - ht, ht + hr, s, -dq[:, None]], 1))
        return (a - b).squeeze(1) + self.k * dq  # NR difference as a prior, plus learned correction


ftr, fte = feats(tr), feats(te)
m = Comp(dh=NPC)
opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=float(os.environ.get("WD", 1e-2)))
bce = nn.BCEWithLogitsLoss()
n = len(ftr[0])
for ep in range(6):
    perm = torch.randperm(n)
    for s in range(0, n, 1024):
        i = perm[s:s + 1024]
        loss = bce(m(*[x[i] for x in ftr[:4]]), ftr[4][i])
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        acc_tr = ((m(*ftr[:4]) > 0).float() == ftr[4]).float().mean().item()
        acc_te = ((m(*fte[:4]) > 0).float() == fte[4]).float().mean().item()
    m.train()
    print(f"epoch {ep} loss {loss.item():.4f} train acc {acc_tr:.4f} test acc {acc_te:.4f}", flush=True)

m.eval()
with torch.no_grad():
    pred = (m(*fte[:4]) > 0).numpy()
nr = (fte[3] > 0).numpy()
y = fte[4].numpy().astype(bool)
te["comp_ok"] = pred == y
te["nr_ok"] = nr == y
print(te.groupby("dataset")[["nr_ok", "comp_ok"]].mean().round(4))
print("overall", te[["nr_ok", "comp_ok"]].mean().round(4).to_dict())
