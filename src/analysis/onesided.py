"""One-sided (direction-gated) fidelity, training-free, on A-FINE's own terms.

rel(t|r) = (q_t - q_r) * (1 - pi + beta*pi) - pi * gamma * d(r,t)
pi = sigmoid(kappa * (q_r - q_t))  = P(test worse than reference),  q = -N
beta=0: replace NR by fidelity for worse tests (router); beta=1: NR + gated fidelity penalty.
(kappa, gamma, beta) tuned on validation contents only (A-FINE never trained on them).
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from riqa import protocol as P  # noqa: E402
from terms import Terms  # noqa: E402

run = sys.argv[1]
T = Terms(run)
TR = ["KADID10K", "TID2013", "PIPAL"]
val = T.pairs(TR, "validation").reset_index(drop=True)
test = pd.read_parquet(os.path.join(run, "results", "preds_kref.parquet"))[["dataset", "content", "ref", "test"]]
tv, tt = T.afine_terms(val), T.afine_terms(test)


def onesided(tm, kappa, gamma, beta):
    qr, qt = -tm["ns_r"], -tm["ns_t"]
    pi = 1 / (1 + np.exp(-kappa * (qr - qt)))
    return (qt - qr) * (1 - pi + beta * pi) - pi * gamma * tm["d"]


def score(summ):
    s = summ.set_index("dataset")
    return float(((s["std_acc"] + s["swap_acc"]) / 2).mean())


grid = list(itertools.product([2, 4, 8, 16], [0.25, 0.5, 1, 2], [0.0, 0.25, 0.5, 0.75, 1.0]))
res = []
for kappa, gamma, beta in grid:
    sm, _ = P.evaluate(val.assign(m=onesided(tv, kappa, gamma, beta)), T.table, ["m"])
    res.append((score(sm), kappa, gamma, beta))
res.sort(reverse=True)
for r in res[:8]:
    print("val %.4f kappa=%s gamma=%s beta=%s" % r)
base = score(P.evaluate(val.assign(AFINE=-tv["D"]), T.table, ["AFINE"])[0])
print("A-FINE val %.4f" % base)
_, kappa, gamma, beta = res[0]
td = test.assign(AFINE=-tt["D"], N_only=-tt["ns_t"], ONESIDED=onesided(tt, kappa, gamma, beta),
                 ROUTER=onesided(tt, 32, 4, 0.0))
summ, _ = P.evaluate(td, T.table, ["AFINE", "N_only", "ROUTER", "ONESIDED"])
cols = ["dataset", "method", "std_srcc", "std_acc", "swap_srcc", "swap_acc", "swap_srcc_low",
        "acc_both_better", "acc_both_worse", "acc_straddle", "acc_vs_ref"]
pd.set_option("display.width", 250)
print(summ[cols].round(3).sort_values(["dataset", "method"]).to_string())
m = summ.groupby("method")[["std_srcc", "std_acc", "swap_srcc", "swap_acc"]].mean().round(4)
print(m)
