"""Training-free direction-aware routing on A-FINE's own terms.

rel(t|r) = -pi * gamma * d(r,t) + (1 - pi) * (q(t) - q(r)),   q = -Ns,  pi = sigmoid(kappa*(q(r)-q(t)))
pi = P(test worse than reference). Tune (kappa, gamma) on validation contents; report test.
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from riqa import protocol as P  # noqa: E402
from terms import Terms  # noqa: E402

run = sys.argv[1]
T = Terms(run)
TR = ["KADID10K", "TID2013", "PIPAL"]
val = T.pairs(TR, "validation").reset_index(drop=True)
test = pd.read_parquet(os.path.join(run, "results", "preds_kref.parquet"))[["dataset", "content", "ref", "test"]]
tv, tt = T.afine_terms(val), T.afine_terms(test)


def router(tm, kappa, gamma):
    qr, qt = -tm["ns_r"], -tm["ns_t"]
    pi = 1 / (1 + np.exp(-kappa * (qr - qt)))
    return -pi * gamma * tm["d"] + (1 - pi) * (qt - qr)


def score(summ):
    s = summ.set_index("dataset")
    return float((s["std_acc"] + s["swap_acc"]).mean())


best = None
for kappa, gamma in itertools.product([1, 2, 4, 8, 16, 32], [0.25, 0.5, 1, 2, 4]):
    v = val.assign(m=router(tv, kappa, gamma))
    sm, _ = P.evaluate(v, T.table, ["m"])
    sc = score(sm)
    if best is None or sc > best[0]:
        best = (sc, kappa, gamma)
    print(f"kappa={kappa:>3} gamma={gamma:<4} val(std_acc+swap_acc)/2={sc / 2:.4f}", flush=True)
v = val.assign(AFINE=-tv["D"])
print("A-FINE on val:", score(P.evaluate(v, T.table, ["AFINE"])[0]) / 2)
_, kappa, gamma = best
print("BEST", best)
tt_df = test.assign(AFINE=-tt["D"], F_only=-tt["Fs"], N_only=-tt["ns_t"], ROUTER=router(tt, kappa, gamma))
summ, _ = P.evaluate(tt_df, T.table, ["AFINE", "F_only", "N_only", "ROUTER"])
cols = ["dataset", "method", "std_srcc", "std_plcc", "std_acc", "swap_srcc", "swap_acc", "swap_srcc_low",
        "acc_both_better", "acc_both_worse", "acc_straddle", "acc_vs_ref"]
pd.set_option("display.width", 250)
print(summ[cols].round(3).to_string())
