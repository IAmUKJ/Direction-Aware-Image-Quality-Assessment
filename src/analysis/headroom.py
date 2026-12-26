"""Diagnostics on cached A-FINE terms: F-only, N-only, A-FINE, and an oracle router.

Usage: python src/analysis/headroom.py runs/run2
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from riqa import protocol as P  # noqa: E402

run = sys.argv[1]
res, cache = os.path.join(run, "results"), os.path.join(run, "cache")
table = pd.read_csv(os.path.join(res, "table.csv"), index_col=0)
p = json.load(open(os.path.join(cache, "afine_params.json")))
pk = pd.read_parquet(os.path.join(res, "preds_kref.parquet"))[["dataset", "content", "ref", "test"]]

ns = np.full(table.index.max() + 1, np.nan)
Fraw = {}
for ds in pk["dataset"].unique():
    im = np.load(os.path.join(cache, f"{ds}_images.npz"))
    ns[im["row"]] = im["n_s"]
    z = np.load(os.path.join(cache, f"{ds}_pairs.npz"))
    need = set(map(tuple, np.sort(pk.loc[pk.dataset == ds, ["ref", "test"]].values, 1)))
    F = 1.0 - (z["A"].sum(1) + z["B"].sum(1))
    for a, b, f in zip(z["i"], z["j"], F):
        if (a, b) in need:
            Fraw[(a, b)] = f

r, t = pk["ref"].values, pk["test"].values
F = np.array([0.0 if a == b else Fraw[(min(a, b), max(a, b))] for a, b in zip(r, t)])
Fs = 4 / (1 + np.exp(-(F - p["fr_y3"]) / abs(p["fr_y4"]))) - 2
lam = np.exp(p["k"] * (ns[r] - ns[t]))
D = Fs + lam * ns[t]
q = table["q"].reindex(range(table.index.max() + 1)).values
worse = (q[t] < q[r])  # oracle: test worse than (scored) reference

pk["AFINE"] = -D
pk["AFINE_F_only"] = -Fs
pk["AFINE_N_only"] = -ns[t]
pk["log_lambda"] = p["k"] * (ns[r] - ns[t])
# oracle router: fidelity (anchored at the reference's naturalness) for tests that are truly worse
# than the reference, naturalness otherwise. Not a method - an upper-bound style diagnostic.
pk["ORACLE_route"] = np.where(worse, -ns[r] - 2.0 - Fs, -ns[t])
summ, _ = P.evaluate(pk, table, ["AFINE", "AFINE_F_only", "AFINE_N_only", "ORACLE_route"])
cols = ["dataset", "method", "std_srcc", "std_acc", "swap_srcc", "swap_srcc_low", "swap_srcc_high",
        "acc_both_better", "acc_both_worse", "acc_straddle", "acc_vs_ref"]
pd.set_option("display.width", 250)
print(summ[cols].round(3).to_string())
sw = ~table["is_ref"].reindex(r).values
print("\nlog(lambda) under swapped refs: median %.2f, share > ln(10): %.2f" %
      (np.median(pk.loc[sw, "log_lambda"]), np.mean(pk.loc[sw, "log_lambda"] > np.log(10))))
print("log(lambda) under pristine refs: median %.2f" % np.median(pk.loc[~sw, "log_lambda"]))
