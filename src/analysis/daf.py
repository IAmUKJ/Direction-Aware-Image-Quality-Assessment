"""Direction-Aware Fusion (DAF): final, validation-calibrated evaluation.

For an FR metric f (higher = better) and a no-reference naturalness q (higher = better):
    u(r,t)  = CDF_val(f(r,t))                    (calibrated on VALIDATION pairs only; u(r,r)=1)
    pi(r,t) = sigmoid(kappa * (q(r) - q(t)))     (probability that the test is worse than the ref)
    DAF(t|r)= pi * gamma * (u - 1) + (1 - pi) * (q(t) - q(r))
(kappa, gamma) are chosen per FR metric on validation contents (KADID/TID/PIPAL validation splits,
never used by A-FINE for training), then applied unchanged to all test sets.

Usage: python src/analysis/daf.py runs/run2 runs/run3 out_dir
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from riqa import protocol as P  # noqa: E402
from terms import Terms  # noqa: E402

run2, run3, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
T = Terms(run2)
tab = T.table
key = {(d, n): i for i, (d, n) in enumerate(zip(tab["dataset"], tab["name"]))}
key = {k: tab.index[v] for k, v in key.items()}

# ---------------------------------------------------------------- data
fr_te = pd.read_csv(os.path.join(run2, "results", "baselines_fr.csv"))
nr_te = pd.read_csv(os.path.join(run2, "results", "baselines_nr.csv")).set_index("row")
fr_va = pd.read_csv(os.path.join(run3, "results_val", "baselines_fr_val.csv"))
nr_va = pd.read_csv(os.path.join(run3, "results_val", "baselines_nr_val.csv"))
# re-key validation rows to the run-2 table through image names (robust to index differences)
fr_va["ref"] = [key[(d, n)] for d, n in zip(fr_va["dataset"], fr_va["ref_name"])]
fr_va["test"] = [key[(d, n)] for d, n in zip(fr_va["dataset"], fr_va["test_name"])]
nr_va["row"] = [key[(d, n)] for d, n in zip(nr_va["dataset"], nr_va["name"])]
nr_va = nr_va.set_index("row")
FR = ["psnr", "ssim", "ms_ssim", "vif", "fsim", "vsi", "lpips", "dists", "topiq_fr", "ckdn"]
NR = ["clipiqa+", "musiq", "topiq_nr", "liqe_mix"]
base_cols = ["dataset", "content", "ref", "test"]

tv = T.afine_terms(fr_va[base_cols])
tt = T.afine_terms(fr_te[base_cols])
fr_va["afine_F"] = -tv["Fs"]
fr_te["afine_F"] = -tt["Fs"]
FR_ALL = FR + ["afine_F"]


def cdf_from(vals):
    v = np.sort(vals[np.isfinite(vals)])
    return lambda x: np.searchsorted(v, x, side="right") / len(v)


def gate_q(which, rows, split):
    """No-reference quality q (higher=better) for table rows, z-scored with validation statistics."""
    if which == "afine_N":
        return -T.ns[rows]
    src_va = nr_va[which]
    mu, sd = src_va.mean(), src_va.std()
    s = (nr_te if split == "test" else nr_va)[which]
    return ((s.reindex(rows).values - mu) / sd) * float(np.std(-T.ns[nr_va.index.values]))


def daf(f, same, qr, qt, cdf, kappa, gamma):
    u = cdf(f)
    u[same] = 1.0
    pi = 1 / (1 + np.exp(-kappa * (qr - qt)))
    return pi * gamma * (u - 1) + (1 - pi) * (qt - qr)


def objective(summ):
    s = summ.set_index("dataset")
    return float(((s["std_srcc"] + s["swap_srcc"]) / 2).mean())


GRID = list(itertools.product([2, 4, 8, 16, 32], [0.25, 0.5, 1, 2, 4]))
chosen = {}
te = fr_te[base_cols].copy()
te["A-FINE"] = -tt["D"]
te["A-FINE N"] = -tt["ns_t"]
for g in ["afine_N", "clipiqa+", "musiq", "topiq_nr"]:
    gates = [g]
    for m in FR_ALL:
        if g != "afine_N" and m not in ("topiq_fr", "lpips", "psnr"):
            continue  # alternative gates only for a few FR metrics (ablation)
        fva, fte = fr_va[m].values.astype(float), fr_te[m].values.astype(float)
        cdf = cdf_from(fva[(fr_va.ref != fr_va.test).values])
        qr_v, qt_v = gate_q(g, fr_va.ref.values, "val"), gate_q(g, fr_va.test.values, "val")
        same_v = (fr_va.ref == fr_va.test).values
        best = None
        for kappa, gamma in GRID:
            v = fr_va[base_cols].assign(s=daf(fva.copy(), same_v, qr_v, qt_v, cdf, kappa, gamma))
            sc = objective(P.evaluate(v, tab, ["s"])[0])
            if best is None or sc > best[0]:
                best = (sc, kappa, gamma)
        name = f"DAF[{m}]" if g == "afine_N" else f"DAF[{m}|{g}]"
        chosen[name] = dict(val_objective=best[0], kappa=best[1], gamma=best[2])
        qr_t, qt_t = gate_q(g, fr_te.ref.values, "test"), gate_q(g, fr_te.test.values, "test")
        te[name] = daf(fte.copy(), (fr_te.ref == fr_te.test).values, qr_t, qt_t, cdf, best[1], best[2])
        print(name, chosen[name], flush=True)
for m in FR_ALL:
    te[m] = fr_te[m].values
for m in NR:
    te["NR:" + m] = nr_te[m].reindex(te["test"].values).values
json.dump(chosen, open(os.path.join(out, "daf_hyperparams.json"), "w"), indent=1)
te.to_parquet(os.path.join(out, "daf_test_preds.parquet"))

score_cols = [c for c in te.columns if c not in base_cols]
summ, groups = P.evaluate(te, tab, score_cols)
summ.to_csv(os.path.join(out, "daf_summary.csv"), index=False)
groups.to_csv(os.path.join(out, "daf_groups.csv"), index=False)

# ------------------------------------------- paired bootstrap over contents (DAF[x] vs A-FINE)
rng = np.random.default_rng(0)
boot = []
g = groups.copy()
for ds, gd in g.groupby("dataset"):
    for m in ["DAF[topiq_fr]", "DAF[dists]", "DAF[lpips]", "DAF[afine_F]", "topiq_fr"]:
        a = gd[gd.method == m].set_index(["content", "ref"])["srcc"]
        b = gd[gd.method == "A-FINE"].set_index(["content", "ref"])["srcc"]
        d = (a - b).dropna().groupby(level=0).mean()  # per-content mean difference (swap SRCC)
        cs = d.index.values
        bs = [d.loc[rng.choice(cs, len(cs))].mean() for _ in range(2000)]
        boot.append(dict(dataset=ds, method=m, swap_srcc_diff=d.mean(),
                         ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
pd.DataFrame(boot).to_csv(os.path.join(out, "daf_bootstrap_vs_afine.csv"), index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 400)
show = ["std_srcc", "std_plcc", "std_acc", "swap_srcc", "swap_srcc_low", "swap_srcc_high", "acc_both_better",
        "acc_both_worse", "acc_vs_ref"]
for ds in ["KADID10K", "TID2013", "PIPAL", "CSIQ", "LIVE", "SRIQA"]:
    print("=====", ds)
    print(summ[summ.dataset == ds].set_index("method")[show].round(3).sort_values("swap_srcc", ascending=False).to_string())
print(summ.groupby("method")[["std_srcc", "std_acc", "swap_srcc", "swap_acc"]].mean().round(4)
      .sort_values("swap_srcc", ascending=False).to_string())
print(pd.DataFrame(boot).round(4).to_string())
