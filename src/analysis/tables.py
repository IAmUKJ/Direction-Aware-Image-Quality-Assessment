"""Collect all numbers for the paper tables. Usage: python src/analysis/tables.py runs/run2 runs/final"""
import json, os, sys
import numpy as np, pandas as pd
run2, final = sys.argv[1], sys.argv[2]
tab = pd.read_csv(os.path.join(run2, "results", "table.csv"), index_col=0)
s = pd.read_csv(os.path.join(final, "daf_summary.csv"))
r2 = pd.read_csv(os.path.join(run2, "results", "summary_kref.csv")); r2["base"] = r2.method.str.split("@").str[0]
pk = pd.read_parquet(os.path.join(run2, "results", "preds_kref.parquet"))
pa = pd.read_parquet(os.path.join(run2, "results", "preds_allref.parquet"), columns=["dataset"])
O = ["KADID10K", "TID2013", "PIPAL", "CSIQ", "LIVE", "SRIQA"]
print("== Table I: datasets")
for ds in O:
    t = tab[tab.dataset == ds]
    print(ds, "refs", int(t.is_ref.sum()), "dist", int((~t.is_ref).sum()), "contents", t.content.nunique(),
          "test contents", t[t.split == "test"].content.nunique(), "val contents", t[t.split == "validation"].content.nunique(),
          "train contents", t[t.split == "train"].content.nunique(),
          "K-ref pairs", int((pk.dataset == ds).sum()), "all-ref pairs", int((pa.dataset == ds).sum()))
print("total K-ref pairs", len(pk), "all-ref", len(pa))
def row(m, cols=("std_srcc", "swap_srcc")):
    out = []
    for ds in O:
        x = s[(s.dataset == ds) & (s.method == m)]
        out += [float(x[c].iloc[0]) for c in cols]
    a = s[s.method == m].groupby("method")[list(cols)].mean().iloc[0].tolist()
    return out + a
M = ["psnr", "ssim", "ms_ssim", "fsim", "vsi", "vif", "lpips", "dists", "topiq_fr", "ckdn", "afine_F", "A-FINE", "A-FINE N",
     "NR:clipiqa+", "NR:musiq", "NR:topiq_nr", "NR:liqe_mix",
     "DAF[psnr]", "DAF[ssim]", "DAF[ms_ssim]", "DAF[fsim]", "DAF[vsi]", "DAF[vif]", "DAF[lpips]", "DAF[dists]", "DAF[topiq_fr]", "DAF[ckdn]", "DAF[afine_F]",
     "DAF[topiq_fr|clipiqa+]", "DAF[topiq_fr|musiq]", "DAF[topiq_fr|topiq_nr]", "DAF[lpips|musiq]", "DAF[psnr|musiq]"]
print("== Table II: std_srcc/swap_srcc per dataset (+avg)")
T2 = {m: row(m) for m in M}
for m, v in T2.items(): print(f"{m:26s}", " ".join(f"{x:.3f}" for x in v))
print("== std PLCC / acc, swap acc, srcc_low")
for m in ["psnr", "lpips", "dists", "topiq_fr", "A-FINE", "DAF[lpips]", "DAF[dists]", "DAF[topiq_fr]"]:
    print(f"{m:16s} plcc", " ".join(f"{x:.3f}" for x in row(m, ("std_plcc",))), "| std_acc", " ".join(f"{x:.3f}" for x in row(m, ("std_acc",))),
          "| swap_low", " ".join(f"{x:.3f}" for x in row(m, ("swap_srcc_low",))))
print("== Table IV: category accuracies (avg over datasets)")
for m in ["psnr", "lpips", "topiq_fr", "A-FINE", "A-FINE N", "DAF[lpips]", "DAF[dists]", "DAF[topiq_fr]"]:
    x = s[s.method == m][["acc_both_better", "acc_both_worse", "acc_straddle", "acc_vs_ref", "std_acc", "swap_acc"]].mean()
    print(f"{m:16s}", " ".join(f"{k}={v:.3f}" for k, v in x.items()))
print("== learned heads on frozen A-FINE features (mean over 3 seeds, avg over datasets)")
for b in ["afine", "afine_rt", "nr_only", "ours", "ours_no_dir", "ours_no_pairdir", "ours_no_gate", "ours_no_res", "ours_noswap"]:
    x = r2[r2.base == b].groupby("dataset")[["std_srcc", "std_acc", "swap_srcc", "swap_acc"]].mean().mean()
    sd = r2[r2.base == b].groupby("method")[["swap_srcc"]].mean().std().iloc[0]
    print(f"{b:16s}", " ".join(f"{k}={v:.4f}" for k, v in x.items()), f"seed-std(swap)={sd:.4f}")
print("== A-FINE reproduction (std_acc, %)")
for ds in O:
    print(ds, round(100 * s[(s.dataset == ds) & (s.method == "A-FINE")].std_acc.iloc[0], 1))
print(json.load(open(os.path.join(final, "daf_hyperparams.json"))))
print(pd.read_csv(os.path.join(final, "daf_bootstrap_vs_afine.csv")).round(4).to_string())
