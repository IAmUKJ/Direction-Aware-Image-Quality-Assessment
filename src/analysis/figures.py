"""Paper figures from the final results. Usage: python src/analysis/figures.py runs/run2 runs/final paper/figs"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from terms import Terms  # noqa: E402

run2, final, figs = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(figs, exist_ok=True)
C = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100",
     "magenta": "#e87ba4", "green": "#008300", "violet": "#6250d6", "red": "#e34948"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
DSN = {"KADID10K": "KADID-10k", "TID2013": "TID2013", "PIPAL": "PIPAL", "CSIQ": "CSIQ", "LIVE": "LIVE",
       "SRIQA": "SRIQA-Bench"}
ORDER = ["KADID10K", "TID2013", "PIPAL", "CSIQ", "LIVE", "SRIQA"]

T = Terms(run2)
tab = T.table
pred = pd.read_parquet(os.path.join(final, "daf_test_preds.parquet"))
summ = pd.read_csv(os.path.join(final, "daf_summary.csv"))

# ------------------------------------------------------------- Fig: SRCC vs reference quality
q = tab["q"]
pred["q_test"] = q.loc[pred["test"]].values
pred["is_pristine"] = tab["is_ref"].loc[pred["ref"]].values
pct = {}
for (ds, c), g in tab[tab.q.notna()].groupby(["dataset", "content"]):
    pct.update(dict(zip(g.index, g.q.rank(pct=True).values)))
pred["ref_pct"] = pred["ref"].map(pct)
methods = [("psnr", "PSNR", C["violet"], "--"), ("lpips", "LPIPS", C["aqua"], "--"),
           ("topiq_fr", "TOPIQ-FR", C["orange"], "--"), ("A-FINE", "A-FINE", INK2, "-"),
           ("DAF[lpips]", "DAF[LPIPS]", C["aqua"], "-"), ("DAF[topiq_fr]", "DAF[TOPIQ-FR]", C["orange"], "-")]
fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.6), sharey=False)
bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]
for ax, ds in zip(axes.ravel(), ORDER):
    d = pred[pred.dataset == ds]
    sw = d[~d.is_pristine]
    st = d[d.is_pristine]
    for col, lab, colr, ls in methods:
        ys, xs = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            g = sw[(sw.ref_pct > lo) & (sw.ref_pct <= hi)]
            if not len(g):
                continue
            s = [spearmanr(x[col], x["q_test"])[0] for _, x in g.groupby(["content", "ref"]) if x[col].nunique() > 1]
            xs.append((lo + hi) / 2)
            ys.append(np.nanmean(s))
        s0 = [spearmanr(x[col], x["q_test"])[0] for _, x in st.groupby("content") if x[col].nunique() > 1]
        xs.append(1.15)
        ys.append(np.nanmean(s0))
        ax.plot(xs, ys, ls=ls, color=colr, lw=1.4, marker="o", ms=3.2, label=lab, clip_on=False)
    ax.set_title(DSN[ds], fontsize=8.5, color=INK)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9, 1.15])
    ax.set_xticklabels(["0.1", "0.3", "0.5", "0.7", "0.9", "P"])
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_ylim(-0.85, 1.0)
fig.supxlabel("quality of the reference image (within-scene percentile of MOS; P = pristine reference)", fontsize=8)
for ax in axes[:, 0]:
    ax.set_ylabel("SRCC with MOS")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=7.5, handlelength=2.6)
fig.tight_layout(rect=(0, 0.0, 1, 0.94))
fig.savefig(os.path.join(figs, "srcc_vs_refquality.pdf"))
fig.savefig(os.path.join(figs, "srcc_vs_refquality.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------- Fig: before/after DAF (avg over datasets)
FRM = [("psnr", "PSNR"), ("ssim", "SSIM"), ("ms_ssim", "MS-SSIM"), ("vif", "VIF"), ("fsim", "FSIM"),
       ("vsi", "VSI"), ("lpips", "LPIPS"), ("dists", "DISTS"), ("ckdn", "CKDN"), ("topiq_fr", "TOPIQ-FR")]
avg = summ.groupby("method")[["std_srcc", "swap_srcc"]].mean()
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.45), sharey=True)
x = np.arange(len(FRM))
for ax, col, title in [(axs[0], "std_srcc", "Pristine reference (standard protocol)"),
                       (axs[1], "swap_srcc", "Imperfect reference (reference swapping)")]:
    raw = [avg.loc[m, col] for m, _ in FRM]
    daf = [avg.loc[f"DAF[{m}]", col] for m, _ in FRM]
    ax.bar(x - 0.2, raw, 0.38, color=C["blue"], label="metric alone")
    ax.bar(x + 0.2, daf, 0.38, color=C["orange"], label="with DAF (ours)")
    ax.axhline(avg.loc["A-FINE", col], color=INK, lw=1.0, ls=":", label="A-FINE (CVPR'25)")
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in FRM], rotation=45, ha="right", fontsize=7)
    ax.set_title(title, fontsize=8.5)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1)
axs[0].set_ylabel("mean SRCC (6 datasets)")
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=7.5)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(figs, "daf_before_after.pdf"))
fig.savefig(os.path.join(figs, "daf_before_after.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------- Fig: A-FINE adaptive weight distribution
pa = pd.read_parquet(os.path.join(run2, "results", "preds_kref.parquet"))[["dataset", "content", "ref", "test"]]
pa = pa[pa.ref != pa.test]
loglam = T.p["k"] * (T.ns[pa.ref.values] - T.ns[pa.test.values]) / np.log(10)
prist = tab["is_ref"].loc[pa.ref].values
fig, ax = plt.subplots(figsize=(3.45, 1.9))
b = np.linspace(-8, 6, 71)
loglam = np.clip(loglam, -7.99, 5.99)
ax.hist(loglam[prist], bins=b, color=C["blue"], alpha=0.9, label="pristine reference", density=True)
ax.hist(loglam[~prist], bins=b, color=C["orange"], alpha=0.65, label="distorted reference", density=True)
ax.set_xlabel(r"$\log_{10}\lambda(x,y)$ in A-FINE")
ax.set_ylabel("density")
ax.legend(fontsize=7)
ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(figs, "afine_lambda.pdf"))
fig.savefig(os.path.join(figs, "afine_lambda.png"), dpi=200)
plt.close(fig)
print("share of distorted-reference pairs with lambda > 10:", float(np.mean(loglam[~prist] > 1)),
      " > 100:", float(np.mean(loglam[~prist] > 2)), " median pristine log10:", float(np.median(loglam[prist])))
print("figures written to", figs)
