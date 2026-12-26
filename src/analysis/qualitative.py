"""Qualitative CSIQ example: degraded reference + test images, human vs metric rankings."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

run2, final, figs, local_root = sys.argv[1:5]
tab = pd.read_csv(os.path.join(run2, "results", "table.csv"), index_col=0)
pred = pd.read_parquet(os.path.join(final, "daf_test_preds.parquet"))
d = pred[(pred.dataset == "CSIQ")].copy()
d["q"] = tab.q.loc[d.test].values
d["ref_is_pristine"] = tab.is_ref.loc[d.ref].values
d = d[~d.ref_is_pristine]
rows = []
for (c, r), g in d.groupby(["content", "ref"]):
    s = {m: spearmanr(g[m], g.q)[0] for m in ["topiq_fr", "A-FINE", "DAF[topiq_fr]"]}
    pctl = (tab.q.loc[g.test] < tab.q.loc[r]).mean()
    rows.append(dict(content=c, ref=r, pct=pctl, **s))
cand = pd.DataFrame(rows)
cand = cand[(cand.pct > 0.25) & (cand.pct < 0.6)]
cand["gain"] = cand["DAF[topiq_fr]"] - cand["topiq_fr"]
best = cand.sort_values("gain", ascending=False).iloc[0]
print(best.to_dict())
g = d[(d.content == best.content) & (d.ref == best.ref) & (d.test != best.ref)].copy()
# pick 4 tests spread over quality: 2 better than the reference, 2 worse
qr = tab.q.loc[best.ref]
better = g[g.q > qr].sort_values("q")
worse = g[g.q < qr].sort_values("q")
pick = pd.concat([worse.iloc[[0, len(worse) // 2]], better.iloc[[len(better) // 2, -1]]])
ranks = {}
for m in ["q", "topiq_fr", "A-FINE", "DAF[topiq_fr]"]:
    ranks[m] = pick[m].rank(ascending=False).astype(int).values


def load(row):
    p = tab.loc[row, "path"].replace("/tmp/iqa_data", local_root)
    im = Image.open(p).convert("RGB")
    w, h = im.size
    s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)).resize((256, 256))


plt.rcParams.update({"font.family": "serif"})
fig, axs = plt.subplots(1, 5, figsize=(7.16, 2.05))
axs[0].imshow(load(best.ref))
axs[0].set_title("Reference\n" + tab.loc[best.ref, "name"].replace(".png", ""), fontsize=7)
for k, (ax, (_, r)) in enumerate(zip(axs[1:], pick.iterrows())):
    ax.imshow(load(r.test))
    lab = "better than ref." if r.q > qr else "worse than ref."
    ax.set_title(f"{tab.loc[r.test, 'name'].replace('.png', '')}\n({lab})", fontsize=7)
    ax.set_xlabel(f"human {ranks['q'][k]} | TOPIQ-FR {ranks['topiq_fr'][k]}\n"
                  f"A-FINE {ranks['A-FINE'][k]} | DAF {ranks['DAF[topiq_fr]'][k]}", fontsize=6.5)
for ax in axs:
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(os.path.join(figs, "qualitative_csiq.pdf"))
fig.savefig(os.path.join(figs, "qualitative_csiq.png"), dpi=200)
print(pick[["test", "q", "topiq_fr", "A-FINE", "DAF[topiq_fr]"]], ranks)
