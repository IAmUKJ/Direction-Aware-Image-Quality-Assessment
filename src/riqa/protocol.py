"""Evaluation: standard FR-IQA and the reference-swapping (imperfect reference) protocol.

Conventions
-----------
* A prediction frame has columns: dataset, content, ref, test (table row ids) and one or more
  score columns where HIGHER = BETTER predicted quality of `test` given `ref`.
* Tests are every image of the content that carries a subjective score (all distorted images;
  for SRIQA-Bench also the original). When the reference itself carries a score (i.e. it is a
  distorted image), the pair (ref, ref) is included: humans rated the reference too, so a metric
  must be able to place the reference correctly among the tests.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, spearmanr


def logistic5(x, b1, b2, b3, b4, b5):
    return b1 * (0.5 - 1.0 / (1 + np.exp(b2 * (x - b3)))) + b4 * x + b5


def plcc_fitted(pred, mos):
    pred = np.asarray(pred, float)
    mos = np.asarray(mos, float)
    try:
        p0 = [np.max(mos), 1.0, np.mean(pred), 0.0, np.mean(mos)]
        sd = np.std(pred) + 1e-12
        z = (pred - pred.mean()) / sd
        popt, _ = curve_fit(logistic5, z, mos, p0=[np.ptp(mos), 1.0, 0.0, 0.0, np.mean(mos)], maxfev=20000)
        return float(pearsonr(logistic5(z, *popt), mos)[0])
    except Exception:  # noqa: BLE001
        return float(abs(pearsonr(pred, mos)[0]))


def _pair_acc(s, q, qr=None, ref_pos=None):
    """Pairwise ranking accuracy inside one (content, ref) group, split by category."""
    s = np.asarray(s, float)
    q = np.asarray(q, float)
    i, j = np.triu_indices(len(s), k=1)
    dq = q[i] - q[j]
    keep = dq != 0
    i, j, dq = i[keep], j[keep], dq[keep]
    ds = s[i] - s[j]
    correct = (np.sign(ds) == np.sign(dq)).astype(float)
    correct[ds == 0] = 0.5
    if qr is None or np.isnan(qr):
        cat = np.full(len(i), "pristine_ref", dtype=object)
    else:
        lo = np.minimum(q[i], q[j])
        hi = np.maximum(q[i], q[j])
        cat = np.where(lo > qr, "both_better", np.where(hi < qr, "both_worse", "straddle")).astype(object)
        if ref_pos is not None:
            isref = (i == ref_pos) | (j == ref_pos)
            cat[isref] = "vs_ref"
    return correct, cat


def evaluate(pred, table, score_cols):
    """Return (summary DataFrame, per-group DataFrame) for each score column."""
    q = table["q"]
    is_ref = table["is_ref"]
    pred = pred.copy()
    pred["q_test"] = q.loc[pred["test"]].values
    pred["q_ref"] = q.loc[pred["ref"]].values
    # standard protocol = pristine reference (SRIQA's original carries a MOS but is still pristine)
    pred["pristine"] = is_ref.loc[pred["ref"]].values

    # within-content quality percentile of each reference (0 = worst, 1 = best)
    pct = {}
    for (ds, c), g in table[table["q"].notna()].groupby(["dataset", "content"]):
        r = g["q"].rank(pct=True, method="average")
        pct.update(dict(zip(g.index, r.values)))
    pred["ref_pct"] = pred["ref"].map(pct)

    summaries, groups = [], []
    for col in score_cols:
        for ds, d in pred.groupby("dataset", sort=False):
            if d[col].isna().all():
                continue
            row = dict(dataset=ds, method=col)
            # ---- standard protocol (pristine reference)
            st = d[d["pristine"]]
            if len(st):
                row["std_srcc"] = float(spearmanr(st[col], st["q_test"])[0])
                row["std_plcc"] = plcc_fitted(st[col], st["q_test"])
                accs = [_pair_acc(g[col].values, g["q_test"].values)[0] for _, g in st.groupby("content")]
                row["std_acc"] = float(np.concatenate(accs).mean())
            # ---- swap protocol (distorted reference)
            sw = d[~d["pristine"]]
            if len(sw):
                srccs, pcts, cats_all, corr_all = [], [], [], []
                for (c, r), g in sw.groupby(["content", "ref"], sort=False):
                    if g[col].nunique() < 2:
                        srcc = 0.0
                    else:
                        srcc = float(spearmanr(g[col], g["q_test"])[0])
                    srccs.append(srcc)
                    pcts.append(g["ref_pct"].iloc[0])
                    tests = g["test"].values
                    ref_pos = np.where(tests == r)[0]
                    corr, cat = _pair_acc(g[col].values, g["q_test"].values, g["q_ref"].iloc[0],
                                          ref_pos[0] if len(ref_pos) else None)
                    corr_all.append(corr); cats_all.append(cat)
                    groups.append(dict(dataset=ds, method=col, content=c, ref=r,
                                       ref_pct=g["ref_pct"].iloc[0], srcc=srcc, acc=float(corr.mean())))
                srccs, pcts = np.array(srccs), np.array(pcts)
                corr_all, cats_all = np.concatenate(corr_all), np.concatenate(cats_all)
                row["swap_srcc"] = float(np.nanmean(srccs))
                row["swap_acc"] = float(corr_all.mean())
                for name, lo, hi in [("low", 0, 1 / 3), ("mid", 1 / 3, 2 / 3), ("high", 2 / 3, 1.01)]:
                    m = (pcts > lo) & (pcts <= hi) if lo > 0 else (pcts <= hi)
                    row[f"swap_srcc_{name}"] = float(np.nanmean(srccs[m])) if m.any() else np.nan
                for cat in ["both_better", "both_worse", "straddle", "vs_ref"]:
                    m = cats_all == cat
                    row[f"acc_{cat}"] = float(corr_all[m].mean()) if m.any() else np.nan
            summaries.append(row)
    return pd.DataFrame(summaries), pd.DataFrame(groups)


def attach_nr(pairs, nr_scores, col):
    """NR metric as a (reference-agnostic) predictor on the protocol pairs."""
    mp = dict(zip(nr_scores["row"], nr_scores[col]))
    return pairs["test"].map(mp).values
