"""Run pyiqa baseline metrics on the reference-swapping protocol.

For each test content we pick K pseudo-references (the pristine image + distorted images at fixed
quality quantiles) and score every other distorted image of the same content against each of them.
No-reference metrics are scored once per image.
"""
import os
import time
import traceback

import numpy as np
import pandas as pd
import torch

from .imageio import load_group

# metric name -> (pyiqa name, kind). Scores are re-oriented to higher = better.
FR_METRICS = ["psnr", "ssim", "ms_ssim", "vif", "fsim", "vsi", "lpips", "dists", "topiq_fr", "ckdn"]
NR_METRICS = ["clipiqa+", "musiq", "topiq_nr", "liqe_mix"]  # maniqa: OOM at native resolution on T4
REF_QUANTILES = (0.1, 0.3, 0.5, 0.7, 0.9)


def choose_refs(g, quantiles=REF_QUANTILES):
    """Rows (table index) used as references for one content: pristine + quantile-picked distorted."""
    dist = g[~g["is_ref"]].sort_values("q")
    picks = []
    pristine = g[g["is_ref"]]
    if len(pristine):
        picks.append(int(pristine.index[0]))
    if g["dataset"].iloc[0] == "SRIQA":
        return [int(x) for x in g.index]  # 11 images: use all as references
    for qt in quantiles:
        picks.append(int(dist.index[min(len(dist) - 1, int(round(qt * (len(dist) - 1))))]))
    return list(dict.fromkeys(picks))


def protocol_pairs(table, datasets, split="test", all_refs=False):
    """All (ref_row, test_row) pairs of the evaluation protocol.

    Tests = every image of the content with a subjective score (incl. the reference itself when it
    is a distorted, i.e. scored, image). all_refs=True uses every image as reference (cached models).
    """
    out = []
    for ds in datasets:
        sub = table[(table["dataset"] == ds) & (table["split"] == split)]
        for c, g in sub.groupby("content", sort=False):
            tests = g[g["q"].notna()].index.values
            refs = [int(x) for x in g.index] if all_refs else choose_refs(g)
            for r in refs:
                for t in tests:
                    out.append((ds, c, r, int(t)))
    return pd.DataFrame(out, columns=["dataset", "content", "ref", "test"])


def _make(name, device):
    import pyiqa

    m = pyiqa.create_metric(name, device=device, as_loss=False)
    m.eval()
    return m


@torch.no_grad()
def run_fr(table, pairs, metrics, device, out_csv, bs=8, time_budget_s=3600):
    """Score all protocol pairs with each FR metric. Results appended column-wise to out_csv."""
    res = pairs.copy()
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        if len(prev) == len(res):
            res = prev
    for name in metrics:
        if name in res.columns:
            continue
        t0 = time.time()
        try:
            m = _make(name, device)
            sign = -1.0 if m.lower_better else 1.0
            scores = np.full(len(res), np.nan)
            for (ds, c), g in res.groupby(["dataset", "content"], sort=False):
                rows = sorted(set(g["ref"]) | set(g["test"]))
                pos = {r: k for k, r in enumerate(rows)}
                imgs = load_group(list(table.loc[rows, "path"])).to(device)
                ref_idx = torch.tensor([pos[r] for r in g["ref"]])
                tst_idx = torch.tensor([pos[t] for t in g["test"]])
                vals = []
                for s in range(0, len(g), bs):
                    x = imgs[tst_idx[s:s + bs]].clone()
                    y = imgs[ref_idx[s:s + bs]].clone()
                    v = m(x, y)
                    vals.append(v.detach().float().view(-1).cpu())
                v = sign * torch.cat(vals).numpy().astype(np.float64)
                # identical images give PSNR = +inf: map to a large finite value (keeps ranking)
                scores[g.index.values] = np.nan_to_num(v, nan=np.nan, posinf=1e6, neginf=-1e6)
                if time.time() - t0 > time_budget_s:
                    raise TimeoutError(f"{name} exceeded {time_budget_s}s")
            res[name] = scores
            res.to_csv(out_csv, index=False)
            print(f"[baseline FR] {name}: {len(res)} pairs in {time.time() - t0:.0f}s", flush=True)
        except Exception:  # noqa: BLE001
            print(f"[baseline FR] {name} FAILED - skipped:\n{traceback.format_exc()}", flush=True)
        finally:
            torch.cuda.empty_cache()
    return res


@torch.no_grad()
def run_nr(table, rows, metrics, device, out_csv, bs=8):
    res = pd.DataFrame({"row": rows})
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv)
        if len(prev) == len(res):
            res = prev
    sub = table.loc[rows]
    for name in metrics:
        if name in res.columns:
            continue
        t0 = time.time()
        try:
            m = _make(name, device)
            sign = -1.0 if m.lower_better else 1.0
            out = {}
            for (ds, c), g in sub.groupby(["dataset", "content"], sort=False):
                imgs = load_group(list(g["path"]))
                vals = []
                for s in range(0, len(imgs), bs):
                    vals.append(m(imgs[s:s + bs].to(device)).detach().float().view(-1).cpu())
                out.update(dict(zip(g.index.values, sign * torch.cat(vals).numpy())))
            res[name] = res["row"].map(out)
            res.to_csv(out_csv, index=False)
            print(f"[baseline NR] {name}: {len(res)} images in {time.time() - t0:.0f}s", flush=True)
        except Exception:  # noqa: BLE001
            print(f"[baseline NR] {name} FAILED - skipped:\n{traceback.format_exc()}", flush=True)
        finally:
            torch.cuda.empty_cache()
    return res
