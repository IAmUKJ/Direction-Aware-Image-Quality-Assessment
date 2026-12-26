"""Train / evaluate heads on cached A-FINE statistics with reference-swapping triplets."""
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .model import build

SQRT2 = float(np.sqrt(2.0))


class TripletSampler:
    """Samples (r, t1, t2) inside one content of the training split.

    r = pristine with prob p_pristine, otherwise a random scored (distorted) image.
    t1, t2 = random scored images (t2 = r with prob p_vs_ref when r is scored).
    Label p = P(t1 better than t2) from human scores (0.5 on ties).
    """

    def __init__(self, table, datasets, split, seed, p_pristine=0.25, p_vs_ref=0.15, swap=True):
        self.rng = np.random.default_rng(seed)
        self.p_pristine = 1.0 if not swap else p_pristine
        self.p_vs_ref = p_vs_ref
        self.groups = []
        for ds in datasets:
            sub = table[(table["dataset"] == ds) & (table["split"] == split)]
            for c, g in sub.groupby("content", sort=False):
                scored = g.index[g["q"].notna()].values
                prist = g.index[g["is_ref"]].values
                self.groups.append((ds, scored, prist))
        self.ds_names = sorted({g[0] for g in self.groups})
        self.by_ds = {d: [k for k, g in enumerate(self.groups) if g[0] == d] for d in self.ds_names}
        # indexed by table row label (labels are not positions after subsetting)
        self.q = np.full(int(table.index.max()) + 1, np.nan)
        self.q[table.index.values] = table["q"].values

    def _arrays(self):
        if hasattr(self, "_pad"):
            return
        L = max(len(g[1]) for g in self.groups)
        self._pad = np.zeros((len(self.groups), L), np.int64)
        self._len = np.array([len(g[1]) for g in self.groups])
        self._prist = np.array([g[2][0] if len(g[2]) else -1 for g in self.groups])
        for k, g in enumerate(self.groups):
            self._pad[k, :len(g[1])] = g[1]
        self._ds_groups = [np.array(self.by_ds[d]) for d in self.ds_names]

    def sample(self, n):
        """Vectorized: dataset uniformly (balance datasets), then content, then r, t1 != t2."""
        self._arrays()
        rng = self.rng
        dsi = rng.integers(len(self.ds_names), size=n)
        gi = np.empty(n, np.int64)
        for d in range(len(self.ds_names)):
            m = dsi == d
            gi[m] = self._ds_groups[d][rng.integers(len(self._ds_groups[d]), size=m.sum())]
        L = self._len[gi]
        r = self._pad[gi, (rng.random(n) * L).astype(np.int64)]
        use_p = (rng.random(n) < self.p_pristine) & (self._prist[gi] >= 0)
        r = np.where(use_p, self._prist[gi], r)
        a = (rng.random(n) * L).astype(np.int64)
        b = (rng.random(n) * (L - 1)).astype(np.int64)
        b = b + (b >= a)
        T1, T2 = self._pad[gi, a], self._pad[gi, b]
        vs_ref = (~use_p) & (rng.random(n) < self.p_vs_ref) & (T1 != r)
        T2 = np.where(vs_ref, r, T2)
        R = r
        dq = self.q[T1] - self.q[T2]
        p = np.where(dq > 0, 1.0, np.where(dq < 0, 0.0, 0.5))
        return R, T1, T2, p


def fidelity_loss(s1, s2, p):
    ph = torch.distributions.Normal(0, 1).cdf((s1 - s2) / SQRT2).clamp(1e-6, 1 - 1e-6)
    return (1 - torch.sqrt(p * ph + 1e-10) - torch.sqrt((1 - p) * (1 - ph) + 1e-10)).mean()


@torch.no_grad()
def predict(model, store, pairs, bs=65536):
    model.eval()
    dev = store.dev
    out = []
    r_all = torch.as_tensor(pairs["ref"].values, device=dev)
    t_all = torch.as_tensor(pairs["test"].values, device=dev)
    for s in range(0, len(pairs), bs):
        b = store.gather(r_all[s:s + bs], t_all[s:s + bs])
        out.append(model(b).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def predict_parts(model, store, pairs, bs=65536):
    model.eval()
    dev = store.dev
    keys = None
    acc = {}
    r_all = torch.as_tensor(pairs["ref"].values, device=dev)
    t_all = torch.as_tensor(pairs["test"].values, device=dev)
    for s in range(0, len(pairs), bs):
        b = store.gather(r_all[s:s + bs], t_all[s:s + bs])
        pt = model.parts(b)
        keys = list(pt.keys())
        for k in keys:
            acc.setdefault(k, []).append(pt[k].float().cpu())
    return pd.DataFrame({k: torch.cat(v).numpy() for k, v in acc.items()})


def quick_val(model, store, val_pairs, table):
    """Mean of within-(content, ref) SRCC on validation pairs (fast proxy for model selection)."""
    s = predict(model, store, val_pairs)
    d = val_pairs.assign(s=s, q=table["q"].loc[val_pairs["test"]].values)
    rk = d.groupby(["content", "ref"])[["s", "q"]].rank()
    d = d.assign(rs=rk["s"], rq=rk["q"])
    srcc = d.groupby(["content", "ref"])[["rs", "rq"]].corr().unstack().iloc[:, 1]
    return float(srcc.mean())


def train_model(name, p, store, table, train_ds, val_pairs, seed, steps=6000, bs=512, lr=2e-3,
                swap=True, log=print, tag=None):
    tag = tag or name
    torch.manual_seed(seed)
    model = build(name, p).to(store.dev)
    params = [x for x in model.parameters() if x.requires_grad]
    if not params:
        return model, {}
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    sampler = TripletSampler(table, train_ds, "train", seed, swap=swap)
    best, best_state, hist = -1e9, None, []
    t0 = time.time()
    for it in range(1, steps + 1):
        model.train()
        R, T1, T2, pl = sampler.sample(bs)
        dev = store.dev
        R, T1, T2 = (torch.as_tensor(x, device=dev) for x in (R, T1, T2))
        s1 = model(store.gather(R, T1))
        s2 = model(store.gather(R, T2))
        loss = fidelity_loss(s1, s2, torch.as_tensor(pl, device=dev, dtype=torch.float32))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        if it % 500 == 0 or it == steps:
            v = quick_val(model, store, val_pairs, table)
            hist.append(dict(step=it, loss=float(loss), val_srcc=v))
            if v > best:
                best = v
                best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}
            log(f"[train {tag} seed={seed}] step {it} loss {float(loss):.4f} val {v:.4f} ({time.time() - t0:.0f}s)")
    model.load_state_dict(best_state)
    return model, dict(best_val=best, history=hist)
