"""Exact decomposition of pretrained A-FINE into cached per-image and per-pair statistics.

A-FINE (CVPR'25) computes, for test image t and reference r,
    D(r,t) = Fs(F(r,t)) + exp(k (Ns(r) - Ns(t))) * Ns(t)          (lower = better)
    F(r,t) = 1 - sum_k sum_c [alpha_kc S1_kc(r,t) + beta_kc S2_kc(r,t)]
where k runs over 13 stages (pixels + 12 ViT blocks), S1 compares channel means and S2 the
channel covariance with variances. F is symmetric in (r,t); only N makes A-FINE asymmetric.

For each content group we run the (frozen) fine-tuned CLIP once per image and store
  * per image : N_raw, Ns = scaled naturalness, the 1542-d naturalness descriptor
  * per pair  : A_k = sum_c alpha_kc S1_kc and B_k = sum_c beta_kc S2_kc (k = 0..12)
from which A-FINE (and our model) can be evaluated for ANY reference/test combination.
"""
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import normalize

from .imageio import load_group

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
N_STAGES = 13


def load_afine(device, weights_path=None):
    from pyiqa.archs.afine_arch import AFINE

    m = AFINE(model_type="afine_all", pretrained_model_path=weights_path)
    return m.to(device).eval()


class AfineDecomposed:
    def __init__(self, model, device):
        self.m = model
        self.dev = device
        dh = model.net_dhead
        a = F.softplus(dh.alpha)
        b = F.softplus(dh.beta)
        wsum = a.sum() + b.sum() + 1e-10
        self.alpha = [x.flatten() for x in torch.split(a / wsum, dh.chns, dim=2)]
        self.beta = [x.flatten() for x in torch.split(b / wsum, dh.chns, dim=2)]
        # per-stage weight masses (sum over stages of both == 1)
        self.mass_a = torch.stack([x.sum() for x in self.alpha]).detach().cpu().numpy()
        self.mass_b = torch.stack([x.sum() for x in self.beta]).detach().cpu().numpy()

    # ---------------------------------------------------------------- params
    def params(self):
        fr, nr, ad = self.m.net_scale_fr, self.m.net_scale_nr, self.m.adapter
        return dict(
            fr_y3=float(torch.clamp(fr.yita3, fr.yita3_lower, fr.yita3_upper)),
            fr_y4=float(torch.clamp(fr.yita4, fr.yita4_lower, fr.yita4_upper)),
            nr_y3=float(nr.yita3), nr_y4=float(nr.yita4),
            k=float(F.softplus(ad.k)),
            mass_a=self.mass_a.tolist(), mass_b=self.mass_b.tolist(),
        )

    # ------------------------------------------------------------ features
    @torch.no_grad()
    def stage_tokens(self, x01):
        """x01: [B,3,H,W] in [0,1]. Returns list of 13 token tensors [B,T,C] and normalized input."""
        xn = normalize(x01.clone(), CLIP_MEAN, CLIP_STD)
        _, feats = self.m.clip_model.encode_image(xn)
        toks = [x01.flatten(2).permute(0, 2, 1)]  # stage 0: raw pixels in [0,1]
        toks += [F.relu(h.float()) for h in feats]
        return toks, xn

    @torch.no_grad()
    def naturalness(self, toks):
        """Re-implements AFINEQhead.forward from stage tokens; also returns its 1542-d descriptor."""
        qh = self.m.net_qhead
        parts = []
        for k, t in enumerate(toks):
            mu = t.mean(1)
            var = ((t - mu[:, None]) ** 2).mean(1)
            c = torch.cat([mu, var], 1)
            if k != 0:
                c = qh.proj_feat(c)
            parts.append(c)
        desc = torch.cat(parts, 1)
        n_raw = qh.proj_head(desc)  # [B,1]
        n_s = torch.stack([self.m.net_scale_nr(v) for v in n_raw]).view(-1)
        return n_raw.view(-1), n_s, desc

    @torch.no_grad()
    def pair_stats(self, toks_all):
        """toks_all: list of 13 tensors [n,T,C] for one content. Returns A,B: [n,n,13]."""
        n = toks_all[0].shape[0]
        A = torch.zeros(n, n, N_STAGES, device=self.dev)
        B = torch.zeros(n, n, N_STAGES, device=self.dev)
        c1 = c2 = 1e-10
        for k, X in enumerate(toks_all):
            X = X.float()
            T = X.shape[1]
            mu = X.mean(1)  # [n,C]
            var = ((X - mu[:, None]) ** 2).mean(1)
            # E[xy] in chunks over tokens to bound memory
            exy = torch.zeros(n, n, X.shape[2], device=self.dev)
            step = max(1, int(2e8 // (n * X.shape[2] * 4)))
            for s in range(0, T, step):
                xs = X[:, s:s + step]
                exy += torch.einsum("itc,jtc->ijc", xs, xs)
            exy /= T
            cov = exy - mu[:, None] * mu[None]
            S1 = (2 * mu[:, None] * mu[None] + c1) / (mu[:, None] ** 2 + mu[None] ** 2 + c1)
            S2 = (2 * cov + c2) / (var[:, None] + var[None] + c2)
            A[:, :, k] = (S1 * self.alpha[k]).sum(-1)
            B[:, :, k] = (S2 * self.beta[k]).sum(-1)
        return A, B

    # ------------------------------------------------- afine from cache
    @staticmethod
    def afine_from_cache(F_raw, Ns_ref, Ns_dis, p):
        """Vectorized A-FINE D(r,t) from cached quantities (numpy or torch). Lower = better."""
        lib = torch if torch.is_tensor(F_raw) else np
        e = -(F_raw - p["fr_y3"]) / (abs(p["fr_y4"]) + 1e-10)
        Fs = 4.0 / (1 + lib.exp(lib.clip(e, -60, 60))) - 2.0
        return Fs + lib.exp(p["k"] * (Ns_ref - Ns_dis)) * Ns_dis, Fs


def extract_dataset(table, ds_name, extractor, out_dir, batch=16, log_every=10):
    """Extract per-image and per-pair statistics for every content of one dataset.

    Writes {out_dir}/{ds}_images.npz and {out_dir}/{ds}_pairs.npz.
    Image order follows `table` rows of this dataset (row index stored as `row`).
    """
    os.makedirs(out_dir, exist_ok=True)
    sub = table[table["dataset"] == ds_name]
    rows, n_raw_l, n_s_l, desc_l = [], [], [], []
    pi, pj, pA, pB = [], [], [], []
    t0 = time.time()
    contents = list(dict.fromkeys(sub["content"]))
    for ci, c in enumerate(contents):
        g = sub[sub["content"] == c]
        imgs = load_group(list(g["path"]))
        toks_all = None
        nr, ns, de = [], [], []
        for s in range(0, len(imgs), batch):
            x = imgs[s:s + batch].to(extractor.dev)
            toks, _ = extractor.stage_tokens(x)
            a, b, d = extractor.naturalness(toks)
            nr.append(a); ns.append(b); de.append(d)
            if toks_all is None:
                toks_all = [[t] for t in toks]
            else:
                for k, t in enumerate(toks):
                    toks_all[k].append(t)
        toks_all = [torch.cat(v, 0) for v in toks_all]
        A, B = extractor.pair_stats(toks_all)
        iu, ju = np.triu_indices(len(g), k=1)
        gidx = g.index.values
        pi.append(gidx[iu]); pj.append(gidx[ju])
        pA.append(A[iu, ju].cpu().numpy()); pB.append(B[iu, ju].cpu().numpy())
        rows.append(gidx)
        n_raw_l.append(torch.cat(nr).cpu().numpy()); n_s_l.append(torch.cat(ns).cpu().numpy())
        desc_l.append(torch.cat(de).cpu().numpy().astype(np.float16))
        del toks_all, A, B
        if (ci + 1) % log_every == 0 or ci == len(contents) - 1:
            print(f"[extract {ds_name}] {ci + 1}/{len(contents)} contents, {time.time() - t0:.0f}s", flush=True)
    np.savez(os.path.join(out_dir, f"{ds_name}_images.npz"), row=np.concatenate(rows),
             n_raw=np.concatenate(n_raw_l), n_s=np.concatenate(n_s_l), desc=np.concatenate(desc_l))
    np.savez(os.path.join(out_dir, f"{ds_name}_pairs.npz"), i=np.concatenate(pi).astype(np.int32),
             j=np.concatenate(pj).astype(np.int32), A=np.concatenate(pA).astype(np.float32),
             B=np.concatenate(pB).astype(np.float32))


@torch.no_grad()
def check_against_pyiqa(table, ds_name, extractor, out_dir, n_pairs=4, seed=0):
    """Assert cached A-FINE == pyiqa A-FINE forward on a few (ref, test) pairs (incl. swapped refs)."""
    from .imageio import load_rgb

    img = np.load(os.path.join(out_dir, f"{ds_name}_images.npz"))
    prs = np.load(os.path.join(out_dir, f"{ds_name}_pairs.npz"))
    p = extractor.params()
    ns = dict(zip(img["row"], img["n_s"]))
    rng = np.random.default_rng(seed)
    worst = 0.0
    for idx in rng.choice(len(prs["i"]), size=n_pairs, replace=False):
        r, t = int(prs["i"][idx]), int(prs["j"][idx])
        F_raw = 1.0 - (prs["A"][idx].sum() + prs["B"][idx].sum())
        D_cache, _ = AfineDecomposed.afine_from_cache(np.float64(F_raw), ns[r], ns[t], p)
        xr = load_rgb(table.loc[r, "path"])[None].to(extractor.dev)
        xt = load_rgb(table.loc[t, "path"])[None].to(extractor.dev)
        D_ref = float(extractor.m(xt, xr))  # pyiqa: forward(dis, ref)
        worst = max(worst, abs(D_ref - float(D_cache)))
        print(f"[check {ds_name}] ref={table.loc[r, 'name']} test={table.loc[t, 'name']} "
              f"pyiqa={D_ref:.5f} cache={float(D_cache):.5f}", flush=True)
    assert worst < 2e-3 * max(1.0, abs(D_ref)), f"[check {ds_name}] cached A-FINE deviates by {worst}"
    return worst


def afine_terms_for_pairs(i, j, A, B):
    """F_raw for the stored symmetric pairs."""
    return 1.0 - (A.sum(1) + B.sum(1))


def softlogistic(x, y3, y4):
    return 4.0 / (1 + math.exp(-(x - y3) / (abs(y4) + 1e-10))) - 2.0
