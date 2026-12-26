"""Reference-reliability-aware generalized FR-IQA heads on top of frozen A-FINE statistics.

Notation (all scores HIGHER = BETTER):
  q(x)      no-reference quality  = -Ns(x) + residual(desc(x))
  d(r,t)>=0 symmetric perceptual distance from A-FINE's fidelity statistics (d(r,r)=0)
  delta     antisymmetric direction in (-1,1): is t better (+) or worse (-) than r?
  omega     reference-reliability gate in (0,1)

  s(t | r) = omega * [ q(r) + gamma * delta * d ]  +  (1 - omega) * q(t)

The bracket is an "anchor + signed fidelity" estimate (quality of the reference plus a signed
displacement); it reduces to classic FR-IQA (q(r) - gamma*d) when delta=-1 (pristine reference).
Because d(r,r)=0, s(r | r) = q(r): the model gives a self-consistent relative judgement
s(t|r) - s(r|r) whose sign says whether the test beats the reference.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_STAGES = 13


class CacheStore:
    """Holds cached A-FINE statistics for many datasets and gathers them for (r, t) batches."""

    def __init__(self, table, cache_dir, datasets, device="cpu"):
        n_rows = int(table.index.max()) + 1
        self.dev = device
        self.ns = torch.full((n_rows,), float("nan"))
        self.desc = None
        self.cont_of = torch.full((n_rows,), -1, dtype=torch.long)
        self.pos_of = torch.full((n_rows,), -1, dtype=torch.long)
        mats_A, mats_B, offsets, sizes = [], [], [], []
        off = 0
        for ds in datasets:
            im = np.load(f"{cache_dir}/{ds}_images.npz")
            pr = np.load(f"{cache_dir}/{ds}_pairs.npz")
            rows = im["row"]
            if self.desc is None:
                self.desc = torch.zeros(n_rows, im["desc"].shape[1], dtype=torch.float16)
            self.ns[rows] = torch.from_numpy(im["n_s"].astype(np.float32))
            self.desc[rows] = torch.from_numpy(im["desc"].astype(np.float16))
            sub = table.loc[rows]
            # rows were stored content by content; build local positions
            for c, g in sub.groupby("content", sort=False):
                idx = torch.as_tensor(g.index.values.copy())
                k = len(offsets)
                self.cont_of[idx] = k
                self.pos_of[idx] = torch.arange(len(idx))
                offsets.append(off)
                sizes.append(len(idx))
                off += len(idx) * len(idx)
            # dense symmetric matrices
            A_dense = {}
            for c, g in sub.groupby("content", sort=False):
                n = len(g)
                A_dense[c] = (np.zeros((n, n, N_STAGES), np.float32), np.zeros((n, n, N_STAGES), np.float32))
            pi, pj = pr["i"], pr["j"]
            ci = self.cont_of[pi].numpy()
            li, lj = self.pos_of[pi].numpy(), self.pos_of[pj].numpy()
            cont_names = sub.groupby("content", sort=False).size().index.tolist()
            first_k = self.cont_of[sub.index.values[0]].item()
            for kk, c in enumerate(cont_names):
                m = ci == first_k + kk
                Ad, Bd = A_dense[c]
                Ad[li[m], lj[m]] = pr["A"][m]; Ad[lj[m], li[m]] = pr["A"][m]
                Bd[li[m], lj[m]] = pr["B"][m]; Bd[lj[m], li[m]] = pr["B"][m]
                mats_A.append(torch.from_numpy(Ad.reshape(-1, N_STAGES)))
                mats_B.append(torch.from_numpy(Bd.reshape(-1, N_STAGES)))
        self.A = torch.cat(mats_A).to(device)
        self.B = torch.cat(mats_B).to(device)
        self.off = torch.tensor(offsets, dtype=torch.long)
        self.size = torch.tensor(sizes, dtype=torch.long)
        self.ns = self.ns.to(device)
        self.desc = self.desc.to(device)
        self.cont_of = self.cont_of.to(device)
        self.pos_of = self.pos_of.to(device)
        self.off = self.off.to(device)
        self.size = self.size.to(device)

    def gather(self, r, t):
        """r, t: LongTensor of table rows (same content). Returns dict of batch tensors."""
        c = self.cont_of[r]
        assert bool((c == self.cont_of[t]).all()), "ref and test must share content"
        flat = self.off[c] + self.pos_of[r] * self.size[c] + self.pos_of[t]
        A, B = self.A[flat], self.B[flat]
        return dict(A=A, B=B, same=(r == t), ns_r=self.ns[r], ns_t=self.ns[t],
                    desc_r=self.desc[r].float(), desc_t=self.desc[t].float())


def _mlp(i, h, o, zero_last=True):
    net = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))
    if zero_last:
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
    return net


class AfineHead(nn.Module):
    """A-FINE's own functional form, optionally re-tuned (ablation 'A-FINE-RT')."""

    def __init__(self, p, trainable=False):
        super().__init__()
        self.register_buffer("mass_a", torch.tensor(p["mass_a"], dtype=torch.float32))
        self.register_buffer("mass_b", torch.tensor(p["mass_b"], dtype=torch.float32))
        self.u_a = nn.Parameter(torch.zeros(N_STAGES), requires_grad=trainable)
        self.u_b = nn.Parameter(torch.zeros(N_STAGES), requires_grad=trainable)
        self.y3 = nn.Parameter(torch.tensor(p["fr_y3"]), requires_grad=trainable)
        self.y4 = nn.Parameter(torch.tensor(p["fr_y4"]), requires_grad=trainable)
        self.logk = nn.Parameter(torch.tensor(float(np.log(np.expm1(p["k"])))), requires_grad=trainable)

    def fid(self, b):
        ma, mb = torch.exp(self.u_a), torch.exp(self.u_b)
        Z = (ma * self.mass_a).sum() + (mb * self.mass_b).sum()
        A, B = b["A"], b["B"]
        # diagonal (r == t) entries were never stored: identical images -> S1 = S2 = 1
        A = torch.where(b["same"][:, None], self.mass_a.expand_as(A), A)
        B = torch.where(b["same"][:, None], self.mass_b.expand_as(B), B)
        F_raw = 1.0 - ((A * ma).sum(1) + (B * mb).sum(1)) / Z
        Fs = 4 * torch.sigmoid((F_raw - self.y3) / (self.y4.abs() + 1e-6)) - 2
        Fs0 = 4 * torch.sigmoid((0.0 - self.y3) / (self.y4.abs() + 1e-6)) - 2
        return Fs, Fs - Fs0

    def forward(self, b):
        Fs, _ = self.fid(b)
        k = F.softplus(self.logk)
        D = Fs + torch.exp(torch.clamp(k * (b["ns_r"] - b["ns_t"]), max=30)) * b["ns_t"]
        return -D  # higher = better


class RRFine(nn.Module):
    """Proposed model. Flags switch components off for ablations."""

    def __init__(self, p, desc_dim=1542, hidden=128, use_dir=True, use_gate=True, use_res=True,
                 use_pair_dir=True):
        super().__init__()
        self.fid = AfineHead(p, trainable=True)
        self.use_dir, self.use_gate, self.use_res, self.use_pair_dir = use_dir, use_gate, use_res, use_pair_dir
        self.norm = nn.LayerNorm(desc_dim)
        self.res = _mlp(desc_dim, hidden, 1)
        self.cmp = _mlp(2 * desc_dim, hidden, 1)
        self.log_kappa = nn.Parameter(torch.tensor(1.0))
        self.log_gamma = nn.Parameter(torch.tensor(0.0))
        self.gate = nn.Linear(4, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 2.0)  # start trusting the reference (A-FINE-like)
        self.omega_const = nn.Parameter(torch.tensor(2.0))

    def q(self, ns, desc):
        out = -ns
        if self.use_res:
            out = out + self.res(self.norm(desc)).squeeze(-1)
        return out

    def parts(self, b):
        _, d = self.fid.fid(b)
        qr = self.q(b["ns_r"], b["desc_r"])
        qt = self.q(b["ns_t"], b["desc_t"])
        if self.use_dir:
            z = torch.exp(self.log_kappa) * (qt - qr)
            if self.use_pair_dir:
                hr, ht = self.norm(b["desc_r"]), self.norm(b["desc_t"])
                z = z + (self.cmp(torch.cat([ht, hr], 1)) - self.cmp(torch.cat([hr, ht], 1))).squeeze(-1)
            delta = torch.tanh(z)
        else:
            delta = -torch.ones_like(d)
        if self.use_gate:
            g_in = torch.stack([qr, qt - qr, d, (qt - qr).abs()], 1)
            omega = torch.sigmoid(self.gate(g_in).squeeze(-1))
        else:
            omega = torch.sigmoid(self.omega_const).expand_as(d)
        anchor = qr + torch.exp(self.log_gamma) * delta * d
        s = omega * anchor + (1 - omega) * qt
        # relative quality: s(t|r) - s(r|r) = s - q(r)  (> 0  <=>  test judged better than reference)
        rel = s - qr
        return dict(s=s, rel=rel, q_r=qr, q_t=qt, d=d, delta=delta, omega=omega)

    def forward(self, b):
        # Within a fixed reference, ranking by `rel` == ranking by `s`; across contents `rel` is
        # comparable to DMOS-style labels (quality relative to the shown reference).
        return self.parts(b)["rel"]


class NROnly(nn.Module):
    """Ablation: discard the reference entirely (q(t) only, trained the same way)."""

    def __init__(self, p, desc_dim=1542, hidden=128):
        super().__init__()
        self.norm = nn.LayerNorm(desc_dim)
        self.res = _mlp(desc_dim, hidden, 1)

    def forward(self, b):
        return -b["ns_t"] + self.res(self.norm(b["desc_t"])).squeeze(-1)


def build(name, p):
    if name == "afine":
        return AfineHead(p, trainable=False)
    if name == "afine_rt":
        return AfineHead(p, trainable=True)
    if name == "nr_only":
        return NROnly(p)
    if name == "ours":
        return RRFine(p)
    if name == "ours_no_dir":
        return RRFine(p, use_dir=False)
    if name == "ours_no_pairdir":
        return RRFine(p, use_pair_dir=False)
    if name == "ours_no_gate":
        return RRFine(p, use_gate=False)
    if name == "ours_no_res":
        return RRFine(p, use_res=False)
    raise ValueError(name)
