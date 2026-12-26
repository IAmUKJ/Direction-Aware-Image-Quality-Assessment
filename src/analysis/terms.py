"""Load cached A-FINE terms (F_raw, Ns, descriptors) for arbitrary (ref, test) pair lists."""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from riqa import baselines as BL  # noqa: E402


class Terms:
    def __init__(self, run):
        self.res, self.cache = os.path.join(run, "results"), os.path.join(run, "cache")
        self.table = pd.read_csv(os.path.join(self.res, "table.csv"), index_col=0)
        self.p = json.load(open(os.path.join(self.cache, "afine_params.json")))
        n = self.table.index.max() + 1
        self.ns = np.full(n, np.nan)
        self.desc = None
        self.q = self.table["q"].reindex(range(n)).values
        self.pair = {}
        for ds in self.table["dataset"].unique():
            f = os.path.join(self.cache, f"{ds}_images.npz")
            if not os.path.exists(f):
                continue
            im = np.load(f)
            self.ns[im["row"]] = im["n_s"]
            if self.desc is None:
                self.desc = np.zeros((n, im["desc"].shape[1]), np.float32)
            self.desc[im["row"]] = im["desc"].astype(np.float32)
            z = np.load(os.path.join(self.cache, f"{ds}_pairs.npz"))
            self.pair[ds] = z

    def pairs(self, datasets, split, all_refs=False):
        return BL.protocol_pairs(self.table, datasets, split=split, all_refs=all_refs)

    def stage_stats(self, pk):
        """A, B (13 stages each) for every (ref, test) row; identical images -> masses."""
        out_A = np.zeros((len(pk), 13), np.float32)
        out_B = np.zeros((len(pk), 13), np.float32)
        ma, mb = np.array(self.p["mass_a"], np.float32), np.array(self.p["mass_b"], np.float32)
        for ds, idx in pk.groupby("dataset").groups.items():
            z = self.pair[ds]
            key = z["i"].astype(np.int64) * 10**6 + z["j"]
            order = np.argsort(key)
            ks = key[order]
            r, t = pk.loc[idx, "ref"].values, pk.loc[idx, "test"].values
            lo, hi = np.minimum(r, t), np.maximum(r, t)
            q = lo.astype(np.int64) * 10**6 + hi
            pos = np.searchsorted(ks, q)
            same = r == t
            pos[same] = 0
            assert np.all(ks[pos[~same]] == q[~same]), "pair missing from cache"
            A = z["A"][order[pos]]
            B = z["B"][order[pos]]
            A[same] = ma
            B[same] = mb
            loc = pk.index.get_indexer(idx)
            out_A[loc] = A
            out_B[loc] = B
        return out_A, out_B

    def afine_terms(self, pk):
        A, B = self.stage_stats(pk)
        F = 1.0 - (A.sum(1) + B.sum(1))
        p = self.p
        Fs = 4 / (1 + np.exp(-(F - p["fr_y3"]) / abs(p["fr_y4"]))) - 2
        Fs0 = 4 / (1 + np.exp(-(0.0 - p["fr_y3"]) / abs(p["fr_y4"]))) - 2
        r, t = pk["ref"].values, pk["test"].values
        return dict(A=A, B=B, F=F, Fs=Fs, d=Fs - Fs0, ns_r=self.ns[r], ns_t=self.ns[t],
                    D=Fs + np.exp(p["k"] * (self.ns[r] - self.ns[t])) * self.ns[t])
