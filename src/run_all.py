"""End-to-end pipeline (Kaggle GPU). Every stage is skipped if its outputs already exist.

Usage:  python run_all.py --work /kaggle/working --data /tmp/iqa_data [--quick]
"""
import argparse
import json
import os
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from riqa import baselines as BL  # noqa: E402
from riqa import data as D  # noqa: E402
from riqa import protocol as P  # noqa: E402
from riqa.afine_feats import AfineDecomposed, check_against_pyiqa, extract_dataset, load_afine  # noqa: E402
from riqa.model import CacheStore  # noqa: E402
from riqa.train import predict, predict_parts, train_model  # noqa: E402

TRAIN_DS = ["KADID10K", "TID2013", "PIPAL"]            # A-FINE's standard training sets
CROSS_DS = ["CSIQ", "LIVE"]                            # never seen by A-FINE
ALL_DS = TRAIN_DS + CROSS_DS + ["SRIQA"]
# Literature PSNR SRCC (full datasets, pristine reference) used only as a label-orientation sanity check
PSNR_LIT = {"TID2013": 0.687, "KADID10K": 0.676, "CSIQ": 0.809, "LIVE": 0.873}
VARIANTS = ["afine", "afine_rt", "nr_only", "ours", "ours_no_dir", "ours_no_pairdir", "ours_no_gate",
            "ours_no_res", "ours_noswap"]


def resume_from_inputs(work, log):
    """If a previous run's output is attached under /kaggle/input, copy its results/ and cache/."""
    import glob
    import shutil
    import zipfile

    root = os.environ.get("INPUT_ROOT", "/kaggle/input")
    hits = glob.glob(f"{root}/**/results/table.csv", recursive=True)
    zips = glob.glob(f"{root}/**/results.zip", recursive=True)
    if not hits and not zips:
        log("[resume] no previous outputs attached - full run")
        return
    base = os.path.dirname(os.path.dirname(hits[0])) if hits else os.path.dirname(zips[0])
    for sub in ("results", "cache"):
        dst = os.path.join(work, sub)
        os.makedirs(dst, exist_ok=True)
        src = os.path.join(base, sub)
        z = os.path.join(base, f"{sub}.zip")
        if os.path.isdir(src) and os.listdir(src):  # plain folder (failed run keeps folders)
            for f in os.listdir(src):
                if not os.path.isfile(os.path.join(src, f)):
                    continue
                target = os.path.join(dst, "run_log_prev.txt" if f == "run_log.txt" else f)
                if not os.path.exists(target):
                    shutil.copy(os.path.join(src, f), target)
        elif os.path.exists(z):  # zipped (successful run)
            with zipfile.ZipFile(z) as zz:
                for n in zz.namelist():
                    target = os.path.join(dst, "run_log_prev.txt" if n == "run_log.txt" else n)
                    if not os.path.exists(target):
                        with zz.open(n) as fi, open(target, "wb") as fo:
                            shutil.copyfileobj(fi, fo)
    # never reuse stale training outputs
    for f in ("preds_kref.parquet", "preds_allref.parquet", "summary_kref.csv", "summary_allref.csv",
              "groups_kref.csv", "groups_allref.csv", "train_info.json", "ours_parts_allref.parquet"):
        fp = os.path.join(work, "results", f)
        if os.path.exists(fp):
            os.remove(fp)
    log(f"[resume] copied previous results/ and cache/ from {hits[0] if hits else zips[0]}")
    log(f"[resume] results: {sorted(os.listdir(os.path.join(work, 'results')))}")
    log(f"[resume] cache: {sorted(os.listdir(os.path.join(work, 'cache')))}")


class Logger:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        self.f.write(time.strftime("%H:%M:%S ") + msg + "\n")
        self.f.flush()


def stage(name, log):
    log("\n" + "=" * 70 + f"\n== STAGE: {name}\n" + "=" * 70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--data", default="/tmp/iqa_data")
    ap.add_argument("--splits", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "afine_content_splits.json"))
    ap.add_argument("--quick", action="store_true", help="tiny smoke test (few contents, few steps)")
    ap.add_argument("--datasets", default=",".join(ALL_DS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--skip_baselines", action="store_true")
    ap.add_argument("--local_test", action="store_true", help="CPU smoke test on CSIQ with fake splits")
    args = ap.parse_args()

    out = os.path.join(args.work, "results")
    cache = os.path.join(args.work, "cache")
    meta_dir = os.path.join(args.data, "meta_info")
    os.makedirs(out, exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    log = Logger(os.path.join(out, "run_log.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = args.datasets.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]

    if os.path.isdir(os.environ.get("INPUT_ROOT", "/kaggle/input")):
        resume_from_inputs(args.work, log)

    # ------------------------------------------------------------------ S0
    stage("environment", log)
    env = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
               device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    try:
        import pyiqa
        env["pyiqa"] = pyiqa.__version__
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"pyiqa import failed: {e}")
    log(json.dumps(env))
    json.dump(env, open(os.path.join(out, "env.json"), "w"), indent=1)
    if dev == "cuda":
        x = torch.randn(256, 256, device=dev)
        assert torch.isfinite(x @ x).all(), "CUDA kernels not working on this GPU"
    elif not (args.quick or args.local_test):
        raise SystemExit("No GPU found. In Kaggle: Settings -> Accelerator -> GPU T4 x2, then run again.")

    # ------------------------------------------------------------------ S1
    stage("download + verify datasets", log)
    table_csv = os.path.join(out, "table.csv")
    if not os.path.exists(table_csv):
        os.makedirs(args.data, exist_ok=True)
        log(f"free disk at start: {D.disk_free_gb(args.data):.1f} GB (need ~25 GB)")
        ok = []
        for name in datasets:
            try:
                if name == "SRIQA":
                    if not D.download_sriqa(args.data):
                        continue
                else:
                    D.download_hf(name, args.data, meta_dir)
                ok.append(name)
                log(f"[{name}] ready, free disk {D.disk_free_gb(args.data):.1f} GB")
            except Exception:  # noqa: BLE001
                log(f"[{name}] DOWNLOAD FAILED - dataset skipped:\n{traceback.format_exc()}")
        assert ok, "no dataset could be downloaded (is Internet switched on in Kaggle settings?)"
        table = D.build_table(args.data, meta_dir, args.splits, ok)
        rep = D.verify_table(table)
        json.dump(rep, open(os.path.join(out, "verify.json"), "w"), indent=1)
        table.to_csv(table_csv)
    table = pd.read_csv(table_csv, index_col=0)
    datasets = [d for d in datasets if d in set(table["dataset"])]
    train_sets = [d for d in TRAIN_DS if d in datasets]
    if args.local_test:  # pretend CSIQ is a training set: 3 train / 1 val / 2 test contents
        cs = list(dict.fromkeys(table["content"]))[:6]
        table = table[table["content"].isin(cs)].copy()
        table["split"] = table["content"].map(dict(zip(cs, ["train"] * 3 + ["validation"] + ["test"] * 2)))
        train_sets = ["CSIQ"]
    log("datasets available:", datasets)
    images_ok = bool(os.path.exists(table["path"].iloc[0]))
    if not images_ok:
        log("[resume] images not on disk: using cached features/baselines only (no re-extraction)")
    if args.quick and not args.local_test:  # keep 2 contents per split per dataset
        keep = []
        for (ds, sp), g in table.groupby(["dataset", "split"]):
            cs = list(dict.fromkeys(g["content"]))[:2]
            keep.append(g[g["content"].isin(cs)])
        table = pd.concat(keep).sort_index()

    # ------------------------------------------------------------------ S2
    stage("A-FINE feature cache (+ exactness check vs pyiqa)", log)
    model = load_afine(dev)
    ext = AfineDecomposed(model, dev)
    afp = ext.params()
    json.dump(afp, open(os.path.join(cache, "afine_params.json"), "w"), indent=1)
    checks = {}
    for ds in list(datasets):
        if not os.path.exists(os.path.join(cache, f"{ds}_pairs.npz")):
            if not images_ok:
                log(f"[resume] {ds}: no cache and no images - dataset dropped")
                datasets.remove(ds)
                continue
            extract_dataset(table, ds, ext, cache)
        if images_ok:
            try:
                checks[ds] = check_against_pyiqa(table, ds, ext, cache)
            except AssertionError as e:
                log(f"[check] WARNING {e}")
    if checks:
        json.dump(checks, open(os.path.join(out, "afine_cache_check.json"), "w"), indent=1)
    train_sets = [d for d in train_sets if d in datasets]
    del model, ext
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ S3
    stage("baselines on the evaluation protocol", log)
    eval_ds = [d for d in datasets]
    pairs_k = BL.protocol_pairs(table, eval_ds, split="test")
    log(f"protocol pairs (K refs): {len(pairs_k)}")
    fr_csv = os.path.join(out, "baselines_fr.csv")
    nr_csv = os.path.join(out, "baselines_nr.csv")
    if not args.skip_baselines and images_ok:
        metrics = BL.FR_METRICS if not (args.quick or args.local_test) else ["psnr", "ssim", "lpips", "ckdn"]
        BL.run_fr(table, pairs_k, metrics, dev, fr_csv)
        test_rows = sorted(set(pairs_k["test"]))
        BL.run_nr(table, test_rows, BL.NR_METRICS if not (args.quick or args.local_test) else ["musiq"], dev, nr_csv)

    # label-orientation sanity check: PSNR must correlate POSITIVELY with our quality labels
    if os.path.exists(fr_csv):
        fr = pd.read_csv(fr_csv)
        summ, _ = P.evaluate(fr, table, ["psnr"])
        sanity = {}
        for _, r in summ.iterrows():
            sanity[r["dataset"]] = dict(psnr_std_srcc_testsplit=r.get("std_srcc"), literature_full=PSNR_LIT.get(r["dataset"]))
            log(f"[sanity] PSNR standard SRCC on {r['dataset']} test split = {r.get('std_srcc'):.3f} "
                f"(literature, full dataset: {PSNR_LIT.get(r['dataset'])})")
            if r["dataset"] != "SRIQA" and not np.isnan(r.get("std_srcc", np.nan)):
                if r["std_srcc"] < 0.3:
                    log(f"[sanity] WARNING: PSNR SRCC on {r['dataset']} = {r['std_srcc']}: label orientation bug?")
        json.dump(sanity, open(os.path.join(out, "sanity_psnr.json"), "w"), indent=1, default=float)

    # ------------------------------------------------------------------ S4
    stage("train + evaluate proposed heads and ablations", log)
    store = CacheStore(table, cache, datasets, device=dev)
    train_ds = train_sets
    # consistency: torch A-FINE head on the dense cache == numpy A-FINE formula == pyiqa (checked in S2)
    from riqa.model import build as build_model
    chk = pairs_k.sample(min(2000, len(pairs_k)), random_state=0)
    s_head = predict(build_model("afine", afp).to(dev), store, chk)
    need = {(min(r, t), max(r, t)) for r, t in zip(chk["ref"], chk["test"]) if r != t}
    prs = {}
    for ds in datasets:
        z = np.load(os.path.join(cache, f"{ds}_pairs.npz"))
        Fr_all = 1.0 - (z["A"].sum(1) + z["B"].sum(1))
        for a, b, Fr in zip(z["i"], z["j"], Fr_all):
            if (int(a), int(b)) in need:
                prs[(int(a), int(b))] = Fr
    ns = store.ns.cpu().numpy()
    F_np = np.array([0.0 if r == t else prs[(min(r, t), max(r, t))] for r, t in zip(chk["ref"], chk["test"])])
    D_np, _ = AfineDecomposed.afine_from_cache(F_np, ns[chk["ref"].values], ns[chk["test"].values], afp)
    # A-FINE's raw score spans ~1e-1..1e6 (lambda = exp(k*dN), k~11), so compare RELATIVE error
    rel = np.abs(-D_np - s_head) / np.maximum(1.0, np.abs(D_np))
    err = float(np.max(rel))
    log(f"[check] torch A-FINE head vs formula: max relative diff {err:.2e} "
        f"(|D| up to {float(np.abs(D_np).max()):.3g})")
    if err > 1e-3:
        log("[check] WARNING: A-FINE head deviates from formula - investigate (run continues)")
    del prs
    val_pairs = BL.protocol_pairs(table, train_ds, split="validation")
    pairs_all = BL.protocol_pairs(table, eval_ds, split="test", all_refs=True)
    log(f"val pairs {len(val_pairs)}, all-ref test pairs {len(pairs_all)}")
    steps = 300 if (args.quick or args.local_test) else args.steps
    preds_k = pairs_k.copy()
    preds_all = pairs_all.copy()
    train_info = {}
    variants = VARIANTS if not args.local_test else ["afine", "afine_rt", "ours", "ours_noswap"]
    for v in variants:
        for seed in (seeds if v != "afine" else [0]):
            key = f"{v}@{seed}"
            try:
                mname = "ours" if v == "ours_noswap" else v
                m, info = train_model(mname, afp, store, table, train_ds, val_pairs, seed, steps=steps,
                                      swap=(v != "ours_noswap"), log=log, tag=v)
                train_info[key] = info
                preds_k[key] = predict(m, store, pairs_k)
                preds_all[key] = predict(m, store, pairs_all)
                if key == "ours@0":
                    parts = predict_parts(m, store, pairs_all)
                    parts.astype(np.float32).to_parquet(os.path.join(out, "ours_parts_allref.parquet"))
                    torch.save(m.state_dict(), os.path.join(out, "ours_seed0.pt"))
            except Exception:  # noqa: BLE001
                log(f"[train] {key} FAILED:\n{traceback.format_exc()}")
    json.dump(train_info, open(os.path.join(out, "train_info.json"), "w"), indent=1, default=float)
    preds_k.to_parquet(os.path.join(out, "preds_kref.parquet"))
    preds_all.astype({c: np.float32 for c in preds_all.columns if "@" in c}).to_parquet(
        os.path.join(out, "preds_allref.parquet"))

    # ------------------------------------------------------------------ S5
    stage("evaluation tables", log)
    allk = preds_k.copy()
    if os.path.exists(fr_csv):
        fr = pd.read_csv(fr_csv)
        for c in fr.columns[4:]:
            allk[c] = fr[c].values
    if os.path.exists(nr_csv):
        nr = pd.read_csv(nr_csv)
        for c in nr.columns[1:]:
            allk["NR:" + c] = P.attach_nr(allk, nr, c)
    score_cols = [c for c in allk.columns if c not in ("dataset", "content", "ref", "test")]
    summ_k, groups_k = P.evaluate(allk, table, score_cols)
    summ_k.to_csv(os.path.join(out, "summary_kref.csv"), index=False)
    groups_k.to_csv(os.path.join(out, "groups_kref.csv"), index=False)
    cols_all = [c for c in preds_all.columns if "@" in c]
    summ_a, groups_a = P.evaluate(preds_all, table, cols_all)
    summ_a.to_csv(os.path.join(out, "summary_allref.csv"), index=False)
    groups_a.to_csv(os.path.join(out, "groups_allref.csv"), index=False)
    show = ["dataset", "method", "std_srcc", "std_acc", "swap_srcc", "swap_acc", "acc_both_better", "acc_vs_ref"]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        log(summ_k[[c for c in show if c in summ_k.columns]].round(4).to_string())
    log("DONE.")


if __name__ == "__main__":
    main()
