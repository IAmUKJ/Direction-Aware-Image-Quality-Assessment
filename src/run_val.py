"""Run 3: baseline FR/NR metrics on the VALIDATION contents (for calibrating DAF without touching
test data) + a runtime benchmark. Outputs keyed by image names, so they can be joined to any table.

Usage: python run_val.py --work /kaggle/working --data /tmp/iqa_data
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from riqa import baselines as BL  # noqa: E402
from riqa import data as D  # noqa: E402
from riqa.imageio import load_rgb  # noqa: E402

TRAIN_DS = ["KADID10K", "TID2013", "PIPAL"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/kaggle/working")
    ap.add_argument("--data", default="/tmp/iqa_data")
    ap.add_argument("--splits", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "afine_content_splits.json"))
    ap.add_argument("--datasets", default=",".join(TRAIN_DS))
    ap.add_argument("--local_test", action="store_true")
    args = ap.parse_args()
    out = os.path.join(args.work, "results_val")
    os.makedirs(out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not args.local_test:
        raise SystemExit("No GPU: Settings -> Accelerator -> GPU T4 x2")
    meta_dir = os.path.join(args.data, "meta_info")
    datasets = args.datasets.split(",")
    ok = []
    for name in datasets:
        try:
            D.download_hf(name, args.data, meta_dir)
            ok.append(name)
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] download failed: {e}", flush=True)
    table = D.build_table(args.data, meta_dir, args.splits, ok)
    D.verify_table(table)  # full-dataset image/label counts
    if args.local_test:
        cs = list(dict.fromkeys(table["content"]))[:3]
        table = table[table["content"].isin(cs)].copy()
        table["split"] = "validation"
    vds = [d for d in ok]
    pairs = BL.protocol_pairs(table, vds, split="validation")
    print(f"validation pairs (K refs): {len(pairs)}", flush=True)
    metrics = BL.FR_METRICS if not args.local_test else ["psnr", "lpips"]
    fr = BL.run_fr(table, pairs, metrics, dev, os.path.join(out, "tmp_fr_val.csv"))
    fr.insert(4, "ref_name", table.loc[fr["ref"], "name"].values)
    fr.insert(5, "test_name", table.loc[fr["test"], "name"].values)
    fr.to_csv(os.path.join(out, "baselines_fr_val.csv"), index=False)
    rows = sorted(set(pairs["test"]) | set(pairs["ref"]))
    nr_metrics = BL.NR_METRICS if not args.local_test else ["musiq"]
    nr = BL.run_nr(table, [r for r in rows if not table.loc[r, "is_ref"]] + [r for r in rows if table.loc[r, "is_ref"]],
                   nr_metrics, dev, os.path.join(out, "tmp_nr_val.csv"))
    nr.insert(1, "dataset", table.loc[nr["row"], "dataset"].values)
    nr.insert(2, "name", table.loc[nr["row"], "name"].values)
    nr.to_csv(os.path.join(out, "baselines_nr_val.csv"), index=False)

    # ---- runtime benchmark (per image pair, 512x384, batch 1, after warm-up)
    import pyiqa
    from riqa.afine_feats import AfineDecomposed, load_afine
    x = load_rgb(table["path"].iloc[0])[None].to(dev)
    y = load_rgb(table["ref_path"].iloc[0])[None].to(dev)
    bench = {}
    for name in ["psnr", "ssim", "lpips", "dists", "topiq_fr", "afine_all"]:
        try:
            m = pyiqa.create_metric(name, device=dev)
            for _ in range(3):
                m(x.clone(), y.clone())
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(20):
                m(x.clone(), y.clone())
            if dev == "cuda":
                torch.cuda.synchronize()
            bench[name] = (time.time() - t0) / 20 * 1000
        except Exception as e:  # noqa: BLE001
            bench[name] = str(e)[:200]
    # naturalness only (what DAF adds on top of an FR metric): one CLIP pass per image
    ext = AfineDecomposed(load_afine(dev), dev)
    with torch.no_grad():
        for _ in range(3):
            ext.naturalness(ext.stage_tokens(x)[0])
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            ext.naturalness(ext.stage_tokens(x)[0])
        if dev == "cuda":
            torch.cuda.synchronize()
    bench["afine_naturalness_per_image"] = (time.time() - t0) / 20 * 1000
    bench["device"] = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    json.dump(bench, open(os.path.join(out, "runtime_ms.json"), "w"), indent=1)
    print("runtime (ms):", bench, flush=True)
    print("DONE.", flush=True)


if __name__ == "__main__":
    main()
