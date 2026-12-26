"""Dataset download, extraction, verification and a unified image table.

Every dataset is turned into rows of one table with columns
    dataset, content, name, path, ref_path, q, is_ref, split
where `q` is the subjective quality oriented so that HIGHER IS BETTER
(DMOS datasets are negated) and `content` identifies the source scene.
Pristine references are included as rows with is_ref=True and q=NaN.
"""
import glob
import json
import os
import shutil
import subprocess
import zipfile

import numpy as np
import pandas as pd

HF_REPO = "chaofengc/IQA-PyTorch-Datasets"
HF_META_REPO = "chaofengc/IQA-PyTorch-Datasets-metainfo"
ARCHIVES = {
    "TID2013": "tid2013.tgz",
    "KADID10K": "kadid10k.tgz",
    "CSIQ": "csiq.tgz",
    "LIVE": "live.tgz",
    "PIPAL": "pipal.tar",
}
META = {
    "TID2013": "meta_info_TID2013Dataset.csv",
    "KADID10K": "meta_info_KADID10kDataset.csv",
    "CSIQ": "meta_info_CSIQDataset.csv",
    "LIVE": "meta_info_LIVEIQADataset.csv",
    "PIPAL": "meta_info_PIPALDataset.csv",
}
# (number of pristine references, number of distorted images) we must find on disk
EXPECTED = {
    "TID2013": (25, 3000),
    "KADID10K": (81, 10125),
    "CSIQ": (30, 866),
    "LIVE": (29, 779),
    "PIPAL": (200, 23200),
    "SRIQA": (100, 1000),
}
SRIQA_GDRIVE_ID = "1LhtLNDl6Jxwi6CPPVjX2_w4zIDRLFfbO"


def _run(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def download_hf(name, root, meta_dir):
    """Download + extract one dataset archive and its meta CSV from HuggingFace."""
    from huggingface_hub import hf_hub_download

    os.makedirs(root, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)
    meta_path = os.path.join(meta_dir, META[name])
    if not os.path.exists(meta_path):
        p = hf_hub_download(HF_META_REPO, META[name], repo_type="dataset", local_dir=meta_dir)
        assert os.path.exists(p)
    marker = os.path.join(root, f".{name}_extracted")
    if os.path.exists(marker):
        return
    arc = hf_hub_download(HF_REPO, ARCHIVES[name], repo_type="dataset", local_dir=os.path.join(root, "_archives"))
    size_gb = os.path.getsize(arc) / 1e9
    print(f"[{name}] archive {arc} = {size_gb:.2f} GB", flush=True)
    if size_gb < 0.05:
        raise RuntimeError(f"[{name}] archive is only {size_gb:.3f} GB - not a real image archive")
    if os.name == "posix":
        _run(f'tar -xf "{arc}" -C "{root}"')
    else:  # Windows (local tests)
        import tarfile
        with tarfile.open(arc, "r:*") as tf:
            tf.extractall(root)
    os.remove(arc)  # save disk
    open(marker, "w").write("ok")


def download_sriqa(root):
    """SRIQA-Bench lives on the authors' Google Drive; this may fail on quota."""
    marker = os.path.join(root, ".SRIQA_extracted")
    if os.path.exists(marker):
        return True
    os.makedirs(root, exist_ok=True)
    zpath = os.path.join(root, "SRIQA-Bench.zip")
    url = f"https://drive.usercontent.google.com/download?id={SRIQA_GDRIVE_ID}&export=download&confirm=t"
    try:
        _run(f'wget -q -O "{zpath}" "{url}"')
        if os.path.getsize(zpath) < 100e6 or not zipfile.is_zipfile(zpath):
            raise RuntimeError("Google Drive returned an error page (quota exceeded?)")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(os.path.join(root, "SRIQA"))
        os.remove(zpath)
        open(marker, "w").write("ok")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[SRIQA] download failed: {e}. SRIQA-Bench experiments will be skipped.", flush=True)
        if os.path.exists(zpath):
            os.remove(zpath)
        return False


def _stem(x):
    return os.path.splitext(os.path.basename(x))[0]


def build_table(root, meta_dir, splits_json, datasets):
    """Return the unified table for the requested datasets (already downloaded)."""
    splits = json.load(open(splits_json))
    frames = []
    for name in datasets:
        if name == "SRIQA":
            df = _sriqa_table(root)
            if df is None:
                continue
            frames.append(df)
            continue
        meta = pd.read_csv(os.path.join(meta_dir, META[name]))
        if name == "TID2013":
            dist_dir, ref_dir = f"{root}/tid2013/distorted_images", f"{root}/tid2013/reference_images"
            rcol, dcol, q = "ref_name", "dist_name", meta["mos"].values
        elif name == "KADID10K":
            dist_dir = ref_dir = f"{root}/kadid10k/images"
            rcol, dcol, q = "ref_name", "dist_name", meta["dmos"].values  # higher = better
        elif name == "CSIQ":
            dist_dir, ref_dir = f"{root}/CSIQ/dst_imgs", f"{root}/CSIQ/src_imgs"
            rcol, dcol, q = "ref_name", "dist_name", -meta["dmos"].values  # DMOS: lower = better
        elif name == "LIVE":
            dist_dir = ref_dir = f"{root}/LIVEIQA_release2"
            rcol, dcol, q = "ref_name", "dist_name", -meta["mos"].values  # DMOS: lower = better
        elif name == "PIPAL":
            meta = meta[meta["official_split"] == "train"].reset_index(drop=True)
            dist_dir, ref_dir = f"{root}/PIPAL/Dist_Imgs", f"{root}/PIPAL/Train_Ref"
            rcol, dcol, q = "hq_name", "dist_name", meta["elo_score"].values
        else:
            raise ValueError(name)
        content = [_stem(r) for r in meta[rcol]]
        if name == "TID2013":
            content = [c.lower() for c in content]
        df = pd.DataFrame({
            "dataset": name,
            "content": content,
            "name": meta[dcol].values,
            "path": [os.path.join(dist_dir, d) for d in meta[dcol]],
            "ref_path": [os.path.join(ref_dir, r) for r in meta[rcol]],
            "q": q.astype(np.float64),
            "is_ref": False,
        })
        df["path"] = _fix_case(df["path"])
        df["ref_path"] = _fix_case(df["ref_path"])
        refs = df.drop_duplicates("content")[["dataset", "content", "ref_path"]].copy()
        refs["name"] = [os.path.basename(p) for p in refs["ref_path"]]
        refs["path"] = refs["ref_path"]
        refs["q"] = np.nan
        refs["is_ref"] = True
        df = pd.concat([df, refs[df.columns]], ignore_index=True)
        if name in splits:
            sp = {c: s for s, cs in splits[name].items() for c in cs}
            missing = set(df["content"]) - set(sp)
            assert not missing, f"{name}: contents without split: {sorted(missing)[:5]}"
            df["split"] = df["content"].map(sp)
        else:
            df["split"] = "test"  # cross-dataset only
        frames.append(df)
    table = pd.concat(frames, ignore_index=True)
    return table


def _fix_case(paths):
    """Resolve paths whose file-name case differs from the metadata (TID2013 mixes I01/i01, .BMP/.bmp)."""
    paths = list(paths)
    missing = [p for p in paths if not os.path.isfile(p)]
    if not missing:
        return paths
    lut = {}
    for d in {os.path.dirname(p) for p in missing}:
        if os.path.isdir(d):
            for f in os.listdir(d):
                lut[os.path.join(d, f.lower())] = os.path.join(d, f)
    fixed = [p if os.path.isfile(p) else lut.get(os.path.join(os.path.dirname(p), os.path.basename(p).lower()), p)
             for p in paths]
    n_fixed = sum(a != b for a, b in zip(paths, fixed))
    if n_fixed:
        print(f"[data] resolved {n_fixed} file names case-insensitively", flush=True)
    return fixed


def _sriqa_table(root):
    base = os.path.join(root, "SRIQA")
    mos_dirs = [d for d in glob.glob(os.path.join(base, "**", "MOS"), recursive=True) if os.path.isdir(d)]
    if not mos_dirs:
        return None
    mos_dir = mos_dirs[0]
    img_dir = os.path.join(os.path.dirname(mos_dir), "images")
    rows = []
    for txt in sorted(glob.glob(os.path.join(mos_dir, "*.txt"))):
        content = _stem(txt)
        for line in open(txt, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            info = line.split(",") if "," in line else line.split()
            img, score = info[0], float(info[1])
            algo = _stem(img).split("_")[1]
            rows.append(dict(dataset="SRIQA", content=content, name=img,
                             path=os.path.join(img_dir, algo, img),
                             ref_path=os.path.join(img_dir, "Original", f"{content}_Original.png"),
                             q=score, is_ref=(algo == "Original"), split="test"))
    df = pd.DataFrame(rows)
    # Regression-based vs generation-based SR, read from the benchmark's own MOS_Reg folder
    reg = set()
    reg_dir = os.path.join(os.path.dirname(mos_dir), "MOS_Reg")
    for txt in glob.glob(os.path.join(reg_dir, "*.txt")):
        for line in open(txt, encoding="utf-8"):
            if line.strip():
                nm = (line.split(",") if "," in line else line.split())[0]
                reg.add(_stem(nm).split("_")[1])
    reg.discard("Original")
    if not reg:
        reg = {"SwinIRx4", "RealESRNetx4"}
    print(f"[SRIQA] regression-based methods: {sorted(reg)}; all methods: "
          f"{sorted({_stem(n).split('_')[1] for n in df['name']})}", flush=True)
    df["sr_type"] = ["ref" if r else ("reg" if _stem(n).split("_")[1] in reg else "gen")
                     for n, r in zip(df["name"], df["is_ref"])]
    return df


def verify_table(table, check_images=8, seed=0):
    """Hard checks that we have real images + labels (not just weights / error pages)."""
    from PIL import Image

    report = {}
    for name, g in table.groupby("dataset"):
        n_ref = int(g["is_ref"].sum())
        n_dist = int((~g["is_ref"]).sum())
        exp = EXPECTED.get(name)
        missing = [p for p in g["path"] if not os.path.isfile(p)]
        assert not missing, f"[{name}] {len(missing)} image files missing, e.g. {missing[:3]}"
        if exp is not None and name != "SRIQA":
            assert (n_ref, n_dist) == exp, f"[{name}] found {n_ref} refs / {n_dist} distorted, expected {exp}"
        if name == "SRIQA":
            assert n_ref == 100 and n_dist == 1000, f"[SRIQA] found {n_ref}/{n_dist}"
        labels = g.loc[~g["is_ref"], "q"]
        assert labels.notna().all() and labels.std() > 0, f"[{name}] bad labels"
        rng = np.random.default_rng(seed)
        for p in rng.choice(g["path"].values, size=min(check_images, len(g)), replace=False):
            with Image.open(p) as im:
                im.load()
                assert im.size[0] >= 64 and im.size[1] >= 64, f"[{name}] tiny image {p}"
        report[name] = dict(refs=n_ref, distorted=n_dist, contents=g["content"].nunique(),
                            splits=g.drop_duplicates("content")["split"].value_counts().to_dict())
        print(f"[verify] {name}: {report[name]}", flush=True)
    return report


def disk_free_gb(path):
    return shutil.disk_usage(path).free / 1e9
