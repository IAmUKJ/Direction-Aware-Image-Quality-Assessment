# Reference Swapping and Direction-Aware Fusion for Full-Reference Image Quality Assessment under Imperfect References

**Utkarsh Kumar Jha, Surveer Singh Guglani, and Prajjwal Joshi**  
Department of Computer Science and Engineering, Netaji Subhas University of Technology, New Delhi, India

📄 **Paper:** [`paper/main.pdf`](paper/main.pdf)

---

## Overview

Full-reference image quality assessment (FR-IQA) models assume the reference image is distortion-free—an assumption frequently violated in generative restoration, where outputs can look *better* than the degraded input they are compared against.

This repository contains the code, Kaggle reproduction notebooks, evaluation summaries, and final results for our paper:

1. **Reference Swapping Protocol** — Evaluates FR-IQA models under imperfect references using *existing* FR-IQA databases (no new subjective studies required). By designating a distorted image of a scene as the reference while scoring all versions (including the reference itself), every pair retains exact subjective MOS ground truth with known reference quality.
2. **Benchmark & A-FINE Decomposition** — Evaluates 10 FR models, 4 NR models, and A-FINE across 6 datasets (**65,410 K-ref pairs**; **927,168 all-ref pairs** for A-FINE). Conventional FR models collapse as reference quality drops (and turn negatively correlated with MOS on generatively super-resolved images in SRIQA-Bench). An exact decomposition shows A-FINE achieves robustness by letting its adaptive weight λ span ~14 orders of magnitude to suppress the reference-dependent fidelity term.
3. **Direction-Aware Fusion (DAF)** — A **training-free** gating scheme that converts any FR metric into a generalized one using only two scalar parameters `(κ, γ)` calibrated on validation scenes:

$$\pi(r, t) = \sigma\!\big(\kappa (q(r) - q(t))\big), \qquad u(r, t) = \mathrm{CDF}_{\text{val}}\big(f(r, t)\big), \quad u(r, r) = 1$$

$$\mathrm{DAF}(t \mid r) = \pi \, \gamma (u - 1) + (1 - \pi) (q(t) - q(r))$$

   where $f(r, t)$ is any FR similarity metric (higher = better) and $q(\cdot)$ is a no-reference naturalness estimate (we use A-FINE's scaled naturalness $-N$).

---

## Key Results

### Correlation vs. Reference Quality

![SRCC vs. reference quality across six datasets](paper/figs/srcc_vs_refquality.png)

### DAF Before vs. After (Mean over 6 Datasets)

![Mean SRCC before and after DAF across ten FR metrics](paper/figs/daf_before_after.png)

### Datasets (Table I)

| Dataset | Distortions | Scenes (test) | Images | K-ref pairs | All-ref pairs |
|---|---:|---:|---:|---:|---:|
| KADID-10k | synthetic | 81 (16) | 10,125 | 12,000 | 252,000 |
| TID2013 | synthetic | 25 (5) | 3,000 | 3,600 | 72,600 |
| PIPAL | restoration, GAN | 200 (40) | 23,200 | 27,840 | 542,880 |
| CSIQ | synthetic | 30 (30) | 866 | 5,196 | 25,868 |
| LIVE | synthetic | 29 (29) | 779 | 4,674 | 21,720 |
| SRIQA-Bench | SR, diffusion | 100 (100) | 1,000 | 12,100 | 12,100 |
| **Total** | — | — | — | **65,410** | **927,168** |

For KADID-10k, TID2013, and PIPAL we use the scene-disjoint 70/10/20 train/validation/test splits released with A-FINE (`src/afine_content_splits.json`). CSIQ, LIVE, and SRIQA-Bench are evaluated in full (unseen by A-FINE).

### Main Benchmark — Std-SRCC / Swap-SRCC (Table III)

`†`: trained on KADID-10k · `‡`: trained on data including KADID-10k, CSIQ, and LIVE · `§`: trained on PIPAL.

| Model | KADID-10k | TID2013 | PIPAL | CSIQ | LIVE | SRIQA-Bench | Mean |
|---|---|---|---|---|---|---|---|
| PSNR | 0.660 / 0.542 | 0.679 / 0.576 | 0.404 / 0.115 | 0.809 / 0.647 | 0.874 / 0.566 | 0.078 / −0.577 | 0.584 / 0.312 |
| SSIM | 0.604 / 0.514 | 0.623 / 0.539 | 0.522 / 0.151 | 0.837 / 0.612 | 0.910 / 0.501 | 0.064 / −0.559 | 0.593 / 0.293 |
| MS-SSIM | 0.819 / 0.704 | 0.826 / 0.768 | 0.565 / 0.237 | 0.913 / 0.761 | 0.951 / 0.663 | 0.040 / −0.545 | 0.686 / 0.431 |
| VSI | 0.874 / 0.746 | 0.913 / 0.769 | 0.558 / 0.189 | 0.940 / 0.726 | 0.949 / 0.645 | 0.095 / −0.478 | 0.721 / 0.433 |
| LPIPS | 0.817 / 0.672 | 0.756 / 0.621 | 0.631 / 0.330 | 0.923 / 0.662 | 0.924 / 0.544 | 0.362 / 0.059 | 0.736 / 0.481 |
| DISTS† | 0.796 / 0.669 | 0.729 / 0.583 | 0.596 / 0.274 | 0.930 / 0.659 | 0.947 / 0.524 | 0.432 / 0.172 | 0.738 / 0.480 |
| TOPIQ-FR† | 0.986 / 0.809 | 0.936 / 0.735 | 0.730 / 0.435 | 0.967 / 0.725 | 0.976 / 0.657 | 0.328 / −0.028 | 0.821 / 0.556 |
| CKDN§ | 0.480 / 0.536 | 0.585 / 0.645 | 0.735 / 0.737 | 0.624 / 0.643 | 0.674 / 0.682 | 0.025 / −0.071 | 0.520 / 0.529 |
| CLIP-IQA+ (NR) | 0.671 / 0.741 | 0.707 / 0.770 | 0.413 / 0.509 | 0.719 / 0.891 | 0.861 / 0.910 | 0.606 / 0.739 | 0.663 / 0.760 |
| MUSIQ (NR) | 0.574 / 0.616 | 0.645 / 0.641 | 0.462 / 0.567 | 0.710 / 0.815 | 0.880 / 0.900 | 0.497 / 0.728 | 0.628 / 0.711 |
| LIQE‡ (NR) | 0.946 / 0.952 | 0.888 / 0.900 | 0.507 / 0.586 | 0.963 / 0.974 | 0.985 / 0.981 | 0.562 / 0.701 | 0.808 / 0.849 |
| **A-FINE** | 0.902 / 0.927 | 0.900 / 0.932 | 0.676 / 0.782 | 0.924 / 0.931 | 0.949 / 0.954 | 0.574 / 0.736 | 0.821 / 0.877 |
| DAF[PSNR] | 0.813 / 0.918 | 0.853 / 0.922 | 0.532 / 0.764 | 0.935 / 0.923 | 0.922 / 0.939 | 0.508 / 0.667 | 0.760 / 0.855 |
| DAF[MS-SSIM] | 0.862 / 0.923 | 0.887 / 0.931 | 0.622 / 0.769 | 0.945 / 0.928 | 0.953 / 0.947 | 0.519 / 0.646 | 0.798 / 0.857 |
| DAF[VSI] | 0.892 / 0.930 | 0.911 / 0.936 | 0.613 / 0.743 | 0.947 / 0.922 | 0.951 / 0.945 | 0.482 / 0.581 | 0.799 / 0.843 |
| DAF[LPIPS] | 0.849 / 0.909 | 0.834 / 0.912 | 0.660 / 0.742 | 0.935 / 0.902 | 0.939 / 0.924 | 0.589 / 0.608 | 0.801 / 0.833 |
| DAF[DISTS†] | 0.841 / 0.917 | 0.835 / 0.922 | 0.622 / 0.764 | 0.939 / 0.922 | 0.950 / 0.945 | 0.608 / 0.711 | 0.799 / 0.863 |
| **DAF[TOPIQ-FR†]** | **0.982 / 0.943** | **0.941 / 0.935** | 0.729 / 0.766 | **0.968 / 0.930** | **0.976 / 0.953** | 0.558 / 0.657 | **0.859 / 0.864** |

### A-FINE Decomposition (Table II) & Adaptive Weight Distribution

| Model | Swap-SRCC (KADID / PIPAL / LIVE / SRIQA) | Std-SRCC (KADID / PIPAL / LIVE / SRIQA) |
|---|---|---|
| F only | 0.216 / 0.155 / 0.191 / 0.005 | 0.912 / 0.680 / 0.950 / 0.421 |
| N only | 0.924 / 0.781 / 0.947 / 0.753 | 0.859 / 0.479 / 0.830 / 0.331 |
| A-FINE | 0.927 / 0.782 / 0.954 / 0.736 | 0.902 / 0.676 / 0.949 / 0.574 |
| Oracle (diagnostic) | 0.938 / 0.836 / 0.962 / 0.821 | — |

![Distribution of adaptive weight lambda in A-FINE](paper/figs/afine_lambda.png)

### Pairwise Accuracy Under Swapped References (Table IV)

Mean over six datasets, grouped by test-image positions relative to the reference:

| Model | Both better | Both worse | Straddle | vs-ref | Std-Acc |
|---|---:|---:|---:|---:|---:|
| PSNR | 0.534 | 0.637 | 0.667 | 0.494 | 0.713 |
| TOPIQ-FR | 0.534 | 0.839 | 0.829 | 0.497 | 0.868 |
| A-FINE | 0.804 | 0.845 | 0.944 | 0.853 | 0.872 |
| DAF[DISTS] | 0.797 | 0.835 | 0.941 | 0.823 | 0.859 |
| DAF[TOPIQ-FR] | 0.800 | 0.857 | 0.939 | 0.797 | **0.896** |

### Qualitative Example (CSIQ)

![Qualitative CSIQ ranking example](paper/figs/qualitative_csiq.png)

---

## Repository Structure

```text
.
├── paper/
│   ├── main.pdf                      # Full paper PDF
│   └── figs/                         # PNG figures rendered in this README
├── src/
│   ├── run_all.py                    # End-to-end pipeline (datasets, A-FINE cache, baselines, learned heads)
│   ├── run_val.py                    # Validation-split baselines & T4 GPU runtime benchmark
│   ├── afine_content_splits.json     # Scene-disjoint 70/10/20 splits from A-FINE
│   ├── riqa/
│   │   ├── afine_feats.py            # Exact cached CLIP ViT-B/32 statistics for A-FINE
│   │   ├── baselines.py              # pyiqa FR & NR baseline evaluation
│   │   ├── data.py                   # Automated dataset download, extraction & verification
│   │   ├── imageio.py                # Shared center-crop-to-32 image loader
│   │   ├── model.py                  # Learned fusion heads on frozen A-FINE features (Sec. VI-C)
│   │   ├── protocol.py               # Standard & reference-swapping metrics
│   │   └── train.py                  # 3-seed training/eval for learned-head ablations
│   └── analysis/
│       ├── terms.py                  # Loader for cached A-FINE F/N terms
│       ├── daf.py                    # Validation-calibrated DAF evaluation & bootstrap CIs
│       ├── headroom.py               # F-only / N-only / A-FINE / Oracle decomposition (Table II)
│       ├── comparator_probe.py       # Diagnostic direction-comparator probe (Sec. VI-C)
│       ├── onesided.py               # One-sided penalty recombination (Sec. VI-C)
│       ├── router_freetrain.py       # Routing recombination (Sec. VI-C)
│       ├── tables.py                 # Aggregates numbers for paper Tables I–IV
│       ├── figures.py                # Generates Figs. 2, 3, and 5
│       └── qualitative.py            # Generates Fig. 6 (CSIQ example)
├── kaggle/
│   ├── build_notebook.py             # Generates self-contained Kaggle GPU notebooks
│   ├── cv_iqa_run2.ipynb             # Main GPU run (datasets, baselines, A-FINE cache, learned heads)
│   └── cv_iqa_run3.ipynb             # Validation-split baselines & runtime benchmark
├── runs/
│   ├── final/                        # Final DAF outputs (summary, bootstrap CIs, hyperparams, groups, preds)
│   ├── run2/results/                 # Verification JSONs, baseline CSVs, K-ref predictions & summaries
│   └── run3/results_val/             # Validation baseline CSVs & T4 runtime_ms.json
├── requirements.txt
└── .gitignore
```

**Note on omitted large files:** Raw datasets (downloaded automatically by `src/riqa/data.py`), cached CLIP feature archives (`runs/run2/cache/`, ~352 MB), and the exhaustive `preds_allref.parquet` dump (~90 MB) are excluded to stay within GitHub limits. All compact summaries, verification JSONs, and K-ref/validation/final result tables used in the paper are included.

---

## Reproducing the Experiments

### 1. Environment

Recorded experiment environment (`runs/run2/results/env.json`): Python `3.13.15`, PyTorch `2.11.0+cu128`, CUDA `12.8`, `pyiqa==0.1.16`, NVIDIA Tesla T4 GPU.

```bash
pip install -r requirements.txt
```

### 2. Full GPU Runs (Kaggle T4)

Import and run the self-contained notebooks (with **Accelerator = GPU T4 x2** and **Internet = On**):
- `kaggle/cv_iqa_run2.ipynb` — Downloads all 6 datasets (~11 GB), verifies them, caches A-FINE features across all 927k pairs, evaluates all FR/NR baselines, and runs the 3-seed learned-head ablations. Outputs `results.zip` and `cache.zip` into `runs/run2/`.
- `kaggle/cv_iqa_run3.ipynb` — Scores FR/NR baselines on the validation scenes and records per-pair/per-image T4 latency. Outputs `results_val.zip` into `runs/run3/`.

Or run directly on any CUDA machine:

```bash
python src/run_all.py --work runs/run2 --data /path/to/iqa_data
python src/run_val.py --work runs/run3 --data /path/to/iqa_data
```

### 3. Direction-Aware Fusion, Analysis & Figures

Once `runs/run2/cache/` is populated by `run_all.py`:

```bash
# Calibrate (kappa, gamma) on validation scenes and evaluate DAF on test sets
python src/analysis/daf.py runs/run2 runs/run3 runs/final

# A-FINE decomposition & oracle diagnostic (Table II)
python src/analysis/headroom.py runs/run2

# Sec. VI-C ablations & diagnostic probe
python src/analysis/comparator_probe.py runs/run2
python src/analysis/onesided.py runs/run2
python src/analysis/router_freetrain.py runs/run2

# Regenerate paper tables and figures
python src/analysis/figures.py runs/run2 runs/final paper/figs
python src/analysis/qualitative.py runs/run2 runs/final paper/figs /path/to/iqa_data
# Note: tables.py also reads runs/run2/results/preds_allref.parquet from the full run
python src/analysis/tables.py runs/run2 runs/final
```

---

## Citation

```bibtex
@misc{jha2026refswapdaf,
  title  = {Reference Swapping and Direction-Aware Fusion for Full-Reference Image Quality Assessment under Imperfect References},
  author = {Jha, Utkarsh Kumar and Guglani, Surveer Singh and Joshi, Prajjwal},
  year   = {2026},
  note   = {Department of Computer Science and Engineering, Netaji Subhas University of Technology, New Delhi}
}
```
