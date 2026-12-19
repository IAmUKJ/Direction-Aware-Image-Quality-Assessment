# Reference Swapping and Direction-Aware Fusion for Full-Reference Image Quality Assessment

> **Project status: repository scaffold / implementation pending.**  
> This repository layout documents the research pipeline and provides typed function interfaces. The core algorithms, model integrations, dataset loaders, and experiments are **not implemented yet**. Stub functions intentionally raise `NotImplementedError`; no results should be attributed to this code until the implementation and experiments have been run.

## Overview

Full-reference image quality assessment (FR-IQA) compares a test image with a reference image. Conventional FR metrics often assume that the reference is pristine. That assumption can fail in restoration and generative imaging pipelines: an enhanced test image may be perceptually better than an imperfect reference, even when it differs substantially from it.

This project is based on the paper **“Reference Swapping and Direction-Aware Fusion for Full-Reference Image Quality Assessment under Imperfect References”** by Utkarsh Kumar Jha, Surveer Singh Guglani, and Prajjwal Joshi.

The paper studies two connected ideas:

1. **Reference swapping:** choose distorted images from an existing IQA scene as references, rather than always using the pristine image. Since every image in a scene has a MOS, the MOS ranking supplies the subjective ground truth for each swapped-reference evaluation.
2. **Direction-Aware Fusion (DAF):** combine an arbitrary full-reference metric with a no-reference naturalness/quality estimate. The no-reference estimate predicts whether the test image is worse than the reference and gates the FR distance accordingly.

## Method at a glance

For a scene `c`, let `S_c` be its distorted images and `q(x)` their quality scores, oriented so that higher means better quality. For a selected reference `r`, score every test image `t` in the same scene, including `t = r`.

The paper defines the direction probability:

\[
\pi(r,t)=\sigma\left(\kappa(q(r)-q(t))\right)
\]

where `sigma` is the logistic sigmoid and `kappa` controls gate sharpness.

For an FR metric distance `f(r,t)`, its empirical validation-set CDF maps it to a common `[0, 1]` scale:

\[
u(r,t)=\operatorname{CDF}_{val}(f(r,t)), \qquad u(r,r)=1
\]

DAF then computes:

\[
\operatorname{DAF}(t\mid r)
=\pi\,\gamma(u-1)+(1-\pi)(q(t)-q(r))
\]

Here `gamma` scales the FR branch. The first branch is active when the test is estimated to be worse than the reference; the second branch uses the no-reference quality advantage when the test is estimated to be better. Both branches are zero when `t = r`. The intended score orientation is higher-is-better.

**Important:** the paper calibrates only `kappa` and `gamma` on validation scenes. The empirical CDF is also estimated from validation pairs. Test scenes must not be used for calibration.

## Evaluation protocol

The paper evaluates on six datasets:

- TID2013
- KADID-10k
- PIPAL
- CSIQ
- LIVE
- SRIQA-Bench

For the external baselines, the paper uses the pristine reference plus five distorted references nearest the 10th, 30th, 50th, 70th, and 90th MOS percentiles. SRIQA-Bench uses each of its eleven images as the reference in turn.

Reported measures include:

- **Std-SRCC / Std-PLCC:** conventional correlations under pristine references.
- **Swap-SRCC:** Spearman correlation within each `(scene, reference)` group, averaged over swapped-reference groups; results can also be stratified by reference quality.
- **Pairwise accuracy:** fraction of correctly ordered non-tied image pairs, with swapped pairs grouped as both-better, both-worse, straddle, and vs-reference.

The paper reports 65,410 reference-test pairs for its main protocol. These are paper results, not results produced by the scaffold in this repository.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── configs/
│   └── default.yaml
├── src/
│   └── daf_iqa/
│       ├── __init__.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── datasets.py
│       │   └── reference_swapping.py
│       ├── metrics/
│       │   ├── __init__.py
│       │   ├── full_reference.py
│       │   └── no_reference.py
│       ├── fusion/
│       │   ├── __init__.py
│       │   └── daf.py
│       └── evaluation/
│           ├── __init__.py
│           ├── correlations.py
│           └── pairwise.py
└── scripts/
    └── run_evaluation.py
```

## Planned pipeline

1. Load dataset metadata, image paths, scene IDs, and MOS values.
2. Normalize score orientation so higher MOS means better perceptual quality.
3. Generate pristine-reference and reference-swapped `(reference, test)` pairs within each scene.
4. Compute FR distances and NR quality estimates for each image/pair.
5. Fit the empirical CDF and select `kappa` and `gamma` using validation scenes only.
6. Apply DAF to validation/test pairs without fitting on test scenes.
7. Compute standard and swapped-reference correlations and pairwise accuracy.
8. Save per-dataset and aggregate metrics for reproducible analysis.

## Quick start

The files in this initial commit are interfaces only. Install dependencies when the implementation is added:

```bash
pip install -r requirements.txt
```

The evaluation entry point is reserved but will currently stop with `NotImplementedError`:

```bash
python scripts/run_evaluation.py --config configs/default.yaml
```

## Implementation roadmap

- [ ] Dataset adapters and scene-disjoint train/validation/test splits
- [ ] Reference-swapping pair generator and MOS-based pair categories
- [ ] FR metric adapters (e.g. PSNR, SSIM, MS-SSIM, LPIPS, DISTS, TOPIQ-FR)
- [ ] NR quality estimator adapter and consistent higher-is-better score convention
- [ ] Validation-only empirical CDF and grid-search calibration
- [ ] DAF scoring implementation and unit tests
- [ ] Std-SRCC, Std-PLCC, Swap-SRCC, and pairwise accuracy
- [ ] Experiment runner, result tables, and reproducibility metadata

## Reproducibility and responsible reporting

- Keep validation and test scenes strictly separate.
- Record dataset versions, preprocessing, metric versions, random seeds, and calibration parameters.
- Do not report paper table values as local experimental results.
- Mark any incomplete model adapter or dataset as unavailable rather than silently substituting another method.
- Add generated plots and result tables only after the corresponding experiments have actually run.

## Citation

Jha, U. K., Guglani, S. S., and Joshi, P., “Reference Swapping and Direction-Aware Fusion for Full-Reference Image Quality Assessment under Imperfect References.”

Please consult the paper for the complete experimental setup, baselines, tables, and limitations.
