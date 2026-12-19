# Improved CLIP-Based Full-Reference Image Quality Assessment

### Multi-Layer Aggregation, Adaptive Fusion, and Verified Stability

**A Computer Vision Project **  
Department of Computer Science  
Netaji Subhas University of Technology (NSUT)

---

## 📌 Overview

Image Quality Assessment (IQA) aims to evaluate the perceptual quality of images in a way that closely matches human judgment. Traditional image quality metrics such as Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index (SSIM) primarily focus on pixel-level differences and structural similarities, often failing to capture perceptual realism and semantic degradation.

This project presents an **improved CLIP-based Full-Reference Image Quality Assessment (FR-IQA) framework** that leverages pretrained visual representations from CLIP (Contrastive Language-Image Pre-training).

The proposed approach enhances image quality prediction through multi-layer feature aggregation, explicit reference-distorted feature interaction, adaptive fidelity-naturalness fusion, and direct Mean Opinion Score (MOS) regression.

The model is evaluated on the TID2013 benchmark and demonstrates improved correlation with human subjective quality ratings compared to traditional metrics and baseline models.

## 🎯 Objectives

- Develop a deep learning-based Full-Reference Image Quality Assessment model using pretrained CLIP representations.
- Capture multi-scale perceptual information using features from multiple transformer layers.
- Model differences and structural similarities between reference and distorted images.
- Introduce adaptive fusion between fidelity and naturalness information.
- Predict perceptual image quality using direct MOS regression.
- Evaluate model performance and verify stability across different random seeds.

## 🧠 Proposed Methodology

The proposed framework consists of the following major components:

### 1. CLIP Feature Extraction

A pretrained CLIP ViT-B/32 visual encoder extracts features from both the reference image and its distorted counterpart.

- Reference image: `Ir`
- Distorted image: `Id`

Both images are passed through the shared CLIP encoder to obtain their visual representations.

### 2. Multi-Layer Feature Aggregation

Instead of relying only on the final transformer layer, the proposed model aggregates features from the last four transformer layers.

This allows the model to capture both low-level visual characteristics, such as edges and textures, and high-level semantic information.

### 3. Feature Interaction Modeling

The model explicitly captures the relationship between reference and distorted image features through two operations:

- **Feature Difference:** Measures the absolute difference between reference and distorted representations.
- **Feature Product:** Captures their element-wise similarity and structural agreement.

These interaction features are combined with the original representations to create a comprehensive feature representation.

### 4. Adaptive Fidelity-Naturalness Fusion

A learnable gating mechanism dynamically balances two quality prediction branches:

- Fidelity branch: Evaluates how closely the distorted image preserves the reference image.
- Naturalness branch: Evaluates the perceptual naturalness of the image.

The adaptive gate determines the contribution of each branch to the final quality prediction.

### 5. Direct MOS Regression

The final quality score is predicted using a regression head trained with Mean Squared Error (MSE) loss.

This approach directly optimizes the predicted quality scores to match human Mean Opinion Scores.

## 🏗️ Model Architecture

The overall architecture follows this pipeline:

```text
             Reference Image
                    |
                    |
             Shared CLIP Encoder
                    |
                    |
           Multi-Layer Aggregation
                    |
                    |
             Interaction Module
                    |
                    |
             Adaptive Gate Fusion
                    |
                    |
              Quality Score
                    |
                    |
             Predicted MOS


             Distorted Image
                    |
                    |
             Shared CLIP Encoder
```

The adaptive fusion stage also incorporates a naturalness branch to balance fidelity and perceptual realism.

## 📊 Dataset

The model is evaluated using the **TID2013 (Tampere Image Database 2013)** benchmark.

| Dataset Attribute | Description |
|---|---|
| Reference Images | 25 |
| Distorted Images | 3,000 |
| Distortion Categories | 25 |
| Quality Labels | Human Subjective MOS |
| Task | Full-Reference IQA |

The dataset provides reference images, their distorted versions, and corresponding subjective quality scores.

## ⚙️ Training Configuration

The following hyperparameters were used in the experiments:

| Parameter | Value |
|---|---|
| Backbone | CLIP ViT-B/32 |
| Optimizer | AdamW |
| Learning Rate | 5 × 10⁻⁶ |
| Weight Decay | 10⁻³ |
| Epochs | 15 |
| Warm-up | 1 Epoch |
| Single Loader Batch Size | 8 |
| Pair Loader Batch Size | 4 |
| Train/Validation/Test Split | 70/10/20 |
| Loss Function | MSE |
| Hardware | CUDA GPU |

## 📈 Experimental Results

The proposed model was compared against traditional image quality metrics and deep learning baselines.

### Performance on TID2013

| Method | SRCC | PLCC | Accuracy |
|---|---:|---:|---:|
| PSNR | 0.6898 | 0.6763 | 0.7635 |
| SSIM | 0.7601 | 0.7650 | 0.7817 |
| Pure CLIP | 0.8018 | 0.6597 | 0.8031 |
| Ranking Model | 0.8932 | 0.9052 | 0.8236 |
| **Proposed MSE Model** | **0.9294** | **0.9474** | **0.8903** |

The proposed model achieves the highest performance across all three evaluation metrics.

### Evaluation Metrics

- **SRCC (Spearman Rank Correlation Coefficient):** Measures the consistency between predicted quality rankings and human judgments.
- **PLCC (Pearson Linear Correlation Coefficient):** Measures the linear correlation between predicted quality scores and MOS values.
- **Pairwise Accuracy:** Measures how accurately the model identifies the better-quality image in a pair.

## 🔬 Seed Stability and Reproducibility

To verify the stability of the proposed framework, additional experiments were conducted using a different random seed (Seed 123).

| Method | Original SRCC | Seed 123 SRCC |
|---|---:|---:|
| PSNR | 0.6898 | 0.7059 |
| SSIM | 0.7601 | 0.7630 |
| Pure CLIP | 0.8018 | 0.8307 |
| Ranking Model | 0.8932 | 0.8899 |
| **Proposed MSE Model** | **0.9294** | **0.9490** |

The model maintains strong performance across independent runs, indicating stable and reproducible behavior.

### Comparison with A-FINE

| Metric | A-FINE | Proposed Model | Seed 123 |
|---|---:|---:|---:|
| Pairwise Accuracy | 88.1% | 89.0% | 90.4% |
| SRCC | N/A | 0.929 | 0.949 |
| PLCC | N/A | 0.947 | 0.961 |
| Training Data | Multi-dataset | TID2013 only | TID2013 only |

*Note: The comparison is indicative rather than strictly equivalent because the training protocols and evaluation procedures differ.*

## 🛠️ Technologies and Tools

The project is based on deep learning and computer vision techniques, including:

- **CLIP:** Pretrained visual feature extraction.
- **Vision Transformers (ViT):** Multi-layer visual representation learning.
- **PyTorch:** Deep learning model development and training.
- **AdamW:** Model optimization.
- **CUDA:** GPU-accelerated computation.
- **TID2013:** Benchmark dataset for image quality assessment.

## 🚀 Future Scope

Potential extensions of this research include:

1. **No-Reference IQA:** Extending the framework to assess image quality without requiring a reference image.
2. **Video Quality Assessment:** Applying the proposed perceptual learning approach to video quality evaluation.
3. **Real-Time Deployment:** Optimizing the architecture for faster inference and practical applications.
4. **Generalization:** Evaluating the model across additional image quality assessment datasets.

## 👥 Project Team

| Team Member | Roll Number |
|---|---|
| Utkarsh Kumar Jha | 2023UCS1520 |
| Surveer Singh Guglani | 2023UCS1535 |
| Prajjwal Joshi | 2023UCS1547 |

**Department of Computer Science**  
Netaji Subhas University of Technology (NSUT)

## 📚 References

1. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML, 2021.
2. Wang et al., *Image Quality Assessment: From Error Visibility to Structural Similarity*, IEEE TIP, 2004.
3. Ponomarenko et al., *Image Database TID2013: Peculiarities, Results and Perspectives*, 2015.
4. Chen et al., *Toward Generalized Image Quality Assessment: Relaxing the Perfect Reference Quality Assumption*, arXiv:2503.11221, 2025.
5. Ding et al., *Image Quality Assessment: Unifying Structure and Texture Similarity*, IEEE TPAMI, 2020.

---

**⭐ Key Achievement:** The proposed CLIP-based Full-Reference Image Quality Assessment framework achieves an SRCC of **0.9294** and PLCC of **0.9474** on TID2013, demonstrating strong agreement with human perceptual quality judgments.