# NeuroFusion AI — Hybrid CNN–Transformer Brain Tumor Segmentation System

**NeuroFusion AI** is an academic deep learning research system and interactive medical-imaging web application for **2D binary brain tumor segmentation** on the TCIA Low-Grade Glioma (LGG) MRI Segmentation dataset. It systematically benchmarks a pure CNN baseline (**U-Net**), a bottleneck CNN–Transformer hybrid (**TransUNet-Inspired**), and a custom multi-scale hybrid architecture (**NeuroFusion**) under strict patient-level split controls.

> **Research Disclaimer:** NeuroFusion AI is an educational research prototype for binary tumor region segmentation only. It is **not** clinically validated and must not be used for medical diagnosis, tumor grading, staging, or clinical decision-making.

---

## 1. Main Objectives

1. Enforce zero patient-level data leakage via deterministic `70% / 15% / 15%` patient-level splitting (`seed = 42`) with automated verification tests.
2. Implement and benchmark three distinct PyTorch segmentation architectures on identical preprocessing, splits, loss functions, and evaluation protocols.
3. Investigate via a controlled ablation study whether Transformer global self-attention and multi-scale gated CNN–Transformer skip fusion improve segmentation quality.
4. Provide explainability (Transformer Attention Rollout, multi-stage activation maps, and segmentation-adapted Grad-CAM) and a production-structured multi-page Streamlit application.

---

## 2. Dataset & Patient-Level Splits

- **Source:** [LGG MRI Segmentation Dataset (Kaggle / TCIA)](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) | [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/)
- **Verified Discovery (`scripts/prepare_data.py`):**
  - **Patients:** `110` unique TCGA cases (`0` duplicate cases)
  - **Valid Image–Mask Pairs:** `3,929` (`0` corrupted files, `0` unmatched images/masks)
  - **Image Format:** `(256, 256, 3)` uint8 (pre-contrast, FLAIR, post-contrast MRI sequences)
  - **Mask Format:** `(256, 256)` `{0, 255}` normalized to binary `{0.0, 1.0}`
  - **Class Imbalance:** `1,373` tumor-positive slices (`34.95%`), `2,556` empty slices (`65.05%`); mean tumor area when present is `2.95%` of pixels.
- **Saved Patient-Level Split (`artifacts/metrics/patient_splits.json`, `seed = 42`):**

| Split | Patients | Total Slices | Tumor-Positive Slices | Empty-Mask Slices |
|---|---:|---:|---:|---:|
| **Train (70%)** | 77 | 2,854 | 993 | 1,861 |
| **Validation (15%)** | 16 | 445 | 127 | 318 |
| **Test (15%, Held-Out)** | 17 | 630 | 253 | 377 |

---

## 3. Preprocessing & Augmentation

- **Deterministic Base Pipeline (`src/data/preprocessing.py`):**
  - Resize MRI to `256 × 256` (bilinear) and mask to `256 × 256` (nearest-neighbor).
  - Per-channel MRI normalization: z-score computed over non-zero brain pixels, clipped to `[-5, 5]`, and linearly scaled to `[0, 1]`.
  - Binary `{0.0, 1.0}` float mask conversion.
- **Training-Only Augmentation (`src/data/augmentation.py`):**
  - Horizontal flip (`p=0.5`), mild affine scaling/translation/rotation (`±12°`), controlled elastic deformation (`p=0.25`), and brightness/contrast jitter (`p=0.5`).
  - **Validation and test slices are never augmented.**
- **Foreground-Aware Sampling:** Training `WeightedRandomSampler` (`foreground_oversample_prob = 0.65`) reduces empty-slice dominance.

---

## 4. Model Architectures

Verified shapes `(1, 3, 256, 256)` → `(1, 1, 256, 256)`:

| Key | Architecture | Total Parameters | Key Mechanism |
|---|---|---:|---|
| `unet` | **U-Net** (Ronneberger et al., 2015) | 7,763,041 | 4-stage `DoubleConv` encoder–decoder + skip connections |
| `transunet` | **TransUNet-Inspired** (inspired by Chen et al., 2021) | 7,545,057 | CNN encoder + `16×16` tokens + 4-layer Transformer bottleneck |
| `neurofusion` | **NeuroFusion** (Proposed Hybrid) | 13,101,753 | `ResidualSEBlock` CNN + Transformer + `CrossScaleGatedFusion` |
| `neurofusion_cnn_only` | **NeuroFusion Ablation 1** | 5,973,433 | Residual-SE CNN backbone only (no Transformer) |
| `neurofusion_no_multiscale` | **NeuroFusion Ablation 2** | 10,706,617 | Residual-SE CNN + bottleneck Transformer (no multi-scale skip fusion) |

See [docs/architecture.md](docs/architecture.md) and [docs/methodology.md](docs/methodology.md) for full tensor shapes and mathematical formulation.

---

## 5. Experimental Results (Completed on Colab T4 GPU)

All models were trained using identical patient splits (`seed = 42`), `0.5 × BCEWithLogits + 0.5 × Soft Dice` loss, `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), linear warmup + cosine decay, AMP (`fp16`), and early stopping (`patience = 6`). Evaluation thresholds were selected on the validation set (`0.70`) and frozen before held-out test evaluation.

### Held-Out Test Set Comparison (`17` Patients, `630` Slices)

| Model | Val Best Dice | Test Dice | Test IoU | Precision | Recall | Specificity | Tumor-Slice Dice | Params | GPU Infer (ms/slice) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **U-Net (CNN Baseline)** | 0.8255 | **0.8252** | **0.7024** | 0.9061 | **0.7575** | 0.9989 | **0.7916** | 7,763,041 | 6.97 |
| **NeuroFusion (Hybrid)** | **0.8482** | 0.7966 | 0.6620 | **0.9365** | 0.6931 | **0.9993** | 0.7677 | 13,101,753 | 11.06 |
| **TransUNet-Inspired** | 0.8330 | 0.7263 | 0.5702 | 0.9263 | 0.5973 | **0.9993** | 0.6639 | 7,545,057 | **5.88** |

### Controlled NeuroFusion Ablation Study

| Variant | Val Best Dice | Test Dice | Test IoU | Precision | Recall | Tumor-Slice Dice | Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full NeuroFusion (CNN + Transformer + Multi-Scale Fusion)** | **0.8482** | **0.7966** | **0.6620** | **0.9365** | **0.6931** | **0.7677** | 13,101,753 |
| **Ablation 1: CNN-Only (`ResidualSE` Backbone)** | 0.8408 | 0.7764 | 0.6345 | 0.9254 | 0.6687 | 0.7609 | 5,973,433 |
| **Ablation 2: CNN + Bottleneck Transformer (No Multi-Scale)** | 0.8162 | 0.7571 | 0.6091 | 0.9134 | 0.6464 | 0.7239 | 10,706,617 |

### Key Scientific Takeaways
- **U-Net** achieved the highest overall held-out **Test Dice (`0.8252`)** and **Recall (`0.7575`)** due to strong convolutional spatial inductive bias when training from scratch on `77` patients.
- **NeuroFusion** achieved the highest **Validation Dice (`0.8482`)**, highest test **Precision (`0.9365`)**, and highest **Specificity (`0.9993`)**, outperforming `TransUNet-Inspired` by **+7.03% Test Dice** (`0.7966` vs `0.7263`).
- In the controlled ablation study, **Multi-Scale `CrossScaleGatedFusion`** proved critical: bottleneck-only Transformer attention (`0.7571`) underperformed CNN-only (`0.7764`), whereas fusing Transformer global context across multi-scale skip stages (`0.7966`) beat both ablations.

Generated plots and reports are saved in [artifacts/figures/](file:///d:/College/4th%20year%20semster1/Deep%20Learning/New%20folder/artifacts/figures/) and [artifacts/reports/experiment_report.md](file:///d:/College/4th%20year%20semster1/Deep%20Learning/New%20folder/artifacts/reports/experiment_report.md).

---

## 6. Explainability

- **Attention Rollout (`src/explainability/attention_visualization.py`):** Aggregates 8-head self-attention matrices across all 4 Transformer layers with residual connections for `TransUNet` and `NeuroFusion`.
- **Segmentation Grad-CAM & Feature Maps (`src/explainability/feature_visualization.py`):** Backpropagates foreground tumor logits to spatial encoder/fusion layers across all three architectures.
- *(Explainability maps illustrate internal model focus and are not clinical proof of diagnostic reasoning.)*

---

## 7. Running Locally & Deployment

### Local Execution
```bash
pip install -r requirements.txt
python scripts/prepare_data.py          # Dataset validation & patient splits
pytest -v                               # Run automated tests (18/18 passed)
streamlit run app/Home.py               # Launch web dashboard
```

### Re-Running Training & Evaluation (GPU / Google Colab)
```bash
python scripts/train.py --models unet transunet neurofusion --epochs 25 --batch-size 16
python scripts/evaluate.py --models unet transunet neurofusion
python scripts/compare_models.py --models unet transunet neurofusion
python scripts/run_ablation.py --epochs 25 --batch-size 16 --skip-full-if-exists
python scripts/export_results.py
```
Or open [notebooks/colab_train_and_export.ipynb](file:///d:/College/4th%20year%20semster1/Deep%20Learning/New%20folder/notebooks/colab_train_and_export.ipynb) on Google Colab T4 GPU.

### Docker & Streamlit Community Cloud
- **Docker:** `docker compose up --build` (serves `http://localhost:8501`).
- **Streamlit Cloud:** Host `.pt` checkpoints on Hugging Face Hub and set `NEUROFUSION_HF_REPO_ID` in Streamlit Secrets (see [docs/deployment.md](file:///d:/College/4th%20year%20semster1/Deep%20Learning/New%20folder/docs/deployment.md)).

---

## 8. Project Structure

```
NeuroFusion-AI/
├── app/                     # Multi-page Streamlit medical AI dashboard
├── src/
│   ├── config/              # YAML config loader & model presets
│   ├── data/                # Discovery, preprocessing, augmentation, patient splitting, leakage checks
│   ├── models/              # UNet, TransUNet, NeuroFusion, blocks, model factory
│   ├── training/            # Trainer, BCE+Dice loss, AdamW, cosine warmup, early stopping
│   ├── evaluation/          # Metrics, held-out evaluator, cross-model comparison
│   ├── explainability/      # Attention Rollout, feature activation maps, segmentation Grad-CAM
│   ├── inference/           # Checkpoint loader, input validation, postprocessing, predictor
│   └── utils/               # Seeding, logging, MLflow/JSON tracker, visualization
├── scripts/                 # CLI entrypoints for inspect, prepare, train, evaluate, compare, ablation
├── notebooks/               # colab_train_and_export.ipynb & exploratory_analysis.ipynb
├── artifacts/               # Saved checkpoints (.pt), metrics (.json/.csv), figures (.png), reports
├── tests/                   # Pytest suites (dataset, data leakage, models, metrics, inference)
├── docs/                    # architecture.md, methodology.md, experiments.md, deployment.md
├── Dockerfile
├── docker-compose.yml
├── config.yaml
├── requirements.txt
├── README.md
└── PRESENTATION_AND_VIVA_GUIDE.md
```

---

## 9. Limitations & Future Improvements

- **2D Slice Formulation:** Processes axial slices independently without 3D Z-axis continuity.
- **From-Scratch Transformer Training:** On `77` training patients, Transformers lack large-scale medical pretraining; self-supervised pretraining (e.g., MAE / SwinUNETR) or pretrained hybrid backbones could further boost recall.
- **Single-Cohort Scope:** Evaluated on TCIA LGG MRI only; external multi-institutional / BraTS validation is needed for broader generalization.
- **Threshold Sensitivity:** Validation-frozen `0.70` prioritized precision (`0.9365`) for NeuroFusion at the cost of lower recall (`0.6931`); focal-Tversky loss or per-patient calibration could improve boundary sensitivity.
