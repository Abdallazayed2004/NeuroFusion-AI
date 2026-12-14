# Experiments & Reproducibility Log

## 1. Dataset & Leakage-Free Patient Split (`scripts/prepare_data.py`)

- **Dataset:** LGG MRI Segmentation (TCIA, `mateuszbuda/lgg-mri-segmentation`)
- **Canonical Root:** `data/raw/lgg-mri-segmentation/kaggle_3m`
- **Patients:** `110` unique TCGA case IDs (`0` duplicate cases)
- **Valid Image–Mask Pairs:** `3,929` (`0` corrupted files, `0` unmatched images/masks)
- **Raw Dimensions & Mask Values:** `(256, 256, 3)` uint8 MRI slices, `{0, 255}` binary masks
- **Foreground Imbalance:** `1,373` tumor-positive slices (`34.95%`), `2,556` empty-mask slices (`65.05%`); mean tumor area when present is `2.95%` of pixels
- **Deterministic Patient-Level Split (`seed = 42`, `artifacts/metrics/patient_splits.json`):**
  - **Train (70%):** `77` patients (`2,854` slices: `993` tumor-positive, `1,861` empty)
  - **Validation (15%):** `16` patients (`445` slices: `127` tumor-positive, `318` empty)
  - **Test (15%, Held-Out):** `17` patients (`630` slices: `253` tumor-positive, `377` empty)
  - **Leakage Check:** Automated verification confirmed zero `case_id` and `patient_id` overlap across splits.

---

## 2. Training Runs Summary (Google Colab T4 GPU, AMP fp16, `batch_size=16`, `seed=42`)

| Run Name | Completed / Target Epochs | Best Epoch | Best Val Dice | Best Val Loss | Duration (s) | Checkpoint |
|---|---:|---:|---:|---:|---:|---|
| `unet` | 23 / 25 (Early Stop) | 17 | 0.8255 | 0.3966 | 880.45 | `artifacts/checkpoints/unet_best.pt` |
| `transunet` | 21 / 25 (Early Stop) | 15 | 0.8330 | 0.4053 | 843.20 | `artifacts/checkpoints/transunet_best.pt` |
| `neurofusion` | 25 / 25 | 19 | **0.8482** | **0.3941** | 1632.22 | `artifacts/checkpoints/neurofusion_best.pt` |
| `neurofusion_cnn_only` | 25 / 25 | 19 | 0.8408 | 0.3941 | 1375.24 | `artifacts/checkpoints/neurofusion_cnn_only_best.pt` |
| `neurofusion_no_multiscale` | 15 / 25 (Early Stop) | 9 | 0.8162 | 0.4114 | 892.81 | `artifacts/checkpoints/neurofusion_no_multiscale_best.pt` |

---

## 3. Held-Out Test Set Evaluation (`17` Unseen Patients, `630` Slices, Frozen Val Threshold = `0.70`)

| Model | Test Dice | Test IoU | Precision | Recall | Specificity | Tumor-Slice Dice | Pixel Acc (Supp.) | Params | Size (MB) | GPU Infer (ms/slice) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **U-Net (CNN Baseline)** | **0.8252** | **0.7024** | 0.9061 | **0.7575** | 0.9989 | **0.7916** | **0.9955** | 7,763,041 | 88.958 | 6.972 |
| **NeuroFusion (Hybrid CNN + Multi-Scale Transformer)** | 0.7966 | 0.6620 | **0.9365** | 0.6931 | **0.9993** | 0.7677 | 0.9951 | 13,101,753 | 150.299 | 11.057 |
| **TransUNet-Inspired (CNN + Bottleneck Transformer)** | 0.7263 | 0.5702 | 0.9263 | 0.5973 | **0.9993** | 0.6639 | 0.9938 | 7,545,057 | 86.530 | **5.884** |

---

## 4. Controlled NeuroFusion Ablation Study (`threshold = 0.70`)

| Variant | Test Dice | Test IoU | Precision | Recall | Specificity | Tumor-Slice Dice | Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Full NeuroFusion (CNN + Transformer + Multi-Scale Gated Fusion)** | **0.7966** | **0.6620** | **0.9365** | **0.6931** | **0.9993** | **0.7677** | 13,101,753 |
| **Ablation 1: CNN-Only (Residual-SE Backbone)** | 0.7764 | 0.6345 | 0.9254 | 0.6687 | 0.9992 | 0.7609 | 5,973,433 |
| **Ablation 2: CNN + Bottleneck Transformer (No Multi-Scale Fusion)** | 0.7571 | 0.6091 | 0.9134 | 0.6464 | 0.9991 | 0.7239 | 10,706,617 |

---

## 5. Scientific Analysis of Findings

1. **Why U-Net Achieved the Highest Held-Out Test Dice (`0.8252`) Despite NeuroFusion Winning Validation (`0.8482`):**
   - With `77` training patients and from-scratch initialization (no ImageNet pretraining), U-Net's strong convolutional spatial inductive bias and compact `7.76M` capacity generalized with almost zero val-to-test drop (`0.8255` val → `0.8252` test).
   - NeuroFusion achieved higher validation Dice (`0.8482`) and the highest test **Precision (`0.9365`)** and **Specificity (`0.9993`)**, but at the validation-selected `0.70` probability cutoff its predictions on unseen test margins were slightly conservative (`Recall = 0.6931` vs U-Net's `0.7575`).
2. **Why Multi-Scale Fusion Matters When Adding Transformers:**
   - Across both `TransUNet-Inspired` (`0.7263`) and `NeuroFusion Ablation 2` (`0.7571`), adding a bottleneck-only Transformer *without* multi-scale fusion degraded test generalization relative to pure CNNs (`0.7764` / `0.8252`).
   - Restoring `CrossScaleGatedFusion` in full **NeuroFusion** recovered and surpassed both ablations (**+3.95% Dice** over bottleneck-only Ablation 2, **+2.02% Dice** over Residual-SE CNN-only Ablation 1, and **+7.03% Dice** over TransUNet-Inspired).
