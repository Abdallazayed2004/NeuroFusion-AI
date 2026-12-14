# Experimental Methodology

## 1. Problem Formulation
Binary 2D semantic segmentation of low-grade glioma (LGG) tumor regions on axial brain MRI slices:
given an input slice $X \in \mathbb{R}^{3 \times 256 \times 256}$ (pre-contrast, FLAIR, and post-contrast sequences), predict pixel-wise tumor probabilities $\hat{Y} \in [0, 1]^{1 \times 256 \times 256}$.

## 2. Dataset & Leakage-Free Splitting
- **Source:** TCIA LGG MRI Segmentation Dataset (`mateuszbuda/lgg-mri-segmentation`), comprising 110 TCGA patients and 3,929 paired MRI/mask slices.
- **Patient-Level Split:** Stratified 70% / 15% / 15% split (`seed = 42`) grouped strictly by canonical patient `case_id` (77 train / 16 val / 17 test patients).
- **Automated Leakage Verification:** `src/data/validation.py` asserts empty intersection across train, validation, and test `case_id` and `patient_id` sets prior to any training or evaluation.

## 3. Preprocessing & Augmentation
- **Identical Base Pipeline:** All models receive identical `256 × 256` inputs normalized per channel over non-zero brain pixels (z-score clipped to `[-5, 5]` and scaled to `[0, 1]`), with nearest-neighbor resizing and `{0, 1}` binarization for masks.
- **Training-Only Augmentation:** Horizontal flip (`p=0.5`), mild affine scaling/translation/rotation (`±12°`), mild elastic deformation (`p=0.25`), and brightness/contrast jitter (`p=0.5`). Validation and test data are never augmented.
- **Class Imbalance Mitigation:** Foreground-aware weighted random sampling (`p_fg = 0.65`) on the training loader only, paired with combined BCE + Soft Dice loss.

## 4. Loss Function & Optimization
$$\mathcal{L} = 0.5 \cdot \mathcal{L}_{\text{BCEWithLogits}} + 0.5 \cdot \left(1 - \frac{2 \sum_i p_i y_i + \epsilon}{\sum_i p_i + \sum_i y_i + \epsilon}\right)$$
Trained with `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), 2-epoch linear warmup + cosine decay, gradient norm clipping (`1.0`), AMP (`fp16` on CUDA), and early stopping (`patience = 6` on validation Dice).

## 5. Evaluation & Threshold Convention
- Threshold optimization sweeps `[0.30, ..., 0.70]` on **validation patients only**, freezes the optimal threshold, and evaluates once on held-out test patients.
- Metrics reported: Global micro Dice, IoU, Precision, Recall, Specificity, F1, supplementary Pixel Accuracy, Mean All-Slice Dice (empty-mask convention: `both_empty = 1.0`, `GT empty & Pred non-empty = 0.0`), and **Tumor-Positive Slice Dice** (`gt.sum() > 0`).
