# NeuroFusion AI — System & Model Architecture

## 1. End-to-End Data & Inference Flow

```
Raw TCIA LGG Dataset (110 patients, 3,929 slices × 256×256×3)
   └─▶ Patient-Level Stratified Split (70% Train / 15% Val / 15% Test, seed=42)
        └─▶ Automated Leakage Check (zero case_id or patient_id overlap)
             └─▶ Preprocessing (256×256, per-channel non-zero z-score -> [0,1], NN mask)
                  ├─▶ Train Only: Albumentations (HFlip, Affine, Elastic, Brightness/Contrast) + Foreground Oversampling (0.65)
                  └─▶ Model Training (BCE+Dice, AdamW, Cosine Warmup, AMP, Early Stopping)
                       └─▶ Validation Threshold Freeze ─▶ Held-Out Test Evaluation ─▶ Streamlit App
```

## 2. Model 1: U-Net (CNN Baseline)

- **Reference:** Ronneberger et al., *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- **Encoder:** 4 stages (`32 -> 64 -> 128 -> 256`) using `DoubleConv` (`Conv2d(3×3) -> BatchNorm2d -> ReLU` × 2) and `MaxPool2d(2)`.
- **Bottleneck:** `DoubleConv(256 -> 512)` at `16×16`.
- **Decoder:** `ConvTranspose2d(stride=2)` upsampling + skip concatenation + `DoubleConv`, ending with `Conv2d(1×1)` logit map `(B, 1, 256, 256)`.

## 3. Model 2: TransUNet-Inspired (CNN + Bottleneck Transformer)

- **Reference:** Inspired by Chen et al., *TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation*, 2021 (lightweight 2D adaptation trained from scratch).
- **Stage Tensor Flow (`256×256` input):**
  1. `enc1`: `(B, 32, 256, 256)`
  2. `enc2`: `(B, 64, 128, 128)`
  3. `enc3`: `(B, 128, 64, 64)`
  4. `enc4`: `(B, 256, 32, 32)`
  5. `cnn_bottleneck`: `(B, 256, 16, 16)`
  6. `token_proj + flatten`: `(B, 256, 256)` (`256` spatial tokens of dim `256`) + learnable 2D positional embeddings
  7. `TransformerEncoderBlock × 4`: Pre-LN `MultiheadAttention` (`8` heads) + GELU FFN (`mlp_ratio=2.0`)
  8. `reshape + reconstruct_proj`: `(B, 256, 16, 16)`
  9. `up4..up1`: U-Net skip decoder -> `(B, 1, 256, 256)`

## 4. Model 3: NeuroFusion (Custom Hybrid CNN–Transformer)

- **A. Residual-SE CNN Encoder (`ResidualSEBlock`):** Adds residual skip connections and Squeeze-and-Excitation channel recalibration (Hu et al., 2018) so the network emphasizes diagnostic MRI sequences (e.g., FLAIR vs pre/post-contrast).
- **B. Global Transformer Context Encoder:** 4 Pre-LN `MultiheadAttention` blocks over `16×16` bottleneck tokens capture long-range bilateral hemisphere symmetry and distant context.
- **C. Cross-Scale Gated Fusion (`CrossScaleGatedFusion`):** Unlike bottleneck-only hybrids, NeuroFusion projects the global Transformer representation `g_map` and fuses it into both the bottleneck and higher-resolution skip maps (`enc4` at `32×32`, `enc3` at `64×64`) using a learned spatial-channel gate `σ(W_g([F_local, F_global_up]))`.
- **D. Progressive Bilinear Decoder:** Bilinear upsampling + `3×3` conv + `ResidualSEBlock` refinement avoids transposed-convolution checkerboard artifacts.
