# NeuroFusion AI Experimental Results Report

## Dataset Summary
- Dataset: LGG MRI Segmentation (TCIA)
- Total Patients: 110
- Total Slices: 3929
- Tumor-Positive Slices: 1373 (34.95%)

## Held-Out Test Set Model Comparison
| Model | Threshold | Test Dice | Test IoU | Precision | Recall | Specificity | Params | Inference (ms/slice) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| U-Net (CNN Baseline) | 0.70 | 0.8252 | 0.7024 | 0.9061 | 0.7575 | 0.9989 | 7,763,041 | 6.97 |
| NeuroFusion (Hybrid CNN + Multi-Scale Transformer Fusion) | 0.70 | 0.7966 | 0.6620 | 0.9365 | 0.6931 | 0.9993 | 13,101,753 | 11.06 |
| TransUNet-Inspired (CNN + Bottleneck Transformer) | 0.70 | 0.7263 | 0.5702 | 0.9263 | 0.5973 | 0.9993 | 7,545,057 | 5.88 |

## Ablation Study Results
| Variant | Test Dice | Test IoU | Precision | Recall | Params |
|---|---:|---:|---:|---:|---:|
| NeuroFusion (Hybrid CNN + Multi-Scale Transformer Fusion) | 0.7966 | 0.6620 | 0.9365 | 0.6931 | 13,101,753 |
| NeuroFusion Ablation 1: CNN-Only (Residual SE Backbone) | 0.7764 | 0.6345 | 0.9254 | 0.6687 | 5,973,433 |
| NeuroFusion Ablation 2: CNN + Bottleneck Transformer (No Multi-Scale Fusion) | 0.7571 | 0.6091 | 0.9134 | 0.6464 | 10,706,617 |
