# Skin Cancer Detection — Training & Evaluation Results

## Experiment Overview
- **Model Architecture**: Pretrained `EfficientNet-B2` (`torchvision`) + Clinical Metadata Fusion (`age`, `sex`, `localization`)
- **Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, CUDA 12.8, PyTorch 2.11.0+cu128, AMP FP16 + TF32)
- **Image Preprocessing**: Shades of Gray color constancy, resized to `260×260`
- **Dataset Splits (Leakage-Free, Lesion-Grouped)**:
  - **HAM10000**: 10,015 unique images (grouped by `lesion_id` across train/val/test)
  - **External ISIC Archive**: 2,202 unique images → **1,437** overlapping `image_id`s removed to prevent data leakage → **765** truly unseen external images split 50/50 across `val` and `test`
  - **Train**: 7,009 images (HAM10000)
  - **Validation**: 2,386 images (2,004 HAM10000 + 382 external)
  - **Test**: 1,385 images (1,002 HAM10000 + 383 external)

---

## Training Pipeline & Adjustments

### Stage 1 — Initial Training
- **Setup**: `AdamW` (`lr=3e-4`, `weight_decay=0.01`, `betas=(0.9, 0.999)`), `OneCycleLR` (`max_lr=5e-4`, `pct_start=0.2`), Dropout (`0.35`), Class-Weighted Multi-Class Focal Loss (`gamma=2.0`, `label_smoothing=0.05`), effective batch size 32 (`batch_size=16`, `grad_accum_steps=2`), 20 epochs.
- **Best Stage 1 Checkpoint** (`models/checkpoints/stage1_best.pth`, Epoch 18):
  - Val Accuracy: **79.04%**
  - Val Macro F1: **0.7337**
  - Val Macro Precision: **0.7474**
  - Val Melanoma Recall: **64.06%**

### Stage 2 — Imbalance-Aware Decoupled Fine-Tuning
- **Adjustment during monitoring**: Unfreezing the full backbone with `logit_adjust_tau=1.0` caused overfitting (`val_loss` rose from `0.675` to `0.802`). Switched to **decoupled frozen-backbone head rebalancing** (`freeze_backbone=True`, `head_lr=1.5e-4`, `weight_decay=0.03`, `CosineAnnealingLR`, `LogitAdjustedLoss(tau=0.5)`, early stopping patience 4) with a regression guard.
- **Best Stage 2 Checkpoint** (`models/checkpoints/best_model.pth`, Epoch 3 — promoted):
  - Val Loss: **0.6520** (Epoch 2 low: `0.6490`)
  - Val Accuracy: **81.31%**
  - Val Macro F1: **0.7413**
  - Val Macro Precision: **0.7699**
  - Val Melanoma Recall: **61.83%**

### Stage 3 — Post-Hoc Threshold Tuning (Validation Set)
- **Method**: Coordinate ascent over per-class probability multipliers targeting high melanoma sensitivity (`min_melanoma_recall=0.85`).
- **Tuned Multipliers** (`models/checkpoints/thresholds.json`):
  - `akiec`: `0.25`, `bcc`: `0.25`, `bkl`: `0.25`, `df`: `1.00`, `mel`: `4.00`, `nv`: `0.25`, `vasc`: `1.00`
- **Validation Impact**:
  - Val Melanoma Recall: `61.83%` → **82.59%** (`+20.76%`)
  - Val Macro F1: `0.7412` → `0.7087`
  - Val Macro Precision: `0.7697` → `0.7651`

---

## Final Summary Metrics

| Metric | Val (Raw) | Val (Tuned) | Test (Raw) | Test (Tuned) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 81.27% | 72.88% | **76.82%** | 70.61% |
| **Balanced Accuracy** | 72.03% | 68.91% | **69.50%** | 68.03% |
| **Macro F1** | 0.7412 | 0.7087 | **0.6928** | 0.6719 |
| **Macro Precision** | 0.7697 | 0.7651 | **0.7309** | 0.6875 |
| **Melanoma (`mel`) Recall** | 61.83% | **82.59%** | 55.19% | **77.15%** |

---

## Held-Out Test Set Per-Class Breakdown (`n = 1,385`)

| Class | Support | Raw Precision | Raw Recall | Raw F1 | Tuned Precision | Tuned Recall | Tuned F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `akiec` | 37 | 0.5405 | 0.5405 | 0.5405 | 0.5517 | 0.4324 | 0.4848 |
| `bcc` | 52 | 0.7414 | 0.8269 | 0.7818 | 0.7636 | 0.8077 | 0.7850 |
| `bkl` | 112 | 0.5096 | 0.7143 | 0.5948 | 0.5648 | 0.5446 | 0.5545 |
| `df` | 14 | 1.0000 | 0.4286 | 0.6000 | 0.7000 | 0.5000 | 0.5833 |
| **`mel`** | **337** | **0.6392** | **0.5519** | **0.5924** | **0.4753** | **0.7715** | **0.5882** |
| `nv` | 819 | 0.8732 | 0.8742 | 0.8737 | 0.9338 | 0.7057 | 0.8039 |
| `vasc` | 14 | 0.8125 | 0.9286 | 0.8667 | 0.8235 | 1.0000 | 0.9032 |

---

## Saved Artifacts
- `models/checkpoints/best_model.pth` — Promoted Stage 2 multimodal checkpoint
- `models/checkpoints/stage1_best.pth` — Best Stage 1 checkpoint
- `models/checkpoints/thresholds.json` — Post-hoc tuned class multipliers & validation comparison
- `models/checkpoints/finetune_metrics.json` — Stage 2 per-epoch metrics history
- `models/checkpoints/test_evaluation.json` — Full raw & tuned test classification reports and confusion matrices

---

## Improvement 1.1 — 8-View GPU Dihedral Test-Time Augmentation (TTA)

Added [tta.py](pipelines/training/tta.py) (averaging softmax probabilities across all 8 dihedral rotations/flips on GPU) and wired it into threshold tuning, test evaluation, and the Flask inference service (`tta_views: 8`).

| Metric (Held-Out Test, `n = 1,385`) | No TTA (Raw) | 8-View TTA (Raw) | No TTA (Tuned) | 8-View TTA (Tuned) |
| :--- | :---: | :---: | :---: | :---: |
| **Test Accuracy** | 76.82% | **77.18%** (`+0.36%`) | 70.61% | **70.90%** (`+0.29%`) |
| **Test Macro F1** | 0.6928 | 0.6923 | 0.6719 | 0.6482 |
| **Test Macro Precision** | 0.7309 | 0.7032 | 0.6875 | 0.6629 |
| **Test Melanoma (`mel`) Recall** | 55.19% | 54.90% | 77.15% | **81.01%** (`+3.86%`) |
| **Val Melanoma (`mel`) Recall** | 61.83% | **62.50%** | 82.59% | **85.04%** *(meets ≥85% target)* |

---

## Improvements 1 + 2 + 3 — Model Soup + 12-View Multi-Scale TTA + Temperature Scaling & Logit-Bias Tuning

- **Model Soup** ([model_soup.py](pipelines/training/model_soup.py)): Blended `25% stage1_best.pth + 75% stage2_best.pth` (`alpha=0.25`), beating both individual checkpoints on validation (`Val F1: 0.7415 → 0.7432`) and saved to `models/checkpoints/soup_model.pth` & `models/checkpoints/best_model.pth`.
- **12-View Multi-Scale TTA** ([tta.py](pipelines/training/tta.py)): 8 dihedral views + 4 center-cropped (`0.88×`) zoomed views averaging **raw logits**.
- **Temperature Scaling + Additive Logit-Bias Tuning** ([threshold_tuning.py](pipelines/training/threshold_tuning.py)): Fitted `T = 1.4639` on validation logits (reducing Val NLL from **`0.5287 → 0.4837`**) and optimized smooth unclipped logit biases (`mel: +1.357`, `df: +0.732`, `bcc: -0.143`, `bkl: -0.393`, `vasc: -0.393`, `nv: -0.518`, `akiec: -0.643`).

| Metric | Val (Baseline) | Val (Soup + MS-TTA + Calib) | Test (8-View TTA) | Test (Soup + MS-TTA + Calib) |
| :--- | :---: | :---: | :---: | :---: |
| **Raw Accuracy** | 81.27% | **82.36%** (`+1.09%`) | **77.18%** | 76.90% |
| **Raw Balanced Accuracy** | 72.03% | **73.81%** (`+1.78%`) | 69.50% | 69.14% |
| **Raw Macro F1** | 0.7412 | **0.7558** (`+1.46%`) | 0.6923 | 0.6914 |
| **Raw Macro Precision** | 0.7697 | **0.7829** (`+1.32%`) | 0.7032 | **0.7202** (`+1.70%`) |
| **Tuned Macro F1** | 0.7050 | **0.7297** (`+2.47%`) | 0.6482 | **0.6587** (`+1.05%`) |
| **Tuned Macro Precision** | 0.7651 | **0.7733** (`+0.82%`) | 0.6629 | **0.6674** (`+0.45%`) |
| **Tuned Melanoma Recall** | 85.04% | **85.27%** | **81.01%** | 78.34% |

---

## Improvement 4 — Stage 2 with 40% Unknown-Vector Metadata Dropout

- **Change**: During frozen-backbone Stage 2 fine-tuning (`metadata_dropout_prob: 0.40`), 40% of training samples had their clinical metadata randomly replaced with the exact encoded `unknown` vector produced by external ISIC images.
- **Calibration**: Fitted `T = 1.5810`, achieving our **lowest validation NLL yet (`0.4729`)** and **highest validation accuracy (`82.77%`)**, **highest tuned validation F1 (`0.7338`)**, **highest test raw accuracy (`77.55%`)**, and **highest test raw melanoma recall (`57.27%`)**.

| Metric | Val (Prev MS-TTA + Calib) | Val (+40% Meta-Drop) | Test (Prev MS-TTA + Calib) | Test (+40% Meta-Drop) |
| :--- | :---: | :---: | :---: | :---: |
| **Calibrated NLL** | 0.4837 | **0.4729** *(best)* | — | — |
| **Raw Accuracy** | 82.36% | **82.77%** *(best)* | 76.90% | **77.55%** *(best)* |
| **Raw Balanced Accuracy** | 73.81% | **73.85%** *(best)* | 69.14% | 68.53% |
| **Raw Melanoma Recall** | 58.26% | **64.06%** (`+5.80%`) | 50.45% | **57.27%** (`+6.82%`) |
| **Tuned Accuracy** | 73.93% | **74.64%** (`+0.71%`) | 70.11% | **70.18%** |
| **Tuned Balanced Accuracy** | 71.72% | **73.37%** (`+1.65%`) | — | — |
| **Tuned Macro F1** | 0.7297 | **0.7338** *(best)* | 0.6587 | 0.6552 |
| **Tuned Melanoma Recall** | **85.27%** | 85.04% | 78.34% | **79.23%** (`+0.89%`) |
