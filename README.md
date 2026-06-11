# Breast Cancer Histopathology Classification

Automated classification of H&E stained breast tissue patches using deep learning. Trained and evaluated five CNN architectures across two classification tasks on 78,789 histopathology images.

---

## Overview

This project classifies 100×100px haematoxylin and eosin (H&E) stained breast tissue patches into:

- **3-class** (clinical grouping): Early Tumour, Invasive Tumour, Immune
- **6-class** (fine-grained): DCIS_1, DCIS_2, Invasive_Tumor, CD8+_T_Cells, Macrophages_1, Macrophages_2

### Results (3-Class)

| Model | Test Accuracy | Macro F1 |
|---|---|---|
| ResNet18 | 88.65% | 0.8796 |
| EfficientNetB0 | 87.57% | 0.8686 |
| Deeper CNN | 85.10% | 0.843 |
| DenseNet121 | 82.86% | — |
| Simple CNN | 82.30% | 0.813 |

---

## Project Structure

```
dataset_biomed/
├── data/                          # Raw images (6 class subfolders)
│   ├── DCIS_1/
│   ├── DCIS_2/
│   ├── Invasive_Tumor/
│   ├── CD8+_T_Cells/
│   ├── Macrophages_1/
│   └── Macrophages_2/
└── splits/                        # Train/val/test split (auto-generated)
    ├── train/
    ├── val/
    └── test/

# Notebooks
simple_cnn_classifier.ipynb        # Simple CNN — 3-class
deeper_cnn_classifier.ipynb        # Deeper CNN — 3-class
efficientnet_classifier.ipynb      # EfficientNetB0 — 3-class (+ GradCAM, t-SNE)
densenet_3class.ipynb              # DenseNet121 — 3-class (+ GradCAM, t-SNE)
simple_cnn_6class.ipynb            # Simple CNN — 6-class (+ t-SNE)
efficientnet_6class.ipynb          # EfficientNetB0 — 6-class (+ GradCAM)
```

---

## Setup

**Requirements:** macOS with Apple Silicon recommended (tested on M5). TensorFlow with Metal GPU acceleration.

```bash
# Create and activate virtual environment
python3.11 -m venv ~/Desktop/ml_env
source ~/Desktop/ml_env/bin/activate

# Install dependencies
pip install tensorflow==2.16.2 tensorflow-metal
pip install scikit-learn matplotlib pillow jupyter
pip install umap-learn   # optional, for UMAP visualisation
```

**Launch a notebook:**
```bash
cd ~/Desktop
source ml_env/bin/activate
jupyter notebook simple_cnn_classifier.ipynb
```

---

## Key Design Decisions

**Class imbalance** — the dataset is heavily skewed (Invasive_Tumor ~38%, Macrophages_2 <2%). Addressed using `tf.data.Dataset.sample_from_datasets()` with equal weights, drawing 1/3 per clinical group (3-class) or 1/6 per class (6-class) at every training step. No `class_weight` is passed to `model.fit()`.

**Augmentation** — rotation (±25%) and horizontal/vertical flip only. Brightness and contrast augmentation were excluded to preserve the H&E stain colour ratio, which is a primary visual cue for cell type discrimination.

**Label smoothing (0.1)** — applied to all models to prevent a zero-gradient symmetry trap that occurs when balanced batches meet uniform initial predictions.

**Transfer learning** — pretrained models (EfficientNetB0, DenseNet121) use a two-phase training strategy: Phase 1 trains the head only with the backbone frozen, Phase 2 fine-tunes the top layers at a lower learning rate.

**Fixed split** — all models share the same 70/15/15 train/val/test split (seed=42), saved to disk on first run and reused by all subsequent notebooks.

---

## Reproducibility

All notebooks are fully self-contained and reproducible:
1. Place the raw dataset at `~/Desktop/dataset_biomed/data/` with one subfolder per class
2. Run any notebook top-to-bottom — the split is created automatically on first run and skipped on subsequent runs
3. Outputs (model checkpoints, plots) are saved to `~/Desktop/dataset_biomed/`

---

## Environment

- Python 3.11
- TensorFlow 2.16.2 + tensorflow-metal
- scikit-learn
- matplotlib
- Pillow
- umap-learn (optional)
