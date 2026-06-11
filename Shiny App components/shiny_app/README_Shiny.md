# Image21 Shiny App

## Purpose

This app demonstrates CNN-based classification of **100 × 100** H&E breast cancer image patches into three grouped categories:

- **Early Tumour** (DCIS_1, DCIS_2)
- **Invasive Tumour** (Invasive_Tumor)
- **Immune** (CD8+ T cells, macrophages)

## Important disclaimer

**Research and education only.** Not for clinical diagnosis. Model output scores are softmax values and are **not** calibrated clinical probabilities.

## Folder structure

| Path | Role |
|------|------|
| `app.R` | Shiny UI and server |
| `config.yml` | Metrics table text, disclaimers, evaluation notes |
| `R/` | Model loading, preprocessing, prediction, Grad-CAM, plots, validation |
| `python/` | TensorFlow/PyTorch inference bridge |
| `models/` | Weight files (see `models/README_models.md`) |
| `example_images/` | Reference demonstration patches |
| `www/` | CSS and screenshot |
| `outputs/` | Optional runtime outputs (not required to run) |
| `tests/` | Lightweight checks |

## Requirements

### R (≥ 4.1 recommended)

Install packages:

```r
install.packages(c(
  "shiny", "bslib", "ggplot2", "DT", "htmltools", "scales",
  "yaml", "jsonlite", "png", "jpeg"
))
```

Optional: `magick` (image resize), `here` (path helpers).

### Python (for live inference)

- Python 3.9+
- TensorFlow 2.x (EfficientNetB0, Simple CNN, Deeper CNN)
- PyTorch + torchvision (ResNet18, DenseNet121)
- NumPy, Pillow

Use the project virtual environment:

```bash
cd shiny_app
python3 -m venv .venv
.venv/bin/pip install -r requirements_shiny.txt
```

Or point to the parent repo `.venv` (the app checks `../.venv` automatically).

## How to run

1. Open R or RStudio.
2. Set working directory to **`shiny_app/`** (the folder containing `app.R`).
3. Install R packages (above).
4. Place model files in `models/` (see `models/README_models.md`).
5. Run:

```r
shiny::runApp()
```

Or from the terminal:

```bash
cd /path/to/shiny_app
Rscript -e "shiny::runApp()"
```

## Model files

Expected filenames in `models/`:

- `efficientnet_best.keras` — **default** live model + Grad-CAM
- `simple_cnn.keras`
- `deeper_cnn.keras`
- `resnet18_checkpoint.pt`
- `densenet121_checkpoint.pt`

## Example images

Reference patches under `example_images/` are **internal labelled examples** for demonstration. They are not external validation cases.

## Known limitations

- No external clinical validation
- Patch-level only (not whole-slide imaging)
- Limited source diversity
- Grad-CAM available for TensorFlow models in this build; message shown otherwise
- Softmax scores are not diagnostic probabilities

## Troubleshooting

| Problem | Fix |
|---------|-----|
| App opens but prediction fails | Check `models/efficientnet_best.keras` exists; run `python python/inference.py --model efficientnetb0 --image example_images/early_tumour/sample_early_tumour.png` |
| Python not found | Create `.venv` or install Python 3; see `requirements_shiny.txt` |
| Wrong colours / size | Upload 100×100 RGB PNG/JPEG; app resizes when `magick` is installed |
| Model missing | Copy weights per `models/README_models.md` or run `bash scripts/prepare_submission.sh` from a full clone |

## Tests

```bash
cd shiny_app
Rscript tests/test_app_inputs.R
Rscript tests/test_model_loading.R
Rscript tests/test_prediction_format.R
```

## Parent project

Full training, manifests, and extended tabs live in the repository root `Shiny_Interactive/`. This folder is the **submission-ready** subset.
