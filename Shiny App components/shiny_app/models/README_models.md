# Model weight files

Place trained weights in this folder using **exact filenames** below. The submission copy may use symbolic links to the parent `Shiny_Interactive/models/` tree during development.

| File | Model | Framework | Approx. size |
|------|--------|-----------|--------------|
| `efficientnet_best.keras` | EfficientNetB0 | TensorFlow/Keras | ~31 MB |
| `simple_cnn.keras` | Simple CNN | TensorFlow/Keras | ~1.5 MB |
| `deeper_cnn.keras` | Deeper CNN | TensorFlow/Keras | ~56 MB |
| `resnet18_checkpoint.pt` | ResNet18 | PyTorch | ~43 MB |
| `densenet121_checkpoint.pt` | DenseNet121 | PyTorch | ~27 MB |

## Default app model

**EfficientNetB0** (`efficientnet_best.keras`) is required for the full live-demo experience including Grad-CAM.

## Missing files

If a file is absent, the app still launches. That model appears in the selector but shows a warning; predictions are disabled until the file is added.

## Git / submission

Weight files are large. For Git submission, either:

- omit binaries and document download/copy instructions, or  
- provide a separate zip with `models/` only.

Do not commit credentials or absolute paths.

## Source checkpoints (development)

From the main project repository:

- `models/efficientnetb0/efficientnet_best.keras` → `efficientnet_best.keras`
- `models/simple_cnn/simple_cnn_best.keras` → `simple_cnn.keras`
- `models/deeper_cnn/exp3_deeper_cnn_tf.keras` → `deeper_cnn.keras`
- `models/resnet18/resnet18_best.pt` → `resnet18_checkpoint.pt`
- `models/densenet121/densenet121_best.pt` → `densenet121_checkpoint.pt`

Run `bash scripts/prepare_submission.sh` from `shiny_app/` to refresh symlinks.
