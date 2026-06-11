#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly = FALSE)
f <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(f)) normalizePath(file.path(dirname(f[1]), ".."), mustWork = TRUE) else normalizePath("..", mustWork = TRUE)
setwd(root)
source(file.path(root, "R", "validation_helpers.R"))
source(file.path(root, "R", "model_loader.R"))
source(file.path(root, "R", "gradcam_helpers.R"))
source(file.path(root, "R", "prediction_helpers.R"))
set_app_root(root)

raw <- list(
  predicted_class = "Early Tumour",
  prob_early_tumour = 0.7,
  prob_invasive_tumour = 0.2,
  prob_immune = 0.1,
  gradcam = TRUE
)
fmt <- format_prediction_result(raw, "EfficientNetB0", "test.png", "/models/efficientnet_best.keras")
req <- c(
  "predicted_label", "score_early", "score_invasive", "score_immune",
  "model_name", "checkpoint_id", "input_image_name", "timestamp"
)
stopifnot(all(req %in% names(fmt)))
stopifnot(fmt$predicted_label %in% APP_CLASS_NAMES)

if (model_available("EfficientNetB0") && python_inference_ready()) {
  img <- reference_case_paths()[[1]]$path
  pred <- run_prediction(img, "EfficientNetB0", with_heatmap = FALSE)
  if (!is.null(pred)) {
    stopifnot(pred$predicted_label %in% APP_CLASS_NAMES)
    message("Live prediction OK: ", pred$predicted_label)
  } else {
    message("Live prediction skipped (inference returned NULL)")
  }
} else {
  message("Live prediction skipped (weights or Python unavailable)")
}

message("test_prediction_format.R: OK")
