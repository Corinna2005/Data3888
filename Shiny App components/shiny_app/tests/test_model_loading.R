#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly = FALSE)
f <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(f)) normalizePath(file.path(dirname(f[1]), ".."), mustWork = TRUE) else normalizePath("..", mustWork = TRUE)
setwd(root)
source(file.path(root, "R", "validation_helpers.R"))
source(file.path(root, "R", "model_loader.R"))
set_app_root(root)

stopifnot(model_available("EfficientNetB0") || !is.na(model_weight_path("EfficientNetB0")))
avail <- list_available_models()
message("Available models: ", paste(avail, collapse = ", "))
stopifnot("EfficientNetB0" %in% avail || length(avail) == 0)

for (m in MODEL_DISPLAY_NAMES) {
  p <- model_weight_path(m)
  if (!is.na(p)) {
    stopifnot(file.exists(p))
    stopifnot(file.info(p)$size > 1000)
  }
}

message("test_model_loading.R: OK")
