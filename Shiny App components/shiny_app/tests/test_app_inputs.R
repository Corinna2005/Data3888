#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly = FALSE)
f <- sub("^--file=", "", args[grep("^--file=", args)])
root <- if (length(f)) normalizePath(file.path(dirname(f[1]), ".."), mustWork = TRUE) else normalizePath("..", mustWork = TRUE)
setwd(root)
source(file.path(root, "R", "validation_helpers.R"))
source(file.path(root, "R", "model_loader.R"))
set_app_root(root)

stopifnot(dir.exists(app_path("R")))
stopifnot(file.exists(app_path("config.yml")))
stopifnot(length(ALLOWED_IMAGE_EXT) >= 2)

err <- validate_uploaded_file(NULL)
stopifnot(!is.null(err))

source(file.path(root, "R", "gradcam_helpers.R"))
source(file.path(root, "R", "prediction_helpers.R"))
refs <- reference_case_paths()
stopifnot(length(refs) == 3)
for (nm in names(refs)) {
  stopifnot(file.exists(refs[[nm]]$path))
}

message("test_app_inputs.R: OK")
