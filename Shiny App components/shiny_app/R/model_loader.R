#' Model file discovery and availability (relative paths under shiny_app/models/).
NULL

MODEL_DISPLAY_NAMES <- c(
  "Simple CNN",
  "Deeper CNN",
  "EfficientNetB0",
  "ResNet18",
  "DenseNet121"
)

DEFAULT_MODEL <- "EfficientNetB0"

MODEL_WEIGHT_FILES <- c(
  "Simple CNN" = "simple_cnn.keras",
  "Deeper CNN" = "deeper_cnn.keras",
  "EfficientNetB0" = "efficientnet_best.keras",
  "ResNet18" = "resnet18_checkpoint.pt",
  "DenseNet121" = "densenet121_checkpoint.pt"
)

MODEL_SLUGS <- c(
  "Simple CNN" = "simple_cnn",
  "Deeper CNN" = "deeper_cnn",
  "EfficientNetB0" = "efficientnetb0",
  "ResNet18" = "resnet18",
  "DenseNet121" = "densenet121"
)

model_weight_path <- function(model_name) {
  fname <- MODEL_WEIGHT_FILES[[model_name]]
  if (is.null(fname) || !nzchar(fname)) {
    return(NA_character_)
  }
  path <- app_path("models", fname)
  if (file.exists(path) && file.info(path)$size > 1000) {
    return(normalizePath(path, winslash = "/", mustWork = FALSE))
  }
  NA_character_
}

model_available <- function(model_name) {
  !is.na(model_weight_path(model_name))
}

list_available_models <- function() {
  MODEL_DISPLAY_NAMES[vapply(MODEL_DISPLAY_NAMES, model_available, logical(1))]
}

model_status_message <- function(model_name) {
  if (model_available(model_name)) {
    return(NULL)
  }
  paste0(
    "Model file not available in this submission copy (expected: models/",
    MODEL_WEIGHT_FILES[[model_name]],
    ")."
  )
}

python_dir <- function() {
  app_path("python")
}

python_executable <- function() {
  # Do not resolve symlinks — normalizePath would break venv site-packages.
  venv_py <- app_path(".venv", "bin", "python")
  if (file.exists(venv_py)) {
    return(venv_py)
  }
  venv_win <- app_path(".venv", "Scripts", "python.exe")
  if (file.exists(venv_win)) {
    return(venv_win)
  }
  parent_venv <- app_path("..", ".venv", "bin", "python")
  if (file.exists(parent_venv)) {
    return(parent_venv)
  }
  py <- Sys.which("python3")
  if (nzchar(py)) {
    return(normalizePath(py, winslash = "/", mustWork = FALSE))
  }
  ""
}

python_inference_ready <- function() {
  nzchar(python_executable()) &&
    file.exists(app_path("python", "inference.py"))
}

inference_script_path <- function() {
  app_path("python", "inference.py")
}
