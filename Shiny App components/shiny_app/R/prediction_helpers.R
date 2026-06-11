#' Run inference and format structured prediction output.
NULL

run_python_inference <- function(image_path, model_name, heatmap_path = NULL) {
  if (!python_inference_ready()) {
    warning("Python inference environment not available.")
    return(NULL)
  }
  if (!model_available(model_name)) {
    warning(model_status_message(model_name))
    return(NULL)
  }

  py <- python_executable()
  slug <- MODEL_SLUGS[[model_name]]
  json_out <- tempfile(fileext = ".json")

  img_q <- shQuote(normalizePath(image_path, winslash = "/", mustWork = FALSE))
  json_q <- shQuote(json_out)
  cmd <- paste(
    shQuote(py),
    shQuote(inference_script_path()),
    "--image", img_q,
    "--model", slug,
    "--json-out", json_q
  )
  if (!is.null(heatmap_path) && nzchar(heatmap_path)) {
    cmd <- paste(cmd, "--heatmap", shQuote(normalizePath(heatmap_path, winslash = "/", mustWork = FALSE)))
  }

  env <- paste0("PYTHONPATH=", shQuote(python_dir(), type = "cmd"), " TF_CPP_MIN_LOG_LEVEL=2")
  status <- system(paste(env, cmd), ignore.stdout = TRUE, ignore.stderr = TRUE)
  if (status != 0 || !file.exists(json_out)) {
    if (file.exists(json_out)) unlink(json_out)
    return(NULL)
  }
  txt <- paste(readLines(json_out, warn = FALSE), collapse = "\n")
  unlink(json_out)
  if (!nzchar(txt)) {
    return(NULL)
  }
  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    warning("Package 'jsonlite' required to parse inference output.")
    return(NULL)
  }
  tryCatch(jsonlite::fromJSON(txt), error = function(e) NULL)
}

format_prediction_result <- function(raw, model_name, input_image_name, checkpoint_path = NA_character_) {
  if (is.null(raw)) {
    return(NULL)
  }
  scores <- c(
    score_early = as.numeric(raw$prob_early_tumour),
    score_invasive = as.numeric(raw$prob_invasive_tumour),
    score_immune = as.numeric(raw$prob_immune)
  )
  predicted <- as.character(raw$predicted_class)
  if (!predicted %in% APP_CLASS_NAMES) {
    idx <- which.max(scores)
    predicted <- APP_CLASS_NAMES[idx]
  }

  list(
    predicted_label = predicted,
    score_early = scores[["score_early"]],
    score_invasive = scores[["score_invasive"]],
    score_immune = scores[["score_immune"]],
    model_name = model_name,
    checkpoint_id = checkpoint_path %||% model_weight_path(model_name),
    input_image_name = input_image_name,
    timestamp = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
    heatmap_path = raw$heatmap_path %||% NA_character_,
    gradcam_available = isTRUE(raw$gradcam)
  )
}

run_prediction <- function(image_path, model_name, with_heatmap = FALSE) {
  heatmap_path <- NULL
  if (isTRUE(with_heatmap) && model_supports_gradcam(model_name)) {
    heatmap_path <- tempfile(fileext = ".png")
  }
  raw <- run_python_inference(image_path, model_name, heatmap_path)
  fmt <- format_prediction_result(
    raw,
    model_name,
    basename(image_path),
    model_weight_path(model_name)
  )
  if (is.null(fmt)) {
    return(NULL)
  }
  fmt
}

scores_data_frame <- function(pred) {
  data.frame(
    Class = APP_CLASS_NAMES,
    `Model output score` = c(pred$score_early, pred$score_invasive, pred$score_immune),
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
}

reference_case_paths <- function() {
  list(
    `Sample Early Tumour` = list(
      path = app_path("example_images", "early_tumour", "sample_early_tumour.png"),
      label = "Early Tumour"
    ),
    `Sample Invasive Tumour` = list(
      path = app_path("example_images", "invasive_tumour", "sample_invasive_tumour.png"),
      label = "Invasive Tumour"
    ),
    `Sample Immune` = list(
      path = app_path("example_images", "immune", "sample_immune.png"),
      label = "Immune"
    )
  )
}
