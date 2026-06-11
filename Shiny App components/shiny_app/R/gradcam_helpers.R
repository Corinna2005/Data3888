#' Grad-CAM availability and display helpers.
NULL

gradcam_supported_models <- function() {
  cfg <- load_app_config()
  m <- cfg$app$gradcam_models %||% c("EfficientNetB0", "Simple CNN", "Deeper CNN")
  m[m %in% MODEL_DISPLAY_NAMES]
}

model_supports_gradcam <- function(model_name) {
  model_name %in% gradcam_supported_models() && model_available(model_name)
}

gradcam_status_ui <- function(model_name) {
  cfg <- load_app_config()
  explanation <- cfg$text$gradcam_explanation %||% ""
  if (model_supports_gradcam(model_name)) {
    return(tags$div(
      class = "help-block",
      tags$p(explanation),
      tags$p(tags$em(cfg$text$softmax_note %||% ""))
    ))
  }
  tags$div(
    class = "alert alert-warning",
    cfg$text$gradcam_unavailable %||%
      "Grad-CAM is currently available only for the EfficientNetB0 workflow in this app."
  )
}
