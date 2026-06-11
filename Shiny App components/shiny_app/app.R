# Image21 — DATA3888 submission Shiny app
# Run from shiny_app/: shiny::runApp()  or  R -e "setwd('shiny_app'); shiny::runApp()"

source_app_modules <- function() {
  r_dir <- file.path(getwd(), "R")
  files <- c(
    "validation_helpers.R",
    "model_loader.R",
    "preprocessing.R",
    "gradcam_helpers.R",
    "prediction_helpers.R",
    "plotting_helpers.R"
  )
  for (f in files) {
    source(file.path(r_dir, f), local = FALSE)
  }
}

if (file.exists("app.R")) {
  set_app_root(getwd())
} else {
  set_app_root()
}
source_app_modules()

required_pkgs <- c("shiny", "bslib", "ggplot2", "DT", "htmltools", "scales", "yaml", "jsonlite")
missing_pkgs <- required_pkgs[!vapply(required_pkgs, requireNamespace, quietly = TRUE, FUN.VALUE = logical(1))]
if (length(missing_pkgs)) {
  stop(
    "Install required packages: ",
    paste(missing_pkgs, collapse = ", "),
    "\nSee README_Shiny.md"
  )
}

cfg <- load_app_config()
app_title <- cfg$app$title %||% "Image21 Breast Cancer H&E Patch Classifier"
app_subtitle <- cfg$app$subtitle %||% "Research and education prototype — not for clinical diagnosis"
disclaimer_txt <- cfg$text$disclaimer %||%
  "This app is for research and education only. It is not a diagnostic device."

available_models <- list_available_models()
default_model <- if (DEFAULT_MODEL %in% available_models) {
  DEFAULT_MODEL
} else if (length(available_models)) {
  available_models[1]
} else {
  DEFAULT_MODEL
}

ui <- bslib::page_navbar(
  title = tags$div(
    class = "app-brand",
    tags$span(class = "app-brand-title", app_title),
    tags$span(class = "app-brand-sub", app_subtitle)
  ),
  theme = bslib::bs_theme(
    version = 5,
    bootswatch = "flatly",
    primary = "#1b2a4a",
    base_font = bslib::font_google("Source Sans 3")
  ),
  id = "main_nav",
  fillable = TRUE,
  tags$head(tags$link(rel = "stylesheet", href = "styles.css")),
  footer = tags$footer(
    class = "site-footer",
    tags$p(class = "disclaimer-footer", disclaimer_txt)
  ),

  bslib::nav_panel(
    "Classify Patch",
    value = "classify",
    bslib::layout_sidebar(
      sidebar = bslib::sidebar(
        width = 360,
        tags$h4("Input"),
        fileInput(
          "upload",
          "Upload H&E patch (PNG/JPEG)",
          accept = c("image/png", "image/jpeg", ".png", ".jpg", ".jpeg")
        ),
        selectInput(
          "reference_case",
          "Reference example (optional)",
          choices = c(
            "— None —" = "",
            names(reference_case_paths())
          )
        ),
        tags$p(class = "help-block", cfg$text$reference_cases_note %||% ""),
        selectInput(
          "model",
          "Model",
          choices = stats::setNames(MODEL_DISPLAY_NAMES, MODEL_DISPLAY_NAMES),
          selected = default_model
        ),
        checkboxInput("request_gradcam", "Show Grad-CAM overlay (if available)", value = TRUE),
        actionButton("predict_btn", "Run classification", class = "btn-primary btn-lg"),
        tags$hr(),
        tags$p(class = "help-block", tags$strong("Note:"), " ", cfg$text$softmax_note %||% "")
      ),
      tags$div(
        class = "classify-main",
        uiOutput("classify_status"),
        fluidRow(
          column(
            6,
            tags$h4("Input patch"),
            imageOutput("patch_preview", height = "320px"),
            uiOutput("reference_label_ui")
          ),
          column(
            6,
            tags$h4("Model output"),
            uiOutput("prediction_summary"),
            tableOutput("scores_table"),
            uiOutput("gradcam_note")
          )
        ),
        fluidRow(
          column(
            12,
            tags$h4("Visual explanation"),
            fluidRow(
              column(6, imageOutput("heatmap_original", height = "280px")),
              column(6, imageOutput("heatmap_overlay", height = "280px"))
            )
          )
        ),
        tags$div(class = "disclaimer-box", tags$p(disclaimer_txt))
      )
    )
  ),

  bslib::nav_panel(
    "Model Comparison",
    value = "compare",
    tags$div(
      class = "tab-panel-pad",
      tags$p(cfg$text$resnet_efficientnet_note %||% ""),
      tags$p(
        class = "metrics-split-note",
        tags$strong("Evaluation split: "),
        cfg$evaluation$split_label %||% ""
      ),
      tags$p(cfg$evaluation$metrics_note %||% ""),
      DT::dataTableOutput("metrics_table"),
      tags$br(),
      plotOutput("metrics_plot", height = "360px"),
      tags$hr(),
      tags$p(cfg$text$model_ranking_note %||% "")
    )
  ),

  bslib::nav_panel(
    "How It Works",
    value = "how",
    tags$div(
      class = "tab-panel-pad",
      tags$h3("Pipeline overview"),
      tags$ol(
        tags$li(tags$strong("Input:"), " 100 × 100 RGB H&E image patch."),
        tags$li(tags$strong("Preprocessing:"), " Resize to 100 × 100 if needed; model-specific scaling (see below)."),
        tags$li(tags$strong("Inference:"), " Convolutional neural network outputs three softmax scores."),
        tags$li(
          tags$strong("Output classes:"),
          " Early Tumour, Invasive Tumour, Immune (grouped from six biological patch folders)."
        ),
        tags$li(
          tags$strong("Grad-CAM:"),
          " Optional heatmap for TensorFlow models showing regions that influenced the output."
        )
      ),
      tags$h4("Upload vs reference-case mode"),
      tags$ul(
        tags$li(
          tags$strong("Upload:"),
          " You provide an external patch; the selected model runs live inference when weights and Python are available."
        ),
        tags$li(
          tags$strong("Reference case:"),
          " Loads a labelled internal example from ",
          tags$code("example_images/"),
          " to demonstrate expected behaviour."
        )
      ),
      tags$div(
        class = "alert alert-secondary",
        cfg$text$reference_cases_note %||% ""
      ),
      tags$h4("Preprocessing by model"),
      tags$ul(
        tags$li(preprocessing_note_for_model("EfficientNetB0")),
        tags$li(preprocessing_note_for_model("Simple CNN")),
        tags$li(preprocessing_note_for_model("Deeper CNN")),
        tags$li(preprocessing_note_for_model("ResNet18"))
      ),
      tags$p(
        tags$em(
          "EfficientNetB0 is used as the default live model because it provides a strong performance–deployment trade-off and is directly integrated with the app’s TensorFlow/Keras inference and Grad-CAM workflow. ResNet18 achieved the highest reported numerical test performance, but EfficientNetB0 was the most practical default for interactive deployment."
        )
      )
    )
  ),

  bslib::nav_panel(
    "Limitations",
    value = "limits",
    tags$div(
      class = "tab-panel-pad",
      tags$ul(
        tags$li("Research and education only; not for diagnosis or treatment decisions."),
        tags$li("No external clinical validation has been performed."),
        tags$li("Limited patient and source diversity relative to real clinical deployment."),
        tags$li("Patch-level analysis only — not whole-slide image interpretation."),
        tags$li("100 × 100 pixel patches limit spatial context for heterogeneous tumours."),
        tags$li("H&E stain variation across laboratories may reduce generalisation."),
        tags$li("Grad-CAM highlights influential regions but does not prove biological mechanism."),
        tags$li("Softmax output scores are not calibrated clinical probabilities.")
      ),
      tags$div(class = "disclaimer-box", tags$p(disclaimer_txt))
    )
  )
)

server <- function(input, output, session) {
  pred_result <- reactiveVal(NULL)
  active_image_path <- reactiveVal(NULL)
  is_reference <- reactiveVal(FALSE)
  reference_label <- reactiveVal(NA_character_)

  observeEvent(input$reference_case, {
    if (!nzchar(input$reference_case %||% "")) {
      return()
    }
    refs <- reference_case_paths()
    ref <- refs[[input$reference_case]]
    if (!is.null(ref) && file.exists(ref$path)) {
      active_image_path(ref$path)
      reference_label(ref$label)
      is_reference(TRUE)
      pred_result(NULL)
    }
  }, ignoreInit = TRUE)

  observeEvent(input$upload, {
    if (is.null(input$upload) || !nzchar(input$upload$datapath %||% "")) {
      return()
    }
    active_image_path(write_resized_temp(input$upload$datapath))
    is_reference(FALSE)
    reference_label(NA_character_)
    pred_result(NULL)
  }, ignoreInit = TRUE)

  resolve_image_path <- function() {
    if (nzchar(input$reference_case %||% "")) {
      refs <- reference_case_paths()
      ref <- refs[[input$reference_case]]
      if (!is.null(ref) && file.exists(ref$path)) {
        is_reference(TRUE)
        reference_label(ref$label)
        return(ref$path)
      }
    }
    is_reference(FALSE)
    reference_label(NA_character_)
    if (!is.null(input$upload) && nzchar(input$upload$datapath %||% "")) {
      write_resized_temp(input$upload$datapath)
    } else {
      NULL
    }
  }

  observeEvent(input$predict_btn, {
    path <- resolve_image_path()
    err <- validate_uploaded_file(
      if (!is.null(path)) {
        list(datapath = path, name = basename(path))
      } else {
        NULL
      }
    )
    if (!is.null(err) && !nzchar(input$reference_case %||% "")) {
      pred_result(NULL)
      showNotification(err, type = "error")
      return()
    }
    if (is.null(path)) {
      showNotification("Please upload an image or select a reference example.", type = "error")
      return()
    }
    err2 <- validate_image_readable(path)
    if (!is.null(err2)) {
      showNotification(err2, type = "error")
      return()
    }
  active_image_path(path)

    model <- input$model %||% default_model
    if (!model_available(model)) {
      showNotification(model_status_message(model), type = "warning", duration = 8)
      pred_result(NULL)
      return()
    }
    if (!python_inference_ready()) {
      showNotification(
        "Python/TensorFlow environment not available. See README_Shiny.md.",
        type = "error",
        duration = 10
      )
      pred_result(NULL)
      return()
    }

    withProgress(message = "Running model inference...", value = 0.4, {
      use_gc <- isTRUE(input$request_gradcam) && model_supports_gradcam(model)
      res <- run_prediction(path, model, with_heatmap = use_gc)
    })
    if (is.null(res)) {
      showNotification(
        paste(
          "Prediction could not be completed.",
          "Please check that the selected model file exists and that the uploaded image is a valid RGB image."
        ),
        type = "error",
        duration = 10
      )
      pred_result(NULL)
      return()
    }
    pred_result(res)
  })

  output$classify_status <- renderUI({
    model <- input$model %||% default_model
    msgs <- character()
    if (!model_available(model)) {
      msgs <- c(msgs, model_status_message(model))
    }
    if (!python_inference_ready()) {
      msgs <- c(msgs, "Python inference not configured (optional .venv in shiny_app/ or parent project).")
    }
    if (!length(msgs)) {
      return(NULL)
    }
    tags$div(class = "alert alert-warning", lapply(msgs, tags$p))
  })

  output$reference_label_ui <- renderUI({
    if (!isTRUE(is_reference()) || is.na(reference_label())) {
      return(NULL)
    }
    tags$div(
      class = "reference-label",
      tags$p(tags$strong("Reference label:"), reference_label()),
      tags$p(class = "help-block", cfg$text$reference_cases_note %||% "")
    )
  })

  render_image <- function(path) {
    if (is.null(path) || !file.exists(path)) {
      return(NULL)
    }
    img <- prepare_image_for_display(path)
    if (inherits(img, "magick-image")) {
      return(img)
    }
    if (!is.null(img)) {
      return(grid::rasterGrob(img, interpolate = TRUE))
    }
    NULL
  }

  output$patch_preview <- renderImage({
    path <- active_image_path()
    if (is.null(path)) {
      path <- resolve_image_path()
    }
    list(src = path, contentType = "image/png", width = 280, height = 280, alt = "H&E patch")
  }, deleteFile = FALSE)

  output$prediction_summary <- renderUI({
    pred <- pred_result()
    if (is.null(pred)) {
      return(tags$p(class = "text-muted", "Run classification to view results."))
    }
    tags$div(
      class = "prediction-box",
      tags$p(tags$strong("Predicted class:"), tags$span(class = "pred-class", pred$predicted_label)),
      tags$p(tags$strong("Model:"), pred$model_name),
      tags$p(tags$small("Input:"), pred$input_image_name, " | ", pred$timestamp)
    )
  })

  output$scores_table <- renderTable({
    pred <- pred_result()
    if (is.null(pred)) {
      return(NULL)
    }
    scores_data_frame(pred)
  }, bordered = TRUE, striped = TRUE)

  output$gradcam_note <- renderUI({
    gradcam_status_ui(input$model %||% default_model)
  })

  output$heatmap_original <- renderImage({
    pred <- pred_result()
    path <- active_image_path()
    if (is.null(path) || !file.exists(path)) {
      return(list(src = "", contentType = "image/png"))
    }
    list(src = path, contentType = "image/png", width = 260, height = 260, alt = "Original")
  }, deleteFile = FALSE)

  output$heatmap_overlay <- renderImage({
    pred <- pred_result()
    if (is.null(pred) || is.na(pred$heatmap_path) || !file.exists(pred$heatmap_path)) {
      path <- active_image_path()
      if (!is.null(path) && file.exists(path)) {
        return(list(src = path, contentType = "image/png", width = 260, height = 260))
      }
      return(list(src = "", contentType = "image/png"))
    }
    list(
      src = pred$heatmap_path,
      contentType = "image/png",
      width = 260,
      height = 260,
      alt = "Grad-CAM overlay"
    )
  }, deleteFile = FALSE)

  metrics_df <- comparison_metrics_df()
  output$metrics_table <- DT::renderDataTable({
    show <- metrics_df[, c("Model", "Accuracy", "Macro-F1", "Notes"), drop = FALSE]
    DT::datatable(show, options = list(dom = "t", pageLength = 10), rownames = FALSE)
  })

  output$metrics_plot <- renderPlot({
    metrics_comparison_plot(metrics_df)
  })

  session$onSessionEnded(function() {
    pred <- pred_result()
    if (!is.null(pred) && !is.na(pred$heatmap_path) && file.exists(pred$heatmap_path)) {
      unlink(pred$heatmap_path)
    }
  })
}

shiny::shinyApp(ui, server)
