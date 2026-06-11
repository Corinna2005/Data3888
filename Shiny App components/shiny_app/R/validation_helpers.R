#' App root and input validation (relative paths only).
NULL

APP_CLASS_NAMES <- c("Early Tumour", "Invasive Tumour", "Immune")

#' Directory containing app.R (set on load).
app_root <- function() {
  root <- Sys.getenv("IMAGE21_SHINY_ROOT", unset = "")
  if (nzchar(root) && dir.exists(root)) {
    return(normalizePath(root, winslash = "/", mustWork = TRUE))
  }
  if (requireNamespace("here", quietly = TRUE)) {
    return(normalizePath(here::here(), winslash = "/", mustWork = TRUE))
  }
  normalizePath(getwd(), winslash = "/", mustWork = TRUE)
}

set_app_root <- function(root = NULL) {
  if (!is.null(root)) {
    assign(".app_root", normalizePath(root, winslash = "/", mustWork = TRUE), envir = .GlobalEnv)
    return(invisible(get(".app_root", envir = .GlobalEnv)))
  }
  if (file.exists("app.R")) {
    assign(".app_root", normalizePath(getwd(), winslash = "/", mustWork = TRUE), envir = .GlobalEnv)
  } else {
    assign(".app_root", app_root(), envir = .GlobalEnv)
  }
  invisible(get(".app_root", envir = .GlobalEnv))
}

get_app_root <- function() {
  if (exists(".app_root", envir = .GlobalEnv, inherits = FALSE)) {
    return(get(".app_root", envir = .GlobalEnv))
  }
  set_app_root()
  get(".app_root", envir = .GlobalEnv)
}

app_path <- function(...) {
  file.path(get_app_root(), ...)
}

load_app_config <- function() {
  path <- app_path("config.yml")
  if (!file.exists(path)) {
    return(list())
  }
  if (requireNamespace("yaml", quietly = TRUE)) {
    return(yaml::read_yaml(path))
  }
  list()
}

ALLOWED_IMAGE_EXT <- c("png", "jpg", "jpeg")

validate_uploaded_file <- function(file_info) {
  if (is.null(file_info) || is.null(file_info$datapath) || !nzchar(file_info$datapath)) {
    return("Please upload a PNG or JPEG image, or select a reference example.")
  }
  if (!file.exists(file_info$datapath)) {
    return("Uploaded file could not be read.")
  }
  ext <- tolower(tools::file_ext(file_info$name %||% file_info$datapath))
  if (!ext %in% ALLOWED_IMAGE_EXT) {
    return("Unsupported file type. Please upload a .png, .jpg, or .jpeg file.")
  }
  NULL
}

validate_image_readable <- function(path) {
  if (!file.exists(path)) {
    return("Image file not found.")
  }
  ok <- tryCatch({
    if (requireNamespace("png", quietly = TRUE) && grepl("\\.png$", path, ignore.case = TRUE)) {
      png::readPNG(path)
    } else if (requireNamespace("jpeg", quietly = TRUE) && grepl("\\.(jpg|jpeg)$", path, ignore.case = TRUE)) {
      jpeg::readJPEG(path)
    } else {
      grDevices::as.raster(png::readPNG(path))
    }
    TRUE
  }, error = function(e) FALSE)
  if (!isTRUE(ok)) {
    return("Could not read image. Ensure it is a valid RGB PNG or JPEG.")
  }
  NULL
}

`%||%` <- function(x, y) if (is.null(x) || (length(x) == 1L && is.na(x))) y else x
