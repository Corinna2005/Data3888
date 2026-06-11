#' Image loading and display helpers (inference preprocessing runs in Python).
NULL

#' The model expects 100 x 100 x 3 RGB H&E image patches.
IMG_SIZE <- 100L

prepare_image_for_display <- function(path) {
  if (!file.exists(path)) {
    return(NULL)
  }
  ext <- tolower(tools::file_ext(path))
  tryCatch({
    if (ext == "png" && requireNamespace("png", quietly = TRUE)) {
      img <- png::readPNG(path)
    } else if (ext %in% c("jpg", "jpeg") && requireNamespace("jpeg", quietly = TRUE)) {
      img <- jpeg::readJPEG(path)
    } else if (requireNamespace("magick", quietly = TRUE)) {
      img <- magick::image_read(path)
      img <- magick::image_resize(img, paste0(IMG_SIZE, "x", IMG_SIZE))
      return(img)
    } else {
      stop("No image reader available")
    }
    if (length(dim(img)) == 3L && dim(img)[3] == 4L) {
      img <- img[, , 1:3]
    }
    img
  }, error = function(e) NULL)
}

write_resized_temp <- function(src_path, size = IMG_SIZE) {
  dest <- tempfile(fileext = paste0(".", tools::file_ext(src_path)))
  if (requireNamespace("magick", quietly = TRUE)) {
    img <- magick::image_read(src_path)
    img <- magick::image_convert(img, "sRGB")
    img <- magick::image_resize(img, paste0(size, "x", size, "!"))
    magick::image_write(img, dest, format = tools::file_ext(dest))
    return(dest)
  }
  file.copy(src_path, dest, overwrite = TRUE)
  dest
}

preprocessing_note_for_model <- function(model_name) {
  if (identical(model_name, "EfficientNetB0")) {
    return("EfficientNetB0: RGB resized to 100x100; pixel values kept on 0-255 scale (ImageNet backbone preprocessing internal).")
  }
  if (model_name %in% c("Simple CNN", "Deeper CNN")) {
    return("TensorFlow CNN: RGB resized to 100x100; pixels scaled to 0-1.")
  }
  if (model_name %in% c("ResNet18", "DenseNet121")) {
    return("PyTorch model: RGB resized to 100x100; scaled to 0-1 with ImageNet mean/std normalisation.")
  }
  "RGB resized to 100x100 before model inference."
}
