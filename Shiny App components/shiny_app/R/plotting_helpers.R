#' Metrics table and comparison plots.
NULL

comparison_metrics_df <- function() {
  cfg <- load_app_config()
  rows <- cfg$models_comparison
  if (is.null(rows)) {
    return(data.frame())
  }
  df <- do.call(
    rbind,
    lapply(rows, function(r) {
      data.frame(
        Model = r$model,
        Accuracy = if (!is.null(r$accuracy)) sprintf("%.2f%%", 100 * r$accuracy) else NA_character_,
        `Macro-F1` = if (!is.null(r$macro_f1)) sprintf("%.4f", r$macro_f1) else "—",
        Notes = r$notes %||% "",
        accuracy_num = r$accuracy %||% NA_real_,
        macro_f1_num = r$macro_f1 %||% NA_real_,
        stringsAsFactors = FALSE
      )
    })
  )
  df
}

metrics_comparison_plot <- function(df) {
  if (!nrow(df) || !requireNamespace("ggplot2", quietly = TRUE)) {
    return(NULL)
  }
  plot_df <- df[!is.na(df$accuracy_num), , drop = FALSE]
  if (!nrow(plot_df)) {
    return(NULL)
  }
  long <- rbind(
    data.frame(Model = plot_df$Model, metric = "Accuracy (%)", value = 100 * plot_df$accuracy_num),
    data.frame(
      Model = plot_df$Model,
      metric = "Macro-F1 (x100)",
      value = 100 * plot_df$macro_f1_num
    )
  )
  long <- long[!is.na(long$value), , drop = FALSE]
  ggplot2::ggplot(long, ggplot2::aes(x = reorder(Model, value), y = value, fill = metric)) +
    ggplot2::geom_col(position = ggplot2::position_dodge(width = 0.75), width = 0.65) +
    ggplot2::coord_flip() +
    ggplot2::labs(
      title = "Model comparison (reported test-set metrics)",
      x = NULL,
      y = "Score",
      fill = NULL
    ) +
    ggplot2::theme_minimal(base_size = 13) +
    ggplot2::theme(legend.position = "bottom")
}
