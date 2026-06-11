"""Grad-CAM for TensorFlow models (matches efficientnet_classifier.ipynb)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


def compute_gradcam(model, img_array: np.ndarray, class_idx: int) -> np.ndarray:
    """img_array: (1, H, W, 3) float32 — 0-255 for EfficientNet, 0-1 for Simple CNN."""
    last_conv = None
    for layer in reversed(model.layers):
        try:
            if len(layer.output.shape) == 4:
                last_conv = layer.name
                break
        except Exception:
            continue
    if last_conv is None:
        raise RuntimeError("No 4D conv layer found for Grad-CAM")

    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv).output, model.output],
    )
    img_tensor = tf.cast(img_array, tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        conv_out, preds = grad_model(img_tensor)
        if preds.shape[-1] == 1:
            loss = preds[:, 0]
        else:
            loss = preds[:, class_idx]

    grads = tape.gradient(loss, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis])
    heatmap = tf.maximum(heatmap, 0)
    mx = tf.reduce_max(heatmap)
    heatmap = (heatmap / (mx + 1e-8)).numpy()
    h, w = img_array.shape[1], img_array.shape[2]
    heatmap = np.array(
        tf.image.resize(heatmap[..., None], [h, w])
    ).squeeze()
    return heatmap


def overlay_heatmap(rgb: np.ndarray, heatmap: np.ndarray, alpha=0.45) -> np.ndarray:
    """rgb uint8 HxWx3, heatmap 0-1."""
    import matplotlib.cm as cm

    colored = (cm.jet(heatmap)[..., :3] * 255).astype(np.uint8)
    blended = (rgb.astype(np.float32) * (1 - alpha) + colored * alpha).astype(np.uint8)
    return blended


def save_gradcam_png(model, preprocessed: np.ndarray, original_rgb: np.ndarray, class_idx: int, out_path: Path):
    heat = compute_gradcam(model, preprocessed, class_idx)
    overlay = overlay_heatmap(original_rgb, heat)
    Image.fromarray(overlay).save(out_path)
