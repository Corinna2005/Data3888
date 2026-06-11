"""Per-model image preprocessing."""
from __future__ import annotations

import numpy as np
from PIL import Image

from config import IMG_SIZE


def load_rgb(path: str, size: int = IMG_SIZE) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize((size, size), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def preprocess_tf(path: str, model_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns (batch_for_model, original_rgb_uint8)."""
    rgb = load_rgb(path)
    if model_name == "EfficientNetB0":
        batch = rgb.astype(np.float32)[None, ...]  # 0-255
    else:
        batch = (rgb.astype(np.float32) / 255.0)[None, ...]
    return batch, rgb


def preprocess_torch(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns (CHW float tensor batch as numpy, original rgb)."""
    rgb = load_rgb(path)
    x = rgb.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x = (x - mean) / std
    x = np.transpose(x, (2, 0, 1))[None, ...]
    return x, rgb
