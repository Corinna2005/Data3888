"""Locate model weights in shiny_app/models/ (flat filenames)."""
from __future__ import annotations

from pathlib import Path

from config import FLAT_WEIGHT_FILES, TF_MODELS, TORCH_MODELS


def find_weight_path(model_name: str) -> Path | None:
    path = FLAT_WEIGHT_FILES.get(model_name)
    if path is not None and path.is_file() and path.stat().st_size > 1000:
        return path
    return None


def list_available_models() -> list[str]:
    out = []
    for name in list(TF_MODELS) + list(TORCH_MODELS):
        if find_weight_path(name):
            out.append(name)
    return out
