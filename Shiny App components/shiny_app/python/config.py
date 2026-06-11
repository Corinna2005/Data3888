"""Paths and constants for Image21 submission Shiny app (flat models/ layout)."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_ROOT = PROJECT_ROOT / "models"

# Submission filenames (see models/README_models.md)
FLAT_WEIGHT_FILES = {
    "Simple CNN": MODELS_ROOT / "simple_cnn.keras",
    "Deeper CNN": MODELS_ROOT / "deeper_cnn.keras",
    "EfficientNetB0": MODELS_ROOT / "efficientnet_best.keras",
    "ResNet18": MODELS_ROOT / "resnet18_checkpoint.pt",
    "DenseNet121": MODELS_ROOT / "densenet121_checkpoint.pt",
}

GROUPED_CLASSES = ["Early Tumour", "Invasive Tumour", "Immune"]
FOLDER_TO_CLASS = {
    "DCIS_1": "Early Tumour",
    "DCIS_2": "Early Tumour",
    "Invasive_Tumor": "Invasive Tumour",
    "CD8+_T_Cells": "Immune",
    "Macrophages_1": "Immune",
    "Macrophages_2": "Immune",
}

IMG_SIZE = 100
TF_MODELS = ("Simple CNN", "Deeper CNN", "EfficientNetB0")
TORCH_MODELS = ("ResNet18", "DenseNet121")

MODEL_SLUGS = {
    "simple_cnn": "Simple CNN",
    "deeper_cnn": "Deeper CNN",
    "efficientnetb0": "EfficientNetB0",
    "efficientnet": "EfficientNetB0",
    "resnet18": "ResNet18",
    "densenet121": "DenseNet121",
}


def resolve_model_name(name_or_slug: str) -> str:
    key = name_or_slug.strip().replace(" ", "_").lower()
    if key in MODEL_SLUGS:
        return MODEL_SLUGS[key]
    if name_or_slug in FLAT_WEIGHT_FILES:
        return name_or_slug
    raise ValueError(f"Unknown model: {name_or_slug}")
