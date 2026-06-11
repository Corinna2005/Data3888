"""PyTorch supplementary models (ResNet18, DenseNet121) — 3-class head."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 3


def _replace_classifier(backbone: nn.Module, in_features: int) -> nn.Module:
    if hasattr(backbone, "fc"):  # ResNet
        backbone.fc = nn.Linear(in_features, NUM_CLASSES)
    elif hasattr(backbone, "classifier"):  # DenseNet
        backbone.classifier = nn.Linear(in_features, NUM_CLASSES)
    else:
        raise ValueError("Unsupported backbone")
    return backbone


def build_resnet18(pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    in_features = net.fc.in_features
    return _replace_classifier(net, in_features)


def build_densenet121(pretrained: bool = True) -> nn.Module:
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.densenet121(weights=weights)
    in_features = net.classifier.in_features
    return _replace_classifier(net, in_features)


def get_torch_builder(model_name: str):
    builders = {
        "ResNet18": build_resnet18,
        "DenseNet121": build_densenet121,
    }
    if model_name not in builders:
        raise ValueError(f"Not a PyTorch model: {model_name}")
    return builders[model_name]
