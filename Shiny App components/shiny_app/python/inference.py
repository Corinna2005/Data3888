"""Load weights and run single-image or batch prediction."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from config import GROUPED_CLASSES, TF_MODELS, TORCH_MODELS, resolve_model_name
from preprocess import preprocess_tf, preprocess_torch
from weights import find_weight_path


def load_tf_model(model_name: str):
    """Load full .keras from notebooks (preferred) or rebuild architecture + weights."""
    import tensorflow as tf
    from models_tf import get_tf_builder

    path = find_weight_path(model_name)
    if path is None:
        raise FileNotFoundError(
            f"No weights for {model_name}. Train via code_outputs/Python_files/ "
            f"or run: Rscript scripts/import_external_weights.R"
        )

    # Full ModelCheckpoint from notebooks (incl. EfficientNet phase-2 fine-tune)
    try:
        model = tf.keras.models.load_model(path, compile=False)
        return model, path
    except Exception as load_err:
        pass

    # Fallback: build graph matching notebooks, then load_weights
    model = get_tf_builder(model_name)()
    if model_name == "EfficientNetB0":
        # Phase-2 checkpoint may need backbone trainable for weight names to match
        for layer in model.layers:
            if hasattr(layer, "layers"):
                for sub in layer.layers:
                    sub.trainable = True
    try:
        model.load_weights(path)
        return model, path
    except Exception as weight_err:
        raise RuntimeError(
            f"Could not load {path} for {model_name}: {weight_err}"
        ) from weight_err


def load_torch_model(model_name: str):
    import torch
    from models_torch import get_torch_builder

    path = find_weight_path(model_name)
    if path is None:
        raise FileNotFoundError(f"No weights for {model_name}")
    model = get_torch_builder(model_name)(pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, path


def predict_single(image_path: str, model_name: str) -> dict:
    from models_tf import predict_probs

    model_name = resolve_model_name(model_name)
    image_path = str(Path(image_path).resolve())
    if model_name in TF_MODELS:
        import tensorflow as tf

        model, _ = load_tf_model(model_name)
        batch, _rgb = preprocess_tf(image_path, model_name)
        probs = predict_probs(model, batch, model_name)[0]
        class_idx = int(np.argmax(probs))
    elif model_name in TORCH_MODELS:
        import torch
        import torch.nn.functional as F

        model, _ = load_torch_model(model_name)
        batch, _rgb = preprocess_torch(image_path)
        with torch.no_grad():
            logits = model(torch.from_numpy(batch).float())
            probs = F.softmax(logits, dim=1).numpy()[0]
        class_idx = int(np.argmax(probs))
    else:
        raise ValueError(model_name)

    predicted = GROUPED_CLASSES[class_idx]
    return {
        "predicted_class": predicted,
        "prob_early_tumour": float(probs[0]),
        "prob_invasive_tumour": float(probs[1]),
        "prob_immune": float(probs[2]),
        "confidence": float(np.max(probs)),
        "model": model_name,
    }


def predict_with_gradcam(image_path: str, model_name: str, heatmap_path: str) -> dict:
    model_name = resolve_model_name(model_name)
    if model_name not in TF_MODELS:
        result = predict_single(image_path, model_name)
        result["heatmap_path"] = None
        result["gradcam"] = False
        return result

    import tensorflow as tf
    from gradcam import save_gradcam_png
    from models_tf import predict_probs

    model, _ = load_tf_model(model_name)
    batch, rgb = preprocess_tf(image_path, model_name)
    probs = predict_probs(model, batch, model_name)[0]
    class_idx = int(np.argmax(probs))
    out = Path(heatmap_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        save_gradcam_png(model, batch, rgb, class_idx, out)
        heat_ok = True
    except Exception as exc:
        print(f"Grad-CAM failed: {exc}", file=sys.stderr)
        heat_ok = False
        out = None

    result = {
        "predicted_class": GROUPED_CLASSES[class_idx],
        "prob_early_tumour": float(probs[0]),
        "prob_invasive_tumour": float(probs[1]),
        "prob_immune": float(probs[2]),
        "confidence": float(np.max(probs)),
        "model": model_name,
        "heatmap_path": str(out) if heat_ok and out else None,
        "gradcam": heat_ok,
    }
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Single-image inference for Shiny")
    parser.add_argument("--image", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--heatmap", default="")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    if args.heatmap:
        result = predict_with_gradcam(args.image, args.model, args.heatmap)
    else:
        result = predict_single(args.image, args.model)

    text = json.dumps(result)
    if args.json_out:
        Path(args.json_out).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
