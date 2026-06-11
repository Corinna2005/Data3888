#!/usr/bin/env bash
# Link model weights and refresh example images from parent Shiny_Interactive repo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PARENT="$(cd "$ROOT/.." && pwd)"
MODELS="$ROOT/models"
mkdir -p "$MODELS"

link() {
  local src="$1" dst="$2"
  if [[ -f "$src" ]]; then
    ln -sf "$src" "$dst"
    echo "Linked $(basename "$dst")"
  else
    echo "SKIP missing: $src" >&2
  fi
}

link "$PARENT/models/simple_cnn/simple_cnn_best.keras" "$MODELS/simple_cnn.keras"
link "$PARENT/models/deeper_cnn/exp3_deeper_cnn_tf.keras" "$MODELS/deeper_cnn.keras"
link "$PARENT/models/efficientnetb0/efficientnet_best.keras" "$MODELS/efficientnet_best.keras"
link "$PARENT/models/resnet18/resnet18_best.pt" "$MODELS/resnet18_checkpoint.pt"
link "$PARENT/models/densenet121/densenet121_best.pt" "$MODELS/densenet121_checkpoint.pt"

echo "Done. Model dir:"
ls -lah "$MODELS"
