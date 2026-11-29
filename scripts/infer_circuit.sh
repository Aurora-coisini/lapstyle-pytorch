#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda}"
STYLE_WEIGHTS="${STYLE_WEIGHTS:-$ROOT/weights/trained/circuit/revision512/iter_30000_weight.pt}"
STYLE_IMAGE="${STYLE_IMAGE:-$ROOT/examples/style/circuit.jpg}"
VGG_WEIGHTS="${VGG_WEIGHTS:-$ROOT/weights/converted/vgg_normalised.pt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/outputs/circuit}"

if [[ ! -f "$STYLE_WEIGHTS" ]]; then
  echo "Missing model weights: $STYLE_WEIGHTS" >&2
  echo "Download and arrange the release assets as described in weights/README.md" >&2
  exit 1
fi

if [[ ! -f "$VGG_WEIGHTS" ]]; then
  echo "Missing VGG weights: $VGG_WEIGHTS" >&2
  exit 1
fi

for content in "$ROOT"/examples/content/*; do
  name="$(basename "${content%.*}")"
  "$PYTHON" "$ROOT/infer/infer.py" \
    --content "$content" \
    --style "$STYLE_IMAGE" \
    --weights "$STYLE_WEIGHTS" \
    --vgg-weights "$VGG_WEIGHTS" \
    --output "$OUTPUT_ROOT/$name" \
    --device "$DEVICE"
done
