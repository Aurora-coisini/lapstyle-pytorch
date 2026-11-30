#!/bin/bash
set -euo pipefail

lapstyle_path="$(cd "$(dirname "$0")/.." && pwd)"
python_path="${PYTHON:-python3}"
device="${DEVICE:-cuda}"
model_path="${STYLE_WEIGHTS:-$lapstyle_path/weights/trained/circuit/revision512/iter_30000_weight.pt}"
style_path="${STYLE_IMAGE:-$lapstyle_path/examples/style/circuit.jpg}"
vgg_path="${VGG_WEIGHTS:-$lapstyle_path/weights/converted/vgg_normalised.pt}"
output_path="${OUTPUT_ROOT:-$lapstyle_path/outputs/circuit}"

for path in "$model_path" "$vgg_path"; do
  [[ -f "$path" ]] || { echo "Missing weight file: $path" >&2; exit 1; }
done

for content in "$lapstyle_path"/examples/content/*; do
  name="$(basename "${content%.*}")"
  "$python_path" "$lapstyle_path/infer/infer.py" \
    --content "$content" \
    --style "$style_path" \
    --weights "$model_path" \
    --vgg-weights "$vgg_path" \
    --output "$output_path/$name" \
    --device "$device"
done
