#!/bin/bash
set -euo pipefail

lapstyle_path="$(cd "$(dirname "$0")/.." && pwd)"
python_path="${PYTHON:-python3}"
weights_path="$lapstyle_path/weights/trained/circuit"
logs_path="$lapstyle_path/results/training/circuit"
final_path="$weights_path/revision512/iter_30000_weight.pt"

[[ -d "$lapstyle_path/data/coco/train2017" ]] || {
  echo "Missing COCO data: $lapstyle_path/data/coco/train2017" >&2
  echo "See docs/TRAINING.md for dataset setup." >&2
  exit 1
}

if [[ -f "$final_path" && "${FORCE:-0}" != "1" ]]; then
  echo "circuit weights already exist: $final_path"
  echo "Set FORCE=1 to train again."
  exit 0
fi

mkdir -p "$weights_path" "$logs_path"
START="$(date +%s)"

"$python_path" "$lapstyle_path/train/main.py" \
  --config "$lapstyle_path/train/configs/circuit_draft.yaml" \
  --stage draft \
  --output-dir "$weights_path/draft128" \
  2>&1 | tee "$logs_path/draft128.log"

"$python_path" "$lapstyle_path/train/main.py" \
  --config "$lapstyle_path/train/configs/circuit_revision256.yaml" \
  --stage revision1 \
  --load "$weights_path/draft128/iter_30000_weight.pt" \
  --output-dir "$weights_path/revision256" \
  2>&1 | tee "$logs_path/revision256.log"

"$python_path" "$lapstyle_path/train/main.py" \
  --config "$lapstyle_path/train/configs/circuit_revision512.yaml" \
  --stage revision2 \
  --load "$weights_path/revision256/iter_30000_weight.pt" \
  --output-dir "$weights_path/revision512" \
  2>&1 | tee "$logs_path/revision512.log"

END="$(date +%s)"
ELAPSED="$((END - START))"
{
  echo "CIRCUIT_TRAINING_COMPLETE"
  echo "elapsed_seconds=$ELAPSED"
  echo "draft_weight=$weights_path/draft128/iter_30000_weight.pt"
  echo "revision256_weight=$weights_path/revision256/iter_30000_weight.pt"
  echo "revision512_weight=$weights_path/revision512/iter_30000_weight.pt"
} | tee "$logs_path/training_complete.txt"
