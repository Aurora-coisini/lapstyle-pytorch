#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
TRAIN="$ROOT/train/main.py"
CONFIG="$ROOT/train/configs"
WEIGHTS="$ROOT/weights/trained/circuit"
LOGS="$ROOT/results/training/circuit"
FINAL="$WEIGHTS/revision512/iter_30000_weight.pt"

if [[ ! -d "$ROOT/data/coco/train2017" ]]; then
  echo "Missing COCO data: $ROOT/data/coco/train2017" >&2
  echo "See docs/TRAINING.md for dataset setup." >&2
  exit 1
fi

if [[ -f "$FINAL" && "${FORCE:-0}" != "1" ]]; then
  echo "circuit weights already exist: $FINAL"
  echo "Set FORCE=1 to train again."
  exit 0
fi

mkdir -p "$WEIGHTS" "$LOGS"
START="$(date +%s)"

"$PYTHON" "$TRAIN" \
  --config "$CONFIG/circuit_draft.yaml" \
  --stage draft \
  --output-dir "$WEIGHTS/draft128" \
  2>&1 | tee "$LOGS/draft128.log"

"$PYTHON" "$TRAIN" \
  --config "$CONFIG/circuit_revision256.yaml" \
  --stage revision1 \
  --load "$WEIGHTS/draft128/iter_30000_weight.pt" \
  --output-dir "$WEIGHTS/revision256" \
  2>&1 | tee "$LOGS/revision256.log"

"$PYTHON" "$TRAIN" \
  --config "$CONFIG/circuit_revision512.yaml" \
  --stage revision2 \
  --load "$WEIGHTS/revision256/iter_30000_weight.pt" \
  --output-dir "$WEIGHTS/revision512" \
  2>&1 | tee "$LOGS/revision512.log"

END="$(date +%s)"
ELAPSED="$((END - START))"
{
  echo "CIRCUIT_TRAINING_COMPLETE"
  echo "elapsed_seconds=$ELAPSED"
  echo "draft_weight=$WEIGHTS/draft128/iter_30000_weight.pt"
  echo "revision256_weight=$WEIGHTS/revision256/iter_30000_weight.pt"
  echo "revision512_weight=$WEIGHTS/revision512/iter_30000_weight.pt"
} | tee "$LOGS/training_complete.txt"
