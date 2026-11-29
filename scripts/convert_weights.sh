#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PADDLE_ROOT="${PADDLE_ROOT:-$ROOT/../LapStyle}"
PADDLE_PYTHON="${PADDLE_PYTHON:-python3}"
PYTHON="${PYTHON:-python3}"
WORK="${WORK_DIR:-$ROOT/conversion}"

VGG_SOURCE="$PADDLE_ROOT/weights/pretrained/vgg_normalised.pdparams"
STARRYNEW_SOURCE="$PADDLE_ROOT/weights/pretrained/lapstyle_starrynew.pdparams"
STARS_SOURCE="$PADDLE_ROOT/weights/trained/stars/revision512/iter_30000_weight.pdparams"

mkdir -p "$WORK" "$ROOT/weights/converted"

convert_one() {
  local name="$1"
  local source="$2"
  local kind="$3"

  if [[ ! -f "$source" ]]; then
    echo "Missing Paddle source: $source" >&2
    return 1
  fi

  local arrays="$WORK/${name}.npz"
  local metadata="$WORK/${name}_metadata.json"
  local output="$ROOT/weights/converted/${name}.pt"
  local convert_report="$WORK/${name}_conversion.json"
  local check_report="$WORK/${name}_check.json"

  "$PADDLE_PYTHON" "$ROOT/weight_convert/export_paddle.py" \
    --weights "$source" \
    --output "$arrays" \
    --metadata "$metadata" \
    --kind "$kind"

  "$PYTHON" "$ROOT/weight_convert/convert_to_torch.py" \
    --arrays "$arrays" \
    --metadata "$metadata" \
    --output "$output" \
    --report "$convert_report" \
    --kind "$kind"

  "$PYTHON" "$ROOT/weight_convert/check_mapping.py" \
    --arrays "$arrays" \
    --converted "$output" \
    --report "$check_report" \
    --kind "$kind"
}

convert_one "vgg_normalised" "$VGG_SOURCE" "vgg"
convert_one "starrynew" "$STARRYNEW_SOURCE" "model"
convert_one "stars" "$STARS_SOURCE" "model"

echo "Converted weights written to $ROOT/weights/converted"
