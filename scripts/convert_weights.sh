#!/bin/bash
set -euo pipefail

lapstyle_path="$(cd "$(dirname "$0")/.." && pwd)"
paddle_path="${PADDLE_ROOT:-$lapstyle_path/../LapStyle}"
paddle_python="${PADDLE_PYTHON:-python3}"
torch_python="${PYTHON:-python3}"
work_path="${WORK_DIR:-$lapstyle_path/conversion}"

mkdir -p "$work_path" "$lapstyle_path/weights/converted"

convert_one() {
  local name="$1"
  local source="$2"
  local kind="$3"

  [[ -f "$source" ]] || { echo "Missing Paddle source: $source" >&2; return 1; }

  local arrays="$work_path/${name}.npz"
  local metadata="$work_path/${name}_metadata.json"
  local output="$lapstyle_path/weights/converted/${name}.pt"
  local convert_report="$work_path/${name}_conversion.json"
  local check_report="$work_path/${name}_check.json"

  "$paddle_python" "$lapstyle_path/weight_convert/export_paddle.py" \
    --weights "$source" \
    --output "$arrays" \
    --metadata "$metadata" \
    --kind "$kind"

  "$torch_python" "$lapstyle_path/weight_convert/convert_to_torch.py" \
    --arrays "$arrays" \
    --metadata "$metadata" \
    --output "$output" \
    --report "$convert_report" \
    --kind "$kind"

  "$torch_python" "$lapstyle_path/weight_convert/check_mapping.py" \
    --arrays "$arrays" \
    --converted "$output" \
    --report "$check_report" \
    --kind "$kind"
}

convert_one "vgg_normalised" \
  "$paddle_path/weights/pretrained/vgg_normalised.pdparams" "vgg"
convert_one "starrynew" \
  "$paddle_path/weights/pretrained/lapstyle_starrynew.pdparams" "model"
convert_one "stars" \
  "$paddle_path/weights/trained/stars/revision512/iter_30000_weight.pdparams" "model"

echo "Converted weights written to $lapstyle_path/weights/converted"
