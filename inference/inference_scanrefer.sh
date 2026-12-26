#!/usr/bin/env bash
set -euo pipefail

inference_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$inference_dir/.." && pwd)"
python_bin="${PYTHON_BIN:-python}"

if [[ "${1:-}" == "--help" ]]; then
    echo "Usage: $0 [--dry-run]"
    echo "Run CLIP selection, A3 view reasoning, and B3 instance grounding for ScanRefer."
    exit 0
fi
if (( $# > 1 )) || { (( $# == 1 )) && [[ "$1" != "--dry-run" ]]; }; then
    echo "Unknown argument. Use --help." >&2
    exit 2
fi

cd "$project_dir"
commands=(
    "inference/scanrefer/step2_5_clip_verification_LaZSL_ddl.py"
    "inference/scanrefer/A3_view_level.py"
    "inference/scanrefer/B3_Instance_level.py"
)

if [[ "${1:-}" == "--dry-run" ]]; then
    for script in "${commands[@]}"; do printf '%q %q\n' "$python_bin" "$script"; done
    exit 0
fi

export SCALE3DVG_SCANNET_ROOT="${SCALE3DVG_SCANNET_ROOT:-$project_dir/data/ScanNet/scans}"
export SCALE3DVG_QWEN_MODEL="${SCALE3DVG_QWEN_MODEL:-$project_dir/model_weights/Qwen3-VL-32B-Instruct}"
export SCALE3DVG_SAM3_MODEL="${SCALE3DVG_SAM3_MODEL:-$project_dir/model_weights/sam3}"

for name in SCALE3DVG_CLIP_MODEL SCALE3DVG_QWEN_MODEL SCALE3DVG_SAM3_MODEL SCALE3DVG_SCANNET_ROOT; do
    [[ -n "${!name:-}" ]] || { echo "Set $name before running." >&2; exit 1; }
    [[ -d "${!name}" ]] || { echo "$name directory does not exist: ${!name}" >&2; exit 1; }
done
[[ -d data/posed_images ]] || { echo "Missing data/posed_images; run extract_posed_image.py." >&2; exit 1; }
[[ -d preprocess/scripts/data/scannet_class_based ]] || {
    echo "Missing rendered views; run render_views.sh." >&2; exit 1;
}

for script in "${commands[@]}"; do
    echo "Running $script"
    "$python_bin" "$script"
done
