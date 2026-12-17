#!/usr/bin/env bash
# Align ScanNet meshes and render the five views used by inference.
set -euo pipefail

render_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$render_dir/../../.." && pwd)"
python_bin="${PYTHON_BIN:-python}"
scannet_root="${SCANNET_DATA_DIR:-$project_dir/data/ScanNet}"
scene_list="$project_dir/data/scannetv2_val.txt"
device="cuda"
resume_args=()

while (( $# )); do
    case "$1" in
        --scannet-root) scannet_root="$2"; shift 2 ;;
        --scene-list) scene_list="$2"; shift 2 ;;
        --device) device="$2"; shift 2 ;;
        --no-resume) resume_args=(--no_resume); shift ;;
        --help)
            echo "Usage: $0 [--scannet-root DIR] [--scene-list FILE] [--device cuda|cpu] [--no-resume]"
            echo "Without --scene-list, render scenes in data/scannetv2_val.txt."
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

scans_dir="$scannet_root/scans"
alignment_file="$project_dir/data/scans_axis_alignment_matrices.json"
aligned_dir="$render_dir/aligned_meshes"
output_dir="$project_dir/preprocess/scripts/data/scannet_class_based"

[[ -d "$scans_dir" ]] || { echo "ScanNet scans directory missing: $scans_dir" >&2; exit 1; }
[[ -f "$alignment_file" ]] || { echo "Axis alignment file missing: $alignment_file" >&2; exit 1; }

[[ -s "$scene_list" ]] || { echo "Scene list is missing or empty: $scene_list" >&2; exit 1; }
"$python_bin" "$render_dir/mesh_align.py" \
    --scan_list "$scene_list" \
    --scan_dir "$scans_dir" \
    --output_dir "$aligned_dir" \
    --alignment_file "$alignment_file"

SCANNET_DATA_DIR="$scannet_root" SCANNET_SCANS_DIR="$scans_dir" "$python_bin" "$render_dir/render_multi_views.py" \
    --mesh_dir "$aligned_dir" \
    --scene_list "$scene_list" \
    --output_dir "$output_dir" \
    --image_size 1024 \
    --device "$device" \
    "${resume_args[@]}"

echo "Rendered views: $output_dir"
