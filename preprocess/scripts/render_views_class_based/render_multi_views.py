"""
Render five mesh views (top, left, right, up, down) using PyTorch3D.

The default reproduction setting does not apply semantic ceiling filtering.
Run render_views.sh from the project root to align meshes and render views.
"""

import os
import sys
import csv
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

_RENDER_DIR = Path(__file__).resolve().parent
_DEFAULT_OUTPUT_DIR = _RENDER_DIR.parent / 'data' / 'scannet_class_based'
_PROJECT_ROOT = _RENDER_DIR.parents[2]
_SCANNET_ROOT = Path(os.environ.get('SCANNET_DATA_DIR', _PROJECT_ROOT / 'data' / 'ScanNet'))

# Map the ScanNet200 ceiling class to ScanNet semantic labels for optional filtering.
from scannet200_constants import CLASS_LABELS_200, VALID_CLASS_IDS_200

# ScanNet's label map provides the raw-class-ID to NYU40-ID conversion.
_CEILING_IDX = CLASS_LABELS_200.index('ceiling')
_RAW_CEILING_ID = VALID_CLASS_IDS_200[_CEILING_IDX]  # raw class ID (from VALID_CLASS_IDS_200)

# Resolve the NYU40 ceiling ID when the label map is available.
_TSV_PATH = os.path.join(
    str(_SCANNET_ROOT),
    'scannetv2-labels.combined.tsv',
)

_nyu40_to_labels_id = {}
if os.path.exists(_TSV_PATH):
    with open(_TSV_PATH, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\t')
        for row in reader:
            raw_id = int(row['id'])
            nyu40_id = int(row['nyu40id'])
            _nyu40_to_labels_id[raw_id] = nyu40_id

if _RAW_CEILING_ID in _nyu40_to_labels_id:
    # Convert the raw class ID to the NYU40 ID.
    _NYU40_CEILING_ID = _nyu40_to_labels_id[_RAW_CEILING_ID]
else:
    # Fall back to the original ID when the mapping is unavailable.
    _NYU40_CEILING_ID = _RAW_CEILING_ID

SCANNET_CEILING_LABEL = _RAW_CEILING_ID
# --------------------------------------------------------

# Search the configured ScanNet scans directory for semantic labels.
SCANNET_SCANS_DIRS = [
    os.environ.get('SCANNET_SCANS_DIR', os.path.join(
        str(_SCANNET_ROOT), 'scans')),
]
FILTER_CEILING = False  # The published experiment views were rendered without labels.

def _find_labels_ply(scene_id, mesh_file):
    """Find labels ply."""

    candidates = []

    for scans_dir in SCANNET_SCANS_DIRS:
        if scans_dir:
            candidates.append(os.path.join(scans_dir, scene_id, f"{scene_id}_vh_clean_2.labels.ply"))

    candidates.append(mesh_file.replace('.ply', '.labels.ply'))

    mesh_dir = os.path.dirname(mesh_file)
    candidates.append(os.path.join(mesh_dir, os.pardir, f"{scene_id}_vh_clean_2.labels.ply"))
    candidates.append(os.path.join(mesh_dir, os.pardir, '..', f"{scene_id}_vh_clean_2.labels.ply"))

    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None

def load_vertex_labels_from_labels_ply(mesh_file):
    """Load vertex labels from labels ply."""

    from plyfile import PlyData

    scene_id = os.path.splitext(os.path.basename(mesh_file))[0]

    labels_ply_path = _find_labels_ply(scene_id, mesh_file)
    if labels_ply_path is None:
        print(f"Warning: labels.ply not found for {scene_id}, cannot filter ceiling.")
        return None

    try:
        data = PlyData.read(labels_ply_path)
        labels = np.asarray(data.elements[0].data['label'])
        ceiling_count = int(np.sum(labels == SCANNET_CEILING_LABEL))
        total_count = len(labels)
        print(f"  [{scene_id}] Loaded {total_count} vertex labels (ceiling={ceiling_count}, {ceiling_count/total_count*100:.1f}%)")
        return labels
    except Exception as e:
        print(f"Warning: Failed to load labels from {labels_ply_path}: {e}")
        return None

from render_utils import (
    load_axis_alignment_matrix,
    align_mesh_to_axes,
    stitch_horizontal_views,
)
from mesh_align import load_scene_list

try:
    from mesh_renderer import (
        load_mesh_data as load_mesh_data_for_renderer,
        create_mesh_from_vertices_faces,
        setup_multi_view_cameras as setup_mesh_cameras,
        create_mesh_renderer,
        render_mesh_to_image,
        PYTORCH3D_AVAILABLE,
    )
    MESH_RENDERER_AVAILABLE = PYTORCH3D_AVAILABLE
except ImportError as exc:
    MESH_RENDERER_AVAILABLE = False
    _MESH_IMPORT_ERROR = exc

def render_scene_views_mesh(
    scene_id,
    mesh_file,
    output_dir,
    image_size=1024,
    alignment_matrix=None,
    include_stitched=True,
    device='cuda',
):
    """Render scene views mesh."""

    if not MESH_RENDERER_AVAILABLE:
        print("Error: Mesh renderer not available.")
        return None

    scene_output_dir = os.path.join(output_dir, scene_id)
    os.makedirs(scene_output_dir, exist_ok=True)

    if not os.path.exists(mesh_file):
        print(f"Warning: {mesh_file} not found, skipping...")
        return None

    vertex_labels = load_vertex_labels_from_labels_ply(mesh_file) if FILTER_CEILING else None

    vertices, colors, faces = load_mesh_data_for_renderer(mesh_file)

    if vertices is None or faces is None:
        print(f"Warning: Failed to load mesh for {scene_id}")
        return None

    if alignment_matrix is not None:
        vertices = align_mesh_to_axes(vertices, alignment_matrix)

    if vertex_labels is not None:
        face_keep_mask = np.ones(len(faces), dtype=bool)
        for i, f in enumerate(faces):
            if (vertex_labels[f[0]] == SCANNET_CEILING_LABEL and
                    vertex_labels[f[1]] == SCANNET_CEILING_LABEL and
                    vertex_labels[f[2]] == SCANNET_CEILING_LABEL):
                face_keep_mask[i] = False
        faces = faces[face_keep_mask]
        kept = int(np.sum(face_keep_mask))
        total = len(face_keep_mask)
        removed = total - kept
        print(f"  [{scene_id}] Filtered ceiling: {kept}/{total} faces kept ({removed} ceiling faces removed)")

    center = vertices.mean(axis=0)
    bounds = vertices.max(axis=0) - vertices.min(axis=0)
    max_bound = max(bounds)
    target_scale = 3.0
    scale_factor = target_scale / max_bound if max_bound > 0.1 else 1.0

    mesh = create_mesh_from_vertices_faces(vertices, colors, faces, device=device, auto_scale=True)

    cameras_dict = setup_mesh_cameras(
        vertices,
        center=center,
        image_size=image_size,
        device=device,
        auto_scale=True
    )

    renderer = create_mesh_renderer(
        cameras_dict['top'],
        image_size=image_size,
        background_color=(1.0, 1.0, 1.0),
    )

    output_paths = {}
    for view_name in ['top', 'left', 'right', 'up', 'down']:
        if view_name not in cameras_dict:
            continue

        output_path = os.path.join(scene_output_dir, f"_mesh_{view_name}.png")

        image = render_mesh_to_image(
            mesh,
            cameras_dict[view_name],
            image_size=image_size,
            background_color=(1.0, 1.0, 1.0)
        )

        image.save(output_path, quality=95)
        output_paths[view_name] = output_path
        print(f"  [{scene_id}] Saved {view_name} view: {output_path}")

    if include_stitched:
        images_dict = {view_name: Image.open(path) for view_name, path in output_paths.items()}
        stitched = stitch_horizontal_views(images_dict, image_size=image_size)
        stitched_path = os.path.join(scene_output_dir, "stitched_horizontal.png")
        stitched.save(stitched_path, quality=95)
        output_paths['stitched'] = stitched_path
        print(f"  [{scene_id}] Saved stitched view: {stitched_path}")

    return output_paths

def render_scene_views(
    scene_id,
    mesh_dir,
    output_dir,
    image_size=1024,
    alignment_file=None,
    include_stitched=True,
    device='cuda',
):
    """Render scene views."""

    scene_output_dir = os.path.join(output_dir, scene_id)
    os.makedirs(scene_output_dir, exist_ok=True)

    mesh_file = os.path.join(mesh_dir, f"{scene_id}.ply")

    if not os.path.exists(mesh_file):
        print(f"Warning: {mesh_file} not found, skipping...")
        return None

    alignment_matrix = None
    if alignment_file:
        alignment_matrix = load_axis_alignment_matrix(scene_id, alignment_file)

    return render_scene_views_mesh(
        scene_id=scene_id,
        mesh_file=mesh_file,
        output_dir=output_dir,
        image_size=image_size,
        alignment_matrix=alignment_matrix,
        include_stitched=include_stitched,
        device=device,
    )

def render_all_scenes(
    scene_ids,
    mesh_dir,
    output_dir,
    image_size=1024,
    alignment_file=None,
    max_scenes=None,
    resume=True,
    device='cuda',
):
    """Render all scenes."""

    if not MESH_RENDERER_AVAILABLE:
        raise RuntimeError("PyTorch3D mesh renderer is unavailable") from globals().get('_MESH_IMPORT_ERROR')
    os.makedirs(output_dir, exist_ok=True)

    if max_scenes:
        scene_ids = scene_ids[:max_scenes]

    print(f"Rendering {len(scene_ids)} scenes...")
    print(f"Mesh directory: {mesh_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Image size: {image_size}x{image_size}")
    print("Render mode: MESH")
    print(f"Mesh renderer available: {MESH_RENDERER_AVAILABLE}")
    if resume:
        print("Resume mode: enabled (skipping completed scenes)")
    print("-" * 50)

    success_count = 0
    skipped_count = 0

    for i, scene_id in enumerate(scene_ids):

        if resume:
            scene_output_dir = os.path.join(output_dir, scene_id)
            expected_views = ['top', 'left', 'right', 'up', 'down']
            all_exist = all(
                os.path.exists(os.path.join(scene_output_dir, f"_mesh_{v}.png"))
                for v in expected_views
            )
            if all_exist:
                skipped_count += 1
                print(f"[{i+1}/{len(scene_ids)}] Skipping {scene_id} (already completed)")
                continue

        print(f"[{i+1}/{len(scene_ids)}] Processing scene: {scene_id}")

        try:
            output_paths = render_scene_views(
                scene_id=scene_id,
                mesh_dir=mesh_dir,
                output_dir=output_dir,
                image_size=image_size,
                alignment_file=alignment_file,
                include_stitched=True,
                device=device,
            )

            if output_paths:
                success_count += 1
        except Exception as e:
            print(f"Error processing {scene_id}: {e}")
            import traceback
            traceback.print_exc()

    print("-" * 50)
    print(f"Done! Successfully rendered {success_count}/{len(scene_ids)} scenes.")
    if skipped_count > 0:
        print(f"Skipped {skipped_count} already completed scenes (incremental run).")
    print(f"Output saved to: {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Render multi-view images for ScanNet scenes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Render aligned meshes with the default paths.
  python render_multi_views.py

  # Render raw meshes with an axis alignment matrix.
  python render_multi_views.py --mesh_dir ./original_meshes \\
                               --output_dir ../data/scannet_class_based \\
                               --alignment_file ../../../data/scans_axis_alignment_matrices.json \\

  # Render three scenes for a quick check.
  python render_multi_views.py --mesh_dir ./aligned_meshes \\
                               --output_dir ../data/scannet_class_based \\
                               --max_scenes 3
        """
    )

    # Inputs.
    parser.add_argument('--mesh_dir', type=str, default=str(_RENDER_DIR / 'aligned_meshes'),
                        help="Directory containing aligned mesh PLY files")
    parser.add_argument('--scene_list', type=str, default=None,
                        help="Path to scene list file (uses all scenes in mesh_dir if not specified)")

    # Output.
    parser.add_argument('--output_dir', type=str, default=str(_DEFAULT_OUTPUT_DIR),
                        help="Output directory for rendered views")

    # Optional settings.
    parser.add_argument('--alignment_file', type=str,
                        default=None,
                        help="Axis alignment matrices JSON file, only for raw meshes")
    parser.add_argument('--image_size', type=int, default=1024,
                        help="Output image size (default: 1024)")
    parser.add_argument('--max_scenes', type=int, default=None,
                        help="Maximum number of scenes to process (for testing)")
    parser.add_argument('--filter_ceiling', action='store_true',
                        help='Enable optional ScanNet semantic ceiling filtering')
    parser.add_argument('--use_nyu40_ceiling_id', action='store_true',
                        help='Use TSV-mapped ceiling ID 22 instead of raw ID 41 (with --filter_ceiling)')

    # Device.
    parser.add_argument('--device', type=str, default='cuda',
                        help="Device to use (default: cuda)")

    # Resume behavior.
    parser.add_argument('--no_resume', action='store_true',
                        help="Disable resume mode (process all scenes from scratch)")

    args = parser.parse_args()
    FILTER_CEILING = args.filter_ceiling
    if args.use_nyu40_ceiling_id:
        SCANNET_CEILING_LABEL = _NYU40_CEILING_ID

    # Load an alignment matrix only when requested.
    alignment_file = None
    if args.alignment_file and os.path.exists(args.alignment_file):
        alignment_file = args.alignment_file

    # Determine which scenes to render.
    if args.scene_list:
        scene_ids = load_scene_list(args.scene_list)
    else:
        # Use all PLY files in mesh_dir.
        scene_ids = [
            f[:-4] for f in os.listdir(args.mesh_dir)
            if f.endswith('.ply')
        ]
        scene_ids = sorted(scene_ids)

    print(f"Found {len(scene_ids)} scenes")

    # Render the selected scenes.
    render_all_scenes(
        scene_ids=scene_ids,
        mesh_dir=args.mesh_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        alignment_file=alignment_file,
        max_scenes=args.max_scenes,
        resume=not args.no_resume,
        device=args.device,
    )
