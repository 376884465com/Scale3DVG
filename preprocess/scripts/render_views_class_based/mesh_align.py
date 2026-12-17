"""ScanNet mesh preprocessing utilities."""

import os
from pathlib import Path
import json
import numpy as np
from plyfile import PlyData, PlyElement
from tqdm import tqdm

def read_dict(file_path):
    """Read dict."""
    with open(file_path, 'r') as f:
        return json.load(f)

def load_mesh_data(scan_data_file):
    """Load mesh data."""

    data = PlyData.read(scan_data_file)

    x = np.asarray(data.elements[0].data["x"])
    y = np.asarray(data.elements[0].data["y"])
    z = np.asarray(data.elements[0].data["z"])
    red = np.asarray(data.elements[0].data["red"])
    green = np.asarray(data.elements[0].data["green"])
    blue = np.asarray(data.elements[0].data["blue"])

    vertices = np.stack([x, y, z], axis=1)
    colors = np.stack([red, green, blue], axis=1)

    faces = None
    if len(data.elements) > 1:
        faces = np.asarray(data.elements[1].data["vertex_indices"])

    return vertices, colors, faces

def save_aligned_mesh(vertices, colors, faces, file_path):
    """Save aligned mesh."""

    vertex_data = np.array(
        [(v[0], v[1], v[2], c[0], c[1], c[2]) for v, c in zip(vertices, colors)],
        dtype=[
            ("x", "f4"), ("y", "f4"), ("z", "f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ],
    )
    vertex_element = PlyElement.describe(vertex_data, "vertex")

    elements = [vertex_element]
    if faces is not None:
        face_data = np.array(
            [(f,) for f in faces],
            dtype=[("vertex_indices", "i4", (3,))]
        )
        face_element = PlyElement.describe(face_data, "face")
        elements.append(face_element)

    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    PlyData(elements, text=True).write(file_path)

class MeshAligner:
    """Mesh aligner."""

    def __init__(self, axis_alignment_file):
        """Init."""

        self.scans_axis_alignment_matrices = read_dict(axis_alignment_file)

    def get_alignment_matrix(self, scan_id):
        """Get alignment matrix."""

        alignment_matrix = self.scans_axis_alignment_matrices[scan_id]
        return np.array(alignment_matrix, dtype=np.float32).reshape(4, 4)

    def align_vertices(self, vertices, scan_id):
        """Align vertices."""

        alignment_matrix = self.get_alignment_matrix(scan_id)

        pts = np.ones((vertices.shape[0], 4), dtype=vertices.dtype)
        pts[:, 0:3] = vertices
        aligned_vertices = np.dot(pts, alignment_matrix.T)[:, :3]

        assert np.sum(np.isnan(aligned_vertices)) == 0, "NaN values after alignment!"
        return aligned_vertices

    def process_single_scene(self, scene_id, scan_dir, output_dir, mesh_suffix='_vh_clean_2.ply'):
        """Process single scene."""

        scan_data_file = os.path.join(scan_dir, scene_id, scene_id + mesh_suffix)

        if not os.path.exists(scan_data_file):
            print(f"Warning: {scan_data_file} not found, skipping...")
            return None

        vertices, colors, faces = load_mesh_data(scan_data_file)

        aligned_vertices = self.align_vertices(vertices, scene_id)

        output_path = os.path.join(output_dir, f"{scene_id}.ply")
        save_aligned_mesh(aligned_vertices, colors, faces, output_path)

        return output_path

    def process_all_scenes(self, scene_ids, scan_dir, output_dir, mesh_suffix='_vh_clean_2.ply'):
        """Process all scenes."""

        os.makedirs(output_dir, exist_ok=True)

        skipped = 0
        processed = 0
        for scene_id in tqdm(scene_ids, desc="Aligning meshes"):
            output_path = os.path.join(output_dir, f"{scene_id}.ply")

            if os.path.exists(output_path):
                skipped += 1
                continue

            result = self.process_single_scene(scene_id, scan_dir, output_dir, mesh_suffix)
            if result is not None:
                processed += 1

        if skipped > 0:
            print(f"Skipped {skipped} already processed scenes (incremental run).")
        print(f"Processed {processed} new scenes.")

def load_scene_list(file_path):
    """Load scene list."""

    with open(file_path, 'r') as f:
        scene_ids = sorted([line.strip() for line in f if line.strip()])
    return scene_ids

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="Align ScanNet meshes to axes")
    parser.add_argument('--scan_list', type=str, required=True,
                        help="Path to scene list file")
    parser.add_argument('--scan_dir', type=str, required=True,
                        help="Original ScanNet scans directory")
    parser.add_argument('--output_dir', type=str, required=True,
                        help="Output directory for aligned meshes")
    parser.add_argument('--alignment_file', type=str,
                        default=str(Path(__file__).resolve().parents[3] / 'data' / 'scans_axis_alignment_matrices.json'),
                        help="Axis alignment matrices JSON file")
    parser.add_argument('--mesh_suffix', type=str, default='_vh_clean_2.ply',
                        help="Mesh file suffix")

    args = parser.parse_args()

    scene_ids = load_scene_list(args.scan_list)
    print(f"Processing {len(scene_ids)} scenes...")

    aligner = MeshAligner(args.alignment_file)

    aligner.process_all_scenes(scene_ids, args.scan_dir, args.output_dir, args.mesh_suffix)

    print(f"Done! Aligned meshes saved to {args.output_dir}")
