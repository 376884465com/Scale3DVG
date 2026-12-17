"""Geometry and image assembly helpers for mesh view rendering."""

import json
import numpy as np
from PIL import Image

def load_axis_alignment_matrix(scan_id, alignment_file):
    """Load axis alignment matrix."""

    with open(alignment_file, 'r') as f:
        alignment_matrices = json.load(f)

    alignment_matrix = np.array(alignment_matrices[scan_id], dtype=np.float32).reshape(4, 4)
    return alignment_matrix

def align_mesh_to_axes(vertices, alignment_matrix):
    """Align mesh to axes."""

    pts = np.ones((vertices.shape[0], 4), dtype=vertices.dtype)
    pts[:, 0:3] = vertices
    aligned_vertices = np.dot(pts, alignment_matrix.T)[:, :3]

    assert np.sum(np.isnan(aligned_vertices)) == 0, "NaN values after alignment!"
    return aligned_vertices

def stitch_horizontal_views(images_dict, image_size=1024):
    """Stitch horizontal views."""

    views_order = ['top', 'left', 'right', 'up', 'down']
    selected_images = [images_dict[v] for v in views_order if v in images_dict]

    total_width = len(selected_images) * image_size
    stitched = Image.new('RGB', (total_width, image_size))

    for i, img in enumerate(selected_images):
        stitched.paste(img, (i * image_size, 0))

    return stitched
