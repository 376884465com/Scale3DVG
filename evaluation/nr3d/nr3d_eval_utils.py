"""Evaluation utilities for Nr3D."""

import json
import numpy as np


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def calculate_iou_3d(box1, box2):
    """Compute the intersection over union of two axis-aligned 3D boxes."""
    center1, size1 = box1[:3], box1[3:]
    center2, size2 = box2[:3], box2[3:]

    vol1 = np.prod(size1) if np.all(size1 > 0) else 0
    vol2 = np.prod(size2) if np.all(size2 > 0) else 0

    min1 = center1 - size1 / 2
    max1 = center1 + size1 / 2
    min2 = center2 - size2 / 2
    max2 = center2 + size2 / 2

    inter_min = np.maximum(min1, min2)
    inter_max = np.minimum(max1, max2)
    inter_dims = np.maximum(inter_max - inter_min, 0)
    intersection_vol = np.prod(inter_dims)
    union_vol = vol1 + vol2 - intersection_vol

    if union_vol == 0:
        return 0.0
    return intersection_vol / union_vol


def read_axis_alignment(txt_path):
    with open(txt_path, 'r', encoding='utf-8') as f:
        content = f.read()

    start = content.find('axisAlignment =') + len('axisAlignment =')
    end = content.find('colorHeight', start)
    axis_data_str = content[start:end].strip()
    nums = list(map(float, axis_data_str.split()))
    return np.array(nums).reshape(4, 4)


def align_axis(points, axisAlignment):
    points_h = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
    return (axisAlignment @ points_h.T).T[:, :3]


def parse_ply_simple(ply_path):
    points = []
    in_header = True
    num_vertices = 0

    with open(ply_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if in_header:
                if line.startswith('element vertex'):
                    num_vertices = int(line.split()[-1])
                elif line == 'end_header':
                    in_header = False
            else:
                if num_vertices > 0:
                    parts = line.split()
                    if len(parts) >= 3:
                        points.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    num_vertices -= 1

    return np.array(points) if points else np.array([]).reshape(0, 3)


def load_aligned_scene_bounds(ply_path, axisAlignment):
    """Compute scene bounds after applying the axis alignment transform."""
    try:
        import open3d as o3d
        try:
            from pcd.pcd_loader import load_o3d_pcd
            ply = load_o3d_pcd(ply_path)
        except Exception:
            ply = o3d.io.read_point_cloud(ply_path)
        points = np.asarray(ply.points)
    except Exception:
        points = parse_ply_simple(ply_path)

    if points.size == 0:
        raise ValueError(f"Empty point cloud: {ply_path}")

    points_aligned = align_axis(points, axisAlignment)
    return points_aligned.min(axis=0), points_aligned.max(axis=0)


def _bbox_inside_bounds(bbox, scene_bounds):
    min_bound, max_bound = scene_bounds
    cx, cy, cz, dx, dy, dz = bbox
    bbox_min = np.array([cx - dx / 2.0, cy - dy / 2.0, cz - dz / 2.0])
    bbox_max = np.array([cx + dx / 2.0, cy + dy / 2.0, cz + dz / 2.0])
    return np.all(bbox_min >= min_bound) and np.all(bbox_max <= max_bound)


def proposal_matching(pred_bbox, object_lookup_table, match_threshold=0.25,
                      proposal_filter='none', scene_bounds=None):
    """Match the prediction to the proposal with the highest IoU above the threshold."""
    pred_bbox = np.asarray(pred_bbox, dtype=float)
    if object_lookup_table is None:
        return pred_bbox, 0.0, 0, False

    if proposal_filter not in ('none', 'scene_bounds'):
        raise ValueError(f"Unknown proposal filter: {proposal_filter}")
    if proposal_filter == 'scene_bounds' and scene_bounds is None:
        raise ValueError("proposal_filter='scene_bounds' requires scene_bounds")

    matched_bbox = pred_bbox
    best_iou = 0.0
    matched_iou = 0.0
    bbox_num = 0
    proposal_matched = False

    for item in object_lookup_table:
        curr_bbox = np.asarray(item['bbox_3d'], dtype=float)

        if proposal_filter == 'scene_bounds' and not _bbox_inside_bounds(curr_bbox, scene_bounds):
            continue

        bbox_num += 1
        curr_iou = calculate_iou_3d(pred_bbox, curr_bbox)
        if curr_iou > best_iou:
            best_iou = curr_iou
        if curr_iou > match_threshold and curr_iou > matched_iou:
            matched_iou = curr_iou
            matched_bbox = curr_bbox
            proposal_matched = True

    return matched_bbox, best_iou, bbox_num, proposal_matched


def load_bboxes_from_raw(ply_path, segs_path, agg_path, axisAlignment):
    """Compute instance boxes from mesh vertices and ScanNet segment annotations."""
    try:
        import open3d as o3d
        ply = o3d.io.read_point_cloud(ply_path)
        points = np.asarray(ply.points)
    except Exception:
        points = parse_ply_simple(ply_path)

    segs_data = load_json(segs_path)
    agg_data = load_json(agg_path)

    segs_indices = np.array(segs_data["segIndices"])
    seg_groups = agg_data["segGroups"]

    all_bboxes = []
    all_labels = []

    for group in seg_groups:
        object_id = group.get("objectId")
        label = group.get("label", "unknown")
        segments = set(group["segments"])

        point_mask = np.isin(segs_indices, list(segments))
        object_points = points[point_mask]

        if len(object_points) == 0:
            continue

        object_points_aligned = align_axis(object_points, axisAlignment)

        min_bound = object_points_aligned.min(axis=0)
        max_bound = object_points_aligned.max(axis=0)
        bbox_center = (min_bound + max_bound) / 2.0
        bbox_size = max_bound - min_bound

        # [cx, cy, cz, dx, dy, dz]
        bbox = np.concatenate([bbox_center, bbox_size])
        all_bboxes.append(bbox)
        all_labels.append(label)

    return all_labels, np.array(all_bboxes) if all_bboxes else np.array([])


def load_bboxes(ply_path, segs_path, agg_path, axisAlignment):
    try:
        import open3d as o3d
        from pcd.pcd_loader import load_o3d_pcd

        ply = load_o3d_pcd(ply_path)
        points = np.asarray(ply.points)
    except Exception:
        return load_bboxes_from_raw(ply_path, segs_path, agg_path, axisAlignment)

    segs_data = load_json(segs_path)
    agg_data = load_json(agg_path)

    segs_indices = np.array(segs_data["segIndices"])
    seg_groups = agg_data["segGroups"]

    all_bboxes = []
    all_labels = []

    for group in seg_groups:
        label = group.get("label", "unknown")
        segments = set(group["segments"])

        point_mask = np.isin(segs_indices, list(segments))
        object_points = points[point_mask]

        if len(object_points) == 0:
            continue

        object_points_aligned = align_axis(object_points, axisAlignment)

        min_bound = object_points_aligned.min(axis=0)
        max_bound = object_points_aligned.max(axis=0)
        bbox_center = (min_bound + max_bound) / 2.0
        bbox_size = max_bound - min_bound

        bbox = np.concatenate([bbox_center, bbox_size])
        all_bboxes.append(bbox)
        all_labels.append(label)

    return all_labels, np.array(all_bboxes) if all_bboxes else np.array([])
