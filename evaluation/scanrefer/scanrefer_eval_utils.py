"""Evaluation utilities for ScanRefer."""

import json
import os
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


def load_bboxes_from_raw(ply_path, segs_path, agg_path, axisAlignment):
    """Compute instance boxes from mesh vertices and ScanNet segment annotations."""
    try:
        points = parse_ply_simple(ply_path)
    except Exception:
        return [], np.array([])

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

        bbox = np.concatenate([bbox_center, bbox_size])
        all_bboxes.append(bbox)
        all_labels.append(label)

    return all_labels, np.array(all_bboxes) if all_bboxes else np.array([])


def load_bboxes(ply_path, segs_path, agg_path, axisAlignment):
    try:
        import open3d as o3d

        ply = o3d.io.read_point_cloud(ply_path)
        points = np.asarray(ply.points)
    except Exception as e:
        print(f"[ERROR] open3d load failed: {e}")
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


def load_gt_data_for_scene(scene_id, anno_path):
    ply_path = os.path.join(anno_path, scene_id, f'{scene_id}_vh_clean_2.ply')
    segs_path = os.path.join(anno_path, scene_id, f'{scene_id}_vh_clean_2.0.010000.segs.json')
    agg_path = os.path.join(anno_path, scene_id, f'{scene_id}.aggregation.json')
    txt_path = os.path.join(anno_path, scene_id, f'{scene_id}.txt')

    for path in [ply_path, segs_path, agg_path, txt_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

    axisAlignment = read_axis_alignment(txt_path)

    try:
        labels, bboxes = load_bboxes(ply_path, segs_path, agg_path, axisAlignment)
    except Exception:
        labels, bboxes = load_bboxes_from_raw(ply_path, segs_path, agg_path, axisAlignment)

    return labels, bboxes, axisAlignment


def determine_query_type(labels, object_id, object_name):
    """Count exact matches of the annotated object name among scene labels."""
    normalized_name = object_name.replace('_', ' ')
    count = labels.count(normalized_name)

    return 'multiple' if count > 1 else 'unique'


def proposal_matching(pred_bbox, object_lookup_table, match_threshold=0):
    """Match the prediction to the proposal with the highest IoU above the threshold."""
    if object_lookup_table is None:
        return pred_bbox, 0.0, 0

    matched_bbox = pred_bbox
    max_iou = float(match_threshold)
    bbox_num = 0

    for item in object_lookup_table:
        curr_bbox = np.array(item['bbox_3d'])

        bbox_num += 1
        curr_iou = calculate_iou_3d(pred_bbox, curr_bbox)
        if curr_iou > max_iou:
            max_iou = curr_iou
            matched_bbox = curr_bbox

    return matched_bbox, max_iou, bbox_num
