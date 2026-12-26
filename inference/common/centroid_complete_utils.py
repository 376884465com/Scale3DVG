"""
TAB-Agent-style centroid completion utilities for ScanRefer reconstruction.

This module is intentionally independent from B3_step10_segmentation_api_v2.3.py
because that script filename is not importable as a normal Python module.
"""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class CentroidProjection:
    frame_path: str
    frame_id: str
    u_proj: int
    v_proj: int
    u_depth: int
    v_depth: int
    z_predict: float
    actual_z: Optional[float] = None


@dataclass
class SelectedCentroidMask:
    index: int
    mask: np.ndarray
    method: str
    distance_px: Optional[float] = None


@dataclass
class CentroidFrameResult:
    frame_path: str
    frame_id: str
    success: bool
    mask: Optional[np.ndarray] = None
    method: str = ""
    reason: str = ""
    u_proj: Optional[int] = None
    v_proj: Optional[int] = None
    u_depth: Optional[int] = None
    v_depth: Optional[int] = None
    z_predict: Optional[float] = None
    actual_z: Optional[float] = None
    distance_px: Optional[float] = None


@dataclass
class CentroidCompleteSummary:
    success: bool
    centroid_aligned: Optional[List[float]]
    frame_results: List[CentroidFrameResult] = field(default_factory=list)
    output_dir: Optional[str] = None

    @property
    def successful_results(self) -> List[CentroidFrameResult]:
        return [r for r in self.frame_results if r.success and r.mask is not None]


def compute_centroid(points: np.ndarray) -> Optional[np.ndarray]:
    """Match TAB-Agent's point-cloud centroid behavior with a simple point mean."""
    if points is None or len(points) == 0:
        return None
    return np.asarray(points, dtype=np.float64).mean(axis=0)


def check_centroid_depth_visibility(
    depth_image: np.ndarray,
    u_depth: int,
    v_depth: int,
    z_predict: float,
    depth_tolerance: float = 0.4,
    depth_scale: float = 1000.0,
    depth_window_size: int = 1,
) -> Tuple[bool, str, Optional[float]]:
    """
    TAB-Agent exact depth occlusion check.

    It reads exactly one raw depth pixel. A positive depth that is closer than
    z_predict - tolerance is treated as an occluder. Zero/invalid depth is not
    rejected, matching references/TAB-Agent/agent/tools/grounding.py.
    """
    if depth_image is None:
        return False, "missing_depth", None

    h, w = depth_image.shape[:2]
    if not (0 <= u_depth < w and 0 <= v_depth < h):
        return False, "depth_out_of_bounds", None

    if depth_window_size <= 1:
        actual_z = float(depth_image[v_depth, u_depth]) / depth_scale
    else:
        half = depth_window_size // 2
        y0 = max(0, v_depth - half)
        y1 = min(h, v_depth + half + 1)
        x0 = max(0, u_depth - half)
        x1 = min(w, u_depth + half + 1)
        window = depth_image[y0:y1, x0:x1].astype(np.float64) / depth_scale
        valid = window[window > 0]
        actual_z = float(np.median(valid)) if len(valid) > 0 else 0.0

    if actual_z > 0 and actual_z < (z_predict - depth_tolerance):
        return False, "occluded", actual_z
    return True, "visible", actual_z


def project_centroid_to_frame(
    centroid_aligned: np.ndarray,
    camera_to_world: np.ndarray,
    scene_info: Dict,
    color_shape: Tuple[int, int],
    depth_shape: Tuple[int, int],
    align_matrix: Optional[np.ndarray] = None,
) -> Tuple[Optional[CentroidProjection], str]:
    """Project an axis-aligned centroid into one RGB-D frame using TAB-Agent coordinates."""
    if centroid_aligned is None or camera_to_world is None or scene_info is None:
        return None, "missing_projection_inputs"

    axis_alignment = align_matrix
    if axis_alignment is None:
        axis_alignment = scene_info.get("axisAlignment", np.eye(4))

    try:
        inv_axis_alignment = np.linalg.inv(axis_alignment)
        world_to_depth = np.linalg.inv(camera_to_world)
    except np.linalg.LinAlgError:
        return None, "invalid_transform"

    k_depth = scene_info["intrinsic_depth"]
    k_color = scene_info["intrinsic_color"]
    t_d2c = scene_info.get("T_d2c", np.eye(4))

    centroid_h = np.append(np.asarray(centroid_aligned, dtype=np.float64), 1.0)
    centroid_unaligned_h = inv_axis_alignment @ centroid_h
    centroid_depth_h = world_to_depth @ centroid_unaligned_h
    x_d, y_d, z_d = centroid_depth_h[:3]

    centroid_color_h = t_d2c @ centroid_depth_h
    x_c, y_c, z_predict = centroid_color_h[:3]

    if z_predict <= 0.1 or z_d <= 0.1:
        return None, "behind_camera"

    u_proj = int(round((x_c * k_color[0, 0] / z_predict) + k_color[0, 2]))
    v_proj = int(round((y_c * k_color[1, 1] / z_predict) + k_color[1, 2]))
    u_depth = int(round((x_d * k_depth[0, 0] / z_d) + k_depth[0, 2]))
    v_depth = int(round((y_d * k_depth[1, 1] / z_d) + k_depth[1, 2]))

    color_h, color_w = color_shape
    if not (0 <= u_proj < color_w and 0 <= v_proj < color_h):
        return None, "color_out_of_bounds"

    depth_h, depth_w = depth_shape
    if not (0 <= u_depth < depth_w and 0 <= v_depth < depth_h):
        return None, "depth_out_of_bounds"

    return CentroidProjection(
        frame_path="",
        frame_id="",
        u_proj=u_proj,
        v_proj=v_proj,
        u_depth=u_depth,
        v_depth=v_depth,
        z_predict=float(z_predict),
    ), "projected"


def _mask_to_numpy(mask) -> np.ndarray:
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    elif hasattr(mask, "cpu"):
        mask = mask.cpu().numpy()
    return np.asarray(mask)


def select_mask_by_centroid_projection(
    masks: Sequence,
    u_proj: int,
    v_proj: int,
    max_fallback_distance_px: Optional[float] = None,
    accept_single_mask_without_containment: bool = True,
) -> Optional[SelectedCentroidMask]:
    """
    TAB-Agent exact mask selection.

    Single mask: accept directly. Multiple masks: accept the first mask that
    contains the centroid point; otherwise choose the nearest mask with no
    maximum-distance gate.
    """
    if masks is None or len(masks) == 0:
        return None

    min_distance = float("inf")
    fallback = None

    for idx, mask in enumerate(masks):
        mask_np = _mask_to_numpy(mask)
        bool_mask = mask_np > 0.5

        if bool_mask.ndim > 2:
            bool_mask = np.squeeze(bool_mask) > 0.5

        if len(masks) == 1 and accept_single_mask_without_containment:
            return SelectedCentroidMask(index=idx, mask=bool_mask, method="single_mask")

        if not (0 <= v_proj < bool_mask.shape[0] and 0 <= u_proj < bool_mask.shape[1]):
            continue

        if bool_mask[v_proj, u_proj]:
            return SelectedCentroidMask(index=idx, mask=bool_mask, method="contains_centroid", distance_px=0.0)

        y_idx, x_idx = np.where(bool_mask)
        if len(y_idx) == 0:
            continue
        distances = np.sqrt((x_idx - u_proj) ** 2 + (y_idx - v_proj) ** 2)
        current_min_dist = float(np.min(distances))
        if current_min_dist < min_distance:
            min_distance = current_min_dist
            fallback = SelectedCentroidMask(
                index=idx,
                mask=bool_mask,
                method="nearest_fallback",
                distance_px=current_min_dist,
            )

    if (
        fallback is not None
        and max_fallback_distance_px is not None
        and fallback.distance_px is not None
        and fallback.distance_px > max_fallback_distance_px
    ):
        return None

    return fallback


def _save_mask_visualization(image_rgb: np.ndarray, mask: np.ndarray, u_proj: int, v_proj: int, output_path: str) -> None:
    overlay = image_rgb.copy()
    overlay_color = np.array([0, 255, 0], dtype=np.uint8)
    alpha = 0.5
    overlay[mask] = (
        (1 - alpha) * overlay[mask].astype(np.float32) + alpha * overlay_color.astype(np.float32)
    ).astype(np.uint8)
    cv2.circle(overlay, (u_proj, v_proj), radius=6, color=(255, 0, 0), thickness=-1)
    Image.fromarray(overlay).save(output_path)


def run_centroid_complete(
    *,
    initial_points: np.ndarray,
    candidate_frames: Sequence[str],
    posed_images_dir: str,
    scene_dir: str,
    scene_info: Dict,
    align_matrix: Optional[np.ndarray],
    target_class: str,
    sam_segmenter,
    load_camera_params_fn: Callable[[str], Optional[np.ndarray]],
    output_dir: str,
    visualize: bool = True,
    depth_tolerance: float = 0.4,
    depth_window_size: int = 1,
    sam_threshold: float = 0.5,
    max_fallback_distance_px: Optional[float] = None,
    accept_single_mask_without_containment: bool = True,
) -> CentroidCompleteSummary:
    """Run TAB-Agent-style centroid completion and return accepted masks."""
    os.makedirs(output_dir, exist_ok=True)
    vis_dir = os.path.join(output_dir, "centroid_vis")
    mask_vis_dir = os.path.join(output_dir, "centroid_vis_masks")
    if visualize:
        os.makedirs(vis_dir, exist_ok=True)
        os.makedirs(mask_vis_dir, exist_ok=True)

    centroid = compute_centroid(initial_points)
    if centroid is None:
        return CentroidCompleteSummary(success=False, centroid_aligned=None, output_dir=output_dir)

    frame_results: List[CentroidFrameResult] = []

    for rel_frame_path in candidate_frames:
        rgb_path = rel_frame_path if os.path.isabs(rel_frame_path) else os.path.join(posed_images_dir, rel_frame_path)
        frame_no_ext = os.path.splitext(rgb_path)[0]
        frame_id = os.path.splitext(os.path.basename(rgb_path))[0]
        depth_path = frame_no_ext + ".png"

        if not os.path.exists(rgb_path) or not os.path.exists(depth_path):
            frame_results.append(CentroidFrameResult(rgb_path, frame_id, False, reason="missing_frame_or_depth"))
            continue

        camera_to_world = load_camera_params_fn(frame_no_ext)
        if camera_to_world is None or np.any(~np.isfinite(camera_to_world)):
            frame_results.append(CentroidFrameResult(rgb_path, frame_id, False, reason="invalid_camera"))
            continue

        image_rgb = np.array(Image.open(rgb_path).convert("RGB"))
        depth_image = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth_image is None:
            frame_results.append(CentroidFrameResult(rgb_path, frame_id, False, reason="missing_depth"))
            continue

        projection, reason = project_centroid_to_frame(
            centroid_aligned=centroid,
            camera_to_world=camera_to_world,
            scene_info=scene_info,
            color_shape=image_rgb.shape[:2],
            depth_shape=depth_image.shape[:2],
            align_matrix=align_matrix,
        )
        if projection is None:
            frame_results.append(CentroidFrameResult(rgb_path, frame_id, False, reason=reason))
            continue

        projection.frame_path = rgb_path
        projection.frame_id = frame_id

        visible, visible_reason, actual_z = check_centroid_depth_visibility(
            depth_image=depth_image,
            u_depth=projection.u_depth,
            v_depth=projection.v_depth,
            z_predict=projection.z_predict,
            depth_tolerance=depth_tolerance,
            depth_window_size=depth_window_size,
        )
        projection.actual_z = actual_z
        if not visible:
            frame_results.append(CentroidFrameResult(
                rgb_path,
                frame_id,
                False,
                reason=visible_reason,
                u_proj=projection.u_proj,
                v_proj=projection.v_proj,
                u_depth=projection.u_depth,
                v_depth=projection.v_depth,
                z_predict=projection.z_predict,
                actual_z=actual_z,
            ))
            continue

        if visualize:
            centroid_vis = image_rgb.copy()
            cv2.circle(centroid_vis, (projection.u_proj, projection.v_proj), radius=15, color=(255, 255, 255), thickness=4)
            cv2.circle(centroid_vis, (projection.u_proj, projection.v_proj), radius=12, color=(0, 0, 255), thickness=-1)
            cv2.drawMarker(centroid_vis, (projection.u_proj, projection.v_proj), color=(0, 0, 0), markerType=cv2.MARKER_CROSS, markerSize=25, thickness=2)
            Image.fromarray(centroid_vis).save(os.path.join(vis_dir, f"centroid_vis_{frame_id}.jpg"))

        seg_result = sam_segmenter.segment_with_target_class_instances(
            image=image_rgb,
            target_class=target_class,
            threshold=sam_threshold,
        )
        masks = seg_result.get("masks", []) if seg_result else []
        selected = select_mask_by_centroid_projection(
            masks,
            projection.u_proj,
            projection.v_proj,
            max_fallback_distance_px=max_fallback_distance_px,
            accept_single_mask_without_containment=accept_single_mask_without_containment,
        )
        if selected is None:
            frame_results.append(CentroidFrameResult(
                rgb_path,
                frame_id,
                False,
                reason="no_centroid_mask",
                u_proj=projection.u_proj,
                v_proj=projection.v_proj,
                u_depth=projection.u_depth,
                v_depth=projection.v_depth,
                z_predict=projection.z_predict,
                actual_z=actual_z,
            ))
            continue

        if visualize:
            _save_mask_visualization(
                image_rgb=image_rgb,
                mask=selected.mask,
                u_proj=projection.u_proj,
                v_proj=projection.v_proj,
                output_path=os.path.join(mask_vis_dir, f"filtered_mask_{frame_id}.jpg"),
            )

        frame_results.append(CentroidFrameResult(
            rgb_path,
            frame_id,
            True,
            mask=selected.mask,
            method=selected.method,
            reason="accepted",
            u_proj=projection.u_proj,
            v_proj=projection.v_proj,
            u_depth=projection.u_depth,
            v_depth=projection.v_depth,
            z_predict=projection.z_predict,
            actual_z=actual_z,
            distance_px=selected.distance_px,
        ))

    summary = CentroidCompleteSummary(
        success=any(r.success for r in frame_results),
        centroid_aligned=[float(x) for x in centroid.tolist()],
        frame_results=frame_results,
        output_dir=output_dir,
    )
    save_centroid_complete_summary(summary, output_dir)
    return summary


def save_centroid_complete_summary(summary: CentroidCompleteSummary, output_dir: str) -> None:
    path = os.path.join(output_dir, "centroid_complete_results.json")
    serializable = {
        "success": summary.success,
        "centroid_aligned": summary.centroid_aligned,
        "num_frames": len(summary.frame_results),
        "num_success": len(summary.successful_results),
        "frames": [
            {
                "frame_path": r.frame_path,
                "frame_id": r.frame_id,
                "success": r.success,
                "method": r.method,
                "reason": r.reason,
                "u_proj": r.u_proj,
                "v_proj": r.v_proj,
                "u_depth": r.u_depth,
                "v_depth": r.v_depth,
                "z_predict": r.z_predict,
                "actual_z": r.actual_z,
                "distance_px": r.distance_px,
            }
            for r in summary.frame_results
        ],
    }
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)


def build_reconstruction_from_centroid_masks(
    *,
    centroid_results: Sequence[CentroidFrameResult],
    scene_dir: str,
    align_matrix: Optional[np.ndarray],
    extract_pointcloud_fn: Callable,
    merge_pointclouds_fn: Callable,
    align_axis_transform_fn: Callable,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Build the final point cloud from centroid-complete masks."""
    pointclouds = []

    for result in centroid_results:
        if not result.success or result.mask is None:
            continue

        frame_no_ext = os.path.splitext(result.frame_path)[0]
        image_rgb = np.array(Image.open(result.frame_path).convert("RGB"))
        points, colors = extract_pointcloud_fn(
            frame_path=frame_no_ext,
            mask=result.mask,
            scene_dir=scene_dir,
            rgb_image=image_rgb,
        )
        if len(points) > 0:
            pointclouds.append((points, colors, None, None))

    if not pointclouds:
        return np.array([]).reshape(0, 3), None

    merged_points, merged_colors = merge_pointclouds_fn(pointclouds)
    if align_matrix is not None and len(merged_points) > 0:
        merged_points = align_axis_transform_fn(merged_points, align_matrix)

    return merged_points, merged_colors
