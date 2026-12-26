"""Segment candidate instances and combine observations across views to localize the target in 3D."""

import os
import sys
import json
import re
import torch
import numpy as np
import logging
import argparse
import traceback
import signal
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from PIL import Image
from glob import glob
from tqdm import tqdm
from PIL import ImageDraw, ImageFont
import random
import cv2
import base64
import io

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


def init_reproducibility(seed: int = 3407, cuda_deterministic: bool = True):
    """Initialize RNGs for reproducible SAM/VLM-adjacent post-processing."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = cuda_deterministic
        torch.backends.cudnn.benchmark = not cuda_deterministic

# ============================================================================
# ============================================================================

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_EXPLORE_DIR = os.path.dirname(_SCRIPT_DIR)
_PROJECT_ROOT = os.path.dirname(_EXPLORE_DIR)

if _EXPLORE_DIR not in sys.path:
    sys.path.insert(0, _EXPLORE_DIR)

from common.B1_camera_utils import (
    load_camera_params,
    load_intrinsic,
    depth_to_points,
    load_scene_info,
)

from common.centroid_complete_utils import (
    build_reconstruction_from_centroid_masks,
    run_centroid_complete,
)

# TAB-Agent exact centroid-complete mode:
# - single raw depth pixel occlusion check
# - depth_tolerance = 0.4m
# - no max-distance gate for nearest-mask fallback
# - single SAM mask is accepted directly
ENABLE_CENTROID_COMPLETE = True
CENTROID_COMPLETE_STRICT_TAB = True
CENTROID_COMPLETE_DEPTH_TOLERANCE = 0.4
CENTROID_COMPLETE_DEPTH_WINDOW_SIZE = 1
CENTROID_COMPLETE_MAX_FALLBACK_DISTANCE_PX = None
CENTROID_COMPLETE_ACCEPT_SINGLE_MASK_WITHOUT_CONTAINMENT = True
CENTROID_COMPLETE_SAM_THRESHOLD = 0.5
VLM_RECONSTRUCTION_TOP_K = 15
VLM_RECONSTRUCTION_MIN_SCORE = 3.0
VLM_RECONSTRUCTION_VLM_WEIGHT = 0.8
VLM_RECONSTRUCTION_GEOMETRY_WEIGHT = 0.2

BATCH_VERIFICATION_PATH = os.path.join(_SCRIPT_DIR, 'outputs', 'batch_verification_clip_LaZSL_ddl.json')

VLM_RESULTS_PATH = os.path.join(_SCRIPT_DIR, 'outputs', 'A3_view_level', 'results.json')

STEP1_PARSED_RESULTS_PATH = os.path.join(_PROJECT_ROOT, 'data', 'scanrefer', 'scanrefer_val.json')

B3_OUTPUT_ROOT = os.path.join(_SCRIPT_DIR, 'outputs', 'B3_Instance_level_ddl')

_LOCAL_SAM3_PATH = os.environ.get('SCALE3DVG_SAM3_MODEL', os.path.join(_PROJECT_ROOT, "model_weights", "sam3"))

VLM_ASSESS_PANO_QUALITY_PROMPT = """
You are an expert at assessing whether a panoramic view provides useful spatial context.

## Your Task
Given a panoramic view image, determine if it shows a meaningful 3D scene with visible objects and spatial structure.

## Evaluation Criteria
- Is the scene recognizable (e.g., room interior, outdoor environment)?
- Are there visible objects or structures in the image?
- Is the image too dark, too bright, or otherwise unusable?
- Can you identify spatial relationships (floors, walls, objects)?

## Output Format
You MUST return a strict JSON object:
{
  "is_usable": true or false,
  "quality_score": <0.0 to 5.0>,
  "reason": "<brief explanation>"
}

- quality_score >= 3.0: Scene is recognizable and usable
- quality_score < 3.0: Scene is unclear, too dark/bright, or unusable

CRITICAL: Output ONLY valid, raw JSON. No Markdown code blocks.
"""

# ============================================================================
# ============================================================================

def setup_logger(name: str = 'B3_Segmentation') -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger

logger = setup_logger()

_DASHSCOPE_API_CONFIG = {
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "api_key": os.environ.get("DASHSCOPE_API_KEY", ""),
    "model": "qwen3.6-plus",
    "timeout": 120,
}

_openai_client = None


def get_openai_client() -> OpenAI:
    """Get the DashScope client using credentials from the environment."""
    global _openai_client
    if OpenAI is None:
        raise ImportError("Install openai to use --use_api mode: pip install openai")
    if _openai_client is None:
        _openai_client = OpenAI(
            api_key=_DASHSCOPE_API_CONFIG["api_key"],
            base_url=_DASHSCOPE_API_CONFIG["base_url"],
        )
    return _openai_client


def _call_dashscope_api(
    messages: List[Dict],
    response_format: Dict = None,
    max_tokens: int = 200,
    temperature: float = 0.1,
) -> str:
    client = get_openai_client()
    call_kwargs = {
        "model": _DASHSCOPE_API_CONFIG["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "extra_body": {"enable_thinking": False},
    }
    if response_format:
        call_kwargs["response_format"] = response_format

    for attempt in range(3):
        try:
            completion = client.chat.completions.create(**call_kwargs)
            return completion.choices[0].message.content
        except Exception as e:
            logger.warning(f"[DashScope API] Error: {e}, retry {attempt + 1}/3")
            if attempt == 2:
                raise
    return ""


def _encode_image_to_base64(image_path: str) -> str:
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

# Open3D for point cloud processing (TAB-Agent style)
try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False
    logger.warning("[PointCloud] Open3D not installed, point cloud postprocessing unavailable")

# ============================================================================
# ============================================================================
try:
    from common.panorama_projection_utils import (
        load_panoramic_views,
        project_single_frame_mask,
        VIEW_ORDER,
    )
    _PANORAMA_UTILS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"[Panorama augmentation] Could not import panorama_projection_utils: {e}")
    _PANORAMA_UTILS_AVAILABLE = False

A3_RESULTS_PATH = os.path.join(_SCRIPT_DIR, 'outputs', 'A3_view_level', 'results.json')

_USE_PANO_ENHANCE = True

_panorama_mask_cache = {}

# ============================================================================
# ============================================================================
VLM_SELECT_BEST_PANO_VIEW_PROMPT = """
You are an expert at selecting the best viewing angle for understanding a 3D scene.

## Your Task
Given 5 different views of the same scene and a query description, select the ONE view that BEST shows the target object and its spatial relationships as described in the query.

## Input Information
- **Query**: Natural language description of the target object
- **Parsed Query** (JSON):
  - `target_class`: Object category (e.g., "chair", "monitor", "window")
  - `attributes`: Visual appearance (e.g., "brown", "wooden", "tall")
  - `conditions`: Spatial position and relational constraints (e.g., "next to the table", "on the ceiling", "leftmost")

## View Types
The 5 views are all bird's-eye perspectives looking at the scene center:
- **Top**: Bird's-eye view (directly above)
- **Left**: Left-side perspective (from left front)
- **Right**: Right-side perspective (from right front)
- **Up**: Front-side perspective (from front)
- **Down**: Back-side perspective (from back)

All views are oblique top-down perspectives, like a drone circling around and photographing a target on the ground from different angles, with Top being directly overhead.

## Selection Criteria
Choose the view that BEST shows:
1. **The target object** - select the view where the target object appears most clearly and completely
2. **The spatial relationships** mentioned in the query (e.g., "left of desk", "on ceiling", "between chairs")
3. **Any distinguishing attributes** (color, size, position)

Consider each view carefully and select the one where you can most clearly identify the specific object described in the query.

## Output Format
Return a strict JSON object:
{
  "selected_view": "<one of: top, left, right, up, down>",
  "reason": "<1-2 sentences explaining why this view best shows the target object and its relationships>"
}

## Important
- Examine ALL 5 views carefully before making your decision
- The best view depends on WHERE and HOW the object appears most clearly in each view
- Do NOT default to any specific view - let the actual image content guide your choice

CRITICAL: Output ONLY valid, raw JSON. No Markdown code blocks.
"""

# ============================================================================
# ============================================================================

def get_depth_intrinsics(intrinsic_matrix: np.ndarray) -> Tuple[float, float, float, float]:
    if intrinsic_matrix.shape[0] >= 3 and intrinsic_matrix.shape[1] >= 3:
        fx = float(intrinsic_matrix[0, 0])
        fy = float(intrinsic_matrix[1, 1])
        cx = float(intrinsic_matrix[0, 2])
        cy = float(intrinsic_matrix[1, 2])
    else:
        fx, fy, cx, cy = intrinsic_matrix[:4]
    return fx, fy, cx, cy


def load_raw_depth(frame_path: str, depth_scale: float = 1000.0) -> Tuple[np.ndarray, Tuple[int, int]]:
    depth_path = frame_path + '.png'
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"Depth map not found: {depth_path}")

    H, W = depth.shape[:2]
    depth_dim = (W, H)

    depth = depth.astype(np.float32) / depth_scale

    logger.debug(f"[RawDepth] Loading depth map: {depth_path}, size={depth_dim}")
    return depth, depth_dim


def load_raw_depth_and_image(frame_path: str, depth_scale: float = 1000.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int], Tuple[int, int]]:
    img_path = frame_path + '.jpg'
    img = cv2.imread(img_path)
    if img is None:
        img_path = frame_path + '.png'
        img = cv2.imread(img_path)
    rgb_dim = (img.shape[1], img.shape[0])

    depth, depth_dim = load_raw_depth(frame_path, depth_scale)

    return img, depth, rgb_dim, depth_dim


def map_mask_to_depth_coords(
    mask: np.ndarray,
    rgb_dim: Tuple[int, int],
    depth_dim: Tuple[int, int]
) -> np.ndarray:
    """Map RGB mask pixels to depth image coordinates."""
    H_rgb, W_rgb = mask.shape[:2]
    H_depth, W_depth = depth_dim[1], depth_dim[0]

    if W_rgb == W_depth and H_rgb == H_depth:
        return mask.copy()

    scale_u = W_depth / W_rgb
    scale_v = H_depth / H_rgb

    depth_mask = np.zeros((H_depth, W_depth), dtype=mask.dtype)

    y_indices, x_indices = np.where(mask > 0)

    if len(x_indices) == 0:
        return depth_mask

    x_depth = np.round(x_indices * scale_u).astype(np.int32)
    y_depth = np.round(y_indices * scale_v).astype(np.int32)

    x_depth = np.clip(x_depth, 0, W_depth - 1)
    y_depth = np.clip(y_depth, 0, H_depth - 1)

    depth_mask[y_depth, x_depth] = mask[y_indices, x_indices]

    return depth_mask


def check_extrinsic_valid(extrinsic: np.ndarray, frame_path: str = "") -> bool:
    if extrinsic is None:
        logger.warning(f"[Extrinsic] Empty extrinsics: {frame_path}")
        return False

    if np.any(np.isinf(extrinsic)) or np.any(np.isnan(extrinsic)):
        logger.warning(f"[Extrinsic] Extrinsics contain-inf or nan: {frame_path}")
        logger.warning(f"[Extrinsic] Contents:\n{extrinsic}")
        return False

    return True


def get_scene_all_valid_frames(scene_dir: str, posed_images_dir: str) -> List[str]:
    from common.B1_camera_utils import load_camera_params

    valid_frames = []

    jpg_pattern = os.path.join(scene_dir, '*.jpg')
    jpg_files = glob(jpg_pattern)

    for jpg_path in jpg_files:
        frame_path_no_ext = jpg_path[:-4]

        try:
            extrinsic = load_camera_params(frame_path_no_ext)
            if check_extrinsic_valid(extrinsic, frame_path_no_ext):
                rel_path = os.path.relpath(jpg_path, posed_images_dir)
                valid_frames.append(rel_path)
        except Exception as e:
            continue

    return sorted(valid_frames)


def resolve_posed_frame_path(frame_path: str, posed_images_dir: str) -> str:
    """Resolve frame paths saved before the dataset was moved to this server."""
    full_path = os.path.normpath(os.path.join(posed_images_dir, frame_path))
    if os.path.isfile(full_path):
        return full_path

    # A3 results may contain an old absolute path or a relpath to that path.
    marker = os.sep + 'posed_images' + os.sep
    if marker in full_path:
        relative_frame = full_path.rsplit(marker, 1)[1]
        return os.path.normpath(os.path.join(posed_images_dir, relative_frame))
    return full_path


def get_fallback_frames_for_query(
    query_data: Dict,
    posed_images_dir: str,
    matched_score_threshold: float = None,
) -> List[Tuple[str, float]]:
    unmatched_frames = query_data.get('unmatched_frames', [])
    matched_score = float(matched_score_threshold or 0.0)
    min_fallback_score = A3_FALLBACK_MIN_SCORE

    high_score_frames = []
    matched_score_frames = []

    for frame_data in unmatched_frames:
        frame_rgb_path = frame_data.get('rgb_path', '')
        frame_score = frame_data.get('score', 0.0)
        if not frame_rgb_path:
            continue

        rel_path = os.path.relpath(
            resolve_posed_frame_path(frame_rgb_path, posed_images_dir), posed_images_dir
        )
        candidate = (rel_path, frame_score)

        if frame_score >= min_fallback_score:
            high_score_frames.append(candidate)
        if frame_score >= matched_score:
            matched_score_frames.append(candidate)

    fallback_frames = high_score_frames if high_score_frames else matched_score_frames

    fallback_frames.sort(key=lambda x: x[1], reverse=True)

    return fallback_frames


def backproject_mask_to_pointcloud(
    mask: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Recover 3D points from depth samples inside the segmentation mask."""
    H, W = mask.shape[:2]

    if mask.dtype != np.uint8:
        mask = (mask > 0.5).astype(np.uint8)

    y_indices, x_indices = np.where(mask > 0)

    if len(x_indices) == 0:
        logger.debug("[backproject] Empty mask")
        return np.array([]).reshape(0, 3), np.array([])

    fx, fy, cx, cy = get_depth_intrinsics(intrinsic)

    z = depth[y_indices, x_indices]

    total_mask_pixels = len(z)

    valid_depth = z > 0.001
    x_indices = x_indices[valid_depth]
    y_indices = y_indices[valid_depth]
    z = z[valid_depth]

    logger.debug(f"[backproject] Depth filter: {total_mask_pixels} → {len(z)} valid points")

    if len(z) == 0:
        masked_depths = depth[mask > 0]
        valid_masked_depths = masked_depths[masked_depths > 0]
        if len(valid_masked_depths) > 0:
            logger.warning(f"[backproject] Depth range within mask: min={valid_masked_depths.min():.4f}m, max={valid_masked_depths.max():.4f}m")
        return np.array([]).reshape(0, 3), np.array([])

    x_cam = (x_indices - cx) * z / fx
    y_cam = (y_indices - cy) * z / fy

    camera_points = np.stack([x_cam, y_cam, z], axis=-1)
    camera_points_h = np.hstack([camera_points, np.ones((len(camera_points), 1))])
    world_points_h = (extrinsic @ camera_points_h.T).T
    pointcloud = world_points_h[:, :3]

    logger.debug(f"[backproject] Back-projected: {len(pointcloud)}   3D points")
    return pointcloud, np.ones(len(pointcloud), dtype=bool)


def project_pointcloud_to_image(
    pointcloud: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    depth_map: np.ndarray = None,
    image_shape: Tuple[int, int] = None,
    vis_threshold: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    if image_shape is None:
        H, W = 480, 640
    else:
        H, W = image_shape

    projected_mask = np.zeros((H, W), dtype=np.uint8)
    depth_hint = np.zeros((H, W), dtype=np.float32)

    if len(pointcloud) == 0:
        return projected_mask, depth_hint

    fx, fy, cx, cy = get_depth_intrinsics(intrinsic)

    world_to_camera = np.linalg.inv(extrinsic)
    points_h = np.hstack([pointcloud, np.ones((len(pointcloud), 1))])
    camera_points_h = (world_to_camera @ points_h.T).T
    camera_points = camera_points_h[:, :3]

    X_c, Y_c, Z_c = camera_points[:, 0], camera_points[:, 1], camera_points[:, 2]

    front_mask = Z_c > 0
    X_c, Y_c, Z_c = X_c[front_mask], Y_c[front_mask], Z_c[front_mask]

    if len(Z_c) == 0:
        return projected_mask, depth_hint

    u = (X_c * fx / Z_c) + cx
    v = (Y_c * fy / Z_c) + cy

    u_int = np.round(u).astype(np.int32)
    v_int = np.round(v).astype(np.int32)

    inside_mask = (u_int >= 0) & (u_int < W) & (v_int >= 0) & (v_int < H)

    u_int = u_int[inside_mask]
    v_int = v_int[inside_mask]
    Z_c = Z_c[inside_mask]

    if len(Z_c) == 0:
        return projected_mask, depth_hint

    if depth_map is not None:
        actual_depth = depth_map[v_int, u_int]
        depth_diff = np.abs(Z_c - actual_depth)
        visible = depth_diff <= vis_threshold * actual_depth

        u_int = u_int[visible]
        v_int = v_int[visible]
        Z_c = Z_c[visible]

        if len(Z_c) == 0:
            return projected_mask, depth_hint

    for i in range(len(u_int)):
        if Z_c[i] < depth_hint[v_int[i], u_int[i]] or depth_hint[v_int[i], u_int[i]] == 0:
            projected_mask[v_int[i], u_int[i]] = 255
            depth_hint[v_int[i], u_int[i]] = Z_c[i]

    return projected_mask, depth_hint


def project_pointcloud_to_image_dense(
    pointcloud: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
    image_shape: Tuple[int, int],
    exp_depth: np.ndarray = None,
    occlusion_threshold: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, W = image_shape
    projected_mask = np.zeros((H, W), dtype=np.uint8)
    depth_map = np.full((H, W), np.inf, dtype=np.float32)
    visible_point_indices = np.zeros(len(pointcloud), dtype=bool)

    if len(pointcloud) == 0:
        return projected_mask, depth_map, visible_point_indices

    fx, fy, cx, cy = get_depth_intrinsics(intrinsic)

    world_to_camera = np.linalg.inv(extrinsic)
    points_h = np.hstack([pointcloud, np.ones((len(pointcloud), 1))])
    camera_points_h = (world_to_camera @ points_h.T).T
    camera_points = camera_points_h[:, :3]

    X_c, Y_c, Z_c = camera_points[:, 0], camera_points[:, 1], camera_points[:, 2]

    valid_front = Z_c > 0
    if np.sum(valid_front) == 0:
        return projected_mask, depth_map, visible_point_indices

    u = (X_c * fx / Z_c) + cx
    v = (Y_c * fy / Z_c) + cy

    u_int = np.round(u).astype(np.int32)
    v_int = np.round(v).astype(np.int32)

    valid = (u_int >= 0) & (u_int < W) & (v_int >= 0) & (v_int < H) & valid_front

    valid_indices = np.where(valid)[0]
    if len(valid_indices) == 0:
        return projected_mask, depth_map, visible_point_indices

    u_valid = u_int[valid_indices]
    v_valid = v_int[valid_indices]
    Z_valid = Z_c[valid_indices]

    for i, idx in enumerate(valid_indices):
        px, py, pz = u_valid[i], v_valid[i], Z_valid[i]
        if pz < depth_map[py, px] or depth_map[py, px] == 0:
            depth_map[py, px] = pz
            projected_mask[py, px] = 255
            visible_point_indices[idx] = True

    depth_map[np.isinf(depth_map)] = 0

    if exp_depth is not None:
        occlusion_mask = (depth_map > 0) & (exp_depth > 0) & (depth_map > exp_depth + occlusion_threshold)
        projected_mask[occlusion_mask] = 0

        if np.any(occlusion_mask):
            pixel_to_indices = {}
            for i, idx in enumerate(valid_indices):
                px, py = u_valid[i], v_valid[i]
                key = (px, py)
                if key not in pixel_to_indices:
                    pixel_to_indices[key] = []
                pixel_to_indices[key].append(idx)

            occluded_coords = np.where(occlusion_mask)
            for py, px in zip(occluded_coords[0], occluded_coords[1]):
                key = (px, py)
                if key in pixel_to_indices:
                    for orig_idx in pixel_to_indices[key]:
                        visible_point_indices[orig_idx] = False

    return projected_mask, depth_map, visible_point_indices


# ============================================================================
# ============================================================================

def align_depth_to_rgb(
    depth_raw: np.ndarray,
    scene_info: Optional[Dict],
    color_w: int,
    color_h: int,
) -> np.ndarray:
    """Resample depth in the RGB camera frame."""
    depth_h, depth_w = depth_raw.shape[:2]
    depth_float = depth_raw.astype(np.float32) / 1000.0  # mm → m

    if scene_info is not None and 'intrinsic_depth' in scene_info and 'T_d2c' in scene_info:
        K_d = scene_info['intrinsic_depth']
        fx_d, fy_d = K_d[0, 0], K_d[1, 1]
        cx_d, cy_d = K_d[0, 2], K_d[1, 2]

        pts_d, _ = depth_to_points(depth_float, fx_d, fy_d, cx_d, cy_d)
        pts_d_flat = pts_d.reshape(-1, 3)

        if len(pts_d_flat) == 0:
            logger.warning("[AlignDepth] No valid depth samples")
            return np.zeros((color_h, color_w), dtype=np.float32)

        T_d2c = scene_info['T_d2c']
        pts_d_h = np.hstack([pts_d_flat, np.ones((pts_d_flat.shape[0], 1))])
        pts_c_h = (T_d2c @ pts_d_h.T).T
        pts_c = pts_c_h[:, :3]

        K_c = scene_info['intrinsic_color']
        fx_c, fy_c = K_c[0, 0], K_c[1, 1]
        cx_c, cy_c = K_c[0, 2], K_c[1, 2]

        x_c, y_c, z_c = pts_c[:, 0], pts_c[:, 1], pts_c[:, 2]
        u_c = (x_c * fx_c / z_c) + cx_c
        v_c = (y_c * fy_c / z_c) + cy_c

        u_valid = u_c.round().astype(int)
        v_valid = v_c.round().astype(int)
        valid_mask = (
            (u_valid >= 0) & (u_valid < color_w) &
            (v_valid >= 0) & (v_valid < color_h) &
            (z_c > 0)
        )
        u_valid = u_valid[valid_mask]
        v_valid = v_valid[valid_mask]
        z_valid = z_c[valid_mask]

        if len(z_valid) == 0:
            logger.warning("[AlignDepth] RGB-D No valid points after alignment")
            return np.zeros((color_h, color_w), dtype=np.float32)

        aligned_depth = np.zeros((color_h, color_w), dtype=np.float32)
        aligned_depth[v_valid, u_valid] = z_valid

    else:
        logger.info("[AlignDepth] Fallback: Using T_d2c = I")
        K_d = scene_info['intrinsic_depth']
        fx_d, fy_d = K_d[0, 0], K_d[1, 1]
        cx_d, cy_d = K_d[0, 2], K_d[1, 2]

        pts_d, _ = depth_to_points(depth_float, fx_d, fy_d, cx_d, cy_d)
        pts_d_flat = pts_d.reshape(-1, 3)

        if len(pts_d_flat) == 0:
            logger.warning("[AlignDepth] No valid depth samples (fallback)")
            return np.zeros((color_h, color_w), dtype=np.float32)

        pts_c = pts_d_flat

        K_c = scene_info['intrinsic_color']
        fx_c, fy_c = K_c[0, 0], K_c[1, 1]
        cx_c, cy_c = K_c[0, 2], K_c[1, 2]

        x_c, y_c, z_c = pts_c[:, 0], pts_c[:, 1], pts_c[:, 2]
        u_c = (x_c * fx_c / z_c) + cx_c
        v_c = (y_c * fy_c / z_c) + cy_c

        u_valid = u_c.round().astype(int)
        v_valid = v_c.round().astype(int)
        valid_mask = (
            (u_valid >= 0) & (u_valid < color_w) &
            (v_valid >= 0) & (v_valid < color_h) &
            (z_c > 0)
        )
        u_valid = u_valid[valid_mask]
        v_valid = v_valid[valid_mask]
        z_valid = z_c[valid_mask]

        if len(z_valid) == 0:
            logger.warning("[AlignDepth] No valid points after fallback alignment")
            return np.zeros((color_h, color_w), dtype=np.float32)

        aligned_depth = np.zeros((color_h, color_w), dtype=np.float32)
        aligned_depth[v_valid, u_valid] = z_valid

    return aligned_depth


# ============================================================================
# ============================================================================

def compute_aabb(points: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    if len(points) == 0:
        return np.array([]), np.array([])

    min_coords = points.min(axis=0)
    max_coords = points.max(axis=0)

    volume_dims = max_coords - min_coords
    volume_dims = np.maximum(volume_dims, eps)

    return min_coords, min_coords + volume_dims


def compute_bbox_dict(points: np.ndarray) -> Optional[Dict]:
    box_min, box_max = compute_aabb(points)
    if box_min is None or box_max is None or len(box_min) == 0 or len(box_max) == 0:
        return None

    bbox_center = (box_min + box_max) / 2.0
    bbox_size = box_max - box_min
    return {
        'cx': float(bbox_center[0]),
        'cy': float(bbox_center[1]),
        'cz': float(bbox_center[2]),
        'dx': float(bbox_size[0]),
        'dy': float(bbox_size[1]),
        'dz': float(bbox_size[2]),
        'min_coords': [float(x) for x in box_min.tolist()],
        'max_coords': [float(x) for x in box_max.tolist()],
    }


def compute_3d_box_iou(
    box1_min: np.ndarray,
    box1_max: np.ndarray,
    box2_min: np.ndarray,
    box2_max: np.ndarray,
) -> float:
    """Compute intersection over union for two 3D boxes."""
    inter_min = np.maximum(box1_min, box2_min)
    inter_max = np.minimum(box1_max, box2_max)

    inter_dims = np.maximum(inter_max - inter_min, 0)
    inter_volume = np.prod(inter_dims)

    box1_dims = box1_max - box1_min
    box2_dims = box2_max - box2_min
    vol1 = np.prod(box1_dims)
    vol2 = np.prod(box2_dims)

    union_volume = vol1 + vol2 - inter_volume

    if union_volume < 1e-9:
        return 0.0

    return inter_volume / union_volume


def compute_3d_box_iou_from_pointclouds(
    pc1: np.ndarray,
    pc2: np.ndarray,
) -> float:
    """Compare the bounding boxes of two point clouds."""
    if len(pc1) == 0 or len(pc2) == 0:
        return 0.0

    box1_min, box1_max = compute_aabb(pc1)
    box2_min, box2_max = compute_aabb(pc2)

    return compute_3d_box_iou(box1_min, box1_max, box2_min, box2_max)


def backproject_mask_to_pointcloud_3d(
    mask: np.ndarray,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    extrinsic: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    H, W = mask.shape[:2]

    if mask.dtype != np.uint8:
        mask = (mask > 0.5).astype(np.uint8)

    y_indices, x_indices = np.where(mask > 0)

    if len(x_indices) == 0:
        logger.debug("[backproject_3d] Empty mask")
        return np.array([]).reshape(0, 3), np.array([])

    fx, fy, cx, cy = get_depth_intrinsics(intrinsic)

    z = depth[y_indices, x_indices]

    total_mask_pixels = len(z)

    valid_depth = z > 0.001
    x_indices = x_indices[valid_depth]
    y_indices = y_indices[valid_depth]
    z = z[valid_depth]

    logger.debug(f"[backproject_3d] Depth filter: {total_mask_pixels} → {len(z)} valid points")

    if len(z) == 0:
        return np.array([]).reshape(0, 3), np.array([])

    x_cam = (x_indices - cx) * z / fx
    y_cam = (y_indices - cy) * z / fy

    camera_points = np.stack([x_cam, y_cam, z], axis=-1)
    camera_points_h = np.hstack([camera_points, np.ones((len(camera_points), 1))])
    world_points_h = (extrinsic @ camera_points_h.T).T
    pointcloud = world_points_h[:, :3]

    logger.debug(f"[backproject_3d] Back-projected: {len(pointcloud)}   3D points")
    return pointcloud, np.ones(len(pointcloud), dtype=bool)


def compute_pointcloud_projection_mask(
    ref_frame_path: str,
    ref_mask: np.ndarray,
    exp_frame_path: str,
    exp_depth: np.ndarray,
    scene_dir: str,
    scene_info: Optional[Dict] = None,
    align_matrix: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, W = exp_depth.shape[:2]

    ref_extrinsic = load_camera_params(ref_frame_path)
    if not check_extrinsic_valid(ref_extrinsic, ref_frame_path):
        return np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.float32)

    exp_extrinsic = load_camera_params(exp_frame_path)
    if not check_extrinsic_valid(exp_extrinsic, exp_frame_path):
        return np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.float32)

    ref_intrinsic = load_intrinsic(scene_dir)

    ref_img_path = ref_frame_path + '.jpg'
    ref_img = cv2.imread(ref_img_path)
    if ref_img is None:
        ref_img_path = ref_frame_path + '.png'
        ref_img = cv2.imread(ref_img_path)
    color_h, color_w = ref_img.shape[:2]

    ref_depth_path = ref_frame_path + '.png'
    ref_depth_raw = cv2.imread(ref_depth_path, cv2.IMREAD_UNCHANGED)
    if ref_depth_raw is None:
        logger.warning("[PointCloud] Could not load depth map")
        return np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.float32)
    depth_h, depth_w = ref_depth_raw.shape[:2]

    # =========================================================================
    # =========================================================================
    ref_depth = None

    if scene_info is not None and 'intrinsic_depth' in scene_info and 'T_d2c' in scene_info:
        logger.debug(f"[PointCloud] RGB-D Alignment: depth map ({depth_h}x{depth_w}) → RGB size ({color_h}x{color_w})")

        K_d = scene_info['intrinsic_depth']
        fx_d, fy_d = K_d[0, 0], K_d[1, 1]
        cx_d, cy_d = K_d[0, 2], K_d[1, 2]

        depth_float = ref_depth_raw.astype(np.float32) / 1000.0  # mm → m
        pts_d, _ = depth_to_points(depth_float, fx_d, fy_d, cx_d, cy_d)
        pts_d_flat = pts_d.reshape(-1, 3)

        if len(pts_d_flat) == 0:
            logger.warning("[PointCloud] No valid depth samples")
            return np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.float32)

        T_d2c = scene_info['T_d2c']
        pts_d_h = np.hstack([pts_d_flat, np.ones((pts_d_flat.shape[0], 1))])
        pts_c_h = (T_d2c @ pts_d_h.T).T
        pts_c = pts_c_h[:, :3]

        K_c = scene_info['intrinsic_color']
        fx_c, fy_c = K_c[0, 0], K_c[1, 1]
        cx_c, cy_c = K_c[0, 2], K_c[1, 2]

        x_c, y_c, z_c = pts_c[:, 0], pts_c[:, 1], pts_c[:, 2]
        u_c = (x_c * fx_c / z_c) + cx_c
        v_c = (y_c * fy_c / z_c) + cy_c

        u_valid = u_c.round().astype(int)
        v_valid = v_c.round().astype(int)
        valid_mask = (
            (u_valid >= 0) & (u_valid < color_w) &
            (v_valid >= 0) & (v_valid < color_h) &
            (z_c > 0)
        )
        u_valid = u_valid[valid_mask]
        v_valid = v_valid[valid_mask]
        z_valid = z_c[valid_mask]

        if len(z_valid) == 0:
            logger.warning("[PointCloud] RGB-D No valid points after alignment")
            return np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.float32)

        ref_depth = np.zeros((color_h, color_w), dtype=np.float32)
        ref_depth[v_valid, u_valid] = z_valid
        logger.debug(f"[PointCloud] RGB-D Alignment complete: {len(z_valid)} valid points")
    else:
        logger.debug(f"[PointCloud] Fallback: colorToDepthExtrinsics not found, Using T_d2c = I")

        K_d = scene_info['intrinsic_depth']
        fx_d, fy_d = K_d[0, 0], K_d[1, 1]
        cx_d, cy_d = K_d[0, 2], K_d[1, 2]

        depth_float = ref_depth_raw.astype(np.float32) / 1000.0  # mm → m
        pts_d, _ = depth_to_points(depth_float, fx_d, fy_d, cx_d, cy_d)
        pts_d_flat = pts_d.reshape(-1, 3)

        if len(pts_d_flat) == 0:
            logger.warning("[PointCloud] No valid depth samples")
            return np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.float32)

        T_d2c = np.eye(4)
        pts_c = pts_d_flat

        K_c = scene_info['intrinsic_color']
        fx_c, fy_c = K_c[0, 0], K_c[1, 1]
        cx_c, cy_c = K_c[0, 2], K_c[1, 2]

        x_c, y_c, z_c = pts_c[:, 0], pts_c[:, 1], pts_c[:, 2]
        u_c = (x_c * fx_c / z_c) + cx_c
        v_c = (y_c * fy_c / z_c) + cy_c

        u_valid = u_c.round().astype(int)
        v_valid = v_c.round().astype(int)
        valid_mask = (
            (u_valid >= 0) & (u_valid < color_w) &
            (v_valid >= 0) & (v_valid < color_h) &
            (z_c > 0)
        )
        u_valid = u_valid[valid_mask]
        v_valid = v_valid[valid_mask]
        z_valid = z_c[valid_mask]

        if len(z_valid) == 0:
            logger.warning("[PointCloud] No valid points after fallback alignment")
            return np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.float32)

        ref_depth = np.zeros((color_h, color_w), dtype=np.float32)
        ref_depth[v_valid, u_valid] = z_valid
        logger.info(f"[PointCloud] Fallback complete: {len(z_valid)} valid points")

    # =========================================================================
    # =========================================================================
    mask_valid_pixels = np.sum(ref_mask > 0)
    ref_depth_valid = np.sum(ref_depth > 0.01)
    logger.debug(f"[PointCloud] Valid mask pixels: {mask_valid_pixels}, Valid aligned depth pixels: {ref_depth_valid}")
    logger.debug(f"[PointCloud] RGB size: ({color_w}, {color_h})")

    if mask_valid_pixels == 0:
        logger.warning("[PointCloud] Empty reference mask")
        return np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.float32)

    pointcloud, valid_mask = backproject_mask_to_pointcloud(
        mask=ref_mask,
        depth=ref_depth,
        intrinsic=ref_intrinsic,
        extrinsic=ref_extrinsic,
    )

    if len(pointcloud) == 0:
        logger.warning("[PointCloud] Back-projection failed, Empty point cloud")
        masked_depths = ref_depth[ref_mask > 0]
        if len(masked_depths) > 0:
            logger.warning(f"[PointCloud] Masked depth statistics: min={masked_depths.min():.4f}, max={masked_depths.max():.4f}, mean={masked_depths.mean():.4f}")
        return np.zeros((H, W), dtype=np.uint8), np.zeros((H, W), dtype=np.float32)

    logger.debug(f"[PointCloud] Back-projected: {len(pointcloud)}   3D points")

    proj_mask, depth_map, visible_indices = project_pointcloud_to_image_dense(
        pointcloud, ref_intrinsic, exp_extrinsic, (H, W), exp_depth, occlusion_threshold=0.1
    )

    visible_pointcloud = pointcloud[visible_indices] if len(pointcloud) > 0 else np.array([]).reshape(0, 3)
    logger.debug(f"[PointCloud] After occlusion check: {len(pointcloud)} → {len(visible_pointcloud)} visible points")

    return proj_mask, depth_map, visible_pointcloud


def align_axis_transform(points: np.ndarray, align_matrix: np.ndarray) -> np.ndarray:
    points_h = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
    aligned = (align_matrix @ points_h.T).T
    return aligned[:, :3]


# ============================================================================
# ============================================================================

def save_pointcloud_ply(
    points: np.ndarray,
    colors: np.ndarray = None,
    output_path: str = None,
) -> bool:
    if len(points) == 0:
        logger.warning("[PointCloud] Empty point cloud, cannot save")
        return False

    try:
        header = (
            "ply\n"
            "format ascii 1.0\n"
            f"element vertex {len(points)}\n"
        )

        if colors is not None and len(colors) == len(points):
            props = (
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            )
        else:
            props = "property float x\nproperty float y\nproperty float z\n"

        header += props
        header += "end_header\n"

        with open(output_path, 'w') as f:
            f.write(header)
            for i, pt in enumerate(points):
                if colors is not None and len(colors) == len(points):
                    c = colors[i]
                    f.write(f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f} "
                            f"{int(c[0])} {int(c[1])} {int(c[2])}\n")
                else:
                    f.write(f"{pt[0]:.6f} {pt[1]:.6f} {pt[2]:.6f}\n")

        logger.info(f"[PointCloud] Saving point cloud to: {output_path} ({len(points)} points)")
        return True

    except Exception as e:
        logger.error(f"[PointCloud] Could not save point cloud: {e}")
        return False


# ============================================================================
# ============================================================================

def post_process_pointcloud(
    points: np.ndarray,
    colors: np.ndarray = None,
    target_n: int = 100000,
    random_seed: int = 3407,
    sor_nb_neighbors: int = 35,
    sor_std_ratio: float = 1.5,
    dbscan_eps: float = 0.075,
    dbscan_min_points: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    if not HAS_OPEN3D:
        logger.warning("[PostProcess] Open3D unavailable, skipping postprocessing")
        return points, colors

    if len(points) == 0:
        logger.warning("[PostProcess] Empty input point cloud")
        return np.array([]).reshape(0, 3), np.array([]).reshape(0, 3)

    logger.info(f"[PostProcess] Original points: {len(points):,}")
    sampled_points = points.copy()
    sampled_colors = colors.copy() if colors is not None else None

    if len(sampled_points) > target_n:
        rng = np.random.default_rng(random_seed)
        idx = rng.choice(len(sampled_points), target_n, replace=False)
        sampled_points = sampled_points[idx]
        if sampled_colors is not None:
            sampled_colors = sampled_colors[idx]
        logger.info(f"[PostProcess] Randomly downsampled to: {len(sampled_points):,} points")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(sampled_points)

    if sampled_colors is not None:
        if sampled_colors.dtype == np.uint8 or sampled_colors.max() > 1.0:
            processed_colors = sampled_colors.astype(np.float64) / 255.0
        else:
            processed_colors = sampled_colors.astype(np.float64)
        pcd.colors = o3d.utility.Vector3dVector(processed_colors)

    try:
        cl, ind = pcd.remove_statistical_outlier(
            nb_neighbors=sor_nb_neighbors, std_ratio=sor_std_ratio
        )
        pcd = pcd.select_by_index(ind)
        pcd_colors = np.asarray(pcd.colors) if pcd.has_colors() else None
        logger.info(f"[PostProcess] SOR remaining points: {np.asarray(pcd.points).shape[0]:,}")
    except Exception as e:
        logger.warning(f"[PostProcess] SOR failed: {e}")
        pcd_colors = np.asarray(pcd.colors) if pcd.has_colors() else None

    try:
        labels = np.array(pcd.cluster_dbscan(eps=dbscan_eps, min_points=dbscan_min_points, print_progress=False))
        max_label = labels.max()
        logger.info(f"[PostProcess] DBSCAN clustering: Found {max_label + 1} clusters")

        if max_label >= 0:
            counts = np.bincount(labels[labels >= 0])
            largest_cluster_idx = np.argmax(counts)
            ind_cluster = np.where(labels == largest_cluster_idx)[0]
            pcd = pcd.select_by_index(ind_cluster)
            logger.info(f"[PostProcess] DBSCAN After keeping largest cluster: {np.asarray(pcd.points).shape[0]:,} points")
    except Exception as e:
        logger.warning(f"[PostProcess] DBSCAN failed: {e}")

    processed_points = np.asarray(pcd.points)
    processed_colors = np.asarray(pcd.colors) if pcd.has_colors() else None

    if processed_colors is not None:
        processed_colors = (processed_colors * 255).astype(np.uint8)

    logger.info(f"[PostProcess] Final point count: {len(processed_points):,}")
    return processed_points, processed_colors


def merge_pointclouds(
    pointclouds: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    voxel_size: float = 0.0,
    enable_post_process: bool = True,
    post_process_target_n: int = 100000,
    post_process_random_seed: int = 3407,
) -> Tuple[np.ndarray, np.ndarray]:
    all_points = []
    all_colors = []

    for points, colors, extrinsic, intrinsic in pointclouds:
        if len(points) == 0:
            continue

        all_points.append(points)
        if colors is not None and len(colors) == len(points):
            all_colors.append(colors)

    if len(all_points) == 0:
        logger.warning("[Merge] No valid point clouds")
        return np.array([]), np.array([])

    merged_points = np.vstack(all_points)
    merged_colors = np.vstack(all_colors) if len(all_colors) > 0 else None

    logger.info(f"[Merge] Before merging: {len(merged_points):,} points")

    if enable_post_process and HAS_OPEN3D:
        logger.info(f"[Merge] Enable TAB-Agent style postprocessing...")
        merged_points, merged_colors = post_process_pointcloud(
            points=merged_points,
            colors=merged_colors,
            target_n=post_process_target_n,
            random_seed=post_process_random_seed,
        )
    elif voxel_size > 0:
        merged_points, merged_colors = voxel_downsample(
            merged_points, merged_colors, voxel_size
        )
        logger.info(f"[Merge] After voxelization: {len(merged_points):,} points")

    return merged_points, merged_colors


def voxel_downsample(
    points: np.ndarray,
    colors: np.ndarray = None,
    voxel_size: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    voxel_indices = np.floor(points / voxel_size).astype(np.int32)

    voxel_dict = {}
    for i, voxel_idx in enumerate(voxel_indices):
        key = tuple(voxel_idx)
        if key not in voxel_dict:
            voxel_dict[key] = {'points': [], 'colors': []}
        voxel_dict[key]['points'].append(points[i])
        if colors is not None:
            voxel_dict[key]['colors'].append(colors[i])

    downsampled_points = []
    downsampled_colors = []

    for key, data in voxel_dict.items():
        pts = np.array(data['points'])
        center = pts.mean(axis=0)
        downsampled_points.append(center)
        if colors is not None and len(data['colors']) > 0:
            clrs = np.array(data['colors'])
            avg_color = clrs.mean(axis=0)
            downsampled_colors.append(avg_color)

    downsampled_points = np.array(downsampled_points)
    downsampled_colors = np.array(downsampled_colors) if len(downsampled_colors) > 0 else None

    return downsampled_points, downsampled_colors


def extract_pointcloud_from_segmentation(
    frame_path: str,
    mask: np.ndarray,
    scene_dir: str,
    rgb_image: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    extrinsic = load_camera_params(frame_path)
    if extrinsic is None or np.any(np.isinf(extrinsic)) or np.any(np.isnan(extrinsic)):
        logger.warning(f"[ExtractPC] Invalid extrinsics: {frame_path}")
        return np.array([]).reshape(0, 3), np.array([]).reshape(0, 3)

    intrinsic = load_intrinsic(scene_dir)
    if intrinsic is None:
        logger.warning(f"[ExtractPC] Invalid intrinsics: {scene_dir}")
        return np.array([]).reshape(0, 3), np.array([]).reshape(0, 3)

    depth_path = frame_path + '.png'
    if not os.path.exists(depth_path):
        logger.warning(f"[ExtractPC] Depth map not found: {depth_path}")
        return np.array([]).reshape(0, 3), np.array([]).reshape(0, 3)

    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED) / 1000.0  # mm → m

    if rgb_image is not None:
        rgb_h, rgb_w = rgb_image.shape[:2]
        depth = cv2.resize(depth, (rgb_w, rgb_h), interpolation=cv2.INTER_NEAREST)

    points, valid_mask = backproject_mask_to_pointcloud(
        mask=mask,
        depth=depth,
        intrinsic=intrinsic,
        extrinsic=extrinsic,
    )

    if len(points) == 0:
        return np.array([]).reshape(0, 3), np.array([]).reshape(0, 3)

    colors = None
    if rgb_image is not None:
        y_indices, x_indices = np.where(mask > 0)
        valid_indices = np.where(valid_mask)[0]

        if len(valid_indices) > 0:
            colors = np.zeros((len(valid_indices), 3), dtype=np.uint8)
            for i, idx in enumerate(valid_indices):
                y, x = y_indices[idx], x_indices[idx]
                if 0 <= y < rgb_image.shape[0] and 0 <= x < rgb_image.shape[1]:
                    colors[i] = rgb_image[y, x]

    logger.debug(f"[ExtractPC] Extracted point cloud: {len(points)} points")
    return points, colors


def build_initial_reconstruction(
    reference_mask: np.ndarray,
    reference_frame: str,
    expanded_results: List,
    scene_dir: str,
    align_matrix: np.ndarray = None,
    top_k_expanded: int = 15,
) -> Tuple[np.ndarray, np.ndarray]:
    pointclouds = []

    logger.info("[Reconstruct] Processing reference point cloud...")
    ref_rgb_path = reference_frame + ('.jpg' if os.path.exists(reference_frame + '.jpg') else '.png')
    ref_rgb = cv2.imread(ref_rgb_path)
    if ref_rgb is not None:
        ref_rgb = cv2.cvtColor(ref_rgb, cv2.COLOR_BGR2RGB)

    ref_points, ref_colors = extract_pointcloud_from_segmentation(
        frame_path=reference_frame,
        mask=reference_mask,
        scene_dir=scene_dir,
        rgb_image=ref_rgb,
    )

    if len(ref_points) > 0:
        pointclouds.append((ref_points, ref_colors, None, None))
        logger.info(f"[Reconstruct] Reference point cloud: {len(ref_points)} points")

    successful_results = [r for r in expanded_results if r.success and r.mask is not None]
    if len(successful_results) > 0:
        sorted_results = sorted(successful_results, key=lambda x: x.iou_3d, reverse=True)
        selected_results = sorted_results[:top_k_expanded]
        iou_threshold = selected_results[-1].iou_3d if selected_results else None
        iou_threshold_str = f"{iou_threshold:.3f}" if iou_threshold is not None else "N/A"
        logger.info(f"[Reconstruct] From {len(successful_results)} successful frames, selected {len(selected_results)} high-quality frames (IoU threshold: {iou_threshold_str})")
        for r in selected_results:
            logger.info(f"[Reconstruct]   frames {r.frame_id}: IoU_3D={r.iou_3d:.3f}")
    else:
        selected_results = []
        logger.warning("[Reconstruct] No successful additional frames")

    logger.debug(f"[Reconstruct] Processing {len(selected_results)} additional frame point clouds...")
    for exp_result in selected_results:
        if not exp_result.success or exp_result.mask is None:
            continue

        frame_path = exp_result.frame_path
        exp_frame_no_ext = os.path.splitext(frame_path)[0]

        rgb_path = exp_frame_no_ext + ('.jpg' if os.path.exists(exp_frame_no_ext + '.jpg') else '.png')
        exp_rgb = cv2.imread(rgb_path)
        if exp_rgb is not None:
            exp_rgb = cv2.cvtColor(exp_rgb, cv2.COLOR_BGR2RGB)

        exp_points, exp_colors = extract_pointcloud_from_segmentation(
            frame_path=exp_frame_no_ext,
            mask=exp_result.mask,
            scene_dir=scene_dir,
            rgb_image=exp_rgb,
        )

        if len(exp_points) > 0:
            pointclouds.append((exp_points, exp_colors, None, None))
            logger.debug(f"[Reconstruct] Additional frame {os.path.basename(exp_frame_no_ext)}: {len(exp_points)} points")

    logger.info(f"[Reconstruct] Merging {len(pointclouds)} view point clouds...")
    merged_points, merged_colors = merge_pointclouds(pointclouds)

    if align_matrix is not None and len(merged_points) > 0:
        logger.info("[Reconstruct] Applying axis alignment...")
        merged_points = align_axis_transform(merged_points, align_matrix)

    return merged_points, merged_colors


# ============================================================================
# ============================================================================

class SAM3Segmenter:
    """Generate candidate instance masks with SAM 3."""

    def __init__(self, model_path: str = None):
        self.model_path = model_path or _LOCAL_SAM3_PATH
        self.model = None
        self.processor = None
        self._device = None

    def load_model(self):
        if self.model is not None:
            return

        try:
            from transformers import Sam3Processor, Sam3Model
        except ImportError as e:
            logger.warning(f"[SAM3] Could not import transformers: {e}")
            self.model = None
            self.processor = None
            return

        try:
            logger.info(f"[SAM3] Loading local model: {self.model_path}")
            self.model = Sam3Model.from_pretrained(self.model_path)
            self.model.to('cuda')
            self.processor = Sam3Processor.from_pretrained(self.model_path)
            self._device = 'cuda'
            logger.info("[SAM3] Model loaded!")
        except Exception as e:
            logger.warning(f"[SAM3] Could not load SAM3: {e}")
            self.model = None
            self.processor = None

    def unload_model(self):
        import torch
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.debug("[SAM3] Model unloaded")

    def segment_with_target_class_instances(
        self,
        image: np.ndarray,
        target_class: str,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        threshold: float = 0.5
    ) -> Optional[dict]:
        if self.processor is None:
            self.load_model()

        if self.processor is None:
            return None

        try:
            pil_image = Image.fromarray(image)
            img_w, img_h = pil_image.size

            inputs = self.processor(
                images=pil_image,
                text=target_class,
                return_tensors="pt"
            )
            inputs = {k: v.to('cuda') for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)

            results = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=threshold,
                mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist()
            )[0]

            masks = results['masks']
            boxes = results['boxes']
            scores = results['scores']

            if len(masks) > 0:
                return {
                    'masks': [m.cpu().numpy().astype(np.uint8) for m in masks],
                    'boxes': [b.cpu().numpy() for b in boxes],
                    'scores': [float(s) for s in scores],
                    'image_shape': (img_h, img_w),
                    'used_fallback': False
                }
            else:
                return {
                    'masks': [],
                    'boxes': [],
                    'scores': [],
                    'image_shape': (img_h, img_w),
                    'used_fallback': False
                }

        except Exception as e:
            logger.warning(f"[SAM3] Segmentation failed: {e}")
            logger.warning(f"[SAM3] Traceback: {traceback.format_exc()}")
            return None

    def segment_with_fallback(
        self,
        image: np.ndarray,
        target_class: str,
        primary_threshold: float = 0.5,
        fallback_threshold: float = 0.01,
        top_n: int = 3
    ) -> Optional[dict]:
        """Retry segmentation when the initial attempt yields no usable masks."""
        if self.processor is None:
            self.load_model()

        if self.processor is None:
            return None

        result = self.segment_with_target_class_instances(
            image=image,
            target_class=target_class,
            threshold=primary_threshold
        )

        if result is not None and len(result.get('masks', [])) > 0:
            result['used_fallback'] = False
            return result

        logger.info(f"[SAM3] Strict segmentation failed, retrying for higher recall (threshold={fallback_threshold}, top_n={top_n})")

        result = self._segment_with_threshold(image, target_class, fallback_threshold)

        if result is None or len(result.get('masks', [])) == 0:
            logger.warning(f"[SAM3] Recall retry failed: no candidates")
            return {
                'masks': [],
                'boxes': [],
                'scores': [],
                'image_shape': image.shape[:2] if len(image.shape) == 3 else image.shape,
                'used_fallback': True
            }

        masks = result['masks']
        boxes = result['boxes']
        scores = result['scores']

        sorted_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_indices = sorted_indices[:top_n]

        masks = [masks[i] for i in top_indices]
        boxes = [boxes[i] for i in top_indices]
        scores = [scores[i] for i in top_indices]

        logger.info(f"[SAM3] Recall retry succeeded: taking top-{len(masks)} candidates, confidence={[f'{s:.3f}' for s in scores]}")

        return {
            'masks': masks,
            'boxes': boxes,
            'scores': scores,
            'image_shape': result['image_shape'],
            'used_fallback': True
        }

    def _segment_with_threshold(
        self,
        image: np.ndarray,
        target_class: str,
        threshold: float
    ) -> Optional[dict]:
        if self.processor is None:
            self.load_model()

        if self.processor is None:
            return None

        try:
            pil_image = Image.fromarray(image)
            img_w, img_h = pil_image.size

            inputs = self.processor(
                images=pil_image,
                text=target_class,
                return_tensors="pt"
            )
            inputs = {k: v.to('cuda') for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)

            results = self.processor.post_process_instance_segmentation(
                outputs,
                threshold=threshold,
                mask_threshold=0.5,
                target_sizes=inputs.get("original_sizes").tolist()
            )[0]

            masks = results['masks']
            boxes = results['boxes']
            scores = results['scores']

            if len(masks) > 0:
                return {
                    'masks': [m.cpu().numpy().astype(np.uint8) for m in masks],
                    'boxes': [b.cpu().numpy() for b in boxes],
                    'scores': [float(s) for s in scores],
                    'image_shape': (img_h, img_w)
                }
            else:
                return {
                    'masks': [],
                    'boxes': [],
                    'scores': [],
                    'image_shape': (img_h, img_w)
                }

        except Exception as e:
            logger.warning(f"[SAM3] Segmentation failed: {e}")
            return None

    def segment_with_text_and_mask(
        self,
        image: np.ndarray,
        target_class: str,
        reference_mask: np.ndarray,
        threshold: float = 0.5
    ) -> Optional[dict]:
        if self.processor is None:
            self.load_model()

        if self.processor is None:
            return None

        try:
            pil_image = Image.fromarray(image)
            img_w, img_h = pil_image.size

            bool_mask = reference_mask > 0.5
            y_coords, x_coords = np.where(bool_mask)

            if len(x_coords) == 0 or len(y_coords) == 0:
                logger.warning("[SAM3 Comb] Empty reference mask")
                return None

            x_min, x_max = x_coords.min(), x_coords.max()
            y_min, y_max = y_coords.min(), y_coords.max()
            bbox = [int(x_min), int(y_min), int(x_max), int(y_max)]

            cx, cy = int(x_coords.mean()), int(y_coords.mean())

            logger.debug(f"[SAM3 Comb] target_class={target_class}, Mask size={len(x_coords)}, Image size={img_h}x{img_w}")

            class SAM3TimeoutError(Exception):
                pass

            def timeout_handler(signum, frame):
                raise SAM3TimeoutError("SAM3 Inference timed out")

            timeout_seconds = 60
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout_seconds)

            masks = []
            boxes = []
            scores = []
            use_fallback = False

            try:
                logger.debug(f"[SAM3 Comb] Method 1: Calling processor...")
                inputs = self.processor(
                    images=pil_image,
                    text=target_class,
                    return_tensors="pt"
                )
                inputs = {k: v.to('cuda') for k, v in inputs.items()}
                logger.debug(f"[SAM3 Comb] inputs moved to GPU, preparing inference...")

                with torch.no_grad():
                    outputs = self.model(**inputs)
                logger.debug(f"[SAM3 Comb] Inference complete")

                signal.alarm(0)
                results = self.processor.post_process_instance_segmentation(
                    outputs,
                    threshold=threshold,
                    mask_threshold=0.5,
                    target_sizes=inputs.get("original_sizes").tolist()
                )[0]

                masks = results['masks']
                boxes = results['boxes']
                scores = results['scores']
                logger.debug(f"[SAM3 Comb] Method 1 Success: {len(masks)} instances")

            except (TypeError, KeyError) as e:
                signal.alarm(0)
                logger.debug(f"[SAM3 Comb] Method 1 failed, using method 2 (text prompt): {e}")
                signal.alarm(timeout_seconds)
                use_fallback = True

                try:
                    inputs = self.processor(
                        images=pil_image,
                        text=target_class,
                        return_tensors="pt"
                    )
                    inputs = {k: v.to('cuda') for k, v in inputs.items()}

                    with torch.no_grad():
                        outputs = self.model(**inputs)

                    signal.alarm(0)
                    results = self.processor.post_process_instance_segmentation(
                        outputs,
                        threshold=threshold,
                        mask_threshold=0.5,
                        target_sizes=inputs.get("original_sizes").tolist()
                    )[0]

                    masks_all = results['masks']
                    boxes_all = results['boxes']
                    scores_all = results['scores']

                    if len(masks_all) == 0:
                        masks, boxes, scores = [], [], []
                    else:
                        best_idx = -1
                        best_iou = 0.0
                        for idx, m in enumerate(masks_all):
                            m_binary = (m > 0.5).astype(np.uint8)
                            ref_binary = reference_mask.astype(np.uint8)
                            intersection = np.logical_and(m_binary, ref_binary).sum()
                            union = np.logical_or(m_binary, ref_binary).sum()
                            iou = intersection / union if union > 0 else 0
                            if iou > best_iou:
                                best_iou = iou
                                best_idx = idx

                        if best_idx >= 0:
                            masks = [masks_all[best_idx]]
                            boxes = [boxes_all[best_idx]]
                            scores = [scores_all[best_idx]]
                            logger.debug(f"[SAM3 Comb] Method 2: IoU filter selection idx={best_idx}, IoU={best_iou:.3f}")
                        else:
                            masks, boxes, scores = [], [], []

                except SAM3TimeoutError:
                    signal.alarm(0)
                    raise
                except Exception as inner_e:
                    signal.alarm(0)
                    logger.warning(f"[SAM3 Comb] Method 2 also failed: {inner_e}")
                    raise

            except SAM3TimeoutError:
                signal.alarm(0)
                logger.warning(f"[SAM3 Comb] SAM3 Inference timed out ({timeout_seconds} seconds), skipping frame")
                self.unload_model()
                return None

            except Exception as e:
                signal.alarm(0)
                logger.warning(f"[SAM3 Comb] Segmentation failed: {e}")
                return None

            if len(masks) > 0:
                return {
                    'masks': [m.cpu().numpy().astype(np.uint8) if hasattr(m, 'cpu') else m for m in masks],
                    'boxes': [b.cpu().numpy() if hasattr(b, 'cpu') else b for b in boxes],
                    'scores': [float(s) for s in scores],
                    'image_shape': (img_h, img_w)
                }
            else:
                return {
                    'masks': [],
                    'boxes': [],
                    'scores': [],
                    'image_shape': (img_h, img_w)
                }

        except TimeoutError as e:
            signal.alarm(0)
            logger.warning(f"[SAM3 Comb] SAM3 Inference timed out ({timeout_seconds} seconds), skipping frame: {e}")
            self.unload_model()
            return None
        except Exception as e:
            signal.alarm(0)
            logger.warning(f"[SAM3 Comb] Combined prompt segmentation failed: {e}")
            logger.warning(f"[SAM3 Comb] Traceback: {traceback.format_exc()}")
            return None


# ============================================================================
# ============================================================================

# ============================================================================
def _parse_pano_view_response(response: str) -> Tuple[Optional[str], str]:
    try:
        response = response.strip()
        if response.startswith('```'):
            response = response.split('```')[1]
            if response.startswith('json'):
                response = response[4:]
        data = json.loads(response)
        view = data.get("selected_view", "").lower()
        if view in VIEW_ORDER:
            return view, data.get("reason", "")
        return None, f"Invalid view: {view}"
    except Exception as e:
        return None, f"Parse error: {e}"


def _parse_pano_quality_response(response: str) -> Tuple[bool, float, str]:
    try:
        response = response.strip()
        if response.startswith('```'):
            response = response.split('```')[1]
            if response.startswith('json'):
                response = response[4:]
        data = json.loads(response)
        quality_score = float(data.get("quality_score", 0.0))
        quality_score = max(0.0, min(5.0, quality_score))
        is_usable = bool(data.get("is_usable", quality_score >= 3.0))
        if quality_score < 3.0:
            is_usable = False
        return is_usable, quality_score, data.get("reason", "")
    except Exception as e:
        return False, 0.0, f"Parse error: {e}"


def _assess_pano_quality(
    pano_img: Image.Image,
    use_api: bool = False,
    max_retries: int = 3,
) -> Tuple[bool, float, str]:
    if use_api:
        img_byte_arr = io.BytesIO()
        pano_img.save(img_byte_arr, format='PNG')
        img_base64 = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')
        messages = [
            {"role": "system", "content": VLM_ASSESS_PANO_QUALITY_PROMPT.strip()},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_base64}"}},
                {"type": "text", "text": "Assess whether this panoramic view is usable for spatial context."}
            ]}
        ]
        try:
            response = _call_dashscope_api(
                messages,
                response_format={"type": "json_object"},
                max_tokens=120,
                temperature=0.1,
            )
            return _parse_pano_quality_response(response)
        except Exception as e:
            logger.warning(f"[VLM Assess Pano API] Error: {e}")
            return False, 0.0, "API_CALL_FAILED"

    global _VLM_PIPELINE
    if _VLM_PIPELINE is None:
        model_path = _resolve_qwen_model_path()
        load_local_vlm(model_path=model_path, device="cuda")

    model = _VLM_PIPELINE["model"]
    processor = _VLM_PIPELINE["processor"]
    process_vision_info = _VLM_PIPELINE["process_vision_info"]

    temp_dir = os.path.join(B3_OUTPUT_ROOT, "temp_pano_quality")
    os.makedirs(temp_dir, exist_ok=True)
    temp_path = os.path.join(temp_dir, f"pano_quality_{os.getpid()}.jpg")
    pano_img.save(temp_path, quality=95)

    messages = [
        {"role": "system", "content": [{"type": "text", "text": VLM_ASSESS_PANO_QUALITY_PROMPT.strip()}]},
        {"role": "user", "content": [
            {"type": "image", "image": temp_path},
            {"type": "text", "text": "Assess whether this panoramic view is usable for spatial context."},
        ]},
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    for attempt in range(max_retries):
        try:
            output_ids = model.generate(
                **inputs,
                max_new_tokens=120,
                do_sample=False,
                temperature=0.1,
            )
            generated_ids = [
                output_ids[i][len(input_ids):]
                for i, input_ids in enumerate(inputs['input_ids'])
            ]
            response = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()
            return _parse_pano_quality_response(response)
        except Exception as e:
            logger.warning(f"[VLM Assess Pano Local] Error: {e}, retry {attempt + 1}/{max_retries}")

    return False, 0.0, "MAX_RETRIES_EXCEEDED"


def _vlm_select_best_pano_view(
    pano_views: Dict[str, Image.Image],
    query: str,
    parsed_query: Dict,
    use_api: bool = False
) -> Tuple[Optional[str], str]:
    if use_api:
        return _vlm_select_best_pano_view_api(pano_views, query, parsed_query)
    else:
        return _vlm_select_best_pano_view_local(pano_views, query, parsed_query)


def _vlm_select_best_pano_view_api(
    pano_views: Dict[str, Image.Image],
    query: str,
    parsed_query: Dict,
    max_retries: int = 3
) -> Tuple[Optional[str], str]:
    content = []

    text_prompt = VLM_SELECT_BEST_PANO_VIEW_PROMPT.strip()
    text_prompt += f"\n\n**Query**: {query}\n\n"
    parsed_json = json.dumps(parsed_query, ensure_ascii=False, indent=2)
    text_prompt += f"**Parsed Query**:\n{parsed_json}\n\n"
    text_prompt += "Please examine all 5 views and select the best one."

    for view_name in VIEW_ORDER:
        if view_name in pano_views:
            img_byte_arr = io.BytesIO()
            pano_views[view_name].save(img_byte_arr, format='PNG')
            img_base64 = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_base64}"}
            })
            content.append({"type": "text", "text": f"[{view_name.capitalize()} View]"})

    content.append({"type": "text", "text": text_prompt})

    for attempt in range(max_retries):
        try:
            response = _call_dashscope_api(
                [
                    {"role": "system", "content": VLM_SELECT_BEST_PANO_VIEW_PROMPT.strip()},
                    {"role": "user", "content": content},
                ],
                response_format={"type": "json_object"},
                max_tokens=150,
                temperature=0.1,
            )
            return _parse_pano_view_response(response)
        except Exception as e:
            logger.warning(f"[VLM Select Pano API] Error: {e}, retry {attempt + 1}/{max_retries}")
    return None, "MAX_RETRIES_EXCEEDED"


def _vlm_select_best_pano_view_local(
    pano_views: Dict[str, Image.Image],
    query: str,
    parsed_query: Dict,
    max_retries: int = 3
) -> Tuple[Optional[str], str]:
    global _VLM_PIPELINE

    if _VLM_PIPELINE is None:
        model_path = _resolve_qwen_model_path()
        load_local_vlm(model_path=model_path, device="cuda")

    model = _VLM_PIPELINE["model"]
    processor = _VLM_PIPELINE["processor"]

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        logger.error("Missing qwen_vl_utils")
        return None, "MISSING_QWEN_UTILS"

    text_prompt = VLM_SELECT_BEST_PANO_VIEW_PROMPT.strip()
    text_prompt += f"\n\n**Query**: {query}\n\n"
    parsed_json = json.dumps(parsed_query, ensure_ascii=False, indent=2)
    text_prompt += f"**Parsed Query**:\n{parsed_json}\n\n"
    text_prompt += "Please examine all 5 views and select the best one."

    temp_dir = os.path.join(B3_OUTPUT_ROOT, "temp_pano_views")
    temp_paths = []
    for view_name in VIEW_ORDER:
        if view_name in pano_views:
            temp_path = os.path.join(temp_dir, f"{view_name}.png")
            os.makedirs(temp_dir, exist_ok=True)
            pano_views[view_name].save(temp_path)
            temp_paths.append((view_name, temp_path))

    user_content = []
    for name, path in temp_paths:
        user_content.append({"type": "image", "image": path})
        user_content.append({"type": "text", "text": f"[{name.capitalize()} View]"})
    user_content.append({"type": "text", "text": text_prompt})

    messages = [
        {"role": "system", "content": [{"type": "text", "text": VLM_SELECT_BEST_PANO_VIEW_PROMPT.strip()}]},
        {
            "role": "user",
            "content": user_content,
        }
    ]

    for attempt in range(max_retries):
        try:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(model.device)

            output_ids = model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,
                temperature=0.1,
            )
            generated_ids = [
                output_ids[i][len(input_ids):]
                for i, input_ids in enumerate(inputs['input_ids'])
            ]
            response = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()

            return _parse_pano_view_response(response)
        except Exception as e:
            logger.warning(f"[VLM Select Pano Local] Error: {e}, retry {attempt + 1}/{max_retries}")

    return None, "MAX_RETRIES_EXCEEDED"


# ============================================================================
# ============================================================================
def _load_a3_panorama_info(query_idx: int, scene_id: str) -> Tuple[Optional[str], bool]:
    if os.path.exists(A3_RESULTS_PATH):
        try:
            with open(A3_RESULTS_PATH, 'r', encoding='utf-8') as f:
                a3_data = json.load(f)
            results = a3_data.get('results', [])
            for item in results:
                if item.get('query_idx') == query_idx and item.get('scene_id') == scene_id:
                    best_view = item.get('best_pano_view')
                    use_enhance = item.get('use_pano_enhance', False)
                    if best_view and use_enhance:
                        return best_view, True
        except Exception as e:
            logger.warning(f"[Panorama augmentation] Reading A3 results failed: {e}")

    return None, False


# ============================================================================
# ============================================================================
def _generate_frame_panorama_mask(
    scene_id: str,
    rgb_path: str,
    best_view: str,
    query_idx: int = None,
    output_dir: str = None,
    device: str = 'cuda'
) -> Optional[str]:
    if not _PANORAMA_UTILS_AVAILABLE:
        return None

    frame_id = os.path.basename(rgb_path).replace('.jpg', '').replace('.png', '')
    cache_key = (query_idx, scene_id, frame_id, best_view)
    if cache_key in _panorama_mask_cache:
        return _panorama_mask_cache[cache_key]

    try:
        masked_img, _ = project_single_frame_mask(
            scene_id=scene_id,
            rgb_path=rgb_path,
            best_view=best_view,
            device=device,
            downsample=4
        )

        if masked_img is not None:
            if output_dir is None:
                frame_basename = os.path.basename(rgb_path).replace('.jpg', '').replace('.png', '')
                output_dir = os.path.join(B3_OUTPUT_ROOT, f"query_{query_idx:04d}_{scene_id}", "reference_segmentation")

            os.makedirs(output_dir, exist_ok=True)
            pano_save_path = os.path.join(output_dir, f"{frame_id}_pano_mask.jpg")
            masked_img.save(pano_save_path, quality=95)
            logger.info(f"  [Panorama augmentation] Saving mask image: {pano_save_path}")

            _panorama_mask_cache[cache_key] = pano_save_path
            return pano_save_path

    except Exception as e:
        logger.warning(f"[Panorama augmentation] Generating frame {rgb_path} mask failed: {e}")

    return None


# ============================================================================
# ============================================================================
def _get_panorama_mask_for_vlm(
    scene_id: str,
    rgb_path: str,
    query_idx: int,
    output_dir: str = None,
    device: str = 'cuda',
    use_pano_enhance: bool = True,
    use_api: bool = False,
    query: str = "",
    parsed_query: Dict = None
) -> Tuple[Optional[str], bool]:
    if not use_pano_enhance:
        return None, False

    if not _PANORAMA_UTILS_AVAILABLE:
        return None, False

    best_view, a3_use_pano = _load_a3_panorama_info(query_idx, scene_id)

    if not best_view:
        logger.info(f"[Panorama augmentation] A3 No panorama information, for scene {scene_id} Calling VLM selection...")
        try:
            pano_views = load_panoramic_views(scene_id)
            if pano_views:
                best_view, view_reason = _vlm_select_best_pano_view(
                    pano_views, query, parsed_query or {}, use_api=use_api
                )
                if best_view and best_view in pano_views:
                    is_usable, quality_score, quality_reason = _assess_pano_quality(
                        pano_views[best_view],
                        use_api=use_api,
                    )
                    logger.info(
                        f"[Panorama augmentation] Panorama quality assessment: usable={is_usable}, "
                        f"score={quality_score:.1f}, reason={quality_reason[:60]}"
                    )
                    if is_usable:
                        logger.info(f"[Panorama augmentation] VLM Selected view: {best_view} - {view_reason[:60]}")
                    else:
                        logger.warning(f"[Panorama augmentation] Poor panorama quality, disabling augmentation: {quality_reason[:60]}")
                        return None, False
                else:
                    logger.warning(f"[Panorama augmentation] VLM Selection failed: {best_view}, using default top")
                    best_view = 'top'
                    if best_view in pano_views:
                        is_usable, quality_score, quality_reason = _assess_pano_quality(
                            pano_views[best_view],
                            use_api=use_api,
                        )
                        logger.info(
                            f"[Panorama augmentation] Default top quality assessment: usable={is_usable}, "
                            f"score={quality_score:.1f}, reason={quality_reason[:60]}"
                        )
                        if not is_usable:
                            logger.warning(f"[Panorama augmentation] Default top quality too low, disabling augmentation: {quality_reason[:60]}")
                            return None, False
            else:
                logger.warning(f"[Panorama augmentation] Could not load panorama, disabling augmentation")
                return None, False
        except Exception as e:
            logger.warning(f"[Panorama augmentation] Panorama load failed: {e}, using default top")
            best_view = 'top'
            try:
                pano_views = load_panoramic_views(scene_id)
                if pano_views and best_view in pano_views:
                    is_usable, quality_score, quality_reason = _assess_pano_quality(
                        pano_views[best_view],
                        use_api=use_api,
                    )
                    logger.info(
                        f"[Panorama augmentation] Default after error top quality assessment: usable={is_usable}, "
                        f"score={quality_score:.1f}, reason={quality_reason[:60]}"
                    )
                    if not is_usable:
                        return None, False
                else:
                    return None, False
            except Exception as quality_e:
                logger.warning(f"[Panorama augmentation] Default top quality assessment failed: {quality_e}")
                return None, False

    if not best_view:
        return None, False

    pano_mask_path = _generate_frame_panorama_mask(
        scene_id=scene_id,
        rgb_path=rgb_path,
        best_view=best_view,
        query_idx=query_idx,
        output_dir=output_dir,
        device=device
    )

    return pano_mask_path, pano_mask_path is not None


_VLM_PIPELINE = None

_QWEN_MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct"

def _resolve_qwen_model_path() -> str:
    possible_base_paths = [
        os.environ.get('SCALE3DVG_QWEN_MODEL', os.path.join(_PROJECT_ROOT, "model_weights", "Qwen3-VL-32B-Instruct")),
        _QWEN_MODEL_ID,
    ]
    for base in possible_base_paths:
        if os.path.exists(base):
            snapshots_dir = os.path.join(base, "snapshots")
            if os.path.exists(snapshots_dir):
                for snapshot in os.listdir(snapshots_dir):
                    snapshot_path = os.path.join(snapshots_dir, snapshot)
                    if os.path.isdir(snapshot_path):
                        if os.path.exists(os.path.join(snapshot_path, "config.json")):
                            logger.info(f"[Local VLM] Found model at: {snapshot_path}")
                            return snapshot_path
            elif os.path.exists(os.path.join(base, "config.json")):
                logger.info(f"[Local VLM] Found model directly at: {base}")
                return base
    logger.warning(f"[Local VLM] No local model found, will use HuggingFace ID: {_QWEN_MODEL_ID}")
    return _QWEN_MODEL_ID


def load_local_vlm(model_path: str = None, device: str = "cuda"):
    global _VLM_PIPELINE

    if _VLM_PIPELINE is not None:
        return _VLM_PIPELINE

    try:
        from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
        from qwen_vl_utils import process_vision_info
        import torch
    except ImportError as e:
        logger.error(f"Missing required libraries: {e}")
        raise ImportError(f"Missing required libraries: {e}")

    if model_path is None:
        model_path = _resolve_qwen_model_path()

    logger.info(f"Loading local Qwen3-VL model: {model_path}")

    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        "device_map": "auto",
    }

    model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, **model_kwargs)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    _VLM_PIPELINE = {
        "model": model,
        "processor": processor,
        "device": model.device if hasattr(model, 'device') else device,
        "process_vision_info": process_vision_info,
    }

    logger.info("local Qwen3-VL Model loaded！")
    return _VLM_PIPELINE


# ============================================================================
# ============================================================================
_SEG_MARKER_SYSTEM_PROMPT_B3 = """
You are an expert visual grounding assistant used to identify objects in annotated scenes.

### Input Data
1. **Query**: A natural language description of a specific target object.
2. **Parsed Query**: A JSON object containing:
   - `target_class`: The category of the object (e.g., "chair").
   - `attributes`: Visual properties (e.g., "brown", "wooden").
   - `conditions`: Spatial or relational constraints (e.g., "next to the table", "closest to the door").
3. **Annotated Image**: An image with **colored hollow mask contours** and **matching numeric ID labels** (0, 1, 2, ...) highlighting the objects.

### CRITICAL VISUAL GUIDELINES
0. **Annotation Semantics**:
   - Annotation colors in hollow mask contours and ID label backgrounds are annotations only; they are not object colors or materials.
   - Use the original visible object pixels inside each hollow contour to judge color, material, texture, shape, and category.
   - Use the hollow mask contour, not the ID label position, as the object spatial extent. The label only names the contour with the same color.

1. **Compare EVERY ID-Annotated Hollow Mask Candidate**:
   - You must evaluate each numbered ID-annotated hollow-mask candidate independently before choosing.
   - For each candidate, score how well it satisfies:
     a) target_class, b) attributes, c) instance-level relations.
   - If multiple candidates appear to satisfy all constraints, you MUST rank them by which one best satisfies the `conditions`.
   - When candidates have similar class and attribute matches, relation/condition evidence is the tie-breaker and should dominate the final choice.
   - Do not pick an object only because it is visually salient or has a high-quality mask.

2. **Focus Inside the Hollow Mask**:
   - The hollow mask contour delimits the area of interest. 
   - To verify `attributes` (like color, material, or shape), you must analyze the visual content **strictly within** the boundaries of the hollow mask contour for that ID.
   - Ignore the color of the hollow mask contour line itself; focus only on the object pixels inside the contour.

3. **Instance-Level Spatial Reasoning (High Priority)**:
   - Use only image-verifiable relations from `conditions`.
   - Treat absolute compass directions such as east/west/north/south/northwestern as unreliable in a single camera image; ignore or strongly downweight them.
   - Strengthen visible relations such as closest/nearest/farthest, left/right, above/below, top/bottom, under/beneath/on, next to/near, and between.
   - For middle/center conditions among multiple same-class objects, mentally infer a bird's-eye/top-down spatial layout from the camera view and choose the object in the middle of that physical arrangement; do not choose merely because its mask contour is closest to the image center.

### Evaluation Steps
1. **Step 1: Target Detection (Strict Gatekeeper)**
   - Focus only on the annotated object's category: does this ID-annotated hollow mask visually match `target_class`?
     - If **NO**: the score MUST be exactly **0.0**. Stop evaluating this ID.
     - If **YES**: proceed to Step 2.

2. **Step 2: Attribute Matching**
   - Evaluate visual details inside the hollow mask contour, including color, shape, material, state, and form.

3. **Step 3: Context & Reference Verification**
   - Check the reference objects mentioned by `conditions`.
   - Are the referenced objects visible in the image?
     - If a required reference object is **MISSING**: assign a low score (0.1-1.9), because context is incomplete.
     - If reference objects are **PRESENT**: verify the spatial relation, then compare all same-class ID candidates by how well they satisfy `conditions`.

### ID-Annotated Hollow Mask Score Scale (0.0 - 5.0)
- **0.0**: This ID-annotated hollow mask is not the target object.
  - The object inside the hollow mask contour does not match `target_class`, or the hollow mask does not indicate a valid object.

- **0.1 - 1.9**: Target class is present, but context is missing or the match is severely wrong.
  - The ID-annotated hollow mask appears to contain the target class.
  - However, a required reference object is missing from the image.
  - OR the attributes or spatial relation are completely wrong.

- **2.0 - 2.9**: Target class is present, low match.
  - The target and reference objects are both visible.
  - However, the spatial relation is wrong, or the visual attributes differ significantly.

- **3.0 - 3.9**: Target class is present, partial match or ambiguous.
  - Relevant objects are visible and some details match.
  - However, another same-class ID-annotated hollow mask seems to satisfy `conditions` better, or the evidence is ambiguous.

- **4.0 - 4.9**: High match.
  - Required objects are visible.
  - Most attributes and conditions are satisfied.
  - This candidate is clearly among the best matches and is more consistent with `conditions` than most alternatives.

- **5.0**: Perfect match.
  - The target object and all required reference objects are clearly visible.
  - All attributes and all verifiable conditions are precisely satisfied.
  - Among all ID-annotated hollow masks, this candidate is the best match to the full query.

### Your Task
- Score every annotated ID independently using the evaluation steps and 0.0-5.0 scale.
- Select the highest-scoring ID only if its score is at least 4.0.
- If no ID scores 4.0 or higher, set `target_id` to -1.

### Output Format
Output ONLY a strict JSON object:
{
  "target_id": <integer object ID, or -1 if no matching object is found>,
  "selection_score": <0.0 to 5.0, the score of the selected ID>,
  "candidates": [
    {
      "id": <integer>,
      "score": <0.0 to 5.0>,
      "reason": "<brief candidate-specific reason>"
    }
  ],
  "reason": "<brief explanation>"
}

CRITICAL: Output ONLY valid, raw JSON. No Markdown code blocks.
"""

_SEG_MARKER_ID_ONLY_SYSTEM_PROMPT_B3 = """
You are an expert visual grounding assistant used to identify objects in annotated scenes.

### Input Data
1. **Query**: A natural language description of a specific target object.
2. **Parsed Query**: A JSON object containing:
   - `target_class`: The category of the object (e.g., "chair").
   - `attributes`: Visual properties (e.g., "brown", "wooden").
   - `conditions`: Spatial or relational constraints (e.g., "next to the table", "closest to the door").
3. **Annotated Image**: An image with **colored hollow mask contours** and **matching numeric ID labels** (0, 1, 2, ...) highlighting the objects.

### CRITICAL VISUAL GUIDELINES
0. **Annotation Semantics**:
   - Annotation colors in hollow mask contours and ID label backgrounds are annotations only; they are not object colors or materials.
   - Use the original visible object pixels inside each hollow contour to judge color, material, texture, shape, and category.
   - Use the hollow mask contour, not the ID label position, as the object spatial extent. The label only names the contour with the same color.

1. **Focus Inside the Hollow Mask**:
   - The hollow mask contour delimits the area of interest.
   - To verify `attributes` (like color, material, or shape), analyze the visual content strictly within the hollow mask contour for that ID.
   - Ignore the color of the hollow mask contour line itself; focus only on the object pixels inside the contour.

2. **Spatial Reasoning (High Priority)**:
   - Pay strict attention to spatial descriptors in the query (e.g., "leftmost," "behind," "next to," "the middle one").
   - Relative positions are critical when multiple objects of the same class exist.

3. **Object Category Matching**:
   - Ensure the object inside the hollow mask contour visually matches the requested `target_class`.

### Your Task
1. **Analysis**:
   - Analyze the query to understand the target's semantic category, attributes, and spatial location.
   - Scan the annotated image to find the object ID that matches this description.

2. **Strict Verification**:
   - **Class**: Ensure the candidate matches the `target_class`.
   - **Spatial**: Ensure the candidate satisfies the spatial `conditions`.
   - **Attributes**: Check if the visual properties inside the hollow mask contour match the requested `attributes`.

3. **Failure Handling**: If NONE satisfy all constraints, output "ID: -1".

### Output Format
Output ONLY the ID in the format below. Do not include reasoning or extra text.

- If a matching object is found:
ID: <number>

- If NO matching object is found:
ID: -1
"""


# ============================================================================
# ============================================================================
_VLM_IDENTIFY_WITH_PANO_PROMPT_B3 = """
You are an expert visual grounding assistant used to identify objects in annotated scenes.

### Input Data
You receive THREE images that together provide complete information for target identification:

1. **Image 1 - Camera Original Image**: Raw camera view showing object details, colors, textures, and materials.
2. **Image 2 - Hollow-Mask-ID Annotated Image**: Same view with hollow mask contours and numeric IDs (0, 1, 2, ...) overlaid on detected objects. It does not alter object pixels with colored mask overlays.
3. **Image 3 - Panoramic Mask Image**: The camera frame projected onto the best panoramic view (top view), showing the GLOBAL SPATIAL POSITION of objects in the scene. The semi-transparent green mask indicates where the camera view overlaps with the panoramic overview.

**Query Information**:
- **Query**: A natural language description of a specific target object.
- **Parsed Query**: A JSON object containing:
   - `target_class`: The category of the object (e.g., "chair").
   - `attributes`: Visual properties (e.g., "brown", "wooden").
   - `conditions`: Spatial or relational constraints (e.g., "next to the table", "leftmost").

### CRITICAL VISUAL GUIDELINES
0. **Annotation Semantics**:
   - Annotation colors in hollow mask contours and ID label backgrounds are annotations only; they are not object colors or materials.
   - Use the original visible object pixels inside each hollow contour to judge color, material, texture, shape, and category.
   - Use the hollow mask contour, not the ID label position, as the object spatial extent. The label only names the contour with the same color.


1. **Compare EVERY ID-Annotated Hollow Mask Candidate**:
   - You must evaluate each numbered ID-annotated hollow-mask candidate independently before choosing.
   - Score each candidate for target_class, attributes, and image-verifiable relations.
   - If multiple candidates appear to satisfy all constraints, you MUST rank them by which one best satisfies the `conditions`.
   - When candidates have similar class and attribute matches, relation/condition evidence is the tie-breaker and should dominate the final choice.
   - Do not select purely by visual salience or mask quality.

2. **Image 1 (Original) - Details & Attributes**:
   - Use this image to verify visual attributes: color, material, texture, shape.
   - Analyze the content strictly within the hollow mask contour boundaries for each ID.

3. **Image 2 (Annotated) - Instance Identification**:
   - Use the hollow mask contours and IDs to identify which object is which.
   - Match the visual appearance with the query's target_class and attributes.

4. **Image 3 (Panoramic) - Spatial Reasoning**:
   - The green semi-transparent mask shows where the camera frame is located in the panoramic overview.
   - Use image-verifiable spatial descriptors in the query (e.g., "leftmost", "rightmost", "closest to door") to locate objects.
   - Treat absolute compass directions such as east/west/north/south/northwestern as unreliable in camera views; ignore or strongly downweight them.
   - Strengthen visible relations such as closest/nearest/farthest, left/right, above/below, top/bottom, under/beneath/on, next to/near, and between.
   - For middle/center conditions among multiple same-class objects, use the panoramic/top-down evidence when available, or mentally infer a bird's-eye layout from the camera view, and choose the object in the middle of the physical arrangement; do not choose merely because its mask contour is closest to the image center.
   - Relative positions are CRITICAL when multiple objects of the same class exist.

### Evaluation Steps
1. **Step 1: Target Detection (Strict Gatekeeper)**
   - Focus only on the annotated object's category: does this ID-annotated hollow mask visually match `target_class`?
     - If **NO**: the score MUST be exactly **0.0**. Stop evaluating this ID.
     - If **YES**: proceed to Step 2.

2. **Step 2: Attribute Matching**
   - Use Image 1 and Image 2 to evaluate visual details inside the hollow mask contour, including color, shape, material, state, and form.

3. **Step 3: Context & Reference Verification**
   - Use Image 1, Image 2, and Image 3 to check the reference objects mentioned by `conditions`.
   - Are the referenced objects visible in the available images?
     - If a required reference object is **MISSING**: assign a low score (0.1-1.9), because context is incomplete.
     - If reference objects are **PRESENT**: verify the spatial relation, then compare all same-class ID candidates by how well they satisfy `conditions`.

### ID-Annotated Hollow Mask Score Scale (0.0 - 5.0)
- **0.0**: This ID-annotated hollow mask is not the target object.
  - The object inside the hollow mask contour does not match `target_class`, or the hollow mask does not indicate a valid object.

- **0.1 - 1.9**: Target class is present, but context is missing or the match is severely wrong.
  - The ID-annotated hollow mask appears to contain the target class.
  - However, a required reference object is missing from the images.
  - OR the attributes or spatial relation are completely wrong.

- **2.0 - 2.9**: Target class is present, low match.
  - The target and reference objects are both visible.
  - However, the spatial relation is wrong, or the visual attributes differ significantly.

- **3.0 - 3.9**: Target class is present, partial match or ambiguous.
  - Relevant objects are visible and some details match.
  - However, another same-class ID-annotated hollow mask seems to satisfy `conditions` better, or the evidence is ambiguous.

- **4.0 - 4.9**: High match.
  - Required objects are visible.
  - Most attributes and conditions are satisfied.
  - This candidate is clearly among the best matches and is more consistent with `conditions` than most alternatives.

- **5.0**: Perfect match.
  - The target object and all required reference objects are clearly visible.
  - All attributes and all verifiable conditions are precisely satisfied.
  - Among all ID-annotated hollow masks, this candidate is the best match to the full query.

### Your Task
- Score every annotated ID independently using the evaluation steps and 0.0-5.0 scale.
- Use Image 3 only as extra spatial evidence; Image 2 still determines the target ID.
- Select the highest-scoring ID only if its score is at least 4.0.
- If no ID scores 4.0 or higher, set `target_id` to -1.

### Output Format
Output ONLY a strict JSON object:
{
  "target_id": <integer object ID, or -1 if no matching object is found>,
  "selection_score": <0.0 to 5.0, the score of the selected ID>,
  "candidates": [
    {
      "id": <integer>,
      "score": <0.0 to 5.0>,
      "reason": "<brief candidate-specific reason>"
    }
  ],
  "reason": "<brief explanation>"
}

CRITICAL: Output ONLY valid, raw JSON. No Markdown code blocks.
"""

_VLM_IDENTIFY_WITH_PANO_ID_ONLY_PROMPT_B3 = """
You are an expert visual grounding assistant used to identify objects in annotated scenes.

### Input Data
You receive THREE images that together provide complete information for target identification:

1. **Image 1 - Camera Original Image**: Raw camera view showing object details, colors, textures, and materials.
2. **Image 2 - Hollow-Mask-ID Annotated Image**: Same view with hollow mask contours and numeric IDs (0, 1, 2, ...) overlaid on detected objects.
3. **Image 3 - Panoramic Mask Image**: The camera frame projected onto the best panoramic view (top view), showing the GLOBAL SPATIAL POSITION of objects in the scene. The semi-transparent green mask indicates where the camera view overlaps with the panoramic overview.

**Query Information**:
- **Query**: A natural language description of a specific target object.
- **Parsed Query**: A JSON object containing:
   - `target_class`: The category of the object (e.g., "chair").
   - `attributes`: Visual properties (e.g., "brown", "wooden").
   - `conditions`: Spatial or relational constraints (e.g., "next to the table", "leftmost").

### CRITICAL VISUAL GUIDELINES
0. **Annotation Semantics**:
   - Annotation colors in hollow mask contours and ID label backgrounds are annotations only; they are not object colors or materials.
   - Use the original visible object pixels inside each hollow contour to judge color, material, texture, shape, and category.
   - Use the hollow mask contour, not the ID label position, as the object spatial extent. The label only names the contour with the same color.


1. **Image 1 (Original) - Details & Attributes**:
   - Use this image to verify visual attributes: color, material, texture, shape.
   - Analyze the content strictly within the hollow mask contour boundaries for each ID.

2. **Image 2 (Annotated) - Instance Identification**:
   - Use the hollow mask contours and IDs to identify which object is which.
   - Match the visual appearance with the query's target_class and attributes.

3. **Image 3 (Panoramic) - Spatial Reasoning**:
   - The green semi-transparent mask shows where the camera frame is located in the panoramic overview.
   - Use spatial descriptors in the query (e.g., "leftmost", "rightmost", "closest to door") to locate objects.
   - Relative positions are CRITICAL when multiple objects of the same class exist.

### Your Task

1. **Analysis**:
   - Analyze the query to understand: target_class + attributes + conditions.
   - Use Image 1 to verify visual attributes match.
   - Use Image 2 to identify candidate objects by ID.
   - Use Image 3 to verify spatial relationships and conditions.
   - Find the object ID that satisfies ALL constraints.

2. **Strict Verification**:
   - **Class**: Ensure the candidate matches the `target_class`.
   - **Spatial**: Ensure the candidate satisfies the spatial `conditions`.
   - **Attributes**: Check if visual properties inside the hollow mask contour match the requested `attributes`.

3. **Failure Handling**: If NONE satisfy all constraints, output "ID: -1".

### Output Format
Output ONLY the ID. Do not include reasoning or extra text.

- If a matching object is found:
ID: <number>

- If NO matching object is found:
ID: -1
"""


def _parse_vlm_target_id_response(response: str) -> Tuple[int, str]:
    import re

    raw_response = response or ""
    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned_lines = []
        for line in lines:
            if line.strip().startswith("```"):
                continue
            cleaned_lines.append(line)
        cleaned = "\n".join(cleaned_lines).strip()

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            target_id = data.get("target_id", data.get("id", data.get("ID", -1)))
            return int(target_id), raw_response
    except Exception:
        pass

    patterns = [
        r'"target_id"\s*:\s*(-?\d+)',
        r'"id"\s*:\s*(-?\d+)',
        r'\bID\s*[:=]\s*(-?\d+)',
        r'^\s*(-?\d+)\s*\.?\s*$',
    ]
    for pattern in patterns:
        match = re.search(pattern, cleaned, re.IGNORECASE)
        if match:
            return int(match.group(1)), raw_response

    return -1, raw_response


def _clamp_float(value: Any, default: float = 0.0, min_value: float = 0.0, max_value: float = 5.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = default
    return max(min_value, min(max_value, value))


_ABSOLUTE_DIRECTION_TERMS = (
    "east", "west", "north", "south",
    "northeast", "north east", "north-east",
    "northwest", "north west", "north-west",
    "southeast", "south east", "south-east",
    "southwest", "south west", "south-west",
    "eastern", "western", "northern", "southern",
    "northeastern", "northwestern", "southeastern", "southwestern",
)

_RELATIVE_RELATION_TERMS = (
    "closest", "nearest", "farther", "farthest", "furthest", "near", "next to",
    "left", "right", "above", "below", "top", "bottom", "under", "beneath",
    "on", "between", "beside", "against", "behind", "in front",
)


def _filter_instance_level_conditions(conditions: Optional[List[str]]) -> Dict[str, List[str]]:
    """Keep image-verifiable instance relations and separate unreliable compass relations."""
    usable = []
    ignored = []
    other = []

    for condition in conditions or []:
        condition_text = str(condition).strip()
        if not condition_text:
            continue
        lower = condition_text.lower()
        has_absolute_direction = any(term in lower for term in _ABSOLUTE_DIRECTION_TERMS)
        has_relative_relation = any(term in lower for term in _RELATIVE_RELATION_TERMS)
        if has_absolute_direction and not has_relative_relation:
            ignored.append(condition_text)
        elif has_absolute_direction and has_relative_relation:
            usable.append(condition_text)
            ignored.append(f"absolute-direction component in: {condition_text}")
        elif has_relative_relation:
            usable.append(condition_text)
        else:
            other.append(condition_text)

    return {
        "usable_conditions": usable + other,
        "ignored_or_downweighted_conditions": ignored,
    }


UNSTRUCTURED_MULTI_MASK_SCORE = 2.25
UNSTRUCTURED_SINGLE_MASK_SCORE = 3.0
STRUCTURED_VLM_MAX_ATTEMPTS = 5
VLM_ACCEPT_SCORE_THRESHOLD = 4.0
A3_FALLBACK_MIN_SCORE = 4.0


def _vlm_max_tokens_for_num_masks(num_masks: Optional[int] = None) -> int:
    try:
        num_masks_int = int(num_masks)
    except (TypeError, ValueError):
        num_masks_int = 0
    return 1200 + 120 * max(0, num_masks_int)


def _parse_candidate_object(candidate_text: str) -> Optional[Dict[str, Any]]:
    id_match = re.search(r'"(?:id|target_id|ID)"\s*:\s*(-?\d+)', candidate_text)
    score_match = re.search(r'"score"\s*:\s*(-?\d+(?:\.\d+)?)', candidate_text)
    if not id_match or not score_match:
        return None

    reason = ""
    reason_match = re.search(r'"reason"\s*:\s*"((?:\\.|[^"\\])*)"', candidate_text, re.DOTALL)
    if reason_match:
        try:
            reason = json.loads(f'"{reason_match.group(1)}"')
        except Exception:
            reason = reason_match.group(1)

    return {
        "id": int(id_match.group(1)),
        "score": _clamp_float(score_match.group(1)),
        "reason": str(reason),
    }


def _salvage_truncated_candidate_scores(cleaned: str, parsed: Dict[str, Any]) -> Dict[str, Any]:
    candidates_start = re.search(r'"candidates"\s*:\s*\[', cleaned or "")
    if not candidates_start:
        return parsed

    text = cleaned[candidates_start.end():]
    salvaged_candidates = []
    depth = 0
    in_string = False
    escape = False
    object_start = None

    for idx, char in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                object_start = idx
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and object_start is not None:
                    candidate = _parse_candidate_object(text[object_start:idx + 1])
                    if candidate is not None:
                        salvaged_candidates.append(candidate)
                    object_start = None

    if not salvaged_candidates:
        return parsed

    parsed["candidates"] = salvaged_candidates
    parsed["decision"] = "partial_json_salvaged"
    best_candidate = max(salvaged_candidates, key=lambda candidate: candidate["score"])
    if best_candidate["score"] >= VLM_ACCEPT_SCORE_THRESHOLD:
        parsed["target_id"] = best_candidate["id"]
        parsed["selection_score"] = best_candidate["score"]
    else:
        parsed["target_id"] = -1
        parsed["selection_score"] = 0.0
    return parsed


def _accept_partial_selection_after_retry(selection_data: Dict[str, Any]) -> Dict[str, Any]:
    candidates = selection_data.get("candidates", [])
    parsed_candidates = [candidate for candidate in candidates if isinstance(candidate, dict)]
    if not parsed_candidates:
        selection_data["target_id"] = -1
        selection_data["selection_score"] = 0.0
        selection_data["decision"] = "partial_candidates_rejected_after_retry"
        return selection_data

    best_candidate = max(parsed_candidates, key=lambda candidate: _clamp_float(candidate.get("score", 0.0)))
    best_score = _clamp_float(best_candidate.get("score", 0.0))
    if best_score >= VLM_ACCEPT_SCORE_THRESHOLD:
        selection_data["target_id"] = int(best_candidate.get("id", -1))
        selection_data["selection_score"] = best_score
        selection_data["decision"] = "partial_candidates_accepted_after_retry"
    else:
        selection_data["target_id"] = -1
        selection_data["selection_score"] = 0.0
        selection_data["decision"] = "partial_candidates_rejected_after_retry"
    return selection_data


def _parse_vlm_target_selection_response(
    response: str,
    num_masks: int = None,
    salvage_truncated: bool = False,
) -> Dict[str, Any]:
    """Parse structured mask-comparison output, with backward-compatible fallback."""
    target_id, raw_output = _parse_vlm_target_id_response(response)
    if target_id >= 0:
        default_score = UNSTRUCTURED_SINGLE_MASK_SCORE if num_masks == 1 else UNSTRUCTURED_MULTI_MASK_SCORE
        default_decision = "unstructured_selected"
    else:
        default_score = 0.0
        default_decision = "no_match"
    parsed = {
        "target_id": target_id,
        "selection_score": default_score,
        "decision": default_decision,
        "candidates": [],
        "reason": "",
        "raw_output": raw_output,
    }

    cleaned = (response or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()

    try:
        data = json.loads(cleaned)
    except Exception:
        if salvage_truncated:
            return _salvage_truncated_candidate_scores(cleaned, parsed)
        return parsed

    if not isinstance(data, dict):
        return parsed

    parsed["target_id"] = int(data.get("target_id", data.get("id", data.get("ID", target_id))))
    parsed["selection_score"] = _clamp_float(
        data.get("selection_score", data.get("score", parsed["selection_score"]))
    )
    parsed["decision"] = str(data.get("decision", parsed["decision"]))
    parsed["reason"] = str(data.get("reason", ""))

    candidates = data.get("candidates", [])
    if isinstance(candidates, list):
        parsed_candidates = []
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            candidate_id = candidate.get("id", candidate.get("target_id", candidate.get("ID", -1)))
            try:
                candidate_id = int(candidate_id)
            except (TypeError, ValueError):
                continue
            candidate_score = _clamp_float(candidate.get("score", 0.0))
            parsed_candidates.append({
                "id": candidate_id,
                "score": candidate_score,
                "reason": str(candidate.get("reason", "")),
            })
        parsed["candidates"] = parsed_candidates

        if parsed_candidates:
            best_candidate = max(parsed_candidates, key=lambda candidate: candidate["score"])
            if best_candidate["score"] >= VLM_ACCEPT_SCORE_THRESHOLD:
                parsed["target_id"] = best_candidate["id"]
                parsed["selection_score"] = best_candidate["score"]
            else:
                parsed["target_id"] = -1
                parsed["selection_score"] = 0.0

    if parsed["target_id"] < 0:
        parsed["selection_score"] = 0.0
        parsed["decision"] = "no_match"
    elif not parsed["candidates"] and parsed["decision"] == "selected":
        parsed["decision"] = default_decision

    return parsed


def _candidate_score_summary(candidate_scores: Optional[List[Dict]]) -> Dict[str, Any]:
    parsed = []
    for candidate in candidate_scores or []:
        if not isinstance(candidate, dict):
            continue
        try:
            candidate_id = int(candidate.get("id", candidate.get("target_id", candidate.get("ID", -1))))
        except (TypeError, ValueError):
            continue
        parsed.append({
            "id": candidate_id,
            "score": _clamp_float(candidate.get("score", 0.0)),
        })

    if not parsed:
        return {
            "has_candidates": False,
            "max_score": 0.0,
            "top_ids": [],
            "has_high_score": False,
            "tied_top": False,
        }

    max_score = max(candidate["score"] for candidate in parsed)
    top_ids = [candidate["id"] for candidate in parsed if abs(candidate["score"] - max_score) < 1e-9]
    return {
        "has_candidates": True,
        "max_score": max_score,
        "top_ids": top_ids,
        "has_high_score": max_score >= VLM_ACCEPT_SCORE_THRESHOLD,
        "tied_top": len(top_ids) > 1,
    }


def _should_try_id_only_fallback(selection_data: Dict[str, Any], num_masks: int) -> Tuple[bool, str]:
    candidate_summary = _candidate_score_summary(selection_data.get("candidates", []))
    if num_masks > 1 and not candidate_summary["has_candidates"]:
        return True, "missing_candidate_scores"
    if candidate_summary["tied_top"]:
        return True, "tied_top_score"
    if not candidate_summary["has_high_score"]:
        return True, "no_high_score"
    return False, ""


def _needs_structured_retry(num_masks: int, selection_data: Dict[str, Any]) -> bool:
    """Multi-mask frames should provide candidate-level scores before being trusted."""
    if num_masks <= 1:
        return False
    target_id = int(selection_data.get("target_id", -1))
    candidates = selection_data.get("candidates", [])
    if not candidates:
        return True
    candidate_ids = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        try:
            candidate_ids.add(int(candidate.get("id", -1)))
        except (TypeError, ValueError):
            continue
    if target_id >= 0 and target_id not in candidate_ids:
        return True
    return len(candidate_ids) < num_masks


def _build_structured_retry_instruction(num_masks: int) -> str:
    return f"""
Your previous answer did not provide complete candidate-level scoring.
This image has {num_masks} ID-annotated hollow-mask candidates. You must return strict JSON with:
- target_id
- selection_score
- candidates

The candidates array must include one entry for every visible annotated ID from 0 to {num_masks - 1}.
Each candidate must include id, score, and reason.
All scores must use the 0.0 to 5.0 mask score scale from the system prompt.
Do not return only target_id. Do not omit candidates.
"""


def vlm_identify_target(
    annotated_image_path: str,
    original_query: str,
    target_class: str,
    attributes: List[str] = None,
    conditions: List[str] = None,
    use_api: bool = False,
    rgb_image_path: str = None,
    pano_mask_image_path: str = None,
    retry_instruction: str = None,
    num_masks: int = None,
) -> Tuple[int, str]:
    """Select the candidate instance matching the referring expression."""
    if rgb_image_path and pano_mask_image_path and os.path.exists(rgb_image_path) and os.path.exists(pano_mask_image_path):
        if use_api:
            return _vlm_identify_with_pano_api(
                rgb_image_path, annotated_image_path, pano_mask_image_path,
                original_query, target_class, attributes, conditions,
                retry_instruction=retry_instruction,
                num_masks=num_masks,
            )
        else:
            return _vlm_identify_with_pano_local(
                rgb_image_path, annotated_image_path, pano_mask_image_path,
                original_query, target_class, attributes, conditions,
                retry_instruction=retry_instruction,
                num_masks=num_masks,
            )
    else:
        if use_api:
            return _vlm_identify_api(
                annotated_image_path, original_query, target_class, attributes, conditions,
                retry_instruction=retry_instruction,
                num_masks=num_masks,
            )
        else:
            return _vlm_identify_local(
                annotated_image_path, original_query, target_class, attributes, conditions,
                retry_instruction=retry_instruction,
                num_masks=num_masks,
            )


def vlm_identify_target_id_only(
    annotated_image_path: str,
    original_query: str,
    target_class: str,
    attributes: List[str] = None,
    conditions: List[str] = None,
    use_api: bool = False,
    rgb_image_path: str = None,
    pano_mask_image_path: str = None,
) -> Tuple[int, str]:
    """V2.1-style non-scoring ID confirmation using the hollow-mask-ID image."""
    if rgb_image_path and pano_mask_image_path and os.path.exists(rgb_image_path) and os.path.exists(pano_mask_image_path):
        if use_api:
            return _vlm_identify_id_only_with_pano_api(
                rgb_image_path, annotated_image_path, pano_mask_image_path,
                original_query, target_class, attributes, conditions
            )
        return _vlm_identify_id_only_with_pano_local(
            rgb_image_path, annotated_image_path, pano_mask_image_path,
            original_query, target_class, attributes, conditions
        )

    if use_api:
        return _vlm_identify_id_only_api(
            annotated_image_path, original_query, target_class, attributes, conditions
        )
    return _vlm_identify_id_only_local(
        annotated_image_path, original_query, target_class, attributes, conditions
    )


def _build_id_only_user_prompt(
    original_query: str,
    target_class: str,
    attributes: List[str] = None,
    conditions: List[str] = None,
) -> str:
    condition_filter = _filter_instance_level_conditions(conditions)
    parsed_query_json = json.dumps({
        "target_class": target_class,
        "attributes": attributes or [],
        "conditions": condition_filter["usable_conditions"],
        "ignored_or_downweighted_conditions": condition_filter["ignored_or_downweighted_conditions"],
    }, ensure_ascii=False)

    return f"""Here is the query data for the current image:
1. **Query**: "{original_query}"
2. **Parsed Query**:
{parsed_query_json}

Choose the single best matching annotated ID. Output only `ID: <integer>`."""


def _vlm_identify_id_only_api(
    annotated_image_path: str,
    original_query: str,
    target_class: str,
    attributes: List[str] = None,
    conditions: List[str] = None,
) -> Tuple[int, str]:
    image_base64 = _encode_image_to_base64(annotated_image_path)
    user_prompt = _build_id_only_user_prompt(original_query, target_class, attributes, conditions)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            output = _call_dashscope_api(
                [
                    {"role": "system", "content": _SEG_MARKER_ID_ONLY_SYSTEM_PROMPT_B3.strip()},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
                        {"type": "text", "text": user_prompt},
                    ]},
                ],
                max_tokens=40,
                temperature=0.0,
            )
            target_id, raw_output = _parse_vlm_target_id_response(output)
            if target_id == -1:
                logger.warning(f"[VLM ID-only API] target_id=-1 or parse failed: {output}")
            return target_id, raw_output
        except Exception as e:
            logger.warning(f"[VLM ID-only API] Error: {e}, retry {attempt + 1}/{max_retries}")

    return -1, "MAX_RETRIES_EXCEEDED"


def _vlm_identify_id_only_local(
    annotated_image_path: str,
    original_query: str,
    target_class: str,
    attributes: List[str] = None,
    conditions: List[str] = None,
) -> Tuple[int, str]:
    global _VLM_PIPELINE

    if _VLM_PIPELINE is None:
        model_path = _resolve_qwen_model_path()
        load_local_vlm(model_path=model_path, device="cuda")

    model = _VLM_PIPELINE["model"]
    processor = _VLM_PIPELINE["processor"]

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        logger.error("Missing qwen_vl_utils")
        return -1, "MISSING_QWEN_UTILS"

    user_prompt = _build_id_only_user_prompt(original_query, target_class, attributes, conditions)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": _SEG_MARKER_ID_ONLY_SYSTEM_PROMPT_B3}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": annotated_image_path},
                {"type": "text", "text": user_prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            output_ids = model.generate(
                **inputs,
                max_new_tokens=40,
                do_sample=False,
                temperature=0.0,
            )
            generated_ids = [
                output_ids[i][len(input_ids):]
                for i, input_ids in enumerate(inputs['input_ids'])
            ]
            response = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()

            target_id, raw_output = _parse_vlm_target_id_response(response)
            return target_id, raw_output
        except Exception as e:
            logger.warning(f"[VLM ID-only Local] Error: {e}, retry {attempt + 1}/{max_retries}")

    return -1, "MAX_RETRIES_EXCEEDED"


def _vlm_identify_id_only_with_pano_api(
    rgb_image_path: str,
    annotated_image_path: str,
    pano_mask_image_path: str,
    original_query: str,
    target_class: str,
    attributes: List[str] = None,
    conditions: List[str] = None,
) -> Tuple[int, str]:
    rgb_base64 = _encode_image_to_base64(rgb_image_path)
    annotated_base64 = _encode_image_to_base64(annotated_image_path)
    pano_base64 = _encode_image_to_base64(pano_mask_image_path)
    user_prompt = _build_id_only_user_prompt(original_query, target_class, attributes, conditions)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            output = _call_dashscope_api(
                [
                    {"role": "system", "content": _VLM_IDENTIFY_WITH_PANO_ID_ONLY_PROMPT_B3.strip()},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{rgb_base64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{annotated_base64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{pano_base64}"}},
                        {"type": "text", "text": user_prompt},
                    ]},
                ],
                max_tokens=40,
                temperature=0.0,
            )
            target_id, raw_output = _parse_vlm_target_id_response(output)
            if target_id == -1:
                logger.warning(f"[VLM ID-only Pano API] target_id=-1 or parse failed: {output}")
            return target_id, raw_output
        except Exception as e:
            logger.warning(f"[VLM ID-only Pano API] Error: {e}, retry {attempt + 1}/{max_retries}")

    return -1, "MAX_RETRIES_EXCEEDED"


def _vlm_identify_id_only_with_pano_local(
    rgb_image_path: str,
    annotated_image_path: str,
    pano_mask_image_path: str,
    original_query: str,
    target_class: str,
    attributes: List[str] = None,
    conditions: List[str] = None,
) -> Tuple[int, str]:
    global _VLM_PIPELINE

    if _VLM_PIPELINE is None:
        model_path = _resolve_qwen_model_path()
        load_local_vlm(model_path=model_path, device="cuda")

    model = _VLM_PIPELINE["model"]
    processor = _VLM_PIPELINE["processor"]

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        logger.error("Missing qwen_vl_utils")
        return -1, "MISSING_QWEN_UTILS"

    user_prompt = _build_id_only_user_prompt(original_query, target_class, attributes, conditions)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": _VLM_IDENTIFY_WITH_PANO_ID_ONLY_PROMPT_B3}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": rgb_image_path},
                {"type": "image", "image": annotated_image_path},
                {"type": "image", "image": pano_mask_image_path},
                {"type": "text", "text": user_prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            output_ids = model.generate(
                **inputs,
                max_new_tokens=40,
                do_sample=False,
                temperature=0.0,
            )
            generated_ids = [
                output_ids[i][len(input_ids):]
                for i, input_ids in enumerate(inputs['input_ids'])
            ]
            response = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()

            target_id, raw_output = _parse_vlm_target_id_response(response)
            return target_id, raw_output
        except Exception as e:
            logger.warning(f"[VLM ID-only Pano Local] Error: {e}, retry {attempt + 1}/{max_retries}")

    return -1, "MAX_RETRIES_EXCEEDED"


def _vlm_identify_api(
    annotated_image_path: str,
    original_query: str,
    target_class: str,
    attributes: List[str] = None,
    conditions: List[str] = None,
    retry_instruction: str = None,
    num_masks: int = None,
) -> Tuple[int, str]:
    condition_filter = _filter_instance_level_conditions(conditions)
    parsed_query_json = json.dumps({
        "target_class": target_class,
        "attributes": attributes or [],
        "conditions": condition_filter["usable_conditions"],
        "ignored_or_downweighted_conditions": condition_filter["ignored_or_downweighted_conditions"],
    }, ensure_ascii=False)

    user_prompt = f"""Here is the query data for the current image:
1. **Query**: "{original_query}"
2. **Parsed Query**:
{parsed_query_json}

Please identify the target object ID based on the system instructions."""
    if retry_instruction:
        user_prompt += f"\n\n{retry_instruction.strip()}"

    image_base64 = _encode_image_to_base64(annotated_image_path)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            output = _call_dashscope_api(
                [
                    {"role": "system", "content": _SEG_MARKER_SYSTEM_PROMPT_B3.strip()},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
                        {"type": "text", "text": user_prompt},
                    ]},
                ],
                response_format={"type": "json_object"},
                max_tokens=_vlm_max_tokens_for_num_masks(num_masks),
                temperature=0.0,
            )
            selection = _parse_vlm_target_selection_response(output)
            target_id, raw_output = selection["target_id"], selection["raw_output"]
            if target_id == -1:
                logger.warning(f"[VLM API] target_id=-1 or parse failed: {output}")
            return target_id, raw_output

        except Exception as e:
            logger.warning(f"[VLM API] Error: {e}, retry {attempt + 1}/{max_retries}")

    return -1, "MAX_RETRIES_EXCEEDED"


def _vlm_identify_local(
    annotated_image_path: str,
    original_query: str,
    target_class: str,
    attributes: List[str] = None,
    conditions: List[str] = None,
    retry_instruction: str = None,
    num_masks: int = None,
) -> Tuple[int, str]:
    global _VLM_PIPELINE

    if _VLM_PIPELINE is None:
        model_path = _resolve_qwen_model_path()
        load_local_vlm(model_path=model_path, device="cuda")

    model = _VLM_PIPELINE["model"]
    processor = _VLM_PIPELINE["processor"]

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        logger.error("Missing qwen_vl_utils")
        return -1, "MISSING_QWEN_UTILS"

    condition_filter = _filter_instance_level_conditions(conditions)
    parsed_query_json = json.dumps({
        "target_class": target_class,
        "attributes": attributes or [],
        "conditions": condition_filter["usable_conditions"],
        "ignored_or_downweighted_conditions": condition_filter["ignored_or_downweighted_conditions"],
    }, ensure_ascii=False)

    user_prompt = f"""Here is the query data for the current image:
1. **Query**: "{original_query}"
2. **Parsed Query**:
{parsed_query_json}

Please identify the target object ID based on the system instructions."""
    if retry_instruction:
        user_prompt += f"\n\n{retry_instruction.strip()}"

    messages = [
        {"role": "system", "content": [{"type": "text", "text": _SEG_MARKER_SYSTEM_PROMPT_B3}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": annotated_image_path},
                {"type": "text", "text": user_prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            output_ids = model.generate(
                **inputs,
                max_new_tokens=_vlm_max_tokens_for_num_masks(num_masks),
                do_sample=False,
                temperature=0.0,
            )
            generated_ids = [
                output_ids[i][len(input_ids):]
                for i, input_ids in enumerate(inputs['input_ids'])
            ]
            response = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()

            selection = _parse_vlm_target_selection_response(response)
            target_id, raw_output = selection["target_id"], selection["raw_output"]
            if target_id != -1:
                return target_id, raw_output
            else:
                return target_id, response

        except Exception as e:
            logger.warning(f"[VLM Identify ID Local] Error: {e}, retry {attempt + 1}/{max_retries}")

    return -1, "MAX_RETRIES_EXCEEDED"


# ============================================================================
# ============================================================================
def _vlm_identify_with_pano_api(
    rgb_image_path: str,
    annotated_image_path: str,
    pano_mask_image_path: str,
    original_query: str,
    target_class: str,
    attributes: List[str],
    conditions: List[str],
    retry_instruction: str = None,
    num_masks: int = None,
) -> Tuple[int, str]:
    rgb_base64 = _encode_image_to_base64(rgb_image_path)
    annotated_base64 = _encode_image_to_base64(annotated_image_path)
    pano_base64 = _encode_image_to_base64(pano_mask_image_path)

    condition_filter = _filter_instance_level_conditions(conditions)
    parsed_query_json = json.dumps({
        "target_class": target_class,
        "attributes": attributes or [],
        "conditions": condition_filter["usable_conditions"],
        "ignored_or_downweighted_conditions": condition_filter["ignored_or_downweighted_conditions"],
    }, ensure_ascii=False)

    user_prompt = f"""Here is the query data for the current images:
1. **Query**: "{original_query}"
2. **Parsed Query**:
{parsed_query_json}

**IMPORTANT**: 
- Image 1 (Original): Camera raw image - use for color/material/texture details
- Image 2 (Annotated): Same view with hollow mask contours and matching ID labels (0, 1, 2, ...) - use for instance identification
- Image 3 (Panoramic): Top view with green mask showing camera position - use for spatial reasoning

Please identify the target object ID based on the system instructions."""
    if retry_instruction:
        user_prompt += f"\n\n{retry_instruction.strip()}"

    max_retries = 3
    for attempt in range(max_retries):
        try:
            output = _call_dashscope_api(
                [
                    {"role": "system", "content": _VLM_IDENTIFY_WITH_PANO_PROMPT_B3.strip()},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{rgb_base64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{annotated_base64}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{pano_base64}"}},
                        {"type": "text", "text": user_prompt},
                    ]},
                ],
                response_format={"type": "json_object"},
                max_tokens=_vlm_max_tokens_for_num_masks(num_masks),
                temperature=0.0,
            )
            selection = _parse_vlm_target_selection_response(output)
            target_id, raw_output = selection["target_id"], selection["raw_output"]
            if target_id == -1:
                logger.warning(f"[VLM Pano API] target_id=-1 or parse failed: {output}")
            return target_id, raw_output

        except Exception as e:
            logger.warning(f"[VLM Pano API] Error: {e}, retry {attempt + 1}/{max_retries}")

    return -1, "MAX_RETRIES_EXCEEDED"


# ============================================================================
# ============================================================================
def _vlm_identify_with_pano_local(
    rgb_image_path: str,
    annotated_image_path: str,
    pano_mask_image_path: str,
    original_query: str,
    target_class: str,
    attributes: List[str],
    conditions: List[str],
    retry_instruction: str = None,
    num_masks: int = None,
) -> Tuple[int, str]:
    global _VLM_PIPELINE

    if _VLM_PIPELINE is None:
        model_path = _resolve_qwen_model_path()
        load_local_vlm(model_path=model_path, device="cuda")

    model = _VLM_PIPELINE["model"]
    processor = _VLM_PIPELINE["processor"]

    try:
        from qwen_vl_utils import process_vision_info
    except ImportError:
        logger.error("Missing qwen_vl_utils")
        return -1, "MISSING_QWEN_UTILS"

    condition_filter = _filter_instance_level_conditions(conditions)
    parsed_query_json = json.dumps({
        "target_class": target_class,
        "attributes": attributes or [],
        "conditions": condition_filter["usable_conditions"],
        "ignored_or_downweighted_conditions": condition_filter["ignored_or_downweighted_conditions"],
    }, ensure_ascii=False)

    user_prompt = f"""Here is the query data for the current images:
1. **Query**: "{original_query}"
2. **Parsed Query**:
{parsed_query_json}

**IMPORTANT**: 
- Image 1 (Original): Camera raw image - use for color/material/texture details
- Image 2 (Annotated): Same view with hollow mask contours and matching ID labels (0, 1, 2, ...) - use for instance identification
- Image 3 (Panoramic): Top view with green mask showing camera position - use for spatial reasoning

Please identify the target object ID based on the system instructions."""
    if retry_instruction:
        user_prompt += f"\n\n{retry_instruction.strip()}"

    messages = [
        {"role": "system", "content": [{"type": "text", "text": _VLM_IDENTIFY_WITH_PANO_PROMPT_B3}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": rgb_image_path},
                {"type": "image", "image": annotated_image_path},
                {"type": "image", "image": pano_mask_image_path},
                {"type": "text", "text": user_prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            output_ids = model.generate(
                **inputs,
                max_new_tokens=_vlm_max_tokens_for_num_masks(num_masks),
                do_sample=False,
                temperature=0.0,
            )
            generated_ids = [
                output_ids[i][len(input_ids):]
                for i, input_ids in enumerate(inputs['input_ids'])
            ]
            response = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()

            selection = _parse_vlm_target_selection_response(response)
            target_id, raw_output = selection["target_id"], selection["raw_output"]
            return target_id, raw_output

        except Exception as e:
            logger.warning(f"[VLM Pano Local] Error: {e}, retry {attempt + 1}/{max_retries}")

    return -1, "MAX_RETRIES_EXCEEDED"


# ============================================================================
# ============================================================================

def draw_segmentation_masks_with_id(
    image: np.ndarray,
    masks: List[np.ndarray],
    boxes: List,
    highlight_idx: int = -1
) -> np.ndarray:
    image_np = image.copy()
    overlay_np = image_np.copy()

    colors = []
    for i in range(len(masks)):
        color = random.randint(50, 255), random.randint(50, 255), random.randint(50, 255)
        colors.append(color)

    for i, mask in enumerate(masks):
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()

        mask_np = mask
        if mask_np.shape != image_np.shape[:2]:
            import cv2
            mask_np = cv2.resize(mask_np.astype(np.uint8),
                                (image_np.shape[1], image_np.shape[0]),
                                interpolation=cv2.INTER_NEAREST)

        bool_mask = mask_np > 0.5

        if highlight_idx == i:
            overlay_color = np.array([0, 255, 0], dtype=np.float32)
            alpha = 0.6
        else:
            overlay_color = np.array([*colors[i]], dtype=np.float32)
            alpha = 0.5

        original_pixels = image_np[bool_mask].astype(np.float32)
        blended_pixels = (1 - alpha) * original_pixels + alpha * overlay_color
        overlay_np[bool_mask] = np.clip(blended_pixels, 0, 255).astype(np.uint8)

    result = Image.fromarray(overlay_np)
    draw = ImageDraw.Draw(result)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size=40)
    except:
        font = ImageFont.load_default()

    for i, box in enumerate(boxes):
        x_min, y_min, x_max, y_max = box

        if highlight_idx == i:
            outline_color = (0, 255, 0)
            line_width = 6
            bg_color = (0, 200, 0)
        else:
            outline_color = (255, 0, 0)
            line_width = 4
            bg_color = (255, 165, 0)

        draw.rectangle([x_min, y_min, x_max, y_max], outline=outline_color, width=line_width)

        cx = (x_min + x_max) / 2
        cy = (y_min + y_max) / 2
        text = str(i)

        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        pad = 6

        draw.rectangle(
            [cx - text_w/2 - pad, cy - text_h/2 - pad,
             cx + text_w/2 + pad, cy + text_h/2 + pad],
            fill=bg_color
        )
        draw.text((cx - text_w/2, cy - text_h/2), text, fill="white", font=font)

    return np.array(result)


def draw_boxes_with_id(
    image: np.ndarray,
    boxes: List,
    highlight_idx: int = -1
) -> np.ndarray:
    result = Image.fromarray(image.copy())
    draw = ImageDraw.Draw(result)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size=40)
    except:
        font = ImageFont.load_default()

    for i, box in enumerate(boxes):
        x_min, y_min, x_max, y_max = box

        if highlight_idx == i:
            outline_color = (0, 255, 0)
            line_width = 6
            bg_color = (0, 200, 0)
        else:
            outline_color = (255, 0, 0)
            line_width = 4
            bg_color = (255, 165, 0)

        draw.rectangle([x_min, y_min, x_max, y_max], outline=outline_color, width=line_width)

        cx = (x_min + x_max) / 2
        cy = (y_min + y_max) / 2
        text = str(i)

        text_bbox = draw.textbbox((0, 0), text, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        pad = 6

        draw.rectangle(
            [cx - text_w/2 - pad, cy - text_h/2 - pad,
             cx + text_w/2 + pad, cy + text_h/2 + pad],
            fill=bg_color
        )
        draw.text((cx - text_w/2, cy - text_h/2), text, fill="white", font=font)

    return np.array(result)


_HOLLOW_MASK_ID_PALETTE = [
    (0, 180, 80),
    (230, 170, 0),
    (0, 145, 230),
    (220, 70, 70),
    (150, 90, 230),
    (230, 115, 0),
    (0, 170, 170),
    (210, 80, 160),
    (120, 150, 0),
    (80, 120, 230),
]


def _mask_to_uint8(mask: np.ndarray, image_shape: Tuple[int, int]) -> np.ndarray:
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    mask_np = np.asarray(mask)
    if mask_np.shape != image_shape:
        mask_np = cv2.resize(
            mask_np.astype(np.uint8),
            (image_shape[1], image_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return (mask_np > 0.5).astype(np.uint8)


def _load_label_font(size: int):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size=size)
    except Exception:
        try:
            return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size=size)
        except Exception:
            return ImageFont.load_default()


def _find_mask_anchor(mask_u8: np.ndarray) -> Tuple[int, int, float]:
    distance = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    _, max_dist, _, max_loc = cv2.minMaxLoc(distance)
    return int(max_loc[0]), int(max_loc[1]), float(max_dist)


def _draw_label_with_optional_leader(
    draw: ImageDraw.ImageDraw,
    image_size: Tuple[int, int],
    text: str,
    anchor: Tuple[int, int],
    color: Tuple[int, int, int],
    mask_u8: np.ndarray,
    font: ImageFont.ImageFont,
    pad: int,
    allow_external: bool,
):
    img_w, img_h = image_size
    text_bbox = draw.textbbox((0, 0), text, font=font)
    text_w = text_bbox[2] - text_bbox[0]
    text_h = text_bbox[3] - text_bbox[1]
    label_w = text_w + 2 * pad
    label_h = text_h + 2 * pad

    ax, ay = anchor
    x0 = int(np.clip(ax - label_w / 2, 0, max(0, img_w - label_w)))
    y0 = int(np.clip(ay - label_h / 2, 0, max(0, img_h - label_h)))
    x1 = x0 + label_w
    y1 = y0 + label_h

    label_region = mask_u8[y0:y1, x0:x1]
    inside_ratio = float(label_region.mean()) if label_region.size else 0.0

    if inside_ratio < 0.55 and allow_external:
        candidates = [
            (ax + 10, ay - label_h - 10),
            (ax + 10, ay + 10),
            (ax - label_w - 10, ay - label_h - 10),
            (ax - label_w - 10, ay + 10),
        ]
        best = None
        best_score = -1.0
        for cx, cy in candidates:
            cx = int(np.clip(cx, 0, max(0, img_w - label_w)))
            cy = int(np.clip(cy, 0, max(0, img_h - label_h)))
            region = mask_u8[cy:cy + label_h, cx:cx + label_w]
            overlap = float(region.mean()) if region.size else 1.0
            score = 1.0 - overlap
            if score > best_score:
                best_score = score
                best = (cx, cy)
        if best is not None:
            x0, y0 = best
            x1, y1 = x0 + label_w, y0 + label_h
            label_cx, label_cy = x0 + label_w // 2, y0 + label_h // 2
            draw.line([label_cx, label_cy, ax, ay], fill=color, width=3)

    draw.ellipse([ax - 3, ay - 3, ax + 3, ay + 3], fill=color)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=4, fill=color)
    draw.text((x0 + pad, y0 + pad), text, fill="white", font=font)


def draw_hollow_masks_with_id(
    image: np.ndarray,
    masks: List[np.ndarray],
    boxes: List,
    highlight_idx: int = -1,
) -> np.ndarray:
    """Draw hollow mask contours and matching ID labels without filling object pixels."""
    image_np = image.copy()
    image_h, image_w = image_np.shape[:2]
    result = Image.fromarray(image_np)
    draw = ImageDraw.Draw(result)

    for i, mask in enumerate(masks):
        color = _HOLLOW_MASK_ID_PALETTE[i % len(_HOLLOW_MASK_ID_PALETTE)]
        if highlight_idx == i:
            color = (0, 255, 0)
        mask_u8 = _mask_to_uint8(mask, (image_h, image_w))
        if mask_u8.sum() == 0:
            continue

        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour_width = 6 if highlight_idx == i else 4
        contour_layer = np.array(result)
        cv2.drawContours(contour_layer, contours, -1, color, contour_width, lineType=cv2.LINE_AA)
        result = Image.fromarray(contour_layer)
        draw = ImageDraw.Draw(result)

        anchor_x, anchor_y, max_dist = _find_mask_anchor(mask_u8)
        mask_area = int(mask_u8.sum())
        if mask_area >= 2500 and max_dist >= 18:
            font_size, pad, allow_external = 34, 5, False
        elif mask_area >= 700 and max_dist >= 9:
            font_size, pad, allow_external = 24, 4, False
        else:
            font_size, pad, allow_external = 20, 3, True

        _draw_label_with_optional_leader(
            draw=draw,
            image_size=(image_w, image_h),
            text=str(i),
            anchor=(anchor_x, anchor_y),
            color=color,
            mask_u8=mask_u8,
            font=_load_label_font(font_size),
            pad=pad,
            allow_external=allow_external,
        )

    return np.array(result)


def draw_single_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0)
) -> np.ndarray:
    image_np = image.copy()

    if mask.shape != image_np.shape[:2]:
        import cv2
        mask_resized = cv2.resize(mask.astype(np.uint8),
                                  (image_np.shape[1], image_np.shape[0]),
                                  interpolation=cv2.INTER_NEAREST)
    else:
        mask_resized = mask

    bool_mask = mask_resized > 0.5
    alpha = 0.5
    blended = (1 - alpha) * image_np[bool_mask].astype(np.float32) + \
              alpha * np.array(color).astype(np.float32)
    image_np[bool_mask] = np.clip(blended, 0, 255).astype(np.uint8)

    return image_np


# ============================================================================
# ============================================================================

@dataclass
class ReferenceSegmentationResult:
    frame_path: str
    target_mask: Optional[np.ndarray] = None
    target_box: Optional[List[int]] = None
    identified_id: int = -1
    vlm_response: str = ""
    success: bool = False
    used_fallback: bool = False
    selection_score: float = 0.0
    selection_decision: str = ""
    candidate_scores: List[Dict] = field(default_factory=list)
    masks: List[np.ndarray] = field(default_factory=list)
    boxes: List[Any] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)


@dataclass
class ScoredReferenceMaskCandidate:
    """VLM-scored reference/fallback mask candidate used for final fallback."""
    frame_path: str
    mask_id: int
    mask: np.ndarray
    box: List[int]
    vlm_score: float
    sam_score: float
    is_original_reference: bool
    used_fallback: bool
    vlm_response: str
    candidate_scores: List[Dict] = field(default_factory=list)


@dataclass
class VLMReconstructionCandidate:
    """v2.4 final reconstruction candidate mask."""
    source: str
    frame_id: str
    frame_path: str
    frame_no_ext: str
    mask: np.ndarray
    rgb_path: str
    overlay_path: str
    vlm_score: float = 0.0
    geometry_quality: float = 0.0
    final_score: float = 0.0
    vlm_response: str = ""
    reason: str = ""

    def to_summary(self) -> Dict:
        return {
            'source': self.source,
            'frame_id': self.frame_id,
            'frame_path': self.frame_path,
            'overlay_path': self.overlay_path,
            'vlm_score': round(float(self.vlm_score), 4),
            'mask_geometry_score': round(float(self.geometry_quality), 4),
            'final_score': round(float(self.final_score), 4),
            'reason': self.reason,
            'vlm_response': self.vlm_response,
        }


def compute_vlm_candidate_final_score(
    vlm_score: float,
    geometry_quality: float,
    vlm_weight: float = VLM_RECONSTRUCTION_VLM_WEIGHT,
    geometry_weight: float = VLM_RECONSTRUCTION_GEOMETRY_WEIGHT,
) -> float:
    """Combine VLM semantic score and mask geometry score; both use a 0-5 scale."""
    vlm_score = float(np.clip(vlm_score, 0.0, 5.0))
    geometry_quality = float(np.clip(geometry_quality, 0.0, 5.0))
    return round(vlm_weight * vlm_score + geometry_weight * geometry_quality, 6)


def select_top_vlm_reconstruction_candidates(
    candidates: List[VLMReconstructionCandidate],
    top_k: int = VLM_RECONSTRUCTION_TOP_K,
    min_vlm_score: float = VLM_RECONSTRUCTION_MIN_SCORE,
) -> List[VLMReconstructionCandidate]:
    """Filter low-VLM-score candidates and return the top-k by final score."""
    valid = []
    for candidate in candidates:
        if candidate.vlm_score < min_vlm_score:
            continue
        candidate.final_score = compute_vlm_candidate_final_score(
            candidate.vlm_score,
            candidate.geometry_quality,
        )
        valid.append(candidate)

    valid.sort(key=lambda c: (c.final_score, c.vlm_score, c.geometry_quality), reverse=True)
    return valid[:top_k]


def parse_vlm_candidate_score_response(response: str) -> Tuple[float, float, str]:
    """Parse A3-style semantic and mask geometry scores from JSON or text."""
    if not response:
        return 0.0, 0.0, ""

    text = response.strip()
    try:
        start = text.find('{')
        end = text.rfind('}')
        payload = json.loads(text[start:end + 1] if start >= 0 and end >= start else text)
        score = payload.get('score', payload.get('overall_score', 0.0))
        mask_geometry_score = payload.get('mask_geometry_score', payload.get('geometry_score', 0.0))
        reason = payload.get('reason', '')
        return (
            float(np.clip(float(score), 0.0, 5.0)),
            float(np.clip(float(mask_geometry_score), 0.0, 5.0)),
            str(reason),
        )
    except Exception:
        import re
        score_match = re.search(r'(?:overall_score|score)\s*[:=]\s*([0-5](?:\.\d+)?)', text, flags=re.IGNORECASE)
        geometry_match = re.search(r'(?:mask_geometry_score|geometry_score)\s*[:=]\s*([0-5](?:\.\d+)?)', text, flags=re.IGNORECASE)
        score = float(score_match.group(1)) if score_match else 0.0
        mask_geometry_score = float(geometry_match.group(1)) if geometry_match else 0.0
        return (
            float(np.clip(score, 0.0, 5.0)),
            float(np.clip(mask_geometry_score, 0.0, 5.0)),
            text,
        )


def passes_reference_vlm_score_gate(target_id: int, selection_score: float) -> bool:
    """Return whether a per-frame reference VLM selection is trusted."""
    return int(target_id) >= 0 and float(selection_score) >= VLM_ACCEPT_SCORE_THRESHOLD


def _box_to_list(box: Any) -> List[int]:
    if hasattr(box, 'tolist'):
        return box.tolist()
    return list(box)


def collect_scored_reference_mask_candidates(
    result: ReferenceSegmentationResult,
    is_original_reference: bool,
) -> List[ScoredReferenceMaskCandidate]:
    """Build fallback candidates from masks that received VLM candidate scores."""
    candidates = []
    if result is None or not result.candidate_scores or not result.masks:
        return candidates

    for candidate_score in result.candidate_scores:
        if not isinstance(candidate_score, dict):
            continue
        try:
            mask_id = int(candidate_score.get('id', -1))
            vlm_score = float(candidate_score.get('score', 0.0))
        except (TypeError, ValueError):
            continue
        if mask_id < 0 or mask_id >= len(result.masks):
            continue
        box = _box_to_list(result.boxes[mask_id]) if mask_id < len(result.boxes) else []
        sam_score = float(result.scores[mask_id]) if mask_id < len(result.scores) else 0.0
        candidates.append(ScoredReferenceMaskCandidate(
            frame_path=result.frame_path,
            mask_id=mask_id,
            mask=result.masks[mask_id],
            box=box,
            vlm_score=vlm_score,
            sam_score=sam_score,
            is_original_reference=is_original_reference,
            used_fallback=result.used_fallback,
            vlm_response=result.vlm_response,
            candidate_scores=result.candidate_scores,
        ))
    return candidates


def select_unique_best_scored_reference_candidate(
    candidates: List[ScoredReferenceMaskCandidate],
) -> Tuple[Optional[ScoredReferenceMaskCandidate], str]:
    """Select a fallback candidate only when the top VLM score is unique."""
    if not candidates:
        return None, "no_scored_candidates"

    valid_candidates = [
        c for c in candidates
        if c.mask is not None and c.mask_id >= 0 and np.isfinite(float(c.vlm_score))
    ]
    if not valid_candidates:
        return None, "no_valid_scored_candidates"

    max_score = max(float(c.vlm_score) for c in valid_candidates)
    top_candidates = [
        c for c in valid_candidates
        if abs(float(c.vlm_score) - max_score) < 1e-9
    ]
    if len(top_candidates) == 1:
        return top_candidates[0], "unique_top_vlm_score"
    return None, f"tied_top_vlm_score(score={max_score:.3f},n={len(top_candidates)})"


def get_top_scored_reference_frame_paths(
    candidates: List[ScoredReferenceMaskCandidate],
) -> List[str]:
    """Return frame paths that share the highest VLM score, preserving candidate order."""
    valid_candidates = [
        c for c in candidates
        if c.mask is not None and c.mask_id >= 0 and np.isfinite(float(c.vlm_score))
    ]
    if not valid_candidates:
        return []

    max_score = max(float(c.vlm_score) for c in valid_candidates)
    frame_paths = []
    seen = set()
    for candidate in valid_candidates:
        if abs(float(candidate.vlm_score) - max_score) >= 1e-9:
            continue
        if candidate.frame_path not in seen:
            frame_paths.append(candidate.frame_path)
            seen.add(candidate.frame_path)
    return frame_paths


def run_late_id_only_reference_fallback(
    *,
    reference_results: List[ReferenceSegmentationResult],
    preferred_frame_paths: List[str],
    original_query: str,
    target_class: str,
    attributes: List[str],
    conditions: List[str],
    output_dir: str,
    use_api: bool,
    reason: str,
    visualize: bool,
) -> Tuple[Optional[ReferenceSegmentationResult], str]:
    """Use ID-only VLM as the final VLM arbiter before falling back to SAM score."""
    preferred = set(preferred_frame_paths or [])
    ordered_results = []
    if preferred:
        ordered_results.extend([r for r in reference_results if r is not None and r.frame_path in preferred])
    ordered_results.extend([r for r in reference_results if r is not None and r.frame_path not in preferred])

    seen_frames = set()
    for result in ordered_results:
        if result is None or not result.masks or not result.frame_path:
            continue
        if result.frame_path in seen_frames:
            continue
        seen_frames.add(result.frame_path)

        frame_id = os.path.splitext(os.path.basename(result.frame_path))[0]
        annotated_path = os.path.join(output_dir, f"ref_image_with_hollow_mask_id_{frame_id}.png")
        if not os.path.exists(annotated_path):
            if not os.path.exists(result.frame_path):
                continue
            try:
                image = np.array(Image.open(result.frame_path).convert("RGB"))
                hollow_annotated_img = draw_hollow_masks_with_id(image, result.masks, result.boxes)
                Image.fromarray(hollow_annotated_img).save(annotated_path)
            except Exception as e:
                logger.warning(f"[Late ID-only] Could not generate hollow mask annotated image {frame_id}: {e}")
                continue

        pano_mask_path = os.path.join(output_dir, f"{frame_id}_pano_mask.jpg")
        use_pano = os.path.exists(result.frame_path) and os.path.exists(pano_mask_path)
        target_id, id_only_response = vlm_identify_target_id_only(
            annotated_image_path=annotated_path,
            original_query=original_query,
            target_class=target_class,
            attributes=attributes,
            conditions=conditions,
            use_api=use_api,
            rgb_image_path=result.frame_path if use_pano else None,
            pano_mask_image_path=pano_mask_path if use_pano else None,
        )
        if 0 <= target_id < len(result.masks):
            target_box = _box_to_list(result.boxes[target_id]) if target_id < len(result.boxes) else []
            if visualize and os.path.exists(result.frame_path):
                try:
                    image = np.array(Image.open(result.frame_path).convert("RGB"))
                    mask_img = draw_single_mask_overlay(image, result.masks[target_id])
                    mask_path = os.path.join(output_dir, f"ref_target_mask_{frame_id}.png")
                    Image.fromarray(mask_img).save(mask_path)
                except Exception as e:
                    logger.warning(f"[Late ID-only] target mask visualization failed {frame_id}: {e}")

            return ReferenceSegmentationResult(
                frame_path=result.frame_path,
                target_mask=result.masks[target_id],
                target_box=target_box,
                identified_id=int(target_id),
                vlm_response=(
                    f"LATE_ID_ONLY_FALLBACK:{reason}\n"
                    f"{id_only_response}"
                ),
                success=True,
                used_fallback=result.used_fallback,
                selection_score=VLM_ACCEPT_SCORE_THRESHOLD,
                selection_decision=f"late_id_only_fallback:{reason}",
                candidate_scores=result.candidate_scores,
                masks=result.masks,
                boxes=result.boxes,
                scores=result.scores,
            ), f"late_id_only_fallback:{os.path.basename(result.frame_path)}(id={target_id},reason={reason})"

        logger.warning(
            f"[Late ID-only] frames {frame_id} ID-only failed or ID invalid: "
            f"ID={target_id}, response={id_only_response}"
        )

    return None, f"late_id_only_failed:{reason}"


@dataclass
class ExpandedFrameResult:
    frame_path: str
    frame_id: str
    mask: Optional[np.ndarray] = None
    success: bool = False
    method: str = ""  # "text_mask_combination" or "failed"
    error: str = ""
    iou_3d: float = 0.0


@dataclass
class QuerySegmentationResult:
    query_idx: int
    scene_id: str
    target_class: str
    original_query: str
    reference_result: Optional[ReferenceSegmentationResult] = None
    expanded_results: List[ExpandedFrameResult] = field(default_factory=list)
    success: bool = False
    num_valid_frames: int = 0
    num_invalid_frames: int = 0
    initial_3d_bbox: Optional[Dict] = None
    centroid_complete: Optional[Dict] = None
    pred_3d_bbox: Optional[Dict] = None


# ============================================================================
# ============================================================================

class SegmentationProcessor:
    """Track the target across frames and reconstruct its 3D extent."""

    MAX_ALIGNED_DEPTH_CACHE_SIZE = 10
    MAX_SCENE_INFO_CACHE_SIZE = 5

    def __init__(
        self,
        output_root: str = B3_OUTPUT_ROOT,
        use_api: bool = False,
        vlm_results_path: str = VLM_RESULTS_PATH,
        use_pano_enhance: bool = True,
    ):
        self.output_root = output_root
        self.use_api = use_api
        self.vlm_results_path = vlm_results_path
        self.use_pano_enhance = use_pano_enhance
        self.sam_segmenter = None
        self.vlm_results_cache = {}
        self.step1_cache = {}
        self.scene_info_cache = {}
        self.aligned_depth_cache = {}
        self.aligned_depth_cache_order = []

        os.makedirs(output_root, exist_ok=True)

    def _cleanup_memory(self):
        import gc
        import torch

        if len(self.aligned_depth_cache) > 0:
            keys_to_remove = self.aligned_depth_cache_order[:-self.MAX_ALIGNED_DEPTH_CACHE_SIZE] if len(self.aligned_depth_cache_order) > self.MAX_ALIGNED_DEPTH_CACHE_SIZE else []
            for key in keys_to_remove:
                if key in self.aligned_depth_cache:
                    del self.aligned_depth_cache[key]
            self.aligned_depth_cache_order = self.aligned_depth_cache_order[-self.MAX_ALIGNED_DEPTH_CACHE_SIZE:]

        if len(self.scene_info_cache) > self.MAX_SCENE_INFO_CACHE_SIZE:
            items_to_remove = list(self.scene_info_cache.keys())[:-self.MAX_SCENE_INFO_CACHE_SIZE]
            for key in items_to_remove:
                del self.scene_info_cache[key]

        if self.sam_segmenter is not None:
            self.sam_segmenter.unload_model()
            self.sam_segmenter = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.debug("[Memory] Cache cleared")

    def _load_vlm_results_cache(self):
        if not self.vlm_results_cache and os.path.exists(self.vlm_results_path):
            with open(self.vlm_results_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item in data.get('results', []):
                    query_idx = item.get('query_idx', 0)
                    self.vlm_results_cache[query_idx] = item

    def _load_step1_cache(self):
        """Cache parsed queries for reuse across frames."""
        if not self.step1_cache and os.path.exists(STEP1_PARSED_RESULTS_PATH):
            with open(STEP1_PARSED_RESULTS_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for item in data:
                    query_idx = item.get('query_idx', 0)
                    step1_parsing = item.get('step1_parsing', {})
                    self.step1_cache[query_idx] = {
                        'target_class': step1_parsing.get('target_class', ''),
                        'attributes': step1_parsing.get('attributes', []),
                        'conditions': step1_parsing.get('conditions', []),
                        'scene_feature': step1_parsing.get('scene_feature', ''),
                    }

    def _get_query_info(self, query_idx: int) -> Dict:
        if query_idx not in self.vlm_results_cache:
            self._load_vlm_results_cache()

        return self.vlm_results_cache.get(query_idx, {})

    def _get_step1_info(self, query_idx: int) -> Dict:
        if query_idx not in self.step1_cache:
            self._load_step1_cache()

        return self.step1_cache.get(query_idx, {})

    def _get_scene_info(self, scene_id: str, scannet_dataset_root: str = None) -> Optional[Dict]:
        cache_key = f"{scene_id}_{scannet_dataset_root}"
        if cache_key not in self.scene_info_cache:
            info = load_scene_info(scene_id, scannet_dataset_root)
            self.scene_info_cache[cache_key] = info
        return self.scene_info_cache.get(cache_key)

    def _get_aligned_depth(self, exp_frame_path: str, scene_info: Optional[Dict], color_w: int, color_h: int) -> Optional[np.ndarray]:
        """Retrieve depth registered to the RGB image."""
        if exp_frame_path in self.aligned_depth_cache:
            if exp_frame_path in self.aligned_depth_cache_order:
                self.aligned_depth_cache_order.remove(exp_frame_path)
            self.aligned_depth_cache_order.append(exp_frame_path)
            return self.aligned_depth_cache[exp_frame_path]

        try:
            exp_depth_path = exp_frame_path + '.png'
            exp_depth_raw = cv2.imread(exp_depth_path, cv2.IMREAD_UNCHANGED)
            if exp_depth_raw is not None:
                aligned_depth = align_depth_to_rgb(
                    depth_raw=exp_depth_raw,
                    scene_info=scene_info,
                    color_w=color_w,
                    color_h=color_h,
                )
                if len(self.aligned_depth_cache) >= self.MAX_ALIGNED_DEPTH_CACHE_SIZE:
                    oldest_key = self.aligned_depth_cache_order.pop(0)
                    if oldest_key in self.aligned_depth_cache:
                        del self.aligned_depth_cache[oldest_key]
                        logger.debug(f"[DepthCache] Cache full, evicting oldest entry: {os.path.basename(oldest_key)}")

                self.aligned_depth_cache[exp_frame_path] = aligned_depth
                self.aligned_depth_cache_order.append(exp_frame_path)
                return aligned_depth
        except Exception as e:
            logger.warning(f"[DepthCache] Depth alignment failed {exp_frame_path}: {e}")

        return None

    def process_query(
        self,
        query_data: Dict,
        visualize: bool = True,
    ) -> QuerySegmentationResult:
        query_idx = query_data.get('query_idx', 0)
        scene_id = query_data.get('scene_id', '')

        step1_info = self._get_step1_info(query_idx)
        target_class = step1_info.get('target_class', '')
        attributes = step1_info.get('attributes', [])
        conditions = step1_info.get('conditions', [])
        scene_feature = step1_info.get('scene_feature', '')

        original_query = query_data.get('original_query', '')

        if not target_class:
            target_class = query_data.get('target_class', '')

        if not target_class:
            logger.warning(f"[{query_idx}] {scene_id}: Missing target_class")
            return QuerySegmentationResult(
                query_idx=query_idx,
                scene_id=scene_id,
                target_class="",
                original_query="",
                success=False,
            )

        logger.info(f"\n{'='*60}")
        logger.info(f"[{query_idx}] {scene_id}: target_class={target_class}")
        logger.info(f"{'='*60}")

        query_output_dir = os.path.join(
            self.output_root,
            f'query_{query_idx:04d}_{scene_id}'
        )
        os.makedirs(query_output_dir, exist_ok=True)
        ref_dir = os.path.join(query_output_dir, 'reference_segmentation')
        exp_dir = os.path.join(query_output_dir, 'expanded_segmentation')
        os.makedirs(ref_dir, exist_ok=True)
        os.makedirs(exp_dir, exist_ok=True)

        matched_frame_data = query_data.get('matched_frame', {})
        reference_frame = matched_frame_data.get('rgb_path', '') if matched_frame_data else ''

        posed_images_dir = os.path.join(_PROJECT_ROOT, 'data', 'posed_images')
        scene_dir = os.path.join(posed_images_dir, scene_id)
        if reference_frame:
            reference_frame = os.path.relpath(
                resolve_posed_frame_path(reference_frame, posed_images_dir), posed_images_dir
            )

        all_scene_frames = get_scene_all_valid_frames(scene_dir, posed_images_dir)
        expanded_frames = [f for f in all_scene_frames if f != reference_frame]

        if not reference_frame:
            logger.warning(f"[{query_idx}] {scene_id}: Missing reference frame (matched_frame)")
            return QuerySegmentationResult(
                query_idx=query_idx,
                scene_id=scene_id,
                target_class=target_class,
                original_query=original_query,
                success=False,
            )

        align_matrix = None
        align_matrices_path = os.path.join(_PROJECT_ROOT, 'data', 'scans_axis_alignment_matrices.json')
        if os.path.exists(align_matrices_path):
            with open(align_matrices_path, 'r') as f:
                align_matrices = json.load(f)
            if scene_id in align_matrices:
                align_matrix_raw = align_matrices[scene_id]
                align_matrix = np.array(align_matrix_raw).reshape(4, 4)

        scannet_dataset_root = os.environ.get('SCALE3DVG_SCANNET_ROOT', os.path.join(_PROJECT_ROOT, 'data', 'ScanNet', 'scans'))
        scene_info = self._get_scene_info(scene_id, scannet_dataset_root)
        if scene_info is not None:
            logger.info(f"[{query_idx}] RGB-D Alignment: Loaded colorToDepthExtrinsics")
        else:
            logger.info(f"[{query_idx}] RGB-D Alignment: not loaded (using simplified processing)")

        # =========================================================================
        # =========================================================================
        reference_frame_full = os.path.join(posed_images_dir, reference_frame) if not os.path.isabs(reference_frame) else reference_frame
        reference_frame_no_ext = os.path.splitext(reference_frame_full)[0]
        original_reference_frame = reference_frame
        original_reference_frame_full = reference_frame_full

        logger.info(f"[{query_idx}] Reference frame: {os.path.basename(reference_frame)}")
        logger.info(f"[{query_idx}] Additional frame count: {len(expanded_frames)} (source: all valid scene frames)")
        logger.info(f"[{query_idx}] Scene directory: {scene_dir}")

        logger.info(f"[{query_idx}] Stage 1: reference frame segmentation")
        reference_result = self._process_reference_frame(
            reference_frame=reference_frame_full,
            target_class=target_class,
            original_query=original_query,
            attributes=attributes,
            conditions=conditions,
            output_dir=ref_dir,
            visualize=visualize,
            scene_id=scene_id,
            query_idx=query_idx,
            use_pano_enhance=self.use_pano_enhance,
        )
        original_reference_result = reference_result
        reference_attempt_results = [reference_result]
        scored_reference_candidates = collect_scored_reference_mask_candidates(
            reference_result,
            is_original_reference=True,
        )

        # =========================================================================
        # =========================================================================
        fallback_attempted = False
        fallback_source = None

        if not reference_result.success:
            logger.warning(f"[{query_idx}] {scene_id}: Reference frame VLM identification failed, trying alternate frames...")

            fallback_frames = get_fallback_frames_for_query(
                query_data=query_data,
                posed_images_dir=posed_images_dir,
                matched_score_threshold=matched_frame_data.get('score', 0.0)
            )

            matched_frame_score = float(matched_frame_data.get('score', 0.0))
            logger.info(
                f"[{query_idx}] Found {len(fallback_frames)} alternate frames "
                f"(priority A3 Score>={A3_FALLBACK_MIN_SCORE:.1f}; "
                f"No high-scoring alternatives, using>={matched_frame_score:.1f})"
            )

            for fallback_rel_path, fallback_score in fallback_frames:
                logger.info(f"[{query_idx}] trying alternate frames: {os.path.basename(fallback_rel_path)} (score={fallback_score:.1f})")

                fallback_frame_full = os.path.join(posed_images_dir, fallback_rel_path)

                fallback_result = self._process_reference_frame(
                    reference_frame=fallback_frame_full,
                    target_class=target_class,
                    original_query=original_query,
                    attributes=attributes,
                    conditions=conditions,
                    output_dir=ref_dir,
                    visualize=visualize,
                    scene_id=scene_id,
                    query_idx=query_idx,
                    use_pano_enhance=self.use_pano_enhance,
                )
                reference_attempt_results.append(fallback_result)
                scored_reference_candidates.extend(
                    collect_scored_reference_mask_candidates(
                        fallback_result,
                        is_original_reference=False,
                    )
                )

                if fallback_result.success:
                    logger.info(
                        f"[{query_idx}] Alternate frame succeeded, stopping retries: frame_id={os.path.basename(fallback_rel_path)}, "
                        f"target_id={fallback_result.identified_id}, "
                        f"selection_score={fallback_result.selection_score:.3f}"
                    )
                    reference_result = fallback_result
                    reference_frame = fallback_rel_path
                    reference_frame_full = fallback_frame_full
                    reference_frame_no_ext = os.path.splitext(reference_frame_full)[0]
                    fallback_attempted = True
                    fallback_source = (
                        f"unmatched_frame:{os.path.basename(reference_frame)}"
                        f"(score={fallback_score:.1f},"
                        f"selection_score={reference_result.selection_score:.3f})"
                    )
                    break  # first successful fallback wins by A3 score order
                else:
                    logger.warning(f"[{query_idx}] Alternate frame failed: {os.path.basename(fallback_rel_path)}, VLM response: {fallback_result.vlm_response}")

            if not reference_result.success:
                logger.warning(f"[{query_idx}] {scene_id}: All alternate frames failed, trying scored candidates...")

                best_scored_candidate, scored_fallback_reason = select_unique_best_scored_reference_candidate(scored_reference_candidates)
                if best_scored_candidate is not None:
                    selected_rel_path = (
                        os.path.relpath(best_scored_candidate.frame_path, posed_images_dir)
                        if best_scored_candidate.frame_path.startswith(posed_images_dir)
                        else best_scored_candidate.frame_path
                    )
                    reference_frame = selected_rel_path
                    reference_frame_full = best_scored_candidate.frame_path
                    reference_frame_no_ext = os.path.splitext(reference_frame_full)[0]
                    frame_id = os.path.splitext(os.path.basename(reference_frame_full))[0]
                    if visualize and os.path.exists(reference_frame_full):
                        try:
                            image = np.array(Image.open(reference_frame_full).convert('RGB'))
                            mask_img = draw_single_mask_overlay(image, best_scored_candidate.mask)
                            mask_path = os.path.join(ref_dir, f'ref_target_mask_{frame_id}.png')
                            Image.fromarray(mask_img).save(mask_path)
                        except Exception as e:
                            logger.warning(f"[{query_idx}] Scored candidate visualization failed: {e}")

                    reference_result = ReferenceSegmentationResult(
                        frame_path=reference_frame_full,
                        target_mask=best_scored_candidate.mask,
                        target_box=best_scored_candidate.box,
                        identified_id=best_scored_candidate.mask_id,
                        vlm_response=best_scored_candidate.vlm_response,
                        success=True,
                        used_fallback=best_scored_candidate.used_fallback,
                        selection_score=best_scored_candidate.vlm_score,
                        selection_decision="scored_candidate_fallback",
                        candidate_scores=best_scored_candidate.candidate_scores,
                    )
                    fallback_attempted = True
                    fallback_source = (
                        f"scored_candidate_fallback:{os.path.basename(reference_frame_full)}"
                        f"(id={best_scored_candidate.mask_id},"
                        f"vlm_score={best_scored_candidate.vlm_score:.3f},"
                        f"sam_score={best_scored_candidate.sam_score:.3f})"
                    )
                    logger.info(
                        f"[{query_idx}] Scored candidate fallback succeeded: frame={os.path.basename(reference_frame_full)}, "
                        f"ID={best_scored_candidate.mask_id}, "
                        f"vlm_score={best_scored_candidate.vlm_score:.3f}, "
                        f"sam_score={best_scored_candidate.sam_score:.3f}"
                    )
                else:
                    logger.warning(
                        f"[{query_idx}] No unique top candidate: "
                        f"{scored_fallback_reason}, Trying late ID-only fallback..."
                    )
                    late_id_only_result, late_id_only_source = run_late_id_only_reference_fallback(
                        reference_results=reference_attempt_results,
                        preferred_frame_paths=get_top_scored_reference_frame_paths(scored_reference_candidates),
                        original_query=original_query,
                        target_class=target_class,
                        attributes=attributes,
                        conditions=conditions,
                        output_dir=ref_dir,
                        use_api=self.use_api,
                        reason=scored_fallback_reason,
                        visualize=visualize,
                    )
                    if late_id_only_result is not None and late_id_only_result.success:
                        reference_result = late_id_only_result
                        reference_frame_full = late_id_only_result.frame_path
                        reference_frame = (
                            os.path.relpath(reference_frame_full, posed_images_dir)
                            if reference_frame_full.startswith(posed_images_dir)
                            else reference_frame_full
                        )
                        reference_frame_no_ext = os.path.splitext(reference_frame_full)[0]
                        fallback_attempted = True
                        fallback_source = late_id_only_source
                        logger.info(
                            f"[{query_idx}] late ID-only fallback succeeded: "
                            f"frame={os.path.basename(reference_frame_full)}, "
                            f"ID={reference_result.identified_id}, "
                            f"reason={scored_fallback_reason}"
                        )

                if not reference_result.success:
                    logger.warning(f"[{query_idx}] {scene_id}: VLM fallback unsuccessful, using original reference frame SAM score highest mask...")

                    if os.path.exists(original_reference_frame_full):
                        try:
                            image = np.array(Image.open(original_reference_frame_full).convert('RGB'))
                            masks = original_reference_result.masks if original_reference_result else []
                            boxes = original_reference_result.boxes if original_reference_result else []
                            scores = original_reference_result.scores if original_reference_result else []

                            if not masks:
                                if self.sam_segmenter is None:
                                    self.sam_segmenter = SAM3Segmenter()
                                    self.sam_segmenter.load_model()

                                seg_result = self.sam_segmenter.segment_with_fallback(
                                    image, target_class,
                                    primary_threshold=0.5,
                                    fallback_threshold=0.01,
                                    top_n=3
                                )
                                if seg_result:
                                    masks = seg_result.get('masks', [])
                                    boxes = seg_result.get('boxes', [])
                                    scores = seg_result.get('scores', [])

                            if masks and scores:
                                if visualize:
                                    annotated_img = draw_segmentation_masks_with_id(image, masks, boxes)
                                    frame_id = os.path.splitext(os.path.basename(original_reference_frame_full))[0]
                                    annotated_path = os.path.join(ref_dir, f'ref_image_with_mask_id_{frame_id}.png')
                                    Image.fromarray(annotated_img).save(annotated_path)

                                best_mask_idx = int(np.argmax(scores))
                                target_mask = masks[best_mask_idx]
                                target_box = _box_to_list(boxes[best_mask_idx]) if best_mask_idx < len(boxes) else []

                                if visualize:
                                    mask_img = draw_single_mask_overlay(image, target_mask)
                                    mask_path = os.path.join(ref_dir, f'ref_target_mask_{frame_id}.png')
                                    Image.fromarray(mask_img).save(mask_path)

                                logger.info(f"[{query_idx}] Original reference frame SAM score fallback succeeded: ID={best_mask_idx}, score={scores[best_mask_idx]:.3f}")

                                reference_frame = original_reference_frame
                                reference_frame_full = original_reference_frame_full
                                reference_frame_no_ext = os.path.splitext(reference_frame_full)[0]
                                reference_result = ReferenceSegmentationResult(
                                    frame_path=original_reference_frame_full,
                                    target_mask=target_mask,
                                    target_box=target_box,
                                    identified_id=best_mask_idx,
                                    vlm_response=f"FORCE_SELECTED_BY_SAM_SCORE: ID={best_mask_idx} (forced from {len(masks)} masks)",
                                    success=True,
                                    used_fallback=False,
                                    selection_score=0.0,
                                    selection_decision="forced_sam_score_reference",
                                    masks=masks,
                                    boxes=boxes,
                                    scores=scores,
                                )
                                fallback_attempted = True
                                fallback_source = "forced_sam_score_reference"
                            else:
                                logger.warning(f"[{query_idx}] Original reference frame SAM score fallback failed: SAM3 no segmentation results")
                        except Exception as e:
                            logger.warning(f"[{query_idx}] Original reference frame SAM score fallback error: {e}")

            if not reference_result.success:
                logger.error(f"[{query_idx}] {scene_id}: All alternatives and forced selections failed, returning failure")
                return QuerySegmentationResult(
                    query_idx=query_idx,
                    scene_id=scene_id,
                    target_class=target_class,
                    original_query=original_query,
                    reference_result=reference_result,
                    success=False,
                )

        if fallback_attempted:
            logger.info(f"[{query_idx}] Reference frame source: {fallback_source}")

        # =========================================================================
        # =========================================================================
        logger.info(f"[{query_idx}] Stage 2: additional frame segmentation (point cloud mapping + SAM3)")

        expanded_results = []
        for rel_frame_path in tqdm(expanded_frames, desc=f"[{query_idx}] Additional frame"):
            if rel_frame_path == reference_frame:
                continue

            frame_path = os.path.join(posed_images_dir, rel_frame_path)

            exp_frame_path = os.path.splitext(frame_path)[0]

            frame_result = self._process_expanded_frame_with_pointcloud(
                frame_path=frame_path,
                exp_frame_path=exp_frame_path,
                target_class=target_class,
                reference_mask=reference_result.target_mask,
                ref_frame_path=reference_frame_no_ext,
                scene_dir=scene_dir,
                scene_info=scene_info,
                align_matrix=align_matrix,
                output_dir=exp_dir,
                visualize=visualize,
                reference_used_fallback=reference_result.used_fallback,
            )
            expanded_results.append(frame_result)

        num_valid = sum(1 for r in expanded_results if r.success)
        num_invalid = len(expanded_results) - num_valid

        # =========================================================================
        # =========================================================================
        initial_3d_bbox = None
        centroid_complete_stats = None
        if reference_result.success and reference_result.target_mask is not None:
            logger.info(f"[{query_idx}] Stage 3: 3D point cloud reconstruction -> centroid complete -> final reconstruction")

            try:
                initial_points, initial_colors = build_initial_reconstruction(
                    reference_mask=reference_result.target_mask,
                    reference_frame=reference_frame_no_ext,
                    expanded_results=expanded_results,
                    scene_dir=scene_dir,
                    align_matrix=align_matrix,
                )

                if len(initial_points) > 0:
                    pcd_output_dir = os.path.join(query_output_dir, 'pointcloud')
                    os.makedirs(pcd_output_dir, exist_ok=True)

                    initial_ply_path = os.path.join(pcd_output_dir, 'pred_pcd_initial.ply')
                    save_pointcloud_ply(
                        points=initial_points,
                        colors=initial_colors,
                        output_path=initial_ply_path,
                    )
                    initial_ply_path_nocolor = os.path.join(pcd_output_dir, 'pred_pcd_initial_nocolor.ply')
                    save_pointcloud_ply(
                        points=initial_points,
                        colors=None,
                        output_path=initial_ply_path_nocolor,
                    )

                    initial_3d_bbox = compute_bbox_dict(initial_points)
                    initial_bbox_path = os.path.join(pcd_output_dir, 'pred_3d_bbox_initial.json')
                    with open(initial_bbox_path, 'w') as f:
                        json.dump(initial_3d_bbox, f, indent=2)

                    final_points, final_colors = initial_points, initial_colors
                    centroid_used = False

                    if ENABLE_CENTROID_COMPLETE and scene_info is not None:
                        if self.sam_segmenter is None:
                            self.sam_segmenter = SAM3Segmenter()
                            self.sam_segmenter.load_model()

                        centroid_output_dir = os.path.join(query_output_dir, 'centroid_complete')
                        centroid_summary = run_centroid_complete(
                            initial_points=initial_points,
                            candidate_frames=all_scene_frames,
                            posed_images_dir=posed_images_dir,
                            scene_dir=scene_dir,
                            scene_info=scene_info,
                            align_matrix=align_matrix,
                            target_class=target_class,
                            sam_segmenter=self.sam_segmenter,
                            load_camera_params_fn=load_camera_params,
                            output_dir=centroid_output_dir,
                            visualize=visualize,
                            depth_tolerance=CENTROID_COMPLETE_DEPTH_TOLERANCE,
                            depth_window_size=CENTROID_COMPLETE_DEPTH_WINDOW_SIZE,
                            sam_threshold=CENTROID_COMPLETE_SAM_THRESHOLD,
                            max_fallback_distance_px=CENTROID_COMPLETE_MAX_FALLBACK_DISTANCE_PX,
                            accept_single_mask_without_containment=CENTROID_COMPLETE_ACCEPT_SINGLE_MASK_WITHOUT_CONTAINMENT,
                        )

                        centroid_num_success = len(centroid_summary.successful_results)
                        centroid_nearest_fallback_count = sum(
                            1 for r in centroid_summary.successful_results
                            if getattr(r, 'method', '') == 'nearest_fallback'
                        )
                        centroid_fallback_to_initial = (
                            centroid_num_success < 5 or
                            centroid_nearest_fallback_count > 0
                        )
                        centroid_selection_reason = None
                        if centroid_num_success < 5:
                            centroid_selection_reason = f"num_success_lt_5({centroid_num_success})"
                        elif centroid_nearest_fallback_count > 0:
                            centroid_selection_reason = f"nearest_fallback_count_gt_0({centroid_nearest_fallback_count})"
                        else:
                            centroid_selection_reason = "use_centroid_final"

                        centroid_complete_stats = {
                            'enabled': True,
                            'strict_tab_mode': CENTROID_COMPLETE_STRICT_TAB,
                            'depth_tolerance': CENTROID_COMPLETE_DEPTH_TOLERANCE,
                            'depth_window_size': CENTROID_COMPLETE_DEPTH_WINDOW_SIZE,
                            'max_fallback_distance_px': CENTROID_COMPLETE_MAX_FALLBACK_DISTANCE_PX,
                            'accept_single_mask_without_containment': CENTROID_COMPLETE_ACCEPT_SINGLE_MASK_WITHOUT_CONTAINMENT,
                            'num_candidate_frames': len(all_scene_frames),
                            'num_success': centroid_num_success,
                            'nearest_fallback_count': centroid_nearest_fallback_count,
                            'fallback_to_initial': centroid_fallback_to_initial,
                            'selection_reason': centroid_selection_reason,
                            'output_dir': centroid_output_dir,
                        }

                        if centroid_fallback_to_initial:
                            logger.warning(
                                f"[{query_idx}] centroid_complete using initial reconstruction: "
                                f"{centroid_selection_reason}"
                            )
                        elif centroid_summary.successful_results:
                            centroid_points, centroid_colors = build_reconstruction_from_centroid_masks(
                                centroid_results=centroid_summary.successful_results,
                                scene_dir=scene_dir,
                                align_matrix=align_matrix,
                                extract_pointcloud_fn=extract_pointcloud_from_segmentation,
                                merge_pointclouds_fn=merge_pointclouds,
                                align_axis_transform_fn=align_axis_transform,
                            )
                            if len(centroid_points) > 0:
                                final_points, final_colors = centroid_points, centroid_colors
                                centroid_used = True
                                logger.info(f"[{query_idx}] centroid_complete Final reconstruction succeeded: {len(final_points)} points")
                            else:
                                logger.warning(f"[{query_idx}] centroid_complete Empty point cloud, using initial reconstruction")
                        else:
                            logger.warning(f"[{query_idx}] centroid_complete No valid mask, using initial reconstruction")
                    elif ENABLE_CENTROID_COMPLETE and scene_info is None:
                        centroid_complete_stats = {
                            'enabled': True,
                            'strict_tab_mode': CENTROID_COMPLETE_STRICT_TAB,
                            'skipped_reason': 'missing_scene_info',
                        }
                        logger.warning(f"[{query_idx}] centroid_complete Skipping: Missing scene_info")
                    else:
                        centroid_complete_stats = {'enabled': False}

                    ply_path = os.path.join(pcd_output_dir, 'pred_pcd.ply')
                    save_pointcloud_ply(
                        points=final_points,
                        colors=final_colors,
                        output_path=ply_path,
                    )

                    ply_path_nocolor = os.path.join(pcd_output_dir, 'pred_pcd_nocolor.ply')
                    save_pointcloud_ply(
                        points=final_points,
                        colors=None,
                        output_path=ply_path_nocolor,
                    )

                    logger.info(f"[{query_idx}] Final point cloud saved: {len(final_points)} points (centroid_used={centroid_used})")

                    pred_3d_bbox = compute_bbox_dict(final_points)
                    if pred_3d_bbox is not None:
                        bbox_path = os.path.join(pcd_output_dir, 'pred_3d_bbox.json')
                        with open(bbox_path, 'w') as f:
                            json.dump(pred_3d_bbox, f, indent=2)
                        logger.info(f"[{query_idx}] Prediction 3D Box: cx={pred_3d_bbox['cx']:.4f}, cy={pred_3d_bbox['cy']:.4f}, cz={pred_3d_bbox['cz']:.4f}, dx={pred_3d_bbox['dx']:.4f}, dy={pred_3d_bbox['dy']:.4f}, dz={pred_3d_bbox['dz']:.4f}")
                else:
                    logger.warning(f"[{query_idx}] 3D Reconstruction failed: No valid point clouds")
                    pred_3d_bbox = None

            except Exception as e:
                logger.error(f"[{query_idx}] 3D Reconstruction error: {e}")
                import traceback
                logger.error(traceback.format_exc())
                pred_3d_bbox = None
        else:
            pred_3d_bbox = None

        result_data = {
            'query_idx': query_idx,
            'scene_id': scene_id,
            'target_class': target_class,
            'original_query': original_query,
            'reference_frame': reference_frame,
            'reference_success': reference_result.success,
            'reference_id': int(reference_result.identified_id),
            'reference_selection_score': reference_result.selection_score,
            'reference_selection_decision': reference_result.selection_decision,
            'reference_candidate_scores': reference_result.candidate_scores,
            'fallback_source': fallback_source,
            'num_expanded_frames': len(expanded_frames),
            'num_valid_frames': num_valid,
            'num_invalid_frames': num_invalid,
            'initial_3d_bbox': initial_3d_bbox,
            'centroid_complete': centroid_complete_stats,
            'pred_3d_bbox': pred_3d_bbox,
            'expanded_results': [
                {
                    'frame_path': r.frame_path,
                    'frame_id': int(r.frame_id),
                    'success': r.success,
                    'method': r.method,
                    'error': r.error,
                }
                for r in expanded_results
            ]
        }

        result_path = os.path.join(query_output_dir, 'result.json')
        result_data_str = json.dumps(result_data, indent=2, ensure_ascii=False)
        
        tmp_path = result_path + '.tmp'
        try:
            with open(tmp_path, 'w', encoding='utf-8') as f:
                f.write(result_data_str)
            os.replace(tmp_path, result_path)
            logger.info(f"[{query_idx}] result.json Write complete")
        except Exception as e:
            logger.error(f"[{query_idx}] result.json Write failed: {e}")
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
            raise

        self._cleanup_memory()

        return QuerySegmentationResult(
            query_idx=query_idx,
            scene_id=scene_id,
            target_class=target_class,
            original_query=original_query,
            reference_result=reference_result,
            expanded_results=expanded_results,
            success=reference_result.success,
            num_valid_frames=num_valid,
            num_invalid_frames=num_invalid,
            initial_3d_bbox=initial_3d_bbox,
            centroid_complete=centroid_complete_stats,
            pred_3d_bbox=pred_3d_bbox,
        )

    def _process_reference_frame(
        self,
        reference_frame: str,
        target_class: str,
        original_query: str,
        attributes: List[str],
        conditions: List[str],
        output_dir: str,
        visualize: bool,
        scene_id: str = None,
        query_idx: int = None,
        num_masks: int = None,
        use_pano_enhance: bool = True,
    ) -> ReferenceSegmentationResult:
        """Initialize the target reconstruction from the selected reference frame."""
        frame_id = os.path.splitext(os.path.basename(reference_frame))[0]

        if not os.path.exists(reference_frame):
            logger.warning(f"Missing reference frame: {reference_frame}")
            return ReferenceSegmentationResult(frame_path=reference_frame, success=False)

        try:
            image = np.array(Image.open(reference_frame).convert('RGB'))
        except Exception as e:
            logger.warning(f"Could not read reference frame: {e}")
            return ReferenceSegmentationResult(frame_path=reference_frame, success=False)

        if self.sam_segmenter is None:
            self.sam_segmenter = SAM3Segmenter()
            self.sam_segmenter.load_model()

        seg_result = self.sam_segmenter.segment_with_fallback(
            image, target_class,
            primary_threshold=0.5,
            fallback_threshold=0.01,
            top_n=3
        )

        if seg_result is None or len(seg_result.get('masks', [])) == 0:
            logger.warning(f"[{frame_id}] SAM3 Segmentation failed")
            return ReferenceSegmentationResult(
                frame_path=reference_frame,
                success=False,
                vlm_response="SAM3 segmentation failed",
            )

        masks = seg_result['masks']
        boxes = seg_result['boxes']
        scores = seg_result['scores']
        used_fallback = seg_result.get('used_fallback', False)

        if used_fallback:
            logger.info(f"[{frame_id}] SAM3 Segmentation: {len(masks)} instances (recall mode)")
        else:
            logger.info(f"[{frame_id}] SAM3 Segmentation: {len(masks)} instances")

        if visualize:
            annotated_img = draw_segmentation_masks_with_id(image, masks, boxes)
            mask_annotated_path = os.path.join(output_dir, f'ref_image_with_mask_id_{frame_id}.png')
            Image.fromarray(annotated_img).save(mask_annotated_path)

        box_annotated_path = os.path.join(output_dir, f'ref_image_with_box_id_{frame_id}.png')
        if not os.path.exists(box_annotated_path):
            box_annotated_img = draw_boxes_with_id(image, boxes)
            Image.fromarray(box_annotated_img).save(box_annotated_path)

        annotated_path = os.path.join(output_dir, f'ref_image_with_hollow_mask_id_{frame_id}.png')
        if not os.path.exists(annotated_path):
            hollow_annotated_img = draw_hollow_masks_with_id(image, masks, boxes)
            Image.fromarray(hollow_annotated_img).save(annotated_path)

        # =========================================================================
        # =========================================================================
        use_pano_enhance_local = False
        pano_mask_path = None

        if num_masks is not None:
            current_num_masks = num_masks
        else:
            current_num_masks = len(masks)

        if current_num_masks > 1 and use_pano_enhance and _PANORAMA_UTILS_AVAILABLE and scene_id:
            device = 'cuda' if not self.use_api else 'cpu'
            parsed_query = {
                "target_class": target_class,
                "attributes": attributes or [],
                "conditions": conditions or []
            }
            pano_mask_path, use_pano_enhance_local = _get_panorama_mask_for_vlm(
                scene_id=scene_id,
                rgb_path=reference_frame,
                query_idx=query_idx,
                output_dir=output_dir,
                device=device,
                use_pano_enhance=use_pano_enhance,
                use_api=self.use_api,
                query=original_query,
                parsed_query=parsed_query
            )
            if use_pano_enhance_local:
                logger.info(f"[{frame_id}] Using panorama augmentation (3 image input), masks={current_num_masks}")
            else:
                logger.info(f"[{frame_id}] Panorama unavailable, using single image, masks={current_num_masks}")
        else:
            if current_num_masks <= 1:
                logger.info(f"[{frame_id}] Single instance, skipping panorama augmentation, masks={current_num_masks}")
            else:
                logger.info(f"[{frame_id}] Panorama disabled or unavailable, using single image, masks={current_num_masks}")

        retry_instruction = None
        target_id = -1
        vlm_response = ""
        selection_data = {}
        allow_unstructured_result = False
        max_structured_attempts = STRUCTURED_VLM_MAX_ATTEMPTS if current_num_masks > 1 else 1
        for structured_attempt in range(max_structured_attempts):
            target_id, vlm_response = vlm_identify_target(
                annotated_image_path=annotated_path,
                original_query=original_query,
                target_class=target_class,
                attributes=attributes,
                conditions=conditions,
                use_api=self.use_api,
                rgb_image_path=reference_frame if use_pano_enhance_local else None,
                pano_mask_image_path=pano_mask_path if use_pano_enhance_local else None,
                retry_instruction=retry_instruction,
                num_masks=current_num_masks,
            )

            selection_data = _parse_vlm_target_selection_response(vlm_response, num_masks=current_num_masks)
            target_id = int(selection_data.get("target_id", target_id))
            if not _needs_structured_retry(current_num_masks, selection_data):
                break

            if structured_attempt < max_structured_attempts - 1:
                logger.warning(
                    f"[{frame_id}] VLM Output lacks complete candidates, retrying structured scoring "
                    f"{structured_attempt + 2}/{max_structured_attempts}"
                )
                retry_instruction = _build_structured_retry_instruction(current_num_masks)
            else:
                selection_data = _parse_vlm_target_selection_response(
                    vlm_response,
                    num_masks=current_num_masks,
                    salvage_truncated=True,
                )
                if _needs_structured_retry(current_num_masks, selection_data):
                    selection_data = _accept_partial_selection_after_retry(selection_data)
                target_id = int(selection_data.get("target_id", -1))
                allow_unstructured_result = False
                logger.warning(
                    f"[{frame_id}] VLM Structured scores still incomplete, attempt {max_structured_attempts}  "
                    f"Trying to retain parsed candidates: ID={target_id}, "
                    f"score={float(selection_data.get('selection_score', 0.0)):.3f}, "
                    f"decision={selection_data.get('decision', '')}"
                )

        selection_score = float(selection_data.get("selection_score", 0.0))
        selection_decision = str(selection_data.get("decision", ""))
        candidate_scores = selection_data.get("candidates", [])
        logger.info(f"[{frame_id}] VLM identification: ID={target_id}")
        logger.info(f"[{frame_id}] VLM Structured scores: score={selection_score:.3f}, decision={selection_decision}")

        id_only_attempted = False
        id_only_reason = ""
        id_only_response = ""

        if target_id >= 0 and not selection_decision.startswith("id_only_fallback_") and not passes_reference_vlm_score_gate(target_id, selection_score):
            logger.warning(
                f"[{frame_id}] VLM Top candidate score below {VLM_ACCEPT_SCORE_THRESHOLD:.1f}, "
                f"match unreliable: ID={target_id}, score={selection_score:.3f}"
            )
            target_id = -1
            selection_decision = "low_score_no_match"
        elif target_id >= 0 and allow_unstructured_result:
            selection_decision = "unstructured_retry_exhausted"

        vlm_result_data = {
            'frame_id': frame_id,
            'target_id': target_id,
            'selection_score': selection_score,
            'selection_decision': selection_decision,
            'candidate_scores': candidate_scores,
            'vlm_response': vlm_response,
            'id_only_fallback_attempted': id_only_attempted,
            'id_only_fallback_reason': id_only_reason,
            'id_only_fallback_response': id_only_response,
            'num_masks': len(masks),
            'scores': scores,
        }
        frame_vlm_result_path = os.path.join(output_dir, f'ref_vlm_result_{frame_id}.json')
        with open(frame_vlm_result_path, 'w', encoding='utf-8') as f:
            json.dump(vlm_result_data, f, indent=2, ensure_ascii=False)

        vlm_result_path = os.path.join(output_dir, 'ref_vlm_result.json')
        with open(vlm_result_path, 'w', encoding='utf-8') as f:
            json.dump(vlm_result_data, f, indent=2, ensure_ascii=False)

        if target_id < 0 or target_id >= len(masks):
            logger.warning(f"[{frame_id}] VLM identification failed or ID invalid")
            return ReferenceSegmentationResult(
                frame_path=reference_frame,
                identified_id=target_id,
                vlm_response=vlm_response,
                success=False,
                used_fallback=used_fallback,
                selection_score=selection_score,
                selection_decision=selection_decision,
                candidate_scores=candidate_scores,
                masks=masks,
                boxes=boxes,
                scores=scores,
            )

        target_mask = masks[target_id]
        target_box = boxes[target_id].tolist() if hasattr(boxes[target_id], 'tolist') else list(boxes[target_id])

        if visualize:
            mask_img = draw_single_mask_overlay(image, target_mask)
            mask_path = os.path.join(output_dir, f'ref_target_mask_{frame_id}.png')
            Image.fromarray(mask_img).save(mask_path)

        return ReferenceSegmentationResult(
            frame_path=reference_frame,
            target_mask=target_mask,
            target_box=target_box,
            identified_id=target_id,
            vlm_response=vlm_response,
            success=True,
            used_fallback=used_fallback,
            selection_score=selection_score,
            selection_decision=selection_decision,
            candidate_scores=candidate_scores,
            masks=masks,
            boxes=boxes,
            scores=scores,
        )

    def _process_expanded_frame_with_pointcloud(
        self,
        frame_path: str,
        exp_frame_path: str,
        target_class: str,
        reference_mask: np.ndarray,
        ref_frame_path: str,
        scene_dir: str,
        scene_info: Optional[Dict],
        align_matrix: np.ndarray,
        output_dir: str,
        visualize: bool,
        reference_used_fallback: bool = False,
    ) -> ExpandedFrameResult:
        """Use the reconstructed points to guide segmentation in another frame."""
        frame_id = os.path.splitext(os.path.basename(frame_path))[0]

        if not os.path.exists(frame_path):
            logger.warning(f"Additional frame missing: {frame_path}")
            return ExpandedFrameResult(
                frame_path=frame_path,
                frame_id=frame_id,
                success=False,
                method="failed",
                error="Frame not found",
            )

        try:
            image = np.array(Image.open(frame_path).convert('RGB'))
        except Exception as e:
            logger.warning(f"Could not read additional frame: {e}")
            return ExpandedFrameResult(
                frame_path=frame_path,
                frame_id=frame_id,
                success=False,
                method="failed",
                error=str(e),
            )

        rgb_h, rgb_w = image.shape[:2]

        try:
            exp_depth_path = exp_frame_path + '.png'
            exp_depth = cv2.imread(exp_depth_path, cv2.IMREAD_UNCHANGED) / 1000.0
            exp_depth = cv2.resize(exp_depth, (rgb_w, rgb_h), interpolation=cv2.INTER_NEAREST)
        except Exception as e:
            logger.warning(f"[{frame_id}] Depth map load failed: {e}")
            exp_depth = None

        # =========================================================================
        # =========================================================================
        proj_mask = None
        depth_hint = None
        proj_pointcloud = None

        if exp_depth is not None:
            try:
                proj_mask, depth_hint, proj_pointcloud = compute_pointcloud_projection_mask(
                    ref_frame_path=ref_frame_path,
                    ref_mask=reference_mask,
                    exp_frame_path=exp_frame_path,
                    exp_depth=exp_depth,
                    scene_dir=scene_dir,
                    scene_info=scene_info,
                    align_matrix=align_matrix,
                )

                proj_mask_valid = np.sum(proj_mask > 0)
                proj_pointcloud_valid = len(proj_pointcloud) if proj_pointcloud is not None else 0
                logger.debug(f"[{frame_id}] Point cloud projection: {proj_mask_valid} valid pixels, {proj_pointcloud_valid}   3D points")
                logger.debug(f"[{frame_id}] Projection complete, Starting proj_mask and image...")

                if visualize:
                    proj_mask_vis = (proj_mask > 0).astype(np.uint8) * 255
                    proj_mask_path = os.path.join(output_dir, f'frame_{frame_id}_pc_projection.png')
                    Image.fromarray(proj_mask_vis).save(proj_mask_path)
                logger.debug(f"[{frame_id}] Visualization saved")

            except Exception as e:
                logger.warning(f"[{frame_id}] Point cloud mapping failed: {e}")
                proj_mask = None
                depth_hint = None
                proj_pointcloud = None

        logger.debug(f"[{frame_id}] Preparing for SAM3 segmentation stage...")

        # =========================================================================
        # =========================================================================
        proj_mask_valid_pixels = np.sum(proj_mask > 0) if proj_mask is not None else 0
        
        if proj_mask_valid_pixels == 0:
            logger.warning(f"[{frame_id}] Empty projection, target not visible in additional frame, skipping frame")
            
            if visualize:
                empty_proj = np.zeros((rgb_h, rgb_w), dtype=np.uint8)
                proj_mask_path = os.path.join(output_dir, f'frame_{frame_id}_pc_projection.png')
                Image.fromarray(empty_proj).save(proj_mask_path)
            
            return ExpandedFrameResult(
                frame_path=frame_path,
                frame_id=frame_id,
                success=False,
                method="projection_empty",
                error="Point cloud projection has no visible points - target not visible in this frame",
            )

        # =========================================================================
        # =========================================================================
        logger.debug(f"[{frame_id}] Starting SAM3 Segmentation...")
        if self.sam_segmenter is None:
            self.sam_segmenter = SAM3Segmenter()
            self.sam_segmenter.load_model()

        logger.debug(f"[{frame_id}] Calling SAM3 segment_with_text_and_mask...")
        seg_result = self.sam_segmenter.segment_with_text_and_mask(
            image=image,
            target_class=target_class,
            reference_mask=proj_mask,
            threshold=0.5,
        )
        logger.debug(f"[{frame_id}] SAM3 Segmentation complete, results: {seg_result is not None}, masks count: {len(seg_result.get('masks', [])) if seg_result else 0}")
        method_used = "text_mask_pointcloud"

        used_expanded_fallback = False
        if seg_result is None or len(seg_result.get('masks', [])) == 0:
            if reference_used_fallback and proj_mask_valid_pixels > 0:
                logger.info(f"[{frame_id}] Retrying additional frame for recall: reference frame recall + 0.5 no results at threshold + valid projection")
                used_expanded_fallback = True
            else:
                logger.debug(f"[{frame_id}] Recall retry conditions not met: ref_fallback={reference_used_fallback}, proj_valid={proj_mask_valid_pixels}")
                
                seg_result = self.sam_segmenter.segment_with_text_and_mask(
                    image=image,
                    target_class=target_class,
                    reference_mask=proj_mask,
                    threshold=0.01,
                )
                
                if seg_result is not None and len(seg_result.get('masks', [])) > 0:
                    logger.info(f"[{frame_id}] Additional frame recall succeeded: {len(seg_result['masks'])} candidates")
                    method_used = "text_mask_pointcloud_fallback"
                else:
                    logger.debug(f"[{frame_id}] Additional frame recall failed")

        if seg_result is None or len(seg_result.get('masks', [])) == 0:
            return ExpandedFrameResult(
                frame_path=frame_path,
                frame_id=frame_id,
                success=False,
                method="sam_failed",
                error="SAM3 returned no masks" + (" (fallback)" if used_expanded_fallback else ""),
            )

        # =========================================================================
        # =========================================================================
        masks = seg_result['masks']

        try:
            exp_intrinsic = load_intrinsic(scene_dir)
            exp_extrinsic = load_camera_params(exp_frame_path)
        except Exception as e:
            logger.warning(f"[{frame_id}] Could not load camera parameters for additional frame: {e}")
            exp_intrinsic = None
            exp_extrinsic = None

        exp_depth_aligned = self._get_aligned_depth(exp_frame_path, scene_info, rgb_w, rgb_h)
        if exp_depth_aligned is None:
            logger.warning(f"[{frame_id}] Aligned depth unavailable, Skipping 3D Box IoU filtering")

        best_idx = 0
        best_3d_iou = 0.0

        proj_box_min = None
        proj_box_max = None
        if proj_pointcloud is not None and len(proj_pointcloud) > 0:
            aligned_proj_pc = proj_pointcloud
            if align_matrix is not None:
                aligned_proj_pc = align_axis_transform(proj_pointcloud, align_matrix)
            proj_box_min, proj_box_max = compute_aabb(aligned_proj_pc)
            logger.debug(f"[{frame_id}] Projected reference points 3D bounding box(after axis alignment): min={proj_box_min}, max={proj_box_max}")

        batch_seg_pointclouds = []
        if (proj_box_min is not None and proj_box_max is not None and
            exp_intrinsic is not None and exp_extrinsic is not None and
            exp_depth_aligned is not None):

            for idx, seg_mask in enumerate(masks):
                seg_binary = (seg_mask > 0.5).astype(np.uint8)
                if np.sum(seg_binary) > 0:
                    try:
                        seg_pointcloud, _ = backproject_mask_to_pointcloud_3d(
                            mask=seg_binary,
                            depth=exp_depth_aligned,
                            intrinsic=exp_intrinsic,
                            extrinsic=exp_extrinsic,
                        )
                        batch_seg_pointclouds.append((idx, seg_pointcloud))
                    except Exception as e:
                        logger.warning(f"[{frame_id}] SAM3 Segmentation#{idx} Back-projection failed: {e}")
                        batch_seg_pointclouds.append((idx, np.array([]).reshape(0, 3)))
                else:
                    batch_seg_pointclouds.append((idx, np.array([]).reshape(0, 3)))

        for idx, seg_pointcloud in batch_seg_pointclouds:
            iou_3d = 0.0
            seg_box_min, seg_box_max = None, None

            if len(seg_pointcloud) > 0:
                aligned_seg_pc = seg_pointcloud
                if align_matrix is not None:
                    aligned_seg_pc = align_axis_transform(seg_pointcloud, align_matrix)

                seg_box_min, seg_box_max = compute_aabb(aligned_seg_pc)

                iou_3d = compute_3d_box_iou(
                    proj_box_min, proj_box_max, seg_box_min, seg_box_max
                )
                logger.debug(f"[{frame_id}] SAM3 Segmentation#{idx} 3D bounding box: min={seg_box_min}, max={seg_box_max}, IoU={iou_3d:.3f}")

            if iou_3d > best_3d_iou:
                best_3d_iou = iou_3d
                best_idx = idx

        logger.info(f"[{frame_id}] Selected segmentation #{best_idx} (3D IoU={best_3d_iou:.3f})")

        IOU_THRESHOLD_3D = 0.05
        if best_3d_iou < IOU_THRESHOLD_3D:
            logger.warning(f"[{frame_id}] Best 3D Box IoU={best_3d_iou:.3f} < {IOU_THRESHOLD_3D}, projection and segmentation disagree, skipping frame")

            if visualize:
                empty_proj = np.zeros((rgb_h, rgb_w), dtype=np.uint8)
                proj_mask_path = os.path.join(output_dir, f'frame_{frame_id}_pc_projection.png')
                Image.fromarray(empty_proj).save(proj_mask_path)

            return ExpandedFrameResult(
                frame_path=frame_path,
                frame_id=frame_id,
                success=False,
                method="3d_iou_too_low",
                error=f"Best 3D Box IoU {best_3d_iou:.3f} below threshold {IOU_THRESHOLD_3D}",
            )

        mask = masks[best_idx]

        if visualize:
            mask_img = draw_single_mask_overlay(image, mask)
            mask_path = os.path.join(output_dir, f'frame_{frame_id}_mask.png')
            overlay_path = os.path.join(output_dir, f'frame_{frame_id}_overlay.png')
            mask_vis = (mask > 0.5).astype(np.uint8) * 255
            Image.fromarray(mask_vis).save(mask_path)
            Image.fromarray(mask_img).save(overlay_path)

        return ExpandedFrameResult(
            frame_path=frame_path,
            frame_id=frame_id,
            mask=mask,
            success=True,
            method=f"text_mask_3d_box_iou_filter(best_idx={best_idx},3d_iou={best_3d_iou:.3f})",
            iou_3d=best_3d_iou,
        )


# ============================================================================
# ============================================================================

def save_batch_results(output_root: str, results: List, stats: Dict, vlm_results_path: str, query_start: int, total_processed: int, existing_results: List = None):
    merged_results_dict = {}
    
    if existing_results:
        for r in existing_results:
            key = r.get('query_idx')
            merged_results_dict[key] = r
    
    for r in results:
        new_result = {
            'query_idx': r.query_idx,
            'scene_id': r.scene_id,
            'target_class': r.target_class,
            'original_query': r.original_query,
            'success': r.success,
            'reference_success': r.reference_result.success if r.reference_result else False,
            'reference_id': int(r.reference_result.identified_id) if r.reference_result else None,
            'reference_selection_score': r.reference_result.selection_score if r.reference_result else 0.0,
            'reference_selection_decision': r.reference_result.selection_decision if r.reference_result else "",
            'reference_candidate_scores': r.reference_result.candidate_scores if r.reference_result else [],
            'num_expanded_frames': len(r.expanded_results),
            'num_valid_frames': r.num_valid_frames,
            'num_invalid_frames': r.num_invalid_frames,
            'initial_3d_bbox': r.initial_3d_bbox,
            'centroid_complete': r.centroid_complete,
            'pred_3d_bbox': r.pred_3d_bbox,
            'output_dir': os.path.join(output_root, f'query_{r.query_idx:04d}_{r.scene_id}'),
        }
        merged_results_dict[r.query_idx] = new_result
    
    merged_results = list(merged_results_dict.values())
    merged_results.sort(key=lambda x: x.get('query_idx', 0))
    
    summary = {
        'metadata': {
            'source': 'B3_step10_segmentation',
            'vlm_results_path': vlm_results_path,
            'query_range': f"0-{total_processed - 1}" if total_processed > 0 else f"{query_start}-{query_start}",
            'total_processed': total_processed,
            'statistics': stats,
        },
        'results': merged_results,
    }

    summary_path = os.path.join(output_root, 'batch_segmentation_results.json')
    summary_str = json.dumps(summary, indent=2, ensure_ascii=False)
    tmp_path = summary_path + '.tmp'
    try:
        with open(tmp_path, 'w', encoding='utf-8') as f:
            f.write(summary_str)
        os.replace(tmp_path, summary_path)
        logger.info(f"[Batch summary] saved to {summary_path}")
    except Exception as e:
        logger.error(f"[Batch summary] save failed: {e}")
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        raise
    
    return summary_path


def load_checkpoint(output_root: str) -> Tuple[Optional[Dict], int]:
    checkpoint_path = os.path.join(output_root, 'batch_segmentation_results.json')
    
    if not os.path.exists(checkpoint_path):
        return None, -1
    
    try:
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            checkpoint_data = json.load(f)
        
        results = checkpoint_data.get('results', [])
        if results:
            last_completed_query = results[-1].get('query_idx', -1)
            logger.info(f"[Resume] Found checkpoint, completed through query {last_completed_query}")
            return checkpoint_data, last_completed_query
        else:
            return None, -1
    except Exception as e:
        logger.warning(f"[Resume] Could not load checkpoint: {e}")
        return None, -1


def get_failed_queries(output_root: str) -> List[int]:
    checkpoint_path = os.path.join(output_root, 'batch_segmentation_results.json')
    
    if not os.path.exists(checkpoint_path):
        return []
    
    try:
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            checkpoint_data = json.load(f)
        
        failed_queries = []
        results = checkpoint_data.get('results', [])
        
        for r in results:
            query_idx = r.get('query_idx', -1)
            reference_success = r.get('reference_success', False)
            reference_id = r.get('reference_id', -1)
            
            # 1. reference_success == False
            if not reference_success or reference_id == -1 or reference_id is None:
                failed_queries.append(query_idx)
        
        if failed_queries:
            logger.info(f"[Retry failed queries] Found {len(failed_queries)} failed query: {failed_queries}")
        else:
            logger.info(f"[Retry failed queries] No failures for query")
        
        return failed_queries
    except Exception as e:
        logger.warning(f"[Retry failed queries] Could not load checkpoint: {e}")
        return []


def process_batch(
    vlm_results_path: str = VLM_RESULTS_PATH,
    output_root: str = B3_OUTPUT_ROOT,
    query_start: int = 0,
    query_end: int = None,
    use_api: bool = False,
    visualize: bool = True,
    resume: bool = True,
    use_pano_enhance: bool = True,
    retry_failed: bool = False,
) -> Tuple[List[QuerySegmentationResult], Dict]:
    if not os.path.exists(vlm_results_path):
        logger.error(f"VLM Verification results not found: {vlm_results_path}")
        return [], {}

    with open(vlm_results_path, 'r', encoding='utf-8') as f:
        vlm_data = json.load(f)

    batch_verification_count = 0
    if os.path.exists(BATCH_VERIFICATION_PATH):
        with open(BATCH_VERIFICATION_PATH, 'r', encoding='utf-8') as f:
            batch_data = json.load(f)
        batch_verification_count = len(batch_data.get('results', [])) if isinstance(batch_data, dict) else len(batch_data)
        logger.info(f"CLIP Selection input: {BATCH_VERIFICATION_PATH} ({batch_verification_count} queries)")
    else:
        logger.warning(f"CLIP Selection input missing, skipping consistency log: {BATCH_VERIFICATION_PATH}")

    results_list = vlm_data.get('results', [])

    total_results = len(results_list)
    if query_end is not None:
        results_list = results_list[query_start:query_end]
    else:
        results_list = results_list[query_start:]

    logger.info(f"Starting {len(results_list)} queries (query {query_start} - {query_start + len(results_list) - 1})")
    logger.info(f"Input file: {vlm_results_path}")
    logger.info(f"Output directory: {output_root}")

    # =========================================================================
    # =========================================================================
    checkpoint_data = None
    resume_from_query = query_start
    
    if resume:
        checkpoint_data, last_completed = load_checkpoint(output_root)
        if checkpoint_data is not None and last_completed >= query_start:
            results_list = [q for q in results_list 
                          if q.get('query_idx', 0) > last_completed]
            resume_from_query = last_completed + 1
            logger.info(f"[Resume] From query {resume_from_query} resuming, remaining {len(results_list)} queries")

    # =========================================================================
    # =========================================================================
    existing_results_for_merge = None
    
    if retry_failed:
        failed_queries = get_failed_queries(output_root)
        if failed_queries:
            logger.info(f"[Retry failed queries] Preparing to retry {len(failed_queries)} failed query...")
            
            if checkpoint_data is not None:
                existing_results_for_merge = checkpoint_data.get('results', [])
                logger.info(f"[Retry failed queries] Saved {len(existing_results_for_merge)} existing results for merging")
            
            all_check_results = checkpoint_data.get('results', []) if checkpoint_data else []
            failed_query_data = []
            
            for fq_idx in failed_queries:
                for qr in all_check_results:
                    if qr.get('query_idx') == fq_idx:
                        for vlm_result in vlm_data.get('results', []):
                            if vlm_result.get('query_idx') == fq_idx:
                                failed_query_data.append(vlm_result)
                                break
                        break
            
            if failed_query_data:
                logger.info(f"[Retry failed queries] Found {len(failed_query_data)} failed query details")
                results_list = failed_query_data + results_list
                logger.info(f"[Retry failed queries] Retry list: {[q.get('query_idx') for q in failed_query_data]}")

    if len(results_list) == 0:
        logger.info("No pending queries (all complete or out of range)")
        if checkpoint_data is not None:
            return [], checkpoint_data.get('metadata', {}).get('statistics', {})
        return [], {}

    processor = SegmentationProcessor(
        output_root=output_root,
        use_api=use_api,
        vlm_results_path=vlm_results_path,
        use_pano_enhance=use_pano_enhance,
    )

    all_results = []
    stats = {
        'total': len(results_list),
        'total_available': total_results,
        'success': 0,
        'failed': 0,
        'total_expanded_frames': 0,
        'valid_frames': 0,
        'invalid_frames': 0,
        'skipped': resume_from_query - query_start if resume else 0,
    }

    if checkpoint_data is not None and resume:
        existing_results = checkpoint_data.get('results', [])
        for r in existing_results:
            if r.get('query_idx', 0) >= query_start and r.get('query_idx', 0) < resume_from_query:
                result = QuerySegmentationResult(
                    query_idx=r['query_idx'],
                    scene_id=r['scene_id'],
                    target_class=r['target_class'],
                    original_query=r['original_query'],
                    success=r['success'],
                    num_valid_frames=r['num_valid_frames'],
                    num_invalid_frames=r['num_invalid_frames'],
                    pred_3d_bbox=r.get('pred_3d_bbox'),
                )
                all_results.append(result)
                
                if result.success:
                    stats['success'] += 1
                else:
                    stats['failed'] += 1
                stats['total_expanded_frames'] += r['num_expanded_frames']
                stats['valid_frames'] += r['num_valid_frames']
                stats['invalid_frames'] += r['num_invalid_frames']
        
        if len(all_results) > 0:
            logger.info(f"[Resume] Restored {len(all_results)} completed results")

    total_processed = resume_from_query - query_start + len(results_list) if not resume else query_start

    for idx, query_data in enumerate(tqdm(results_list, desc="Processing queries")):
        current_query_idx = query_data.get('query_idx', 0)
        
        logger.info(f"\n{'='*60}")
        logger.info(f"[{idx + 1}/{len(results_list)}] Processing query {current_query_idx}")
        logger.info(f"{'='*60}")
        
        try:
            result = processor.process_query(query_data, visualize=visualize)
        except Exception as e:
            logger.error(f"[{current_query_idx}] Processing failed: {e}")
            logger.error(traceback.format_exc())
            result = QuerySegmentationResult(
                query_idx=current_query_idx,
                scene_id=query_data.get('scene_id', ''),
                target_class=query_data.get('target_class', ''),
                original_query=query_data.get('original_query', ''),
                success=False,
            )
        
        all_results.append(result)

        if result.success:
            stats['success'] += 1
        else:
            stats['failed'] += 1

        stats['total_expanded_frames'] += len(result.expanded_results)
        stats['valid_frames'] += result.num_valid_frames
        stats['invalid_frames'] += result.num_invalid_frames

        # =========================================================================
        # =========================================================================
        total_processed = resume_from_query + idx + 1
        stats['total_processed'] = total_processed
        summary_path = save_batch_results(
            output_root, all_results, stats, vlm_results_path, query_start, total_processed,
            existing_results=existing_results_for_merge
        )
        
        if (idx + 1) % 10 == 0 or idx == len(results_list) - 1:
            logger.info(f"[progress] Saved {len(all_results)}/{len(results_list)} results to {summary_path}")

    summary_path = save_batch_results(
        output_root, all_results, stats, vlm_results_path, query_start, total_processed,
        existing_results=existing_results_for_merge
    )

    logger.info(f"\n{'='*60}")
    logger.info(f"Batch complete！")
    logger.info(f"Success: {stats['success']}/{stats['total']} Query")
    logger.info(f"Valid additional frames: {stats['valid_frames']}/{stats['total_expanded_frames']}")
    if stats.get('skipped', 0) > 0:
        logger.info(f"Skipping (Resume): {stats['skipped']} queries")
    logger.info(f"Summary saved: {summary_path}")
    logger.info(f"{'='*60}")

    return all_results, stats


# ============================================================================
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='B3_step10_segmentation - Two-stage segmentation')
    parser.add_argument('--query_start', type=int, default=0, help='Start query_idx')
    parser.add_argument('--query_end', type=int, default=None, help='End query_idx')
    parser.add_argument('--vlm_results', type=str, default=VLM_RESULTS_PATH,
                        help='VLM Verification results path')
    parser.add_argument('--output_root', type=str, default=B3_OUTPUT_ROOT,
                        help='B3 Output root')
    parser.add_argument('--use_api', action='store_true', default=False,
                        help='Use the VLM API instead of the local model')
    parser.add_argument('--no_viz', action='store_true', default=False,
                        help='Disable visualization')
    parser.add_argument('--gpu', type=str, default=None, help='GPU device ID')
    parser.add_argument('--no_resume', action='store_true', default=False,
                        help='Disable resume, restart from scratch')
    parser.add_argument('--retry_failed', action='store_true', default=False,
                        help='Retry failed queries')
    parser.add_argument('--no_pano', action='store_true', default=False,
                        help='Disable panorama augmentation')
    parser.add_argument('--seed', type=int, default=3407,
                        help='Random seed for NumPy, PyTorch and point cloud processing')
    parser.add_argument('--non_deterministic', action='store_true', default=False,
                        help='Disable deterministic cuDNN operations for speed')

    args = parser.parse_args()

    if args.gpu:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    init_reproducibility(args.seed, cuda_deterministic=not args.non_deterministic)
    logger.info(
        f"[Reproducibility] seed={args.seed}, "
        f"cuda_deterministic={not args.non_deterministic}"
    )

    visualize = not args.no_viz

    resume = not args.no_resume

    process_batch(
        vlm_results_path=args.vlm_results,
        output_root=args.output_root,
        query_start=args.query_start,
        query_end=args.query_end,
        use_api=args.use_api,
        visualize=visualize,
        resume=resume,
        use_pano_enhance=not args.no_pano,
        retry_failed=args.retry_failed,
    )


if __name__ == '__main__':
    main()
