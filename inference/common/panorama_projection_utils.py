"""Project RGB-D frames into the five rendered scene views and assemble annotated panoramas."""

import os
import sys
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typing import Dict, List, Optional, Tuple
import torch

# ============================================================================
# ============================================================================

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))

PRE_RENDERED_IMG_DIR = os.path.join(PROJECT_ROOT, 'preprocess', 'scripts', 'data', 'scannet_class_based')

DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'inference', 'outputs', 'panorama')

ALIGNED_MESHES_DIR = os.path.join(PROJECT_ROOT, 'preprocess', 'scripts', 'render_views_class_based', 'aligned_meshes')

# ============================================================================
# ============================================================================

RENDER_VIEWS_CLASS_DIR = os.path.join(PROJECT_ROOT, 'preprocess', 'scripts', 'render_views_class_based')
if RENDER_VIEWS_CLASS_DIR not in sys.path:
    sys.path.insert(0, RENDER_VIEWS_CLASS_DIR)

from mesh_renderer import (
    load_mesh_data,
    setup_multi_view_cameras,
)

# ============================================================================
# ============================================================================

try:
    from .B1_camera_utils import (
        depth_to_points,
        load_scene_info,
    )
    _B1_AVAILABLE = True
except ImportError as e:
    print(f"[Warning] B1_camera_utils not available: {e}")
    print("[Warning] Will use fallback depth processing (simple resize)")
    _B1_AVAILABLE = False

SCANNET_DATASET_ROOT = os.environ.get(
    'SCALE3DVG_SCANNET_ROOT', os.path.join(PROJECT_ROOT, 'data', 'ScanNet', 'scans')
)

# ============================================================================
# ============================================================================

VIEW_ORDER = ['top', 'left', 'right', 'up', 'down']
DEFAULT_IMAGE_SIZE = 1024
FRAME_BBOX_ID = 9999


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
            print("[AlignDepth] No valid depth samples")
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
            print("[AlignDepth] RGB-D No valid points after alignment")
            return np.zeros((color_h, color_w), dtype=np.float32)

        aligned_depth = np.zeros((color_h, color_w), dtype=np.float32)
        aligned_depth[v_valid, u_valid] = z_valid

    else:
        print("[AlignDepth] Fallback: Using T_d2c = I")
        K_d = scene_info['intrinsic_depth']
        fx_d, fy_d = K_d[0, 0], K_d[1, 1]
        cx_d, cy_d = K_d[0, 2], K_d[1, 2]

        pts_d, _ = depth_to_points(depth_float, fx_d, fy_d, cx_d, cy_d)
        pts_d_flat = pts_d.reshape(-1, 3)

        if len(pts_d_flat) == 0:
            print("[AlignDepth] No valid depth samples (fallback)")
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
            print("[AlignDepth] No valid points after fallback alignment")
            return np.zeros((color_h, color_w), dtype=np.float32)

        aligned_depth = np.zeros((color_h, color_w), dtype=np.float32)
        aligned_depth[v_valid, u_valid] = z_valid

    return aligned_depth


# ============================================================================
# ============================================================================

def draw_4point_viewpolygon_on_image(
    img: Image.Image,
    aligned_corners: np.ndarray,
    cameras,
    scale: float,
    scene_center: np.ndarray,
    image_size: int = 1024,
    color: Tuple[int, int, int] = (0, 255, 0),
    label: str = "frame"
) -> Tuple[Image.Image, Dict]:
    draw = ImageDraw.Draw(img)

    scaled_corners = (aligned_corners - scene_center) * scale
    pts = torch.tensor(scaled_corners, dtype=torch.float32, device=cameras.device).unsqueeze(0)

    screen = cameras.transform_points_screen(pts, image_size=(image_size, image_size))
    screen_np = screen[0].detach().cpu().numpy()
    xs, ys, zs = screen_np[:, 0], screen_np[:, 1], screen_np[:, 2]

    valid = np.isfinite(zs) & (zs > 0)
    if np.sum(valid) < 3:
        return img, None

    valid_xs = xs[valid]
    valid_ys = ys[valid]

    polygon_points = []
    for x, y in zip(valid_xs, valid_ys):
        px = max(0, min(x, image_size))
        py = max(0, min(y, image_size))
        polygon_points.append((px, py))

    if len(polygon_points) < 3:
        return img, None

    draw.polygon(polygon_points, outline=color, width=3)

    poly_center_x = sum(p[0] for p in polygon_points) / len(polygon_points)
    poly_center_y = sum(p[1] for p in polygon_points) / len(polygon_points)

    text = f"{label}"
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except:
        font = ImageFont.load_default()

    bbox = draw.textbbox((poly_center_x, poly_center_y), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    bg_x1 = poly_center_x - text_w // 2 - 3
    bg_y1 = poly_center_y - text_h // 2 - 2
    bg_x2 = bg_x1 + text_w + 6
    bg_y2 = bg_y1 + text_h + 4

    draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(255, 255, 255))
    draw.text((bg_x1 + 1, bg_y1 - 2), text, fill=color, font=font)

    xs_arr = np.array([p[0] for p in polygon_points])
    ys_arr = np.array([p[1] for p in polygon_points])
    x_min, x_max = xs_arr.min(), xs_arr.max()
    y_min, y_max = ys_arr.min(), ys_arr.max()

    projection_info = {
        'polygon': polygon_points,
        'center_2d': (poly_center_x, poly_center_y),
        'bbox': (float(x_min), float(y_min), float(x_max), float(y_max))
    }

    return img, projection_info


# ============================================================================
# ============================================================================

def project_full_frame_mask(
    img: Image.Image,
    aligned_points: np.ndarray,
    cameras,
    scale: float,
    scene_center: np.ndarray,
    image_size: int = 1024,
    mask_color: Tuple[int, int, int, int] = (0, 255, 0, 100),
    downsample: int = 4
) -> Image.Image:
    """Project the visible frame area into a rendered view."""
    if len(aligned_points) == 0:
        return img

    indices = np.arange(0, len(aligned_points), downsample)
    sampled_points = aligned_points[indices]

    scaled_points = (sampled_points - scene_center) * scale
    pts = torch.tensor(scaled_points, dtype=torch.float32, device=cameras.device).unsqueeze(0)

    screen = cameras.transform_points_screen(pts, image_size=(image_size, image_size))
    screen_np = screen[0].detach().cpu().numpy()

    valid = np.isfinite(screen_np[:, 2]) & (screen_np[:, 2] > 0)
    valid_xs = screen_np[valid, 0].astype(np.int32)
    valid_ys = screen_np[valid, 1].astype(np.int32)

    valid_mask = (valid_xs >= 0) & (valid_xs < image_size) & (valid_ys >= 0) & (valid_ys < image_size)
    valid_xs = valid_xs[valid_mask]
    valid_ys = valid_ys[valid_mask]

    if len(valid_xs) == 0:
        return img

    img_rgba = img.convert('RGBA')
    img_array = np.array(img_rgba)

    r, g, b = 0, 255, 0
    alpha = 70

    mask = np.zeros((image_size, image_size), dtype=np.uint8)
    for x, y in zip(valid_xs, valid_ys):
        mask[y, x] = 1

    ys, xs = np.where(mask > 0)

    if len(xs) > 0:
        alpha_ratio = alpha / 255.0

        img_array[ys, xs, 0] = (img_array[ys, xs, 0] * (1 - alpha_ratio) + r * alpha_ratio).astype(np.uint8)
        img_array[ys, xs, 1] = (img_array[ys, xs, 1] * (1 - alpha_ratio) + g * alpha_ratio).astype(np.uint8)
        img_array[ys, xs, 2] = (img_array[ys, xs, 2] * (1 - alpha_ratio) + b * alpha_ratio).astype(np.uint8)

    result = Image.fromarray(img_array, 'RGBA')
    return result


def create_mask_from_points_efficient(
    img_size: int,
    valid_xs: np.ndarray,
    valid_ys: np.ndarray,
    mask_color: Tuple[int, int, int, int] = (0, 255, 0, 100),
    radius: int = 3
) -> Image.Image:
    r, g, b, alpha = mask_color

    mask_rgb = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    mask_alpha = np.zeros((img_size, img_size), dtype=np.uint8)

    for x, y in zip(valid_xs, valid_ys):
        x1, y1 = max(0, x - radius), max(0, y - radius)
        x2, y2 = min(img_size, x + radius + 1), min(img_size, y + radius + 1)
        mask_rgb[y1:y2, x1:x2] = [r, g, b]
        mask_alpha[y1:y2, x1:x2] = alpha

    mask_rgba = np.dstack([mask_rgb, mask_alpha])
    return Image.fromarray(mask_rgba, 'RGBA')


def create_stitched_panoramic(views: Dict[str, Image.Image], image_size: int = 1024) -> Image.Image:
    num_views = len(VIEW_ORDER)
    has_rgba = any(v.mode == 'RGBA' for v in views.values())
    mode = 'RGBA' if has_rgba else 'RGB'
    bg_color = (255, 255, 255, 0) if has_rgba else (255, 255, 255)
    panoramic = Image.new(mode, (num_views * image_size, image_size), bg_color)

    for i, view_name in enumerate(VIEW_ORDER):
        if view_name in views:
            panoramic.paste(views[view_name], (i * image_size, 0))

    return panoramic


# ============================================================================
# ============================================================================

def draw_frame_ids_on_pano(
    pano_img: Image.Image,
    projected_points: List[Tuple[int, int]],
    frame_labels: List[str],
    image_size: int = 1024,
    num_views: int = 5,
    font_size: int = 28,
    id_color: Tuple[int, int, int] = (255, 50, 50)
) -> Image.Image:
    draw = ImageDraw.Draw(pano_img)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
    except:
        font = ImageFont.load_default()

    for i, (px, py) in enumerate(projected_points):
        label = frame_labels[i] if i < len(frame_labels) else str(i + 1)

        bbox = draw.textbbox((px, py), label, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        bg_x1 = px - text_w // 2 - 4
        bg_y1 = py - text_h // 2 - 3
        bg_x2 = bg_x1 + text_w + 8
        bg_y2 = bg_y1 + text_h + 6

        draw.rectangle([bg_x1, bg_y1, bg_x2, bg_y2], fill=(255, 255, 255), outline=(200, 200, 200), width=1)
        draw.text((px - text_w // 2, py - text_h // 2 - 2), label, fill=id_color, font=font)

    return pano_img


def project_multiple_frames_to_pano_with_ids(
    scene_id: str,
    frames_data: List[Dict],
    ply_dir: str = None,
    device: str = 'cuda',
    downsample: int = 4,
    best_view: str = 'top'
) -> Tuple[Optional[Image.Image], List[Tuple[int, int]], List[str]]:
    if not frames_data:
        return None, [], []

    projector = FrameProjectorUsingStep3(ply_dir, device)

    params = projector._get_scene_params(scene_id)
    center = params['center']
    scale = params['scale']
    cameras_dict = params['cameras_dict']

    if best_view not in cameras_dict:
        print(f"[MultiFrame] View {best_view} not available")
        return None, [], []

    pre_path = os.path.join(PRE_RENDERED_IMG_DIR, scene_id, f"_mesh_{best_view}.png")
    if not os.path.exists(pre_path):
        print(f"[MultiFrame] Pre-rendered view not found: {pre_path}")
        return None, [], []

    clean_img = Image.open(pre_path)
    cameras = cameras_dict[best_view]

    projected_points = []
    frame_labels = []

    for idx, frame_info in enumerate(frames_data):
        frame_id = frame_info.get('frame_id', f'{idx:05d}')
        rgb_path = frame_info.get('rgb_path', '')
        depth_path = frame_info.get('depth_path', '')

        if not rgb_path or not os.path.exists(rgb_path):
            continue

        aligned_pts = projector.backproject_full_frame_to_aligned_3d(
            scene_id=scene_id,
            rgb_path=rgb_path,
            depth_path=depth_path,
            downsample=downsample
        )

        if aligned_pts is None or len(aligned_pts) == 0:
            continue

        scaled_points = (aligned_pts - center) * scale
        pts = torch.tensor(scaled_points, dtype=torch.float32, device=cameras.device).unsqueeze(0)
        screen = cameras.transform_points_screen(pts, image_size=(DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))
        screen_np = screen[0].detach().cpu().numpy()

        valid = np.isfinite(screen_np[:, 2]) & (screen_np[:, 2] > 0)
        valid_xs = screen_np[valid, 0]
        valid_ys = screen_np[valid, 1]

        if len(valid_xs) > 0:
            cx = int(np.median(valid_xs))
            cy = int(np.median(valid_ys))
            cx = max(0, min(cx, DEFAULT_IMAGE_SIZE))
            cy = max(0, min(cy, DEFAULT_IMAGE_SIZE))
            projected_points.append((cx, cy))
            frame_labels.append(str(idx + 1))

    if not projected_points:
        return None, [], []

    result_img = draw_frame_ids_on_pano(
        clean_img,
        projected_points,
        frame_labels,
        image_size=DEFAULT_IMAGE_SIZE,
        id_color=(255, 50, 50)
    )

    return result_img, projected_points, frame_labels


# ============================================================================
# ============================================================================

class FrameProjectorUsingStep3:
    """Project camera observations into the coordinate system of the rendered mesh."""

    MAX_SCENE_INFO_CACHE_SIZE = 5
    MAX_ALIGNED_DEPTH_CACHE_SIZE = 10

    def __init__(self, ply_dir: str = None, device: str = 'cuda'):
        if ply_dir is None:
            ply_dir = ALIGNED_MESHES_DIR
        self.ply_dir = ply_dir
        self.device = device if torch.cuda.is_available() else 'cpu'

        self._mesh_cache = {}

        self._scene_info_cache = {}
        self._aligned_depth_cache = {}
        self._aligned_depth_cache_order = []

        print(f"\n{'='*60}")
        print(f"[FrameProjector] Initialized (step3 pipeline)")
        print(f"  PLY dir: {self.ply_dir}")
        print(f"  Device: {self.device}")
        print(f"  Scene info cache size: {self.MAX_SCENE_INFO_CACHE_SIZE}")
        print(f"  Aligned depth cache size: {self.MAX_ALIGNED_DEPTH_CACHE_SIZE}")
        print(f"{'='*60}")

    def _get_scene_params(self, scene_id: str) -> Dict:
        if scene_id in self._mesh_cache:
            return self._mesh_cache[scene_id]

        ply_path = os.path.join(self.ply_dir, f'{scene_id}.ply')
        vertices, colors, faces = load_mesh_data(ply_path)

        vertices_center = vertices.mean(axis=0)

        bounds = vertices.max(axis=0) - vertices.min(axis=0)
        max_bound = max(bounds)
        target_scale = 3.0
        scale = target_scale / max_bound if max_bound > 0.1 else 1.0

        cameras_dict = setup_multi_view_cameras(
            vertices,
            center=vertices_center,
            image_size=DEFAULT_IMAGE_SIZE,
            device=self.device
        )

        params = {
            'vertices': vertices,
            'center': vertices_center,
            'scale': scale,
            'cameras_dict': cameras_dict,
        }
        self._mesh_cache[scene_id] = params
        return params

    # =========================================================================
    # =========================================================================

    def _get_scene_info(self, scene_id: str, scannet_dataset_root: str = SCANNET_DATASET_ROOT) -> Optional[Dict]:
        cache_key = f"{scene_id}_{scannet_dataset_root}"

        if cache_key in self._scene_info_cache:
            return self._scene_info_cache[cache_key]

        if not _B1_AVAILABLE:
            return None

        try:
            info = load_scene_info(scene_id, scannet_dataset_root)
            if info is not None:
                if len(self._scene_info_cache) >= self.MAX_SCENE_INFO_CACHE_SIZE:
                    oldest_key = next(iter(self._scene_info_cache))
                    del self._scene_info_cache[oldest_key]
                self._scene_info_cache[cache_key] = info
                print(f"[SceneInfoCache] Cached scene info: {scene_id}")
            return info
        except Exception as e:
            print(f"[SceneInfoCache] Failed to load scene info: {e}")
            return None

    def _get_aligned_depth(
        self,
        depth_path: str,
        scene_info: Optional[Dict],
        color_w: int,
        color_h: int
    ) -> Optional[np.ndarray]:
        """Retrieve depth registered to the RGB image."""
        if depth_path in self._aligned_depth_cache:
            if depth_path in self._aligned_depth_cache_order:
                self._aligned_depth_cache_order.remove(depth_path)
            self._aligned_depth_cache_order.append(depth_path)
            return self._aligned_depth_cache[depth_path]

        try:
            import cv2
            depth_raw = np.array(Image.open(depth_path))
            if depth_raw is None:
                return None

            if depth_raw.dtype == np.uint16:
                depth_mm_to_m = depth_raw.astype(np.float32) / 1000.0
            else:
                depth_mm_to_m = depth_raw.astype(np.float32)

            if scene_info is not None and 'intrinsic_color' in scene_info:
                aligned_depth = align_depth_to_rgb(depth_raw, scene_info, color_w, color_h)

                hole_mask = (aligned_depth <= 0)

                if depth_mm_to_m.shape[0] != color_h or depth_mm_to_m.shape[1] != color_w:
                    resize_depth = cv2.resize(depth_mm_to_m, (color_w, color_h), interpolation=cv2.INTER_LINEAR)
                else:
                    resize_depth = depth_mm_to_m

                if np.any(hole_mask):
                    aligned_depth[hole_mask] = resize_depth[hole_mask]
            else:
                if depth_mm_to_m.shape[0] != color_h or depth_mm_to_m.shape[1] != color_w:
                    aligned_depth = cv2.resize(depth_mm_to_m, (color_w, color_h), interpolation=cv2.INTER_LINEAR)
                else:
                    aligned_depth = depth_mm_to_m

            if len(self._aligned_depth_cache) >= self.MAX_ALIGNED_DEPTH_CACHE_SIZE:
                oldest_key = self._aligned_depth_cache_order.pop(0)
                if oldest_key in self._aligned_depth_cache:
                    del self._aligned_depth_cache[oldest_key]

            self._aligned_depth_cache[depth_path] = aligned_depth
            self._aligned_depth_cache_order.append(depth_path)

            return aligned_depth

        except Exception as e:
            print(f"[AlignedDepthCache] Failed to align depth: {e}")
            return None

    def clear_caches(self):
        self._mesh_cache.clear()
        self._scene_info_cache.clear()
        self._aligned_depth_cache.clear()
        self._aligned_depth_cache_order.clear()
        print("[Cache] All caches cleared")

    # =========================================================================
    # =========================================================================

    def backproject_frame_corners_to_aligned_3d(
        self,
        scene_id: str,
        rgb_path: str,
        depth_path: str,
        margin_ratio: float = 0.1
    ) -> Optional[np.ndarray]:
        """Lift frame corners into the aligned scene using depth and camera calibration."""
        import cv2

        rgb_img = np.array(Image.open(rgb_path))
        if rgb_img is None:
            print(f"[backproject] Failed to load RGB: {rgb_path}")
            return None

        img_h, img_w = rgb_img.shape[:2]

        scene_info = self._get_scene_info(scene_id)

        if scene_info is not None and 'intrinsic_color' in scene_info:
            depth = self._get_aligned_depth(depth_path, scene_info, img_w, img_h)
            if depth is None:
                print(f"[backproject] Failed to get aligned depth: {depth_path}")
                return None
            print(f"[backproject] Using RGB-D alignment (cached): {scene_id}")
            rgb_intrinsics = scene_info['intrinsic_color']
        else:
            print(f"[backproject] Fallback: simple resize for {scene_id}")
            depth_raw = np.array(Image.open(depth_path))
            if depth_raw is None:
                print(f"[backproject] Failed to load depth: {depth_path}")
                return None
            if depth_raw.dtype == np.uint16:
                depth = depth_raw.astype(np.float32) / 1000.0
            else:
                depth = depth_raw.astype(np.float32)
            if depth.shape[0] != img_h or depth.shape[1] != img_w:
                depth = cv2.resize(depth, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
            scene_dir = os.path.join(PROJECT_ROOT, 'data', 'posed_images', scene_id)
            intrinsic_path = os.path.join(scene_dir, 'intrinsic.txt')
            if not os.path.exists(intrinsic_path):
                print(f"[backproject] Intrinsic not found: {intrinsic_path}")
                return None
            rgb_intrinsics = np.loadtxt(intrinsic_path)
            if rgb_intrinsics.shape[0] == 4:
                rgb_intrinsics = rgb_intrinsics[:3, :3]

        margin_x = img_w * margin_ratio
        margin_y = img_h * margin_ratio
        corner_points = [
            (margin_x, margin_y),
            (img_w - 1 - margin_x, margin_y),
            (img_w - 1 - margin_x, img_h - 1 - margin_y),
            (margin_x, img_h - 1 - margin_y),
        ]

        scene_dir = os.path.join(PROJECT_ROOT, 'data', 'posed_images', scene_id)
        frame_id = os.path.basename(rgb_path).replace('.jpg', '')
        pose_path = os.path.join(scene_dir, f'{frame_id}.txt')
        if not os.path.exists(pose_path):
            print(f"[backproject] Pose not found: {pose_path}")
            return None
        extrinsics = np.loadtxt(pose_path)

        T_cam_to_world = extrinsics
        R_cam_to_world = T_cam_to_world[:3, :3]
        t_cam_to_world = T_cam_to_world[:3, 3]

        axis_file = os.path.join(PROJECT_ROOT, 'data', 'scans_axis_alignment_matrices.json')
        with open(axis_file, 'r') as f:
            alignment_matrices = json.load(f)
        alignment_matrix = np.array(alignment_matrices[scene_id], dtype=np.float32).reshape(4, 4)

        aligned_corners = []
        fx = rgb_intrinsics[0, 0]
        fy = rgb_intrinsics[1, 1]
        cx = rgb_intrinsics[0, 2]
        cy = rgb_intrinsics[1, 2]

        def get_valid_depth(depth: np.ndarray, u: float, v: float, 
                            search_radius: int = 100) -> float:
            u_i, v_i = int(round(u)), int(round(v))
            
            for r in range(0, search_radius + 1):
                for dv in range(-r, r + 1):
                    for du in range(-r, r + 1):
                        ni, nj = v_i + dv, u_i + du
                        if 0 <= ni < depth.shape[0] and 0 <= nj < depth.shape[1]:
                            d = depth[ni, nj]
                            if d > 0.1 and d < 10:
                                return d
            return 3.0

        for i, (u, v) in enumerate(corner_points):
            d = get_valid_depth(depth, u, v)
            
            X_cam = (u - cx) * d / fx
            Y_cam = -(v - cy) * d / fy
            Z_cam = d

            world_pt = R_cam_to_world @ np.array([X_cam, Y_cam, Z_cam]) + t_cam_to_world

            world_hom = np.array([world_pt[0], world_pt[1], world_pt[2], 1.0])
            aligned_pt = alignment_matrix @ world_hom

            aligned_corners.append(aligned_pt[:3])

        return np.array(aligned_corners)

    # =========================================================================
    # =========================================================================

    def backproject_full_frame_to_aligned_3d(
        self,
        scene_id: str,
        rgb_path: str,
        depth_path: str,
        downsample: int = 4,
        min_depth: float = 0.3,
        max_depth: float = 8.0
    ) -> Optional[np.ndarray]:
        """Back-project the depth map into the aligned scene frame."""
        import cv2

        rgb_img = np.array(Image.open(rgb_path))
        if rgb_img is None:
            print(f"[backproject_full] Failed to load RGB: {rgb_path}")
            return None

        img_h, img_w = rgb_img.shape[:2]

        scene_info = self._get_scene_info(scene_id)

        if scene_info is not None and 'intrinsic_color' in scene_info:
            depth = self._get_aligned_depth(depth_path, scene_info, img_w, img_h)
            if depth is None:
                print(f"[backproject_full] Failed to get aligned depth: {depth_path}")
                return None
            print(f"[backproject_full] Using RGB-D alignment (cached): {scene_id}")
            rgb_intrinsics = scene_info['intrinsic_color']
        else:
            print(f"[backproject_full] Fallback: simple resize for {scene_id}")
            depth_raw = np.array(Image.open(depth_path))
            if depth_raw is None:
                print(f"[backproject_full] Failed to load depth: {depth_path}")
                return None
            if depth_raw.dtype == np.uint16:
                depth = depth_raw.astype(np.float32) / 1000.0
            else:
                depth = depth_raw.astype(np.float32)
            if depth.shape[0] != img_h or depth.shape[1] != img_w:
                depth = cv2.resize(depth, (img_w, img_h), interpolation=cv2.INTER_LINEAR)
            scene_dir = os.path.join(PROJECT_ROOT, 'data', 'posed_images', scene_id)
            intrinsic_path = os.path.join(scene_dir, 'intrinsic.txt')
            if not os.path.exists(intrinsic_path):
                print(f"[backproject_full] Intrinsic not found: {intrinsic_path}")
                return None
            rgb_intrinsics = np.loadtxt(intrinsic_path)
            if rgb_intrinsics.shape[0] == 4:
                rgb_intrinsics = rgb_intrinsics[:3, :3]

        scene_dir = os.path.join(PROJECT_ROOT, 'data', 'posed_images', scene_id)
        frame_id = os.path.basename(rgb_path).replace('.jpg', '')
        pose_path = os.path.join(scene_dir, f'{frame_id}.txt')
        if not os.path.exists(pose_path):
            print(f"[backproject_full] Pose not found: {pose_path}")
            return None
        extrinsics = np.loadtxt(pose_path)
        T_cam_to_world = extrinsics
        R_cam_to_world = T_cam_to_world[:3, :3]
        t_cam_to_world = T_cam_to_world[:3, 3]

        axis_file = os.path.join(PROJECT_ROOT, 'data', 'scans_axis_alignment_matrices.json')
        with open(axis_file, 'r') as f:
            alignment_matrices = json.load(f)
        alignment_matrix = np.array(alignment_matrices[scene_id], dtype=np.float32).reshape(4, 4)

        fx = rgb_intrinsics[0, 0]
        fy = rgb_intrinsics[1, 1]
        cx = rgb_intrinsics[0, 2]
        cy = rgb_intrinsics[1, 2]

        v_coords, u_coords = np.meshgrid(
            np.arange(0, img_h, downsample),
            np.arange(0, img_w, downsample),
            indexing='ij'
        )
        u_flat = u_coords.flatten()
        v_flat = v_coords.flatten()
        d_flat = depth[v_flat, u_flat].flatten()

        valid_mask = (d_flat > min_depth) & (d_flat < max_depth)
        u_valid = u_flat[valid_mask]
        v_valid = v_flat[valid_mask]
        d_valid = d_flat[valid_mask]

        if len(d_valid) == 0:
            print(f"[backproject_full] No valid pixels after depth filtering")
            return None

        print(f"[backproject_full] Processing {len(d_valid)} valid pixels (downsample={downsample})")

        X_cam = (u_valid - cx) * d_valid / fx
        Y_cam = -(v_valid - cy) * d_valid / fy
        Z_cam = d_valid

        camera_pts = np.stack([X_cam, Y_cam, Z_cam], axis=1)
        world_pts = (R_cam_to_world @ camera_pts.T).T + t_cam_to_world

        aligned_pts = np.zeros((len(world_pts), 3), dtype=np.float32)
        for i in range(len(world_pts)):
            world_hom = np.array([world_pts[i, 0], world_pts[i, 1], world_pts[i, 2], 1.0])
            aligned = alignment_matrix @ world_hom
            aligned_pts[i] = aligned[:3]

        print(f"[backproject_full] Backprojected to {len(aligned_pts)} aligned 3D points")
        return aligned_pts

    # =========================================================================
    # =========================================================================

    def compute_virtual_bbox_from_corners(
        self,
        aligned_corners: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        center_3d = aligned_corners.mean(axis=0)
        mins = aligned_corners.min(axis=0)
        maxs = aligned_corners.max(axis=0)
        size_3d = maxs - mins
        size_3d = np.maximum(size_3d, 0.1)

        return center_3d, size_3d

    # =========================================================================
    # =========================================================================

    def project_frame_to_5_views(
        self,
        scene_id: str,
        rgb_path: str,
        depth_path: str,
        output_dir: str = None,
        margin_ratio: float = 0.1,
        frame_label: str = "frame",
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> Dict:
        if output_dir is None:
            output_dir = os.path.join(DEFAULT_OUTPUT_DIR, scene_id)
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"[FrameProjector] Projecting frame to 5 views: {scene_id}")
        print(f"{'='*60}")

        print(f"\n[Step 1] Loading scene params (step3 pipeline)...")
        params = self._get_scene_params(scene_id)
        center = params['center']
        scale = params['scale']
        cameras_dict = params['cameras_dict']

        print(f"  Center: {center}")
        print(f"  Scale: {scale:.4f}")
        print(f"  Cameras: {list(cameras_dict.keys())}")

        print(f"\n[Step 2] Backprojecting frame corners to aligned 3D...")
        aligned_corners = self.backproject_frame_corners_to_aligned_3d(
            scene_id=scene_id,
            rgb_path=rgb_path,
            depth_path=depth_path,
            margin_ratio=margin_ratio
        )

        if aligned_corners is None:
            raise ValueError(f"Failed to backproject frame corners")

        print(f"  Aligned corners (4 x 3):")
        for i, pt in enumerate(aligned_corners):
            print(f"    P{i}: ({pt[0]:+.3f}, {pt[1]:+.3f}, {pt[2]:+.3f})")

        print(f"\n[Step 3] Loading pre-rendered clean views...")
        clean_views = {}
        for view_name in VIEW_ORDER:
            pre_path = os.path.join(PRE_RENDERED_IMG_DIR, scene_id, f"_mesh_{view_name}.png")
            if os.path.exists(pre_path):
                clean_views[view_name] = Image.open(pre_path)
                print(f"  Loaded {view_name}: {pre_path}")
            else:
                print(f"  Warning: {pre_path} not found")

        print(f"\n[Step 4] Drawing 4-point polygon (fixed)...")
        annotated_views = {}
        projection_info = {}

        for view_name in VIEW_ORDER:
            if view_name not in clean_views:
                continue
            if view_name not in cameras_dict:
                continue

            cameras = cameras_dict[view_name]
            clean_img = clean_views[view_name].copy()

            annotated_img, proj_info = draw_4point_viewpolygon_on_image(
                img=clean_img,
                aligned_corners=aligned_corners,
                cameras=cameras,
                scale=scale,
                scene_center=center,
                image_size=DEFAULT_IMAGE_SIZE,
                color=color,
                label=frame_label
            )

            annotated_views[view_name] = annotated_img
            projection_info[view_name] = proj_info

            if proj_info:
                bbox = proj_info['bbox']
                print(f"  {view_name}: bbox=[{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}]")

        print(f"\n[Step 5] Creating panoramic image...")
        panoramic = create_stitched_panoramic(annotated_views, DEFAULT_IMAGE_SIZE)

        print(f"\n[Step 6] Saving outputs...")
        for view_name, img in annotated_views.items():
            save_path = os.path.join(output_dir, f"annotated_{view_name}.png")
            img.save(save_path, quality=95)
            print(f"  Saved: {save_path}")

        panoramic_path = os.path.join(output_dir, "panoramic.png")
        panoramic.save(panoramic_path, quality=95)
        print(f"  Saved: {panoramic_path}")

        metadata = {
            'scene_id': scene_id,
            'rgb_path': rgb_path,
            'depth_path': depth_path,
            'margin_ratio': float(margin_ratio),
            'aligned_corners': [[float(x) for x in pt] for pt in aligned_corners.tolist()],
            'center': [float(x) for x in center.tolist()],
            'scale': float(scale),
            'projection_info': {k: v for k, v in projection_info.items() if v is not None},
        }
        for k, v in metadata['projection_info'].items():
            if v is not None:
                if 'polygon' in v:
                    metadata['projection_info'][k]['polygon'] = [[float(x), float(y)] for x, y in v['polygon']]
                if 'center_2d' in v:
                    metadata['projection_info'][k]['center_2d'] = [float(v['center_2d'][0]), float(v['center_2d'][1])]
                if 'bbox' in v:
                    metadata['projection_info'][k]['bbox'] = [float(x) for x in v['bbox']]
        metadata_path = os.path.join(output_dir, "metadata.json")
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {metadata_path}")

        print(f"\n{'='*60}")
        print(f"[Done] Generated {len(annotated_views)} annotated views + 1 panoramic")
        print(f"{'='*60}")

        return {
            'annotated_views': annotated_views,
            'clean_views': clean_views,
            'panoramic': panoramic,
            'aligned_corners': aligned_corners,
            'projection_info': projection_info,
        }

    # =========================================================================
    # =========================================================================

    def project_frame_mask_to_5_views(
        self,
        scene_id: str,
        rgb_path: str,
        depth_path: str,
        output_dir: str = None,
        downsample: int = 4,
        mask_color: Tuple[int, int, int, int] = (0, 255, 0, 40),
        frame_label: str = "frame"
    ) -> Dict:
        if output_dir is None:
            output_dir = os.path.join(DEFAULT_OUTPUT_DIR, scene_id)
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"[FrameProjector] Full-frame mask projection: {scene_id}")
        print(f"{'='*60}")

        print(f"\n[Step 1] Loading scene params...")
        params = self._get_scene_params(scene_id)
        center = params['center']
        scale = params['scale']
        cameras_dict = params['cameras_dict']

        print(f"  Center: {center}")
        print(f"  Scale: {scale:.4f}")

        print(f"\n[Step 2] Backprojecting full frame pixels...")
        aligned_pts = self.backproject_full_frame_to_aligned_3d(
            scene_id=scene_id,
            rgb_path=rgb_path,
            depth_path=depth_path,
            downsample=downsample
        )

        if aligned_pts is None:
            raise ValueError("Failed to backproject frame pixels")

        print(f"  Total aligned points: {len(aligned_pts)}")

        print(f"\n[Step 3] Loading pre-rendered clean views...")
        clean_views = {}
        for view_name in VIEW_ORDER:
            pre_path = os.path.join(PRE_RENDERED_IMG_DIR, scene_id, f"_mesh_{view_name}.png")
            if os.path.exists(pre_path):
                clean_views[view_name] = Image.open(pre_path)
                print(f"  Loaded {view_name}")
            else:
                print(f"  Warning: {pre_path} not found")

        print(f"\n[Step 4] Drawing full-pixel mask...")
        masked_views = {}

        for view_name in VIEW_ORDER:
            if view_name not in clean_views:
                continue
            if view_name not in cameras_dict:
                continue

            cameras = cameras_dict[view_name]
            clean_img = clean_views[view_name].copy()

            masked_img = project_full_frame_mask(
                img=clean_img,
                aligned_points=aligned_pts,
                cameras=cameras,
                scale=scale,
                scene_center=center,
                image_size=DEFAULT_IMAGE_SIZE,
                mask_color=mask_color,
                downsample=1
            )

            masked_views[view_name] = masked_img
            print(f"  {view_name}: mask applied")

        print(f"\n[Step 5] Creating panoramic image...")
        panoramic = create_stitched_panoramic(masked_views, DEFAULT_IMAGE_SIZE)

        print(f"\n[Step 6] Saving outputs...")
        for view_name, img in masked_views.items():
            save_path = os.path.join(output_dir, f"masked_{view_name}.png")
            img.save(save_path, quality=95)
            print(f"  Saved: {save_path}")

        panoramic_path = os.path.join(output_dir, "panoramic_masked.png")
        panoramic.save(panoramic_path, quality=95)
        print(f"  Saved: {panoramic_path}")

        metadata = {
            'scene_id': scene_id,
            'rgb_path': rgb_path,
            'depth_path': depth_path,
            'downsample': downsample,
            'mask_color': list(mask_color),
            'pixel_count': len(aligned_pts),
            'center': [float(x) for x in center.tolist()],
            'scale': float(scale),
        }
        metadata_path = os.path.join(output_dir, "metadata_mask.json")
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"  Saved: {metadata_path}")

        print(f"\n{'='*60}")
        print(f"[Done] Generated {len(masked_views)} masked views + 1 panoramic")
        print(f"{'='*60}")

        return {
            'masked_views': masked_views,
            'clean_views': clean_views,
            'panoramic': panoramic,
            'aligned_points': aligned_pts,
            'pixel_count': len(aligned_pts),
        }


# ============================================================================
# ============================================================================

def project_frame_to_views(
    scene_id: str,
    rgb_path: str,
    depth_path: str,
    ply_dir: str = None,
    output_dir: str = None,
    device: str = 'cuda',
    margin_ratio: float = 0.1,
    frame_label: str = "frame",
    color: Tuple[int, int, int] = (0, 255, 0)
) -> Dict:
    projector = FrameProjectorUsingStep3(ply_dir, device)

    return projector.project_frame_to_5_views(
        scene_id=scene_id,
        rgb_path=rgb_path,
        depth_path=depth_path,
        output_dir=output_dir,
        margin_ratio=margin_ratio,
        frame_label=frame_label,
        color=color,
    )


def project_frame_mask_to_views(
    scene_id: str,
    rgb_path: str,
    depth_path: str,
    ply_dir: str = None,
    output_dir: str = None,
    device: str = 'cuda',
    downsample: int = 4,
    mask_color: Tuple[int, int, int, int] = (0, 255, 0, 40),
    frame_label: str = "frame"
) -> Dict:
    projector = FrameProjectorUsingStep3(ply_dir, device)

    return projector.project_frame_mask_to_5_views(
        scene_id=scene_id,
        rgb_path=rgb_path,
        depth_path=depth_path,
        output_dir=output_dir,
        downsample=downsample,
        mask_color=mask_color,
        frame_label=frame_label,
    )


# ============================================================================
# ============================================================================

def get_frame_depth_path(rgb_path: str) -> str:
    depth_path = rgb_path.replace('.jpg', '.png')
    if not os.path.exists(depth_path):
        depth_path = depth_path.replace('/posed_images/', '/posed_images_depth/')
    return depth_path


def load_panoramic_views(scene_id: str) -> Dict[str, Image.Image]:
    views = {}
    for view_name in VIEW_ORDER:
        pre_path = os.path.join(PRE_RENDERED_IMG_DIR, scene_id, f"_mesh_{view_name}.png")
        if os.path.exists(pre_path):
            views[view_name] = Image.open(pre_path)
    return views


def project_single_frame_mask(
    scene_id: str,
    rgb_path: str,
    best_view: str,
    ply_dir: str = None,
    device: str = 'cuda',
    downsample: int = 4,
    mask_color: Tuple[int, int, int, int] = (0, 255, 0, 40)
) -> Tuple[Optional[Image.Image], Optional[str]]:
    if best_view not in VIEW_ORDER:
        return None, None

    pre_path = os.path.join(PRE_RENDERED_IMG_DIR, scene_id, f"_mesh_{best_view}.png")
    if not os.path.exists(pre_path):
        return None, None

    clean_img = Image.open(pre_path)

    depth_path = get_frame_depth_path(rgb_path)

    projector = FrameProjectorUsingStep3(ply_dir, device)
    result = projector.project_frame_mask_to_5_views(
        scene_id=scene_id,
        rgb_path=rgb_path,
        depth_path=depth_path,
        output_dir=None,
        downsample=downsample,
        mask_color=mask_color,
        frame_label="frame"
    )

    if best_view in result['masked_views']:
        masked_img = result['masked_views'][best_view]
        combined = clean_img.copy().convert('RGBA')
        combined.paste(masked_img, (0, 0), masked_img)
        return combined.convert('RGB'), pre_path

    return None, None


def project_multi_frames_ids(
    scene_id: str,
    frames_data: List[Dict],
    best_view: str,
    ply_dir: str = None,
    device: str = 'cuda',
    downsample: int = 4
) -> Optional[Image.Image]:
    if not frames_data or best_view not in VIEW_ORDER:
        return None

    projector = FrameProjectorUsingStep3(ply_dir, device)

    params = projector._get_scene_params(scene_id)
    center = params['center']
    scale = params['scale']
    cameras_dict = params['cameras_dict']

    if best_view not in cameras_dict:
        return None

    pre_path = os.path.join(PRE_RENDERED_IMG_DIR, scene_id, f"_mesh_{best_view}.png")
    if not os.path.exists(pre_path):
        return None

    clean_img = Image.open(pre_path)
    cameras = cameras_dict[best_view]

    projected_points = []
    frame_labels = []

    for idx, frame_info in enumerate(frames_data):
        frame_id = frame_info.get('frame_id', f'{idx:05d}')
        rgb_path = frame_info.get('rgb_path', '')
        depth_path = get_frame_depth_path(rgb_path)

        if not rgb_path or not os.path.exists(rgb_path):
            continue

        aligned_pts = projector.backproject_full_frame_to_aligned_3d(
            scene_id=scene_id,
            rgb_path=rgb_path,
            depth_path=depth_path,
            downsample=downsample
        )

        if aligned_pts is None or len(aligned_pts) == 0:
            continue

        scaled_points = (aligned_pts - center) * scale
        pts = torch.tensor(scaled_points, dtype=torch.float32, device=cameras.device).unsqueeze(0)
        screen = cameras.transform_points_screen(pts, image_size=(DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE))
        screen_np = screen[0].detach().cpu().numpy()

        valid = np.isfinite(screen_np[:, 2]) & (screen_np[:, 2] > 0)
        valid_xs = screen_np[valid, 0]
        valid_ys = screen_np[valid, 1]

        if len(valid_xs) > 0:
            cx = int(np.median(valid_xs))
            cy = int(np.median(valid_ys))
            cx = max(0, min(cx, DEFAULT_IMAGE_SIZE))
            cy = max(0, min(cy, DEFAULT_IMAGE_SIZE))
            projected_points.append((cx, cy))
            frame_labels.append(str(idx + 1))  # 1-based

    if not projected_points:
        return None

    result_img = draw_frame_ids_on_pano(
        clean_img,
        projected_points,
        frame_labels,
        image_size=DEFAULT_IMAGE_SIZE,
        id_color=(255, 50, 50)
    )

    return result_img


# ============================================================================
# ============================================================================

def debug_single_projection(
    scene_id: str = "scene0011_00",
    frame_id: str = "00000",
    device: str = 'cpu',
    margin_ratio: float = 0.03,
    output_dir: str = None
):
    posed_images_dir = os.path.join(PROJECT_ROOT, 'data', 'posed_images', scene_id)
    rgb_path = os.path.join(posed_images_dir, f"{frame_id}.jpg")
    depth_path = os.path.join(posed_images_dir, f"{frame_id}.png")

    print("=" * 70)
    print(f"[DEBUG] Frame Projection (4-point): {scene_id}/{frame_id}")
    print("=" * 70)

    result = project_frame_to_views(
        scene_id=scene_id,
        rgb_path=rgb_path,
        depth_path=depth_path,
        output_dir=output_dir,
        device=device,
        margin_ratio=margin_ratio,
        frame_label=f"frame_{frame_id}"
    )

    if os.path.exists(rgb_path):
        input_img = Image.open(rgb_path)
        input_save_path = os.path.join(output_dir, "input_frame.jpg")
        input_img.save(input_save_path, quality=95)
        print(f"  Saved input frame: {input_save_path}")

    print(f"\nResult keys: {list(result.keys())}")
    print(f"Annotated views: {list(result['annotated_views'].keys())}")
    print(f"Aligned corners shape: {result['aligned_corners'].shape}")
    print(f"Projection info: {result['projection_info']}")


def debug_mask_projection(
    scene_id: str = "scene0011_00",
    frame_id: str = "00000",
    device: str = 'cpu',
    downsample: int = 4,
    output_dir: str = None
):
    posed_images_dir = os.path.join(PROJECT_ROOT, 'data', 'posed_images', scene_id)
    rgb_path = os.path.join(posed_images_dir, f"{frame_id}.jpg")
    depth_path = os.path.join(posed_images_dir, f"{frame_id}.png")

    print("=" * 70)
    print(f"[DEBUG] Full-frame Mask Projection: {scene_id}/{frame_id}")
    print("=" * 70)

    result = project_frame_mask_to_views(
        scene_id=scene_id,
        rgb_path=rgb_path,
        depth_path=depth_path,
        output_dir=output_dir,
        device=device,
        downsample=downsample,
        mask_color=(0, 255, 0, 40),
        frame_label=f"frame_{frame_id}"
    )

    if os.path.exists(rgb_path):
        input_img = Image.open(rgb_path)
        input_save_path = os.path.join(output_dir, "input_frame.jpg")
        input_img.save(input_save_path, quality=95)
        print(f"  Saved input frame: {input_save_path}")

    print(f"\nResult keys: {list(result.keys())}")
    print(f"Masked views: {list(result['masked_views'].keys())}")
    print(f"Pixel count: {result['pixel_count']}")


# ============================================================================
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Panorama Projection Utils')
    parser.add_argument('--scene_id', type=str, default='scene0011_00')
    parser.add_argument('--frame_id', type=str, default='00000')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--margin', type=float, default=0.03, help='Margin ratio for corner extraction (default: 0.03 = 3%)')
    parser.add_argument('--output', type=str, default=None, help='Output directory name (default: scene_id)')
    parser.add_argument('--mode', type=str, default='corner', choices=['corner', 'mask', 'both'], help='Projection mode: corner (4-point), mask (full-pixel), both')
    parser.add_argument('--downsample', type=int, default=4, help='Downsample rate for mask mode (default: 4)')
    args = parser.parse_args()

    if args.output:
        output_dir = os.path.join(_SCRIPT_DIR, 'test_panorama_output', args.output)
    else:
        output_dir = os.path.join(_SCRIPT_DIR, 'test_panorama_output', args.scene_id)

    os.makedirs(output_dir, exist_ok=True)

    if args.mode in ['corner', 'both']:
        debug_single_projection(
            scene_id=args.scene_id,
            frame_id=args.frame_id,
            device=args.device,
            margin_ratio=args.margin,
            output_dir=output_dir
        )

    if args.mode in ['mask', 'both']:
        debug_mask_projection(
            scene_id=args.scene_id,
            frame_id=args.frame_id,
            device=args.device,
            downsample=args.downsample,
            output_dir=output_dir
        )
