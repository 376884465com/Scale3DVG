"""Load ScanNet camera parameters and transform points between image, world, and aligned scene coordinates."""

import os
import sys
import json
import re
import numpy as np
import cv2
from typing import Dict, Optional, Tuple

# ============================================================================
# ============================================================================
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))

DEFAULT_ALIGN_MATRICES_PATH = os.path.join(_PROJECT_ROOT, 'data', 'scans_axis_alignment_matrices.json')
DEFAULT_DEPTH_SCALE = 1000.0

DEFAULT_SCANNET_DATASET_ROOT = os.environ.get(
    'SCALE3DVG_SCANNET_ROOT', os.path.join(_PROJECT_ROOT, 'data', 'ScanNet', 'scans')
)

# ============================================================================
# ============================================================================

def load_scene_info(scene_id: str, scannet_dataset_root: str = None) -> Optional[Dict]:
    import re as _re

    if scannet_dataset_root is None:
        scannet_dataset_root = DEFAULT_SCANNET_DATASET_ROOT

    txt_path = os.path.join(scannet_dataset_root, scene_id, f"{scene_id}.txt")
    if not os.path.exists(txt_path):
        print(f"[load_scene_info] Scene file not found: {txt_path}")
        return None

    info = {}
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or '=' not in line:
                continue
            key, value = line.split(' = ', 1)
            value = value.strip()
            if _re.match(r'^-?[\d\.]+( -?[\d\.]+)*$', value):
                nums = [float(v) for v in value.split()]
                if len(nums) == 1:
                    info[key] = nums[0]
                elif len(nums) > 1:
                    info[key] = np.array(nums)
                else:
                    info[key] = value
            else:
                info[key] = value

    try:
        fx_d = float(info['fx_depth'])
        fy_d = float(info['fy_depth'])
        cx_d = float(info['mx_depth'])
        cy_d = float(info['my_depth'])
        K_d = np.array([
            [fx_d, 0,    cx_d],
            [0,    fy_d, cy_d],
            [0,    0,    1]
        ], dtype=np.float64)

        fx_c = float(info['fx_color'])
        fy_c = float(info['fy_color'])
        cx_c = float(info['mx_color'])
        cy_c = float(info['my_color'])
        K_c = np.array([
            [fx_c, 0,    cx_c],
            [0,    fy_c, cy_c],
            [0,    0,    1]
        ], dtype=np.float64)

        if 'colorToDepthExtrinsics' in info:
            T_c2d = info['colorToDepthExtrinsics'].reshape(4, 4)
            T_d2c = np.linalg.inv(T_c2d)
        else:
            T_d2c = np.eye(4)
            T_c2d = np.eye(4)

        if 'axisAlignment' in info:
            axisAlignment = info['axisAlignment'].reshape(4, 4)
        else:
            axisAlignment = np.eye(4)

        return {
            'intrinsic_depth': K_d,
            'intrinsic_color': K_c,
            'T_d2c': T_d2c,
            'T_c2d': T_c2d,
            'axisAlignment': axisAlignment,
            'color_width': int(info['colorWidth']),
            'color_height': int(info['colorHeight']),
            'depth_width': int(info['depthWidth']),
            'depth_height': int(info['depthHeight']),
        }
    except Exception as e:
        print(f"[load_scene_info] Parsing failed: {e}")
        return None


# ============================================================================
# ============================================================================

def load_info_file(info_path: str) -> Dict:
    info = {}
    with open(info_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, value = line.split(' = ', 1)
            if re.match(r'^-?[\d\.]+( -?[\d\.]+)*$', value):
                nums = [float(v) for v in value.split()]
                if len(nums) == 1:
                    info[key] = nums[0]
                elif len(nums) > 1:
                    info[key] = np.array(nums)
                else:
                    info[key] = value
            else:
                info[key] = value
    return info


def load_extrinsics(extrinsic_path: str) -> np.ndarray:
    T = np.loadtxt(extrinsic_path)
    if T.shape == (3, 4):
        T = np.vstack([T, [0, 0, 0, 1]])
    return T


# ============================================================================
# ============================================================================

def load_camera_params(frame_path: str) -> np.ndarray:
    pose_path = frame_path + '.txt'
    return np.loadtxt(pose_path)


def load_intrinsic(scene_dir: str) -> np.ndarray:
    intrinsic_path = os.path.join(scene_dir, 'intrinsic.txt')
    return np.loadtxt(intrinsic_path)


def load_depth_and_image(frame_path: str, depth_scale: float = DEFAULT_DEPTH_SCALE) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    img_path = frame_path + '.jpg'
    img = cv2.imread(img_path)
    if img is None:
        img_path = frame_path + '.png'
        img = cv2.imread(img_path)

    image_dim = (img.shape[1], img.shape[0])

    depth_path = frame_path + '.png'
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED) / depth_scale
    depth = cv2.resize(depth, image_dim, interpolation=cv2.INTER_NEAREST)

    return img, depth, image_dim


def load_alignment_matrix(scene_id: str, align_matrices_path: str = None) -> np.ndarray:
    if align_matrices_path is None:
        align_matrices_path = DEFAULT_ALIGN_MATRICES_PATH

    with open(align_matrices_path, 'r') as f:
        align_matrices = json.load(f)

    if scene_id not in align_matrices:
        raise ValueError(f"Scene {scene_id} not found in alignment matrices")

    align_list = align_matrices[scene_id]
    align_matrix = np.array(align_list).reshape(4, 4).astype(np.float32)
    return align_matrix


def get_camera_parameters(scene_dir: str, frame_id: str) -> Dict:
    frame_path = os.path.join(scene_dir, frame_id)

    intrinsic = load_intrinsic(scene_dir)

    camera_to_world = load_camera_params(frame_path)

    depth_intrinsic = None
    color_to_depth = None
    depth_to_color = None

    return {
        'intrinsic': intrinsic,
        'camera_to_world': camera_to_world,
        'depth_intrinsic': depth_intrinsic,
        'color_to_depth': color_to_depth,
        'depth_to_color': depth_to_color,
        'frame_path': frame_path,
        'frame_id': frame_id,
        'scene_dir': scene_dir,
    }


# ============================================================================
# ============================================================================

def depth_to_points(
    depth: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float
) -> Tuple[np.ndarray, np.ndarray]:
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))

    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    valid = z > 0
    x = x[valid]
    y = y[valid]
    z = z[valid]

    points = np.stack([x, y, z], axis=-1)
    return points, valid


def depth_to_points_batch(
    depth: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float
) -> np.ndarray:
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))

    z = depth
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    points = np.stack([x, y, z], axis=-1)
    points[depth <= 0] = [0, 0, 0]

    return points


# ============================================================================
# ============================================================================

def depth_to_world_points(
    depth: np.ndarray,
    extrinsic: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Back-project depth pixels and apply the camera-to-world transform."""
    camera_points, valid_mask = depth_to_points(depth, fx, fy, cx, cy)

    if len(camera_points) == 0:
        return np.array([]).reshape(0, 3), valid_mask

    camera_points_h = np.hstack([camera_points, np.ones((len(camera_points), 1))])
    world_points_h = (extrinsic @ camera_points_h.T).T
    world_points = world_points_h[:, :3]

    return world_points, valid_mask


def project_points_to_image(
    points: np.ndarray,
    intrinsic: np.ndarray,
    camera_to_world: np.ndarray = None
) -> Tuple[np.ndarray, np.ndarray]:
    if camera_to_world is not None:
        world_to_camera = np.linalg.inv(camera_to_world)
        points_h = np.hstack([points, np.ones((len(points), 1))])
        camera_points_h = (world_to_camera @ points_h.T).T
        camera_points = camera_points_h[:, :3]
    else:
        camera_points = points

    x, y, z = camera_points[:, 0], camera_points[:, 1], camera_points[:, 2]

    z = np.maximum(z, 1e-8)

    u = (x * intrinsic[0, 0] / z) + intrinsic[0, 2]
    v = (y * intrinsic[1, 1] / z) + intrinsic[1, 2]

    return np.stack([u, v], axis=1), z


# ============================================================================
# ============================================================================

def align_axis(points: np.ndarray, axis_alignment: np.ndarray) -> np.ndarray:
    """Transform world coordinates into the axis-aligned scene frame."""
    points_h = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
    points_aligned = (axis_alignment @ points_h.T).T[:, :3]
    return points_aligned


def inverse_align_axis(points: np.ndarray, axis_alignment: np.ndarray) -> np.ndarray:
    """Transform aligned coordinates back to the original world frame."""
    inv_axis_alignment = np.linalg.inv(axis_alignment)
    return align_axis(points, inv_axis_alignment)


# ============================================================================
# ============================================================================

class DepthToPointCloudProcessor:
    """Convert depth samples to 3D points using per-frame camera poses."""

    def __init__(
        self,
        scene_id: str,
        scene_dir: str,
        align_matrices_path: str = None,
        depth_scale: float = DEFAULT_DEPTH_SCALE,
        filter_background: bool = True,
        instance_names_dir: str = None
    ):
        self.scene_id = scene_id
        self.scene_dir = scene_dir
        self.depth_scale = depth_scale

        self.axis_alignment = load_alignment_matrix(scene_id, align_matrices_path)

        self.intrinsic = load_intrinsic(scene_dir)

        self._load_depth_intrinsics()

        self.filter_background = filter_background
        if filter_background and instance_names_dir:
            self._load_instance_names(instance_names_dir)
        else:
            self.background_instance_ids = set()

    def _load_depth_intrinsics(self):
        self.fx_depth = float(self.intrinsic[0, 0])
        self.fy_depth = float(self.intrinsic[1, 1])
        self.cx_depth = float(self.intrinsic[0, 2])
        self.cy_depth = float(self.intrinsic[1, 2])

        self.fx_color = self.fx_depth
        self.fy_color = self.fy_depth
        self.cx_color = self.cx_depth
        self.cy_color = self.cy_depth

        self.T_c2d = np.eye(4)
        self.T_d2c = np.eye(4)

    def _load_instance_names(self, instance_names_dir: str):
        BACKGROUND_CLASSES = {'wall', 'floor', 'ceiling'}

        instance_names_path = os.path.join(instance_names_dir, f'{self.scene_id}.json')
        if os.path.exists(instance_names_path):
            with open(instance_names_path, 'r') as f:
                instance_names = json.load(f)

            self.background_instance_ids = set()
            for inst_id, name in enumerate(instance_names):
                if name.lower() in BACKGROUND_CLASSES:
                    self.background_instance_ids.add(inst_id)
        else:
            self.background_instance_ids = set()

    def load_frame(
        self,
        frame_id: str
    ) -> Dict:
        frame_path = os.path.join(self.scene_dir, frame_id)

        camera_to_world = load_camera_params(frame_path)

        img, depth, image_dim = load_depth_and_image(frame_path, self.depth_scale)

        return {
            'frame_id': frame_id,
            'frame_path': frame_path,
            'camera_to_world': camera_to_world,
            'intrinsic': self.intrinsic,
            'depth': depth,
            'image': img,
            'image_dim': image_dim,
        }

    def project_depth_to_world(
        self,
        depth: np.ndarray,
        extrinsic: np.ndarray,
        mask: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        camera_points, valid_mask = depth_to_points(
            depth, self.fx_depth, self.fy_depth, self.cx_depth, self.cy_depth
        )

        if len(camera_points) == 0:
            return np.array([]).reshape(0, 3), None

        camera_points_h = np.hstack([camera_points, np.ones((len(camera_points), 1))])

        world_points_h = (extrinsic @ camera_points_h.T).T
        world_points = world_points_h[:, :3]

        if mask is not None:
            valid_mask_flat = valid_mask.flatten()
            mask_flat = mask.flatten()
            combined_mask = valid_mask_flat & mask_flat
            world_points = world_points[combined_mask]

        return world_points, None

    def get_world_point_at_pixel(
        self,
        depth: np.ndarray,
        extrinsic: np.ndarray,
        u: int,
        v: int
    ) -> Optional[np.ndarray]:
        z = depth[v, u]
        if z <= 0:
            return None

        x = (u - self.cx_depth) * z / self.fx_depth
        y = (v - self.cy_depth) * z / self.fy_depth
        camera_point = np.array([x, y, z])

        camera_point_h = np.append(camera_point, 1)
        world_point = extrinsic @ camera_point_h

        return world_point[:3]

    def project_world_point_to_image(
        self,
        world_point: np.ndarray,
        extrinsic: np.ndarray,
        use_color_intrinsic: bool = False
    ) -> Tuple[int, int, float]:
        world_point_h = np.append(world_point, 1)
        camera_point_h = np.linalg.inv(extrinsic) @ world_point_h
        x, y, z = camera_point_h[:3]

        if z <= 0:
            return -1, -1, -1

        fx = self.fx_color if use_color_intrinsic else self.fx_depth
        fy = self.fy_color if use_color_intrinsic else self.fy_depth
        cx = self.cx_color if use_color_intrinsic else self.cx_depth
        cy = self.cy_color if use_color_intrinsic else self.cy_depth

        u = int(round((x * fx / z) + cx))
        v = int(round((y * fy / z) + cy))

        return u, v, z

    def is_point_visible_in_frame(
        self,
        world_point: np.ndarray,
        depth: np.ndarray,
        extrinsic: np.ndarray,
        tolerance: float = 0.4
    ) -> bool:
        u, v, predicted_depth = self.project_world_point_to_image(world_point, extrinsic)

        if u < 0 or v < 0 or u >= depth.shape[1] or v >= depth.shape[0]:
            return False

        actual_depth = depth[v, u]
        if actual_depth <= 0:
            return False

        if predicted_depth > actual_depth - tolerance:
            return True
        return False


# ============================================================================
# ============================================================================

def create_processor(
    scene_id: str,
    scene_dir: str,
    **kwargs
) -> DepthToPointCloudProcessor:
    return DepthToPointCloudProcessor(scene_id, scene_dir, **kwargs)


# ============================================================================
# ============================================================================

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='B1_camera_utils Test')
    parser.add_argument('--scene_id', type=str, default='scene0606_00',
                        help='Scene ID')
    parser.add_argument('--frame_id', type=str, default='00080',
                        help='frames ID')
    args = parser.parse_args()

    posed_images_dir = os.path.join(_PROJECT_ROOT, 'data', 'posed_images')
    scene_dir = os.path.join(posed_images_dir, args.scene_id)

    if not os.path.exists(scene_dir):
        print(f"Scene directory not found: {scene_dir}")
        print("Check that data/posed_images contains the scene data")
        sys.exit(1)

    print(f"Test B1_camera_utils")
    print(f"Scene: {args.scene_id}")
    print(f"frames: {args.frame_id}")
    print("-" * 50)

    processor = DepthToPointCloudProcessor(
        scene_id=args.scene_id,
        scene_dir=scene_dir,
        filter_background=False
    )

    frame_data = processor.load_frame(args.frame_id)
    print(f"Extrinsic matrix shape: {frame_data['camera_to_world'].shape}")
    print(f"Intrinsics:\n{frame_data['intrinsic']}")
    print(f"Depth map shape: {frame_data['depth'].shape}")
    print(f"Depth range: [{frame_data['depth'].min():.3f}, {frame_data['depth'].max():.3f}]")

    world_points, _ = processor.project_depth_to_world(
        frame_data['depth'],
        frame_data['camera_to_world']
    )
    print(f"World point count: {len(world_points)}")
    if len(world_points) > 0:
        print(f"Point cloud bounds X: [{world_points[:, 0].min():.2f}, {world_points[:, 0].max():.2f}]")
        print(f"Point cloud bounds Y: [{world_points[:, 1].min():.2f}, {world_points[:, 1].max():.2f}]")
        print(f"Point cloud bounds Z: [{world_points[:, 2].min():.2f}, {world_points[:, 2].max():.2f}]")

    center_u = frame_data['depth'].shape[1] // 2
    center_v = frame_data['depth'].shape[0] // 2
    world_point = processor.get_world_point_at_pixel(
        frame_data['depth'],
        frame_data['camera_to_world'],
        center_u,
        center_v
    )
    if world_point is not None:
        print(f"Center pixel ({center_u}, {center_v}) world coordinates: {world_point}")

    print("-" * 50)
    print("Test complete!")
