import os
from pathlib import Path
import struct
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from io import BytesIO

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCANNET_ROOT = Path(os.environ.get('SCANNET_DATA_DIR', PROJECT_ROOT / 'data' / 'ScanNet'))
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / 'data' / 'posed_images'

COMPRESSION_TYPE_COLOR = {-1: "unknown", 0: "raw", 1: "png", 2: "jpeg"}

COMPRESSION_TYPE_DEPTH = {
    -1: "unknown",
    0: "raw_ushort",
    1: "zlib_ushort",
    2: "occi_ushort",
}

class RGBDFrame:
    """Class for single ScanNet RGB-D image processing."""

    def load(self, file_handle):
        self.camera_to_world = np.asarray(
            struct.unpack("f" * 16, file_handle.read(16 * 4)), dtype=np.float32
        ).reshape(4, 4)
        self.timestamp_color = struct.unpack("Q", file_handle.read(8))[0]
        self.timestamp_depth = struct.unpack("Q", file_handle.read(8))[0]
        self.color_size_bytes = struct.unpack("Q", file_handle.read(8))[0]
        self.depth_size_bytes = struct.unpack("Q", file_handle.read(8))[0]
        self.color_data = b"".join(
            struct.unpack(
                "c" * self.color_size_bytes, file_handle.read(self.color_size_bytes)
            )
        )
        self.depth_data = b"".join(
            struct.unpack(
                "c" * self.depth_size_bytes, file_handle.read(self.depth_size_bytes)
            )
        )

    def decompress_depth(self, compression_type):
        assert compression_type == "zlib_ushort"
        return zlib.decompress(self.depth_data)

    def decompress_color(self, compression_type):
        assert compression_type == "jpeg"
        return Image.open(BytesIO(self.color_data)).convert('RGB')


class SensorData:
    """Class for single ScanNet scene processing.

    Single scene file contains multiple RGB-D images.
    """

    def __init__(self, filename, frame_skip):
        self.version = 4
        self.load(filename, frame_skip)

    def load(self, filename, frame_skip):
        with open(filename, "rb") as f:
            version = struct.unpack("I", f.read(4))[0]
            assert self.version == version
            strlen = struct.unpack("Q", f.read(8))[0]
            self.sensor_name = b"".join(struct.unpack("c" * strlen, f.read(strlen)))
            self.intrinsic_color = np.asarray(
                struct.unpack("f" * 16, f.read(16 * 4)), dtype=np.float32
            ).reshape(4, 4)
            self.extrinsic_color = np.asarray(
                struct.unpack("f" * 16, f.read(16 * 4)), dtype=np.float32
            ).reshape(4, 4)
            self.intrinsic_depth = np.asarray(
                struct.unpack("f" * 16, f.read(16 * 4)), dtype=np.float32
            ).reshape(4, 4)
            self.extrinsic_depth = np.asarray(
                struct.unpack("f" * 16, f.read(16 * 4)), dtype=np.float32
            ).reshape(4, 4)
            self.color_compression_type = COMPRESSION_TYPE_COLOR[
                struct.unpack("i", f.read(4))[0]
            ]
            self.depth_compression_type = COMPRESSION_TYPE_DEPTH[
                struct.unpack("i", f.read(4))[0]
            ]
            self.color_width = struct.unpack("I", f.read(4))[0]
            self.color_height = struct.unpack("I", f.read(4))[0]
            self.depth_width = struct.unpack("I", f.read(4))[0]
            self.depth_height = struct.unpack("I", f.read(4))[0]
            self.depth_shift = struct.unpack("f", f.read(4))[0]
            num_frames = struct.unpack("Q", f.read(8))[0]
            print(f"Number of total frames: {num_frames}")
            self.frames = []

            index = list(range(0, num_frames, frame_skip))
            for i in range(num_frames):
                frame = RGBDFrame()
                frame.load(f)  # should iterate to get the next frame
                if i in index:
                    self.frames.append(frame)

            assert len(index) == len(self.frames), "Number of frames mismatch."
            print(f"Exported {len(index)} frames. Frame skip is {frame_skip}.")

    def export_depth_images(self, output_path):
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        for f in range(len(self.frames)):
            depth_data = self.frames[f].decompress_depth(self.depth_compression_type)
            depth = np.frombuffer(depth_data, dtype=np.uint16).reshape(
                self.depth_height, self.depth_width
            )
            Image.fromarray(depth).save(
                os.path.join(output_path, self.index_to_str(f) + ".png")
            )

    def export_color_images(self, output_path):
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        for f in range(len(self.frames)):
            color = self.frames[f].decompress_color(self.color_compression_type)
            color.save(os.path.join(output_path, self.index_to_str(f) + ".jpg"))

    @staticmethod
    def index_to_str(index):
        return str(index).zfill(5)

    @staticmethod
    def save_mat_to_file(matrix, filename):
        with open(filename, "w") as f:
            for line in matrix:
                np.savetxt(f, line[np.newaxis], fmt="%f")

    def export_poses(self, output_path):
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        for f in range(len(self.frames)):
            self.save_mat_to_file(
                self.frames[f].camera_to_world,
                os.path.join(output_path, self.index_to_str(f) + ".txt"),
            )

    def export_intrinsics(self, output_path):
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        self.save_mat_to_file(
            self.intrinsic_color, os.path.join(output_path, "intrinsic.txt")
        )


def process_scene(path, frame_skip, idx, output_root):
    """Process single ScanNet scene.

    Extract RGB images, poses and camera intrinsics.
    """

    if not idx[-2:].isdigit():
        return

    print(f"Processing {idx}.")
    t1 = time.time()
    data = SensorData(os.path.join(path, idx, f"{idx}.sens"), frame_skip)
    output_path = os.path.join(output_root, idx)
    data.export_color_images(output_path)
    data.export_intrinsics(output_path)
    data.export_poses(output_path)
    data.export_depth_images(output_path)
    print(f"Finish processing {idx}. Using {time.time() - t1}s.")


def process_directory(path, frame_skip, nproc, output_root, scene_id=None):
    print(f"processing {path}")
    scan_ids = [scene_id] if scene_id else sorted(os.listdir(path))
    if nproc == 1:
        for scan_id in scan_ids:
            process_scene(path, frame_skip, scan_id, output_root)
    else:
        with ProcessPoolExecutor(max_workers=nproc) as executor:
            futures = [executor.submit(process_scene, path, frame_skip, scan_id, output_root)
                       for scan_id in scan_ids]
            for future in futures:
                future.result()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--frame_skip", type=int, default=20, help="export every nth frame"
    )
    parser.add_argument("--nproc", type=int, default=6)
    parser.add_argument('--scannet_root', type=Path, default=DEFAULT_SCANNET_ROOT,
                        help='Root passed as --out_dir to download-scannet.py')
    parser.add_argument('--output_root', type=Path, default=DEFAULT_OUTPUT_ROOT,
                        help='Destination for scene directories (default: project data/posed_images)')
    parser.add_argument('--scene_id', type=str, default=None,
                        help='Extract only one scene, useful for checking frame sampling')
    args = parser.parse_args()

    if args.frame_skip < 1:
        parser.error('--frame_skip must be positive')
    if args.scene_id and not args.scene_id.startswith('scene'):
        parser.error('--scene_id must be a ScanNet scene ID')
    found = False

    # process train and val scenes
    scans = args.scannet_root / 'scans'
    if scans.is_dir() and (not args.scene_id or (scans / args.scene_id / f'{args.scene_id}.sens').is_file()):
        found = True
        process_directory(
            str(scans), args.frame_skip, args.nproc,
            str(args.output_root), args.scene_id,
        )
    # process test scenes
    scans_test = args.scannet_root / 'scans_test'
    if scans_test.is_dir() and (not args.scene_id or (scans_test / args.scene_id / f'{args.scene_id}.sens').is_file()):
        found = True
        process_directory(
            str(scans_test), args.frame_skip, args.nproc,
            str(args.output_root), args.scene_id,
        )
    if not found:
        parser.error(f'No matching .sens scene found under {args.scannet_root}')
