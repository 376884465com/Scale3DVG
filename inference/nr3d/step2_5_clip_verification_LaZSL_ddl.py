"""Rank scene frames using CLIP image and text features."""

import os
import json
import logging
import argparse
import signal
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import ot  # type: ignore  # POT optimal transport library


# ============================================================================
# ============================================================================

def split_image_into_grid_patches(image: Image.Image, grid_size: int = 4) -> Tuple[List[Image.Image], List[Tuple[int, int, int, int]]]:
    orig_width, orig_height = image.size

    patch_dim = 336 // grid_size  # 84 pixels for 4x4

    if orig_width != 336 or orig_height != 336:
        image_resized = image.resize((336, 336), Image.LANCZOS)
    else:
        image_resized = image

    patches = []
    coords = []

    for i in range(grid_size):
        for j in range(grid_size):
            left = j * patch_dim
            top = i * patch_dim
            right = left + patch_dim
            bottom = top + patch_dim

            patch = image_resized.crop((left, top, right, bottom))
            patches.append(patch)
            coords.append((left, top, right, bottom))

    return patches, coords


def compute_local_alignment_score(
    patch_feats: torch.Tensor,
    attr_feats: torch.Tensor,
    reg: float = 0.05,
    max_iter: int = 100,
    device: str = None,
) -> float:
    """Measure how well image patches match the query."""
    if device is None:
        device = 'cuda' if patch_feats.is_cuda else 'cpu'
    patch_feats = patch_feats.to(device)
    attr_feats = attr_feats.to(device)

    num_patches = patch_feats.shape[0]
    num_attrs = attr_feats.shape[0]

    patch_feats = F.normalize(patch_feats, p=2, dim=1)
    attr_feats = F.normalize(attr_feats, p=2, dim=1)

    # sim[i,j] = cos(patch_i, attr_j) ∈ [-1, 1]
    sim_matrix = torch.mm(patch_feats, attr_feats.T)

    a = np.ones(num_patches) / num_patches
    b = np.ones(num_attrs) / num_attrs
    C = (1.0 - sim_matrix.cpu().numpy())

    T = ot.sinkhorn(a, b, C, reg=reg, max_iter=max_iter, method='sinkhorn')

    local_aligned_score = np.sum(T * sim_matrix.cpu().numpy())

    local_aligned_score = (local_aligned_score + 1.0) / 2.0
    local_aligned_score = float(np.clip(local_aligned_score, 0.0, 1.0))

    return local_aligned_score


# ============================================================================
# ============================================================================
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_EXPLORE_DIR = _SCRIPT_DIR
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_SCRIPT_DIR)))
_DATA_ROOT = os.path.join(_PROJECT_ROOT, 'data')
_POSED_IMAGES_ROOT = os.path.join(_DATA_ROOT, 'posed_images')
_OUTPUTS_DIR = os.path.join(_EXPLORE_DIR, 'outputs', 'batch_verification_clip_LaZSL_ddl')

PARSED_RESULTS_PATH = os.path.join(_DATA_ROOT, 'nr3d', 'nr3d_val.json')
OUTPUT_JSON_PATH = os.path.join(_EXPLORE_DIR, 'outputs', 'batch_verification_clip_LaZSL_ddl.json')

# ============================================================================
# ============================================================================

INTERRUPTED = False


def _signal_handler(signum, frame):
    global INTERRUPTED
    INTERRUPTED = True
    logger.warning(">>> Ctrl+C Received, Waiting for current query to finish before exiting...")


# ============================================================================
# ============================================================================
LOG_FILE = os.path.join(_EXPLORE_DIR, 'step2_5_clip_LaZSL.log')


def setup_logger(name: str = 'Step2_5_CLIP') -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        return logger

    file_handler = logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(console_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


logger = setup_logger()

# ============================================================================
# ============================================================================


class CLIPModel:
    """Encode images and text in a shared CLIP embedding space."""

    def __init__(self, model_path: str, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path

        logger.info(f"Loading CLIP model: {model_path}")
        logger.info(f"Device: {self.device}")

        from transformers import CLIPProcessor, CLIPModel

        self.processor = CLIPProcessor.from_pretrained(model_path)
        self.model = CLIPModel.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        logger.info("CLIP Model loaded")

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        image_outputs = self.model.get_image_features(**inputs)
        image_embeds = F.normalize(image_outputs.pooler_output, p=2, dim=1)
        return image_embeds

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        text_outputs = self.model.get_text_features(**inputs)
        text_embeds = F.normalize(text_outputs.pooler_output, p=2, dim=1)
        return text_embeds

    @torch.no_grad()
    def batch_encode_images(self, images: List[Image.Image], batch_size: int = 32) -> torch.Tensor:
        all_embeds = []

        for i in range(0, len(images), batch_size):
            batch_images = images[i:i + batch_size]
            inputs = self.processor(images=batch_images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            image_outputs = self.model.get_image_features(**inputs)
            image_embeds = F.normalize(image_outputs.pooler_output, p=2, dim=1)
            all_embeds.append(image_embeds)

        return torch.cat(all_embeds, dim=0)


# ============================================================================
# ============================================================================


def temporal_nms(frames_scores: List[Tuple[int, float]], nms_window: int = 5) -> List[int]:
    """Suppress nearby frames to reduce temporal redundancy among high-scoring candidates."""
    if not frames_scores:
        return []

    sorted_frames = sorted(frames_scores, key=lambda x: x[1], reverse=True)

    selected_frames = []
    suppressed = set()

    for frame_idx, score in sorted_frames:
        if frame_idx in suppressed:
            continue

        selected_frames.append(frame_idx)

        for offset in range(-nms_window, nms_window + 1):
            suppressed.add(frame_idx + offset)

    return selected_frames


def filter_low_confidence_frames(
    frames_scores: List[Tuple[int, float]],
    threshold: float = 0.25
) -> List[Tuple[int, float]]:
    return [(idx, score) for idx, score in frames_scores if score >= threshold]


def compute_lazsl_score(
    clip_model,
    frame_image: Image.Image,
    visual_queries: List[str],
    lambda_weight: float = 0.7
) -> Tuple[float, float, float]:
    """Combine global and local evidence to score a frame."""
    device = clip_model.device

    if not visual_queries or len(visual_queries) == 0:
        visual_queries = ['object', 'thing']

    global_img_embed = clip_model.encode_image(frame_image)  # [1, D]
    text_embeds = clip_model.encode_text(visual_queries)  # [num_queries, D]

    global_sim = torch.mm(global_img_embed, text_embeds.t())  # [1, num_queries]
    global_score = torch.max(global_sim, dim=1).values.item()  # scalar

    patches, _ = split_image_into_grid_patches(frame_image, grid_size=4)

    patch_embeds = clip_model.batch_encode_images(patches, batch_size=16)  # [16, D]
    patch_embeds = F.normalize(patch_embeds, p=2, dim=1)  # [16, D]

    query_feats = text_embeds  # [num_queries, D]

    local_score = compute_local_alignment_score(patch_embeds, query_feats, reg=0.05, max_iter=100)

    global_score_norm = (global_score + 1.0) / 2.0
    combined_score = lambda_weight * local_score + (1 - lambda_weight) * global_score_norm

    return float(combined_score), float(local_score), float(global_score_norm)


# ============================================================================
# ============================================================================


# ============================================================================
# ============================================================================


def is_camera_pose_valid(txt_path: str, strict: bool = True) -> Tuple[bool, str]:
    if not os.path.exists(txt_path):
        return False, "file_not_exists"

    try:
        data = np.loadtxt(txt_path)

        if data.shape != (4, 4):
            return False, f"invalid_shape_{data.shape}"

        if np.any(np.isinf(data)) or np.any(np.isnan(data)):
            return False, "contains_inf_or_nan"

        if strict:
            R = data[:3, :3]
            det = np.linalg.det(R)
            if not np.allclose(det, 1.0, atol=1e-3):
                return False, f"invalid_rotation_det_{det:.4f}"

        return True, "valid"

    except Exception as e:
        return False, f"parse_error_{str(e)}"


def load_scene_frames(scene_id: str) -> Tuple[List[Tuple[str, Image.Image]], Dict]:
    scene_dir = os.path.join(_POSED_IMAGES_ROOT, scene_id)

    if not os.path.exists(scene_dir):
        logger.warning(f"Scene directory not found: {scene_dir}")
        return [], {'total_jpg': 0, 'valid_frames': 0, 'invalid_frames': [], 'skip_reasons': {}}

    jpg_files = sorted([
        f for f in os.listdir(scene_dir)
        if f.endswith('.jpg') and f[:-4].isdigit()
    ])

    frames = []
    invalid_frames = []
    skip_reasons = {}

    for jpg_file in jpg_files:
        frame_path = os.path.join(scene_dir, jpg_file)
        txt_path = frame_path.replace('.jpg', '.txt')
        frame_id = jpg_file.replace('.jpg', '')

        is_valid, reason = is_camera_pose_valid(txt_path)
        if not is_valid:
            invalid_frames.append(frame_id)
            skip_reasons[frame_id] = reason
            continue

        try:
            img = Image.open(frame_path).convert('RGB')
            frames.append((frame_path, img))
        except Exception as e:
            invalid_frames.append(frame_id)
            skip_reasons[frame_id] = f"image_load_error"
            logger.warning(f"Image load failed {frame_path}: {e}")

    if invalid_frames:
        logger.info(f"Scene {scene_id}: filtering {len(invalid_frames)}/{len(jpg_files)} invalid frames (invalid extrinsics or load failure)")
        logger.debug(f"Invalid frame: {invalid_frames[:10]}{'...' if len(invalid_frames) > 10 else ''}")

    metadata = {
        'total_jpg': len(jpg_files),
        'valid_frames': len(frames),
        'invalid_frames': invalid_frames,
        'skip_reasons': skip_reasons
    }

    return frames, metadata


def process_single_query(
    clip_model: CLIPModel,
    query_data: Dict,
    nms_window: int = 5,
    confidence_threshold: float = 0.25,
    max_frames: Optional[int] = None
) -> Dict:
    query_idx = query_data['query_idx']
    scene_id = query_data['scene_id']
    visual_queries = query_data['step1_parsing']['visual_query']

    logger.info(f"\n{'='*60}")
    logger.info(f"Processing Query {query_idx}: {query_data['original_query'][:50]}...")
    logger.info(f"Scene: {scene_id}")
    logger.info(f"Visual query count: {len(visual_queries)}")

    logger.info("Step 1: loading scene frames...")
    frames, frame_metadata = load_scene_frames(scene_id)
    if not frames:
        logger.warning(f"Scene {scene_id} no valid frame images (all extrinsics may be invalid)")
        return {
            'query_idx': query_idx,
            'scene_id': scene_id,
            'total_frames': 0,
            'total_jpg_files': frame_metadata['total_jpg'],
            'invalid_frames': frame_metadata['invalid_frames'],
            'verified_frames': []
        }

    frame_paths = [f[0] for f in frames]
    frame_images = [f[1] for f in frames]
    total_frames = len(frames)
    invalid_count = len(frame_metadata['invalid_frames'])
    if invalid_count > 0:
        logger.info(f"Loaded {total_frames} frames (filtered out {invalid_count} frames with invalid extrinsics)")
    else:
        logger.info(f"Loaded {total_frames} frames")

    logger.info("Step 2 & 3: LaZSL local-global alignment scoring...")
    logger.info(f"  - Visual query: {visual_queries}")
    logger.info(f"  - Local weight: 0.7, grid: 4x4")

    frame_scores_with_details = []
    for idx, frame_img in enumerate(frame_images):
        combined_score, local_score, global_score = compute_lazsl_score(
            clip_model, frame_img, visual_queries,
            lambda_weight=0.7
        )
        frame_scores_with_details.append((idx, combined_score, local_score, global_score))

    frame_scores_list = [
        (idx, final_score)
        for idx, final_score, local_score, global_score in frame_scores_with_details
    ]

    valid_scores = [s[1] for s in frame_scores_list if s[1] > 0]
    if valid_scores:
        logger.info(f"LaZSL Score range: [{min(valid_scores):.4f}, {max(valid_scores):.4f}]")
        avg_local = np.mean([x[2] for x in frame_scores_with_details if x[2] > 0])
        avg_global = np.mean([x[3] for x in frame_scores_with_details if x[3] > 0])
        logger.info(f"Mean local score: {avg_local:.4f}, Mean global score: {avg_global:.4f}")

    logger.info(f"Step 4: Temporal NMS deduplication (window={nms_window})...")
    nms_scores = [(idx, score) for idx, score in frame_scores_list]
    selected_indices = temporal_nms(nms_scores, nms_window=nms_window)
    logger.info(f"NMS retained {len(selected_indices)} frames")

    logger.info(f"Step 5: filtering low-confidence frames (threshold={confidence_threshold})...")
    selected_with_scores = [
        (idx, frame_scores_list[idx][1])
        for idx in selected_indices
    ]
    filtered_frames = filter_low_confidence_frames(selected_with_scores, confidence_threshold)
    logger.info(f"Retained after filtering {len(filtered_frames)} frames")

    if max_frames is not None and len(filtered_frames) > max_frames:
        filtered_frames = sorted(filtered_frames, key=lambda x: x[1], reverse=True)[:max_frames]
        logger.info(f"Maximum frames: {max_frames}")

    logger.info("Step 6: preparing output...")

    verified_frames = []
    for frame_idx, score in filtered_frames:
        frame_path = frame_paths[frame_idx]
        frame_id = os.path.basename(frame_path).replace('.jpg', '')
        verified_frames.append({
            'frame_id': frame_id,
            'rgb_path': frame_path,
            'confidence': round(score, 4)
        })

    result = {
        'query_idx': query_idx,
        'scene_id': scene_id,
        'total_frames': total_frames,
        'total_jpg_files': frame_metadata['total_jpg'],
        'invalid_frames': frame_metadata['invalid_frames'],
        'verified_frames': verified_frames
    }

    if verified_frames:
        logger.info("Selected frame scores:")
        for vf in verified_frames[:10]:
            logger.info(f"  frames {vf['frame_id']}: {vf['confidence']:.4f}")
        if len(verified_frames) > 10:
            logger.info(f"  ... Remaining {len(verified_frames) - 10} frames")

    return result


def save_query_frames(result: Dict, output_dir: str) -> None:
    if not result['verified_frames']:
        return

    query_idx = result['query_idx']
    scene_id = result['scene_id']
    verified_frames = result['verified_frames']

    scene_output_dir = os.path.join(output_dir, f"query_{query_idx:04d}_{scene_id}")
    os.makedirs(scene_output_dir, exist_ok=True)

    for vf in verified_frames:
        src_path = vf['rgb_path']
        frame_id = vf['frame_id']
        confidence = vf['confidence']

        dst_name = f"{frame_id}_conf_{confidence:.4f}.jpg"
        dst_path = os.path.join(scene_output_dir, dst_name)

        if os.path.exists(src_path) and not os.path.exists(dst_path):
            img = Image.open(src_path)
            img.save(dst_path, quality=95)


def save_results_atomic(results: List[Dict], output_path: str, total_queries: Optional[int] = None):
    """Replace the results file only after the updated results have been written."""
    tmp = output_path + '.tmp'
    total = total_queries if total_queries is not None else len(results)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    data = {
        'total': total,
        'processed': len(results),
        'success': len([r for r in results if r['verified_frames']]),
        'failed': len([r for r in results if not r['verified_frames']]),
        'results': results
    }
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, output_path)


def main():
    global INTERRUPTED

    parser = argparse.ArgumentParser(description='Step 2.5: CLIP frame selection (NR3D version)')
    parser.add_argument('--step1_json', type=str, default=PARSED_RESULTS_PATH)
    parser.add_argument('--clip_model', type=str, default=os.environ.get('SCALE3DVG_CLIP_MODEL'),
                        help='local CLIP ViT-L/14@336px weights directory, or set SCALE3DVG_CLIP_MODEL')
    parser.add_argument('--output_json', type=str, default=OUTPUT_JSON_PATH)
    parser.add_argument('--output_frames', type=str, default=_OUTPUTS_DIR)
    parser.add_argument('--nms_window', type=int, default=3)
    parser.add_argument('--confidence_threshold', type=float, default=0.15)
    parser.add_argument('--max_frames', type=int, default=10)
    parser.add_argument('--num_queries', type=int, default=None, help='Number of queries to process (default: all)')
    parser.add_argument('--save_every', type=int, default=10, help='Save progress every N queries')
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _signal_handler)
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    os.makedirs(args.output_frames, exist_ok=True)

    logger.info("="*60)
    logger.info("Step 2.5: CLIP Zero-shot video frame selection")
    logger.info("="*60)
    logger.info(f"Input step1: {args.step1_json}")
    if not args.clip_model:
        parser.error('Use --clip_model or SCALE3DVG_CLIP_MODEL to specify CLIP weights directory')
    logger.info(f"Output JSON: {args.output_json}")
    logger.info(f"Frame output directory: {args.output_frames}")
    logger.info(f"NMS Window size: {args.nms_window}")
    logger.info(f"Confidence threshold: {args.confidence_threshold}")
    logger.info(f"Maximum frames: {args.max_frames}")

    logger.info("\n Loading CLIP model...")
    clip_model = CLIPModel(args.clip_model)

    logger.info(f"\n Reading queries: {args.step1_json}")
    with open(args.step1_json, 'r', encoding='utf-8') as f:
        parsed_results = json.load(f)

    if args.num_queries:
        parsed_results = parsed_results[:args.num_queries]

    logger.info(f"total {len(parsed_results)} pending queries")

    all_results = []
    total_verified_frames = 0

    for idx, query_data in enumerate(tqdm(parsed_results, desc="Processing query")):
        if INTERRUPTED:
            break

        result = process_single_query(
            clip_model=clip_model,
            query_data=query_data,
            nms_window=args.nms_window,
            confidence_threshold=args.confidence_threshold,
            max_frames=args.max_frames
        )
        all_results.append(result)
        total_verified_frames += len(result['verified_frames'])

        save_query_frames(result, args.output_frames)

        if (idx + 1) % args.save_every == 0 or idx == len(parsed_results) - 1:
            save_results_atomic(all_results, args.output_json, total_queries=len(parsed_results))
            logger.info(f"Saving progress: {idx + 1}/{len(parsed_results)}")

    logger.info("\n Saving final results...")

    save_results_atomic(all_results, args.output_json, total_queries=len(parsed_results))

    logger.info(f"Results saved: {args.output_json}")

    logger.info("\n Frame images saved during processing")

    logger.info("\n" + "="*60)
    logger.info("Processing complete!")
    logger.info(f"Total queries: {len(parsed_results)}")
    logger.info(f"Total frames: {sum(r['total_frames'] for r in all_results)}")
    logger.info(f"Total selected frames: {total_verified_frames}")
    logger.info(f"Mean selected per query: {total_verified_frames / len(all_results) if all_results else 0:.2f} frames")

    logger.info("="*60)


if __name__ == '__main__':
    main()
