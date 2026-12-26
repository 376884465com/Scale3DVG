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
import ot  # POT optimal transport library


# ============================================================================
# ============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPLORE_DIR = SCRIPT_DIR
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', '..'))

POSED_IMAGES_ROOT = os.path.join(PROJECT_ROOT, 'data', 'posed_images')

PARSED_RESULTS_PATH = os.path.join(PROJECT_ROOT, 'data', 'scanrefer', 'scanrefer_val.json')

OUTPUTS_DIR = os.path.join(EXPLORE_DIR, 'outputs')
OUTPUT_JSON_PATH = os.path.join(OUTPUTS_DIR, 'batch_verification_clip_LaZSL_ddl.json')
_OUTPUTS_DIR = os.path.join(OUTPUTS_DIR, 'batch_verification_clip_LaZSL_ddl')
LOG_FILE = os.path.join(EXPLORE_DIR, 'step2_5_clip_LaZSL.log')


# ============================================================================
# ============================================================================

INTERRUPTED = False

def _signal_handler(signum, frame):
    global INTERRUPTED
    INTERRUPTED = True
    logger.warning(">>> Ctrl+C Received, Waiting for current query to finish before exiting...")


# ============================================================================
# ============================================================================

def setup_logger(name: str = 'Step2_5_ScanRefer') -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    if logger.handlers:
        return logger

    file_handler = logging.FileHandler(LOG_FILE, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S'
    ))

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(message)s'))

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

logger = setup_logger()


# ============================================================================
# ============================================================================

class CLIPModel:
    def __init__(self, model_path: str, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        logger.info(f"Loading CLIP model: {model_path}, device: {self.device}")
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
        outputs = self.model.get_image_features(**inputs)
        return F.normalize(outputs.pooler_output, p=2, dim=1)

    @torch.no_grad()
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model.get_text_features(**inputs)
        return F.normalize(outputs.pooler_output, p=2, dim=1)

    @torch.no_grad()
    def batch_encode_images(self, images: List[Image.Image], batch_size: int = 32) -> torch.Tensor:
        all_embeds = []
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.model.get_image_features(**inputs)
            all_embeds.append(F.normalize(outputs.pooler_output, p=2, dim=1))
        return torch.cat(all_embeds, dim=0)


# ============================================================================
# ============================================================================

def split_image_into_grid_patches(image: Image.Image, grid_size: int = 4) -> Tuple[List[Image.Image], List[Tuple[int, int, int, int]]]:
    orig_width, orig_height = image.size
    patch_dim = 336 // grid_size
    if orig_width != 336 or orig_height != 336:
        image_resized = image.resize((336, 336), Image.LANCZOS)
    else:
        image_resized = image

    patches, coords = [], []
    for i in range(grid_size):
        for j in range(grid_size):
            left = j * patch_dim
            top = i * patch_dim
            patch = image_resized.crop((left, top, left + patch_dim, top + patch_dim))
            patches.append(patch)
            coords.append((left, top, left + patch_dim, top + patch_dim))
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
    sim_matrix = torch.mm(patch_feats, attr_feats.T)

    a = np.ones(num_patches) / num_patches
    b = np.ones(num_attrs) / num_attrs
    C = (1.0 - sim_matrix.cpu().numpy())

    T = ot.sinkhorn(a, b, C, reg=reg, max_iter=max_iter, method='sinkhorn')
    score = np.sum(T * sim_matrix.cpu().numpy())

    score = (float(score) + 1.0) / 2.0
    return float(np.clip(score, 0.0, 1.0))


def compute_lazsl_score(
    clip_model: CLIPModel,
    frame_image: Image.Image,
    visual_queries: List[str],
    lambda_weight: float = 0.7
) -> Tuple[float, float, float]:
    """Combine global and local evidence to score a frame."""
    if not visual_queries:
        visual_queries = ['object']

    global_embed = clip_model.encode_image(frame_image)
    text_embeds = clip_model.encode_text(visual_queries)

    global_sim = torch.mm(global_embed, text_embeds.t())
    global_score = torch.max(global_sim, dim=1).values.item()

    patches, _ = split_image_into_grid_patches(frame_image, grid_size=4)
    patch_embeds = clip_model.batch_encode_images(patches, batch_size=16)
    patch_embeds = F.normalize(patch_embeds, p=2, dim=1)

    local_score = compute_local_alignment_score(patch_embeds, text_embeds, reg=0.05, max_iter=100)

    global_norm = (global_score + 1.0) / 2.0
    combined = lambda_weight * local_score + (1 - lambda_weight) * global_norm

    return float(combined), float(local_score), float(global_norm)


# ============================================================================
# ============================================================================

def temporal_nms(frames_scores: List[Tuple[int, float]], nms_window: int = 5) -> List[int]:
    """Suppress nearby frames to reduce temporal redundancy among high-scoring candidates."""
    if not frames_scores:
        return []
    sorted_frames = sorted(frames_scores, key=lambda x: x[1], reverse=True)
    selected, suppressed = [], set()
    for frame_idx, score in sorted_frames:
        if frame_idx in suppressed:
            continue
        selected.append(frame_idx)
        for offset in range(-nms_window, nms_window + 1):
            suppressed.add(frame_idx + offset)
    return selected


def filter_low_confidence_frames(
    frames_scores: List[Tuple[int, float]],
    threshold: float = 0.25
) -> List[Tuple[int, float]]:
    return [(idx, score) for idx, score in frames_scores if score >= threshold]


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


# ============================================================================
# ============================================================================

def load_scene_frames(scene_id: str) -> Tuple[List[Tuple[str, Image.Image]], Dict]:
    scene_dir = os.path.join(POSED_IMAGES_ROOT, scene_id)
    if not os.path.exists(scene_dir):
        return [], {'total_jpg': 0, 'valid_frames': 0, 'invalid_frames': [], 'skip_reasons': {}}

    jpg_files = sorted([f for f in os.listdir(scene_dir) if f.endswith('.jpg') and f[:-4].isdigit()])

    frames = []
    invalid_frames = []
    skip_reasons = {}

    for jpg in jpg_files:
        path = os.path.join(scene_dir, jpg)
        txt_path = path.replace('.jpg', '.txt')
        frame_id = jpg.replace('.jpg', '')

        is_valid, reason = is_camera_pose_valid(txt_path)
        if not is_valid:
            invalid_frames.append(frame_id)
            skip_reasons[frame_id] = reason
            continue

        try:
            img = Image.open(path).convert('RGB')
            frames.append((path, img))
        except Exception as e:
            invalid_frames.append(frame_id)
            skip_reasons[frame_id] = "image_load_error"
            logger.warning(f"load failed {path}: {e}")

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


# ============================================================================
# ============================================================================

def process_single_query(
    clip_model: CLIPModel,
    query_data: Dict,
    nms_window: int = 5,
    confidence_threshold: float = 0.25,
    max_frames: Optional[int] = 6
) -> Dict:
    query_idx = query_data['query_idx']
    scene_id = query_data['scene_id']
    visual_queries = query_data['step1_parsing'].get('visual_query', [])

    logger.info(f"\n{'='*60}")
    logger.info(f"Query {query_idx}: scene={scene_id}")
    logger.info(f"Original query: {query_data['original_query'][:80]}")
    logger.info(f"Visual query {len(visual_queries)}  : {visual_queries[0][:60] if visual_queries else 'None'}")

    frames, frame_metadata = load_scene_frames(scene_id)
    if not frames:
        logger.warning(f"Scene {scene_id} no valid frames (all extrinsics may be invalid)")
        return {
            'query_idx': query_idx, 'scene_id': scene_id,
            'total_frames': 0, 'total_jpg_files': frame_metadata['total_jpg'],
            'invalid_frames': frame_metadata['invalid_frames'], 'verified_frames': []
        }

    frame_paths = [f[0] for f in frames]
    frame_images = [f[1] for f in frames]
    total_frames = len(frames)
    invalid_count = len(frame_metadata['invalid_frames'])
    if invalid_count > 0:
        logger.info(f"total {total_frames} frames (filtered out {invalid_count} frames with invalid extrinsics)")
    else:
        logger.info(f"total {total_frames} frames")

    frame_scores_list = []
    for idx, frame_img in enumerate(frame_images):
        score, local, global_s = compute_lazsl_score(clip_model, frame_img, visual_queries, lambda_weight=0.7)
        frame_scores_list.append((idx, score, local, global_s))

    valid = [s[1] for s in frame_scores_list if s[1] > 0]
    if valid:
        logger.info(f"Score range: [{min(valid):.4f}, {max(valid):.4f}]")

    nms_input = [(s[0], s[1]) for s in frame_scores_list]
    selected = temporal_nms(nms_input, nms_window=nms_window)
    logger.info(f"NMS after {len(selected)} frames")

    selected_with_scores = [(idx, frame_scores_list[idx][1]) for idx in selected]
    filtered = filter_low_confidence_frames(selected_with_scores, confidence_threshold)
    logger.info(f"After filtering {len(filtered)} frames (threshold={confidence_threshold})")

    if max_frames and len(filtered) > max_frames:
        filtered = sorted(filtered, key=lambda x: x[1], reverse=True)[:max_frames]
        logger.info(f"Maximum frames: {max_frames}")

    verified_frames = []
    for frame_idx, score in filtered:
        frame_id = os.path.basename(frame_paths[frame_idx]).replace('.jpg', '')
        verified_frames.append({
            'frame_id': frame_id,
            'rgb_path': frame_paths[frame_idx],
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
        logger.info("Selected frames:")
        for vf in verified_frames[:5]:
            logger.info(f"  {vf['frame_id']}: {vf['confidence']:.4f}")

    return result


# ============================================================================
# ============================================================================

def save_query_frames(result: Dict, output_dir: str) -> None:
    if not result['verified_frames']:
        return
    query_idx = result['query_idx']
    scene_id = result['scene_id']
    scene_dir = os.path.join(output_dir, f"query_{query_idx:04d}_{scene_id}")
    os.makedirs(scene_dir, exist_ok=True)

    for vf in result['verified_frames']:
        src = vf['rgb_path']
        dst_name = f"{vf['frame_id']}_conf_{vf['confidence']:.4f}.jpg"
        dst = os.path.join(scene_dir, dst_name)
        if os.path.exists(src) and not os.path.exists(dst):
            Image.open(src).save(dst, quality=95)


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


# ============================================================================
# ============================================================================

def main():
    global INTERRUPTED

    parser = argparse.ArgumentParser(description='Step 2.5: CLIP frame selection (ScanRefer version)')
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

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    os.makedirs(args.output_frames, exist_ok=True)

    logger.info("="*60)
    logger.info("Step 2.5: CLIP frame selection (ScanRefer version)")
    logger.info("="*60)
    logger.info(f"Input step1: {args.step1_json}")
    if not args.clip_model:
        parser.error('Use --clip_model or SCALE3DVG_CLIP_MODEL to specify CLIP weights directory')
    logger.info(f"Output JSON: {args.output_json}")
    logger.info(f"Frame output directory: {args.output_frames}")

    logger.info(f"\n Loading step1 data...")
    with open(args.step1_json, 'r', encoding='utf-8') as f:
        parsed_results = json.load(f)
    if args.num_queries:
        parsed_results = parsed_results[:args.num_queries]
    logger.info(f"total {len(parsed_results)}   query Pending")

    logger.info("\n Loading CLIP model...")
    clip_model = CLIPModel(args.clip_model)

    all_results = []
    total_verified = 0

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
        total_verified += len(result['verified_frames'])

        save_query_frames(result, args.output_frames)

        if (idx + 1) % args.save_every == 0 or idx == len(parsed_results) - 1:
            save_results_atomic(all_results, args.output_json, total_queries=len(parsed_results))
            logger.info(f"Progress saved: {idx + 1}/{len(parsed_results)}")

    save_results_atomic(all_results, args.output_json, total_queries=len(parsed_results))

    logger.info("\n" + "="*60)
    logger.info("Processing complete!")
    logger.info(f"Total query count: {len(parsed_results)}")
    logger.info(f"Total frames: {sum(r['total_frames'] for r in all_results)}")
    logger.info(f"Total selected frames: {total_verified}")
    logger.info(f"Mean selected per query: {total_verified / len(all_results) if all_results else 0:.2f} frames")

    logger.info(f"results: {args.output_json}")
    logger.info("="*60)


if __name__ == '__main__':
    main()
