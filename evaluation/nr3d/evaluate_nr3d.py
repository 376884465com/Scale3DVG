#!/usr/bin/env python3
"""Evaluate Nr3D predictions using the TAB-Agent matching protocol."""

import os
import sys
import json
import random
import argparse
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, SCRIPT_DIR)

from nr3d_eval_utils import (
    load_json,
    calculate_iou_3d,
    read_axis_alignment,
    load_bboxes,
    load_bboxes_from_raw,
    load_aligned_scene_bounds,
    proposal_matching,
)


SCANNET_ANNO_PATH = os.environ.get('SCALE3DVG_SCANNET_ROOT', os.path.join(PROJECT_ROOT, 'data', 'ScanNet', 'scans'))

MASK3D_LOOKUP_TABLE_PATH = os.path.join(
    os.environ.get('SCALE3DVG_MASK3D_LOOKUP_ROOT', os.path.join(PROJECT_ROOT, 'data', 'seeground_object_lookup_table')),
    'nr3d',
)
PROPOSAL_MATCH_THRESHOLD = 0.25

DEFAULT_PRED_RESULTS = os.path.join(PROJECT_ROOT, 'inference', 'nr3d', 'outputs', 'B3_Instance_level_ddl', 'batch_segmentation_results.json')
DEFAULT_STEP1_RESULTS = os.path.join(PROJECT_ROOT, 'data', 'nr3d', 'nr3d_val.json')


def load_gt_data(scene_id, anno_path=SCANNET_ANNO_PATH):
    """Load ground-truth boxes in the aligned scene coordinate system."""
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


def build_evaluation_data(pred_results_path, step1_results_path):
    """Join predictions with query metadata by query_idx."""
    with open(pred_results_path, 'r', encoding='utf-8') as f:
        pred_data = json.load(f)

    with open(step1_results_path, 'r', encoding='utf-8') as f:
        step1_data = json.load(f)

    step1_map = {item['query_idx']: item for item in step1_data}

    eval_data = []
    for result in pred_data['results']:
        query_idx = result['query_idx']

        step1_item = step1_map.get(query_idx, {})
        step1_parsing = step1_item.get('step1_parsing', {})

        eval_item = {
            'query_idx': query_idx,
            'scene_id': result['scene_id'],
            'target_class': result.get('target_class', ''),
            'original_query': result.get('original_query', ''),
            'object_id': step1_item.get('object_id'),
            'easy_or_hard': step1_item.get('easy_or_hard', 'unknown'),
            'dep_or_indep': step1_item.get('dep_or_indep', 'unknown'),
            'pred_bbox': result.get('pred_3d_bbox'),
            'success': result.get('success', False),
        }
        eval_data.append(eval_item)

    return eval_data


def match_bbox_to_gt_id(pred_bbox_arr, bboxes, use_distance_fallback=True):
    """Match by maximum 3D IoU, using distance when all overlaps are zero."""
    pred_id = -1
    max_iou = 0.0
    min_distance = None

    for idx, gt_bbox in enumerate(bboxes):
        iou = calculate_iou_3d(pred_bbox_arr, gt_bbox)
        if iou > max_iou:
            pred_id = idx
            max_iou = iou

    if max_iou == 0 and use_distance_fallback:
        min_distance = float('inf')
        for idx, gt_bbox in enumerate(bboxes):
            distance = np.linalg.norm(gt_bbox[:3] - pred_bbox_arr[:3])
            if distance < min_distance:
                pred_id = idx
                min_distance = distance

    if pred_id == -1:
        pred_id = random.choice([i for i in range(len(bboxes))])

    return pred_id, max_iou, min_distance


def evaluate(eval_data, anno_path=SCANNET_ANNO_PATH,
             lookup_table_path=MASK3D_LOOKUP_TABLE_PATH,
             proposal_filter='none'):
    if proposal_filter not in ('none', 'scene_bounds'):
        raise ValueError(f"Unknown proposal filter: {proposal_filter}")

    overall_acc = 0
    hard_acc = 0
    easy_acc = 0
    dep_acc = 0
    indep_acc = 0

    overall_matched_acc = 0
    hard_matched_acc = 0
    easy_matched_acc = 0
    dep_matched_acc = 0
    indep_matched_acc = 0

    hard_num = 0
    easy_num = 0
    dep_num = 0
    indep_num = 0

    gt_cache = {}

    detailed_results = []

    for item in eval_data:
        scene_id = item['scene_id']
        pred_bbox = item['pred_bbox']
        object_id = item.get('object_id')
        easy_or_hard = item.get('easy_or_hard', 'unknown')
        dep_or_indep = item.get('dep_or_indep', 'unknown')

        try:
            object_id_int = int(object_id) if object_id is not None else None
        except (ValueError, TypeError):
            object_id_int = None

        if easy_or_hard == 'hard':
            hard_num += 1
        elif easy_or_hard == 'easy':
            easy_num += 1

        if dep_or_indep == 'dep':
            dep_num += 1
        elif dep_or_indep == 'indep':
            indep_num += 1

        pred_failed = (pred_bbox is None or
                       pred_bbox == 'N/A' or
                       item['success'] == False)

        if pred_failed:
            result_item = {
                'query_idx': item['query_idx'],
                'scene_id': scene_id,
                'correct': False,
                'reason': 'prediction_failed',
                'iou': 0.0,
                'object_id': object_id_int,
                'pred_bbox': None,
                'matched_pred_id': None,
                'matched_correct': False,
                'matched_gt_iou': 0.0,
                'proposal_best_iou': 0.0,
                'proposal_bbox_num': 0,
                'matched_bbox': None,
                'proposal_matched': False,
            }
            detailed_results.append(result_item)
            continue

        if scene_id not in gt_cache:
            try:
                labels, bboxes, axisAlignment = load_gt_data(scene_id, anno_path)
                gt_cache[scene_id] = {
                    'labels': labels,
                    'bboxes': bboxes,
                    'axisAlignment': axisAlignment,
                    'scene_bounds': None,
                }
            except Exception as e:
                print(f"[ERROR] Loading scene {scene_id} ground truth failed: {e}")
                result_item = {
                    'query_idx': item['query_idx'],
                    'scene_id': scene_id,
                    'correct': False,
                    'reason': f'gt_load_failed: {e}',
                    'iou': 0.0,
                    'object_id': object_id_int,
                    'pred_bbox': None,
                    'matched_pred_id': None,
                    'matched_correct': False,
                    'matched_gt_iou': 0.0,
                    'proposal_best_iou': 0.0,
                    'proposal_bbox_num': 0,
                    'matched_bbox': None,
                    'proposal_matched': False,
                }
                detailed_results.append(result_item)
                continue
        else:
            labels = gt_cache[scene_id]['labels']
            bboxes = gt_cache[scene_id]['bboxes']

        try:
            pred_bbox_arr = np.array([
                pred_bbox['cx'], pred_bbox['cy'], pred_bbox['cz'],
                pred_bbox['dx'], pred_bbox['dy'], pred_bbox['dz']
            ])
        except (KeyError, TypeError) as e:
            print(f"[ERROR] Query {item['query_idx']} has an invalid predicted box: {pred_bbox}")
            result_item = {
                'query_idx': item['query_idx'],
                'scene_id': scene_id,
                'correct': False,
                'reason': 'invalid_pred_bbox_format',
                'iou': 0.0,
                'object_id': object_id_int,
                'pred_bbox': None,
                'matched_pred_id': None,
                'matched_correct': False,
                'matched_gt_iou': 0.0,
                'proposal_best_iou': 0.0,
                'proposal_bbox_num': 0,
                'matched_bbox': None,
                'proposal_matched': False,
            }
            detailed_results.append(result_item)
            continue

        if len(bboxes) == 0:
            print(f"[WARNING] scene {scene_id} has no ground-truth boxes")
            result_item = {
                'query_idx': item['query_idx'],
                'scene_id': scene_id,
                'correct': False,
                'reason': 'no_gt_bboxes',
                'iou': 0.0,
                'object_id': object_id_int,
                'pred_bbox': pred_bbox_arr.tolist(),
                'matched_pred_id': None,
                'matched_correct': False,
                'matched_gt_iou': 0.0,
                'proposal_best_iou': 0.0,
                'proposal_bbox_num': 0,
                'matched_bbox': pred_bbox_arr.tolist(),
                'proposal_matched': False,
            }
            detailed_results.append(result_item)
            continue

        pred_id, max_iou, min_distance = match_bbox_to_gt_id(pred_bbox_arr, bboxes)
        if max_iou == 0 and min_distance is not None:
            print(f"[INFO] Query {item['query_idx']}: IoU=0, matching by distance (min_dist={min_distance:.4f})")

        matched_bbox = pred_bbox_arr
        proposal_best_iou = 0.0
        proposal_bbox_num = 0
        proposal_matched = False

        if lookup_table_path:
            try:
                lookup_file = os.path.join(lookup_table_path, 'pred', f'{scene_id}.json')
                object_lookup_table = load_json(lookup_file) if os.path.exists(lookup_file) else None
                scene_bounds = None
                if object_lookup_table is not None and proposal_filter == 'scene_bounds':
                    if gt_cache[scene_id]['scene_bounds'] is None:
                        ply_path = os.path.join(anno_path, scene_id, f'{scene_id}_vh_clean_2.ply')
                        gt_cache[scene_id]['scene_bounds'] = load_aligned_scene_bounds(
                            ply_path, gt_cache[scene_id]['axisAlignment']
                        )
                    scene_bounds = gt_cache[scene_id]['scene_bounds']

                matched_bbox, proposal_best_iou, proposal_bbox_num, proposal_matched = proposal_matching(
                    pred_bbox_arr,
                    object_lookup_table,
                    match_threshold=PROPOSAL_MATCH_THRESHOLD,
                    proposal_filter=proposal_filter,
                    scene_bounds=scene_bounds,
                )
            except Exception as e:
                print(f"[WARNING] Query {item['query_idx']} proposal matching failed: {e}")
                matched_bbox = pred_bbox_arr
                proposal_best_iou = 0.0
                proposal_bbox_num = 0
                proposal_matched = False

        matched_pred_id, matched_gt_iou, matched_min_distance = match_bbox_to_gt_id(matched_bbox, bboxes)
        if matched_gt_iou == 0 and matched_min_distance is not None and proposal_matched:
            print(f"[INFO] Query {item['query_idx']}: matched IoU=0, matching by distance "
                  f"(min_dist={matched_min_distance:.4f})")

        is_correct = (pred_id == object_id_int)
        matched_correct = (matched_pred_id == object_id_int)

        if is_correct:
            overall_acc += 1
            if easy_or_hard == 'hard':
                hard_acc += 1
            elif easy_or_hard == 'easy':
                easy_acc += 1
            if dep_or_indep == 'dep':
                dep_acc += 1
            elif dep_or_indep == 'indep':
                indep_acc += 1

        if matched_correct:
            overall_matched_acc += 1
            if easy_or_hard == 'hard':
                hard_matched_acc += 1
            elif easy_or_hard == 'easy':
                easy_matched_acc += 1
            if dep_or_indep == 'dep':
                dep_matched_acc += 1
            elif dep_or_indep == 'indep':
                indep_matched_acc += 1

        result_item = {
            'query_idx': item['query_idx'],
            'scene_id': scene_id,
            'correct': is_correct,
            'pred_id': int(pred_id) if pred_id >= 0 else None,
            'object_id': object_id_int,
            'iou': float(max_iou),
            'easy_or_hard': easy_or_hard,
            'dep_or_indep': dep_or_indep,
            'pred_bbox': pred_bbox_arr.tolist(),
            'matched_pred_id': int(matched_pred_id) if matched_pred_id >= 0 else None,
            'matched_correct': matched_correct,
            'matched_gt_iou': float(matched_gt_iou),
            'proposal_best_iou': float(proposal_best_iou),
            'proposal_bbox_num': int(proposal_bbox_num),
            'matched_bbox': matched_bbox.tolist(),
            'proposal_matched': proposal_matched,
        }
        detailed_results.append(result_item)

    results = {
        'overall': overall_acc / len(eval_data) if len(eval_data) > 0 else 0.0,
        'easy': easy_acc / easy_num if easy_num > 0 else 0.0,
        'hard': hard_acc / hard_num if hard_num > 0 else 0.0,
        'dep': dep_acc / dep_num if dep_num > 0 else 0.0,
        'indep': indep_acc / indep_num if indep_num > 0 else 0.0,
        'overall_acc': overall_acc,
        'easy_acc': easy_acc,
        'hard_acc': hard_acc,
        'dep_acc': dep_acc,
        'indep_acc': indep_acc,
        'overall_matched': overall_matched_acc / len(eval_data) if len(eval_data) > 0 else 0.0,
        'easy_matched': easy_matched_acc / easy_num if easy_num > 0 else 0.0,
        'hard_matched': hard_matched_acc / hard_num if hard_num > 0 else 0.0,
        'dep_matched': dep_matched_acc / dep_num if dep_num > 0 else 0.0,
        'indep_matched': indep_matched_acc / indep_num if indep_num > 0 else 0.0,
        'overall_matched_acc': overall_matched_acc,
        'easy_matched_acc': easy_matched_acc,
        'hard_matched_acc': hard_matched_acc,
        'dep_matched_acc': dep_matched_acc,
        'indep_matched_acc': indep_matched_acc,
        'total': len(eval_data),
        'easy_num': easy_num,
        'hard_num': hard_num,
        'dep_num': dep_num,
        'indep_num': indep_num,
        'proposal_matching': {
            'lookup_table_path': lookup_table_path,
            'match_threshold': PROPOSAL_MATCH_THRESHOLD,
            'proposal_filter': proposal_filter,
        },
        'detailed_results': detailed_results,
    }

    return results


def print_results(results):
    print("\n" + "=" * 60)
    print("NR3D evaluation results")
    print("=" * 60)
    print(f"Total samples: {results['total']}")
    print("-" * 60)
    print(f"Overall accuracy: {results['overall']:.4f} ({results['overall_acc']}/{results['total']})")
    print(f"Easy   accuracy: {results['easy']:.4f} ({results['easy_acc']}/{results['easy_num']})")
    print(f"Hard   accuracy: {results['hard']:.4f} ({results['hard_acc']}/{results['hard_num']})")
    print(f"Dep.   accuracy: {results['dep']:.4f} ({results['dep_acc']}/{results['dep_num']})")
    print(f"Indep. accuracy: {results['indep']:.4f} ({results['indep_acc']}/{results['indep_num']})")
    print("-" * 60)
    print("Matched proposal accuracy")
    print(f"Overall: {results['overall_matched']:.4f} ({results['overall_matched_acc']}/{results['total']})")
    print(f"Easy   : {results['easy_matched']:.4f} ({results['easy_matched_acc']}/{results['easy_num']})")
    print(f"Hard   : {results['hard_matched']:.4f} ({results['hard_matched_acc']}/{results['hard_num']})")
    print(f"Dep.   : {results['dep_matched']:.4f} ({results['dep_matched_acc']}/{results['dep_num']})")
    print(f"Indep. : {results['indep_matched']:.4f} ({results['indep_matched_acc']}/{results['indep_num']})")
    print("=" * 60)


def save_results(results, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nEvaluation results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='NR3D grounding evaluation')
    parser.add_argument('--pred_results', type=str, default=DEFAULT_PRED_RESULTS,
                        help='Path to the prediction JSON file')
    parser.add_argument('--step1_results', type=str, default=DEFAULT_STEP1_RESULTS,
                        help='Path to the parsed query JSON file')
    parser.add_argument('--anno_path', type=str, default=SCANNET_ANNO_PATH,
                        help='ScanNet scans directory')
    parser.add_argument('--lookup_table', type=str, default=MASK3D_LOOKUP_TABLE_PATH,
                        help='Dataset-specific Mask3D directory containing pred/')
    parser.add_argument('--proposal_filter', type=str, default='none',
                        choices=['none', 'scene_bounds'],
                        help='Filter proposals by scene bounds (default: none)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path for evaluation results')
    args = parser.parse_args()

    if not os.path.exists(args.pred_results):
        print(f"[ERROR] Prediction file not found: {args.pred_results}")
        sys.exit(1)

    if not os.path.exists(args.step1_results):
        print(f"[ERROR] Parsed query file not found: {args.step1_results}")
        sys.exit(1)

    if not os.path.exists(args.anno_path):
        print(f"[ERROR] ScanNet scans directory not found: {args.anno_path}")
        sys.exit(1)

    print(f"Loading predictions: {args.pred_results}")
    print(f"Loading parsed queries: {args.step1_results}")
    print(f"ScanNet scans directory: {args.anno_path}")
    print(f"Mask3D Lookup Table: {args.lookup_table}")
    print(f"Proposal filter: {args.proposal_filter}")

    print("\nPreparing evaluation data...")
    eval_data = build_evaluation_data(args.pred_results, args.step1_results)
    print(f"Total: {len(eval_data)} queries")

    print("\nRunning evaluation...")
    results = evaluate(
        eval_data,
        args.anno_path,
        lookup_table_path=args.lookup_table,
        proposal_filter=args.proposal_filter,
    )

    print_results(results)

    if args.output:
        save_results(results, args.output)
    else:
        output_dir = os.path.dirname(args.pred_results)
        output_path = os.path.join(output_dir, 'evaluation_results_ddl.json')
        save_results(results, output_path)


if __name__ == '__main__':
    main()
