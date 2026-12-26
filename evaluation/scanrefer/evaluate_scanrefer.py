#!/usr/bin/env python3
"""Evaluate ScanRefer predictions using the TAB-Agent matching protocol."""

import os
import sys
import json
import argparse
import numpy as np
from decimal import Decimal, ROUND_HALF_UP

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
sys.path.insert(0, SCRIPT_DIR)

from scanrefer_eval_utils import (
    load_json,
    calculate_iou_3d,
    load_gt_data_for_scene,
    determine_query_type,
    proposal_matching,
)


SCANNET_ANNO_PATH = os.environ.get('SCALE3DVG_SCANNET_ROOT', os.path.join(PROJECT_ROOT, 'data', 'ScanNet', 'scans'))

MASK3D_LOOKUP_TABLE_PATH = os.path.join(
    os.environ.get('SCALE3DVG_MASK3D_LOOKUP_ROOT', os.path.join(PROJECT_ROOT, 'data', 'seeground_object_lookup_table')),
    'scanrefer',
)

DEFAULT_PRED_RESULTS = os.path.join(PROJECT_ROOT, 'inference', 'scanrefer', 'outputs', 'B3_Instance_level_ddl', 'batch_segmentation_results.json')
DEFAULT_STEP1_RESULTS = os.path.join(PROJECT_ROOT, 'data', 'scanrefer', 'scanrefer_val.json')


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
            'target_class': step1_parsing.get('target_class', result.get('target_class', '')),
            'original_query': result.get('original_query', ''),
            'object_id': step1_item.get('object_id'),
            'object_name': step1_item.get('Before_parsed_object_name', ''),
            'pred_bbox': result.get('pred_3d_bbox'),
            'success': result.get('success', False),
        }
        eval_data.append(eval_item)

    return eval_data


def evaluate(eval_data, anno_path=SCANNET_ANNO_PATH, lookup_table_path=None, use_proposal_matching=False):
    overall_metrics = {
        'mIoU': Decimal('0'),
        'IoU25': 0,
        'IoU50': 0,
        'mIoU_matched': Decimal('0'),
        'IoU25_matched': 0,
        'IoU50_matched': 0,
    }

    unique_metrics = {
        'mIoU': Decimal('0'),
        'IoU25': 0,
        'IoU50': 0,
        'mIoU_matched': Decimal('0'),
        'IoU25_matched': 0,
        'IoU50_matched': 0,
    }

    multiple_metrics = {
        'mIoU': Decimal('0'),
        'IoU25': 0,
        'IoU50': 0,
        'mIoU_matched': Decimal('0'),
        'IoU25_matched': 0,
        'IoU50_matched': 0,
    }

    overall_num = 0
    unique_num = 0
    multiple_num = 0

    gt_cache = {}

    detailed_results = []

    for item in eval_data:
        scene_id = item['scene_id']
        pred_bbox = item['pred_bbox']
        object_id = item.get('object_id')
        object_name = item.get('object_name', '')

        pred_failed = (pred_bbox is None or
                       pred_bbox == 'N/A' or
                       item['success'] == False)

        if pred_failed:
            iou = Decimal('0')
            matched_iou = Decimal('0')
            matched_max_iou = 0.0
            bbox_num = 0
            proposal_matched = False

        if scene_id not in gt_cache:
            try:
                labels, bboxes, axisAlignment = load_gt_data_for_scene(scene_id, anno_path)
                gt_cache[scene_id] = {
                    'labels': labels,
                    'bboxes': bboxes,
                    'axisAlignment': axisAlignment,
                }
            except Exception as e:
                raise RuntimeError(
                    f"Loading scene {scene_id} ground truth failed (query_idx={item['query_idx']}): {e}"
                ) from e
        else:
            labels = gt_cache[scene_id]['labels']
            bboxes = gt_cache[scene_id]['bboxes']

        try:
            object_id_int = int(object_id) if object_id is not None else 0
        except (ValueError, TypeError):
            object_id_int = 0

        query_type = determine_query_type(labels, object_id_int, object_name)

        if len(bboxes) == 0:
            print(f"[WARNING] scene {scene_id} has no ground-truth boxes")
            result_item = {
                'query_idx': item['query_idx'],
                'scene_id': scene_id,
                'iou': 0.0,
                'matched_iou': 0.0,
                'type': query_type,
                'reason': 'no_gt_bboxes',
            }
            detailed_results.append(result_item)
            overall_num += 1
            if query_type == 'unique':
                unique_num += 1
            else:
                multiple_num += 1
            continue

        gt_bbox = bboxes[object_id_int] if object_id_int < len(bboxes) else bboxes[0]

        if pred_failed:
            iou = Decimal('0')
            matched_iou = Decimal('0')
        else:
            try:
                pred_bbox_arr = np.array([
                    pred_bbox['cx'], pred_bbox['cy'], pred_bbox['cz'],
                    pred_bbox['dx'], pred_bbox['dy'], pred_bbox['dz']
                ])
            except (KeyError, TypeError) as e:
                print(f"[ERROR] Query {item['query_idx']} has an invalid predicted box")
                iou = Decimal('0')
                matched_iou = Decimal('0')
                pred_failed = True
            else:
                iou = Decimal(str(calculate_iou_3d(gt_bbox, pred_bbox_arr)))
                iou = iou.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

                if use_proposal_matching and lookup_table_path:
                    try:
                        lookup_file = os.path.join(lookup_table_path, 'pred', f'{scene_id}.json')
                        object_lookup_table = load_json(lookup_file) if os.path.exists(lookup_file) else None

                        if object_lookup_table is not None:
                            match_threshold = 0.25
                            matched_bbox, matched_max_iou, bbox_num = proposal_matching(
                                pred_bbox_arr, object_lookup_table, match_threshold
                            )
                            print(f"[INFO] Query {item['query_idx']} ({scene_id}): "
                                  f"scanned {bbox_num} proposals, best IoU with proposal = {matched_max_iou:.4f}")
                            matched_iou = Decimal(str(calculate_iou_3d(gt_bbox, matched_bbox)))
                            matched_iou = matched_iou.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                            proposal_matched = True
                        else:
                            matched_iou = iou
                            matched_max_iou = 0.0
                            bbox_num = 0
                            proposal_matched = False
                    except Exception as e:
                        print(f"[WARNING] Query {item['query_idx']} proposal matching failed: {e}")
                        matched_iou = iou
                        matched_max_iou = 0.0
                        bbox_num = 0
                        proposal_matched = False
                else:
                    matched_iou = iou
                    matched_max_iou = 0.0
                    bbox_num = 0
                    proposal_matched = False

        overall_num += 1
        overall_metrics['mIoU'] += iou
        if iou >= Decimal('0.25'):
            overall_metrics['IoU25'] += 1
        if iou >= Decimal('0.5'):
            overall_metrics['IoU50'] += 1
        overall_metrics['mIoU_matched'] += matched_iou
        if matched_iou >= Decimal('0.25'):
            overall_metrics['IoU25_matched'] += 1
        if matched_iou >= Decimal('0.5'):
            overall_metrics['IoU50_matched'] += 1

        if query_type == 'unique':
            unique_num += 1
            unique_metrics['mIoU'] += iou
            if iou >= Decimal('0.25'):
                unique_metrics['IoU25'] += 1
            if iou >= Decimal('0.5'):
                unique_metrics['IoU50'] += 1
            unique_metrics['mIoU_matched'] += matched_iou
            if matched_iou >= Decimal('0.25'):
                unique_metrics['IoU25_matched'] += 1
            if matched_iou >= Decimal('0.5'):
                unique_metrics['IoU50_matched'] += 1
        else:  # multiple
            multiple_num += 1
            multiple_metrics['mIoU'] += iou
            if iou >= Decimal('0.25'):
                multiple_metrics['IoU25'] += 1
            if iou >= Decimal('0.5'):
                multiple_metrics['IoU50'] += 1
            multiple_metrics['mIoU_matched'] += matched_iou
            if matched_iou >= Decimal('0.25'):
                multiple_metrics['IoU25_matched'] += 1
            if matched_iou >= Decimal('0.5'):
                multiple_metrics['IoU50_matched'] += 1

        result_item = {
            'query_idx': item['query_idx'],
            'scene_id': scene_id,
            'object_id': object_id_int,
            'type': query_type,
            'iou': float(iou),
            'matched_iou': float(matched_iou),
            'pred_success': not pred_failed,
            'proposal_matched': proposal_matched,
            'proposal_best_iou': float(matched_max_iou),
            'proposal_bbox_num': bbox_num,
        }
        detailed_results.append(result_item)

    results = {
        'overall_num': overall_num,
        'unique_num': unique_num,
        'multiple_num': multiple_num,
        'overall_metrics': {
            k: float(v / max(1, overall_num)) for k, v in overall_metrics.items()
        },
        'unique_metrics': {
            k: float(v / max(1, unique_num)) for k, v in unique_metrics.items()
        },
        'multiple_metrics': {
            k: float(v / max(1, multiple_num)) for k, v in multiple_metrics.items()
        },
        'detailed_results': detailed_results,
    }

    return results


def print_results(results):
    print("\n" + "=" * 70)
    print("ScanRefer evaluation results")
    print("=" * 70)
    print(f"Total samples: {results['overall_num']}")
    print(f"Unique samples: {results['unique_num']}")
    print(f"Multiple samples: {results['multiple_num']}")
    print("-" * 70)

    print("\n******* Overall Results *******")
    for key, value in results['overall_metrics'].items():
        print(f"  {key}: {value:.4f}")

    print("\n******* Unique Results *******")
    for key, value in results['unique_metrics'].items():
        print(f"  {key}: {value:.4f}")

    print("\n******* Multiple Results *******")
    for key, value in results['multiple_metrics'].items():
        print(f"  {key}: {value:.4f}")

    print("\n" + "=" * 70)


def save_results(results, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nEvaluation results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='ScanRefer grounding evaluation')
    parser.add_argument('--pred_results', type=str, default=DEFAULT_PRED_RESULTS,
                        help='Path to the prediction JSON file')
    parser.add_argument('--step1_results', type=str, default=DEFAULT_STEP1_RESULTS,
                        help='Path to the parsed query JSON file')
    parser.add_argument('--anno_path', type=str, default=SCANNET_ANNO_PATH,
                        help='ScanNet scans directory')
    parser.add_argument('--lookup_table', type=str, default=MASK3D_LOOKUP_TABLE_PATH,
                        help='Dataset-specific Mask3D directory containing pred/')
    parser.add_argument('--no_proposal_matching', action='store_true',
                        help='Evaluate predicted boxes without proposal matching')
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

    use_proposal_matching = not args.no_proposal_matching and bool(args.lookup_table)
    lookup_table_to_use = args.lookup_table if use_proposal_matching else None

    print(f"Loading predictions: {args.pred_results}")
    print(f"Loading parsed queries: {args.step1_results}")
    print(f"ScanNet scans directory: {args.anno_path}")
    if use_proposal_matching:
        print(f"Mask3D Lookup Table: {args.lookup_table}")
        print("Proposal matching: enabled")
    else:
        print("Proposal matching: disabled")

    print("\nPreparing evaluation data...")
    eval_data = build_evaluation_data(args.pred_results, args.step1_results)
    print(f"Total: {len(eval_data)} queries")

    print("\nRunning evaluation...")
    results = evaluate(
        eval_data,
        args.anno_path,
        lookup_table_path=lookup_table_to_use,
        use_proposal_matching=use_proposal_matching
    )

    print_results(results)

    if args.output:
        save_results(results, args.output)
    else:
        output_dir = os.path.dirname(args.pred_results)
        output_path = os.path.join(output_dir, 'scanrefer_evaluation_results_ddl.json')
        save_results(results, output_path)


if __name__ == '__main__':
    main()
