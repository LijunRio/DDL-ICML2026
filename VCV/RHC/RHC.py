"""Hungarian Matching fusion strategy with original as anchor point."""

import json
import os
import sys
import numpy as np
from typing import List, Dict
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from evluate import calculate_iou


# Configuration
RES_FOLDER = '../V_PUP/new_results_test'
OUTPUT_FOLDER = './final_outputs'

TOTAL_AUGMENTATIONS = 8
HUNGARIAN_MIN_IOU = 0.1


class BBoxUtils:
    """Bounding box utility functions."""
    
    @staticmethod
    def merge_bboxes(boxes: List[List[float]]) -> List[float]:
        """Merge multiple bboxes by averaging."""
        if not boxes:
            return [0, 0, 0, 0]
        boxes = np.array(boxes)
        return boxes.mean(axis=0).tolist()
    
    @staticmethod
    def merge_bboxes_median(boxes: List[List[float]]) -> List[float]:
        """Merge multiple bboxes using median (more robust)."""
        if not boxes:
            return [0, 0, 0, 0]
        boxes = np.array(boxes)
        return np.median(boxes, axis=0).tolist()
    
    @staticmethod
    def compute_iou_with_gt(pred_bbox: List[float], gt_bboxes: List[List[float]]) -> float:
        """Compute max IoU with ground truth bboxes."""
        if not gt_bboxes:
            return 0.0
        
        max_iou = 0.0
        for gt_bbox in gt_bboxes:
            iou = calculate_iou(pred_bbox, gt_bbox)
            max_iou = max(max_iou, iou)
        
        return max_iou


class BBoxFusionStrategies:
    """Hungarian Matching fusion strategy."""
    
    @staticmethod
    def strategy_hungarian_matching(augmentation_data: Dict, 
                                    use_median: bool = True,
                                    return_with_confidence: bool = True,
                                    gt_bboxes: List[List[float]] = None) -> List:
        """Hungarian Matching strategy with confidence and GT IoU scores."""
        original_bboxes = augmentation_data.get('original', {}).get('inverse_bboxes', [])
        if not original_bboxes:
            return []
        
        n_ref = len(original_bboxes)
        matched_boxes = [[] for _ in range(n_ref)]
        matched_ious = [[] for _ in range(n_ref)]
        
        for i, bbox in enumerate(original_bboxes):
            matched_boxes[i].append(bbox)
        
        for aug_type, aug_result in augmentation_data.items():
            if aug_type == 'original':
                continue
            
            aug_bboxes = aug_result.get('inverse_bboxes', [])
            if not aug_bboxes:
                continue
            
            cost_matrix = np.zeros((n_ref, len(aug_bboxes)))
            for i, ref_box in enumerate(original_bboxes):
                for j, aug_box in enumerate(aug_bboxes):
                    iou = calculate_iou(ref_box, aug_box)
                    cost_matrix[i, j] = 1.0 - iou
            
            ref_indices, aug_indices = linear_sum_assignment(cost_matrix)
            
            for ref_idx, aug_idx in zip(ref_indices, aug_indices):
                iou = calculate_iou(original_bboxes[ref_idx], aug_bboxes[aug_idx])
                if iou >= HUNGARIAN_MIN_IOU:
                    matched_boxes[ref_idx].append(aug_bboxes[aug_idx])
                    matched_ious[ref_idx].append(iou)
        
        fused_bboxes = []
        for ref_idx, boxes in enumerate(matched_boxes):
            if len(boxes) >= 2:
                if use_median:
                    merged = BBoxUtils.merge_bboxes_median(boxes)
                else:
                    merged = BBoxUtils.merge_bboxes(boxes)
                
                if return_with_confidence:
                    consensus = len(boxes) / TOTAL_AUGMENTATIONS
                    
                    if matched_ious[ref_idx]:
                        consistency = np.mean(matched_ious[ref_idx])
                    else:
                        consistency = 1.0
                    
                    confidence = 0.6 * consensus + 0.4 * consistency
                    confidence = float(np.clip(confidence, 0, 1))
                    
                    gt_iou = BBoxUtils.compute_iou_with_gt(merged, gt_bboxes) if gt_bboxes else 0.0
                    
                    fused_bboxes.append({
                        'coords': [int(c) for c in merged],
                        'confidence': confidence,
                        'matched_count': len(boxes),
                        'mean_iou': np.mean(matched_ious[ref_idx]) if matched_ious[ref_idx] else 1.0,
                        'gt_iou': gt_iou
                    })
                else:
                    fused_bboxes.append([int(c) for c in merged])
        
        return fused_bboxes


def parse_ground_truth(ground_truth) -> List[List[float]]:
    """Parse ground truth into bbox list format."""
    if not ground_truth:
        return []
    
    gt_bboxes = []
    
    if isinstance(ground_truth, str):
        try:
            json_str = ground_truth.strip()
            if json_str.startswith('```json'):
                json_str = json_str[7:]
            if json_str.startswith('```'):
                json_str = json_str[3:]
            if json_str.endswith('```'):
                json_str = json_str[:-3]
            
            ground_truth = json.loads(json_str.strip())
        except json.JSONDecodeError:
            return []
    
    if isinstance(ground_truth, list):
        for gt_item in ground_truth:
            if isinstance(gt_item, dict):
                if 'bbox_2d' in gt_item:
                    bbox = gt_item['bbox_2d']
                elif 'coords' in gt_item:
                    bbox = gt_item['coords']
                elif 'bbox' in gt_item:
                    bbox = gt_item['bbox']
                else:
                    bbox = None
                
                if bbox and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    gt_bboxes.append(list(bbox))
            elif isinstance(gt_item, (list, tuple)) and len(gt_item) == 4:
                gt_bboxes.append(list(gt_item))
    elif isinstance(ground_truth, dict):
        if 'bbox_2d' in ground_truth:
            bbox = ground_truth['bbox_2d']
        elif 'coords' in ground_truth:
            bbox = ground_truth['coords']
        elif 'bbox' in ground_truth:
            bbox = ground_truth['bbox']
        else:
            bbox = None
        
        if bbox and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            gt_bboxes.append(list(bbox))
    
    return gt_bboxes


def format_bbox_answer(bboxes: List, label: str = "visual_anomaly", include_confidence: bool = False) -> str:
    """Format bbox list as JSON string."""
    if not bboxes:
        return '"no target"'
    
    result = []
    for bbox_item in bboxes:
        if isinstance(bbox_item, dict):
            if include_confidence:
                result.append({
                    "bbox_2d": bbox_item.get('coords', []),
                    "confidence": bbox_item.get('confidence', 1.0),
                    "gt_iou": bbox_item.get('gt_iou', 0.0),
                    "label": label
                })
            else:
                result.append({
                    "bbox_2d": bbox_item.get('coords', []),
                    "label": label
                })
        else:
            result.append({
                "bbox_2d": bbox_item,
                "label": label
            })
    
    return f"```json\n{json.dumps(result)}\n```"


def process_and_save_hungarian(result_json_path: str, 
                               output_folder: str,
                               model_name: str) -> str:
    """Process JSON file and save Hungarian Matching results."""
    with open(result_json_path, 'r') as f:
        data = json.load(f)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_path = data.get('data_path', result_json_path)
    prompt = data.get('prompt', 'Detect visual anomaly in the image.')
    
    strategy_results = {}
    total_samples = len(data.get('results', {}))
    processed_count = 0
    
    for sample_key, sample_data in data.get('results', {}).items():
        image_path = sample_data.get('image_path', '')
        ground_truth = sample_data.get('ground_truth', '')
        gt_bboxes = parse_ground_truth(ground_truth)
        augmentation_data = sample_data.get('augmentation', {})
        
        hungarian_bboxes = BBoxFusionStrategies.strategy_hungarian_matching(
            augmentation_data, use_median=True, 
            return_with_confidence=True, gt_bboxes=gt_bboxes
        )
        strategy_results[sample_key] = {
            'image_path': image_path,
            'ground_truth': ground_truth,
            'answer': format_bbox_answer(hungarian_bboxes, include_confidence=True),
            'results_with_confidence': hungarian_bboxes
        }
        
        processed_count += 1
    
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    output_data = {
        'timestamp': timestamp,
        'data_path': data_path,
        'prompt': prompt,
        'fusion_strategy': 'hungarian',
        'total_samples': total_samples,
        'processed_samples': processed_count,
        'results': strategy_results
    }
    
    output_filename = f"{model_name}_RHC_run1.json"
    output_path = os.path.join(output_folder, output_filename)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    return output_path


if __name__ == '__main__':
    Path(OUTPUT_FOLDER).mkdir(parents=True, exist_ok=True)
    
    model_folders = [d for d in os.listdir(RES_FOLDER) 
                     if os.path.isdir(os.path.join(RES_FOLDER, d))]
    
    print(f"\nFound {len(model_folders)} model folders")
    print("="*80)
    
    total_files_generated = 0
    
    for model_name in sorted(model_folders):
        model_path = os.path.join(RES_FOLDER, model_name)
        json_files = sorted([f for f in os.listdir(model_path) if f.endswith('.json')])
        
        if not json_files:
            print(f"\n⚠️  No JSON files in {model_name}, skipping")
            continue
        
        print(f"\nProcessing {model_name}")
        print(f"  Found {len(json_files)} JSON files")
        print("-"*80)
        
        model_output_folder = os.path.join(OUTPUT_FOLDER, model_name)
        
        for json_file in json_files:
            result_json = os.path.join(model_path, json_file)
            
            try:
                output_path = process_and_save_hungarian(
                    result_json_path=result_json,
                    output_folder=model_output_folder,
                    model_name=model_name
                )
                
                print(f"  ✅ Done: {json_file}")
                print(f"      -> {os.path.basename(output_path)}")
                total_files_generated += 1
                
            except Exception as e:
                print(f"  ❌ Error: {json_file}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print("\n" + "="*80)
    print(f"✅ Completed! Generated {total_files_generated} JSON files")
    print(f"   Output: {OUTPUT_FOLDER}")
    print("="*80)
