
import json
import re
from typing import List, Dict, Tuple
import numpy as np
from pathlib import Path
from collections import defaultdict


def calculate_iou(bbox1: List[int], bbox2: List[int]) -> float:
    """Calculate Intersection over Union (IoU) of two bboxes.
    
    Args:
        bbox1: [x1, y1, x2, y2]
        bbox2: [x1, y1, x2, y2]
    
    Returns:
        IoU value (0-1)
    """
    x1_min, y1_min, x1_max, y1_max = bbox1
    x2_min, y2_min, x2_max, y2_max = bbox2
    
    # Calculate intersection
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
        return 0.0
    
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    
    # Calculate union
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - inter_area
    
    if union_area == 0:
        return 0.0
    
    iou = inter_area / union_area
    return iou




def parse_boxes_from_output(text):
    """Parse all bbox_2d and label from model output robustly."""
    if not text or text.strip() == "":
        return [{"label": "None", "bbox_2d": [0, 0, 0, 0]}]
    results = []

    # 1. Try direct JSON parsing (replace single quotes with double quotes)
    cleaned_text = re.sub(r'<[^>]*>', '', text)
    cleaned_text = re.sub(r'```json\s*', '', cleaned_text)
    cleaned_text = re.sub(r'```\s*$', '', cleaned_text)
    cleaned_text = cleaned_text.strip()
    try:
        json_data = json.loads(cleaned_text)
        if isinstance(json_data, list):
            for item in json_data:
                if isinstance(item, dict) and "bbox_2d" in item and "label" in item:
                    results.append({"label": item["label"], "bbox_2d": item["bbox_2d"]})
        if results:
            return results
    except Exception:
        # Try replacing single quotes with double quotes
        try:
            json_data = json.loads(cleaned_text.replace("'", '"'))
            if isinstance(json_data, list):
                for item in json_data:
                    if isinstance(item, dict) and "bbox_2d" in item and "label" in item:
                        results.append({"label": item["label"], "bbox_2d": item["bbox_2d"]})
            if results:
                return results
        except Exception:
            pass

    # 2. Extract all bbox_2d and label using regex (order independent)
    pattern = r'"bbox_2d"\s*:\s*\[\s*([^\]]+)\s*\][^}]*"label"\s*:\s*"([^"]+)"'
    matches = re.findall(pattern, text)
    for bbox_str, label in matches:
        try:
            bbox_2d = [int(x.strip()) for x in bbox_str.split(',')]
            if len(bbox_2d) == 4:
                results.append({"label": label, "bbox_2d": bbox_2d})
        except Exception:
            continue

    # 3. Try label first, then bbox_2d pattern
    pattern2 = r'"label"\s*:\s*"([^"]+)"[^}]*"bbox_2d"\s*:\s*\[\s*([^\]]+)\s*\]'
    matches2 = re.findall(pattern2, text)
    for label, bbox_str in matches2:
        try:
            bbox_2d = [int(x.strip()) for x in bbox_str.split(',')]
            if len(bbox_2d) == 4:
                results.append({"label": label, "bbox_2d": bbox_2d})
        except Exception:
            continue

    return results if results else [{"label": "None", "bbox_2d": [0, 0, 0, 0]}]

def parse_ground_truth(label_str: str) -> List[List[int]]:
    """Extract bboxes from ground truth label string.
    
    Args:
        label_str: String like "[[133, 0, 259, 156]]"
    
    Returns:
        List of bboxes [[x1, y1, x2, y2], ...]
    """
    try:
        # Convert string to list
        boxes = json.loads(label_str)
        if isinstance(boxes, list) and len(boxes) > 0:
            return boxes
        return []
    except:
        return []


def compute_best_iou(pred_boxes: List[List[int]], gt_boxes: List[List[int]]) -> float:
    """Compute best IoU between prediction and ground truth boxes.
    
    Args:
        pred_boxes: Predicted bboxes
        gt_boxes: Ground truth bboxes
    
    Returns:
        Best IoU value
    """
    if not gt_boxes or not pred_boxes:
        return 0.0
    
    best_iou = 0.0
    for pred_box in pred_boxes:
        for gt_box in gt_boxes:
            iou = calculate_iou(pred_box, gt_box)
            best_iou = max(best_iou, iou)
    
    return best_iou


def compute_precision_recall(pred_boxes: List[List[int]], 
                             gt_boxes: List[List[int]], 
                             iou_threshold: float = 0.5) -> Tuple[float, float]:
    """Compute precision and recall at given IoU threshold.
    
    Args:
        pred_boxes: Predicted bboxes
        gt_boxes: Ground truth bboxes
        iou_threshold: IoU threshold
    
    Returns:
        (precision, recall) tuple
    """
    if not gt_boxes and not pred_boxes:
        return 1.0, 1.0
    
    if not gt_boxes:
        return 0.0, 0.0
    
    if not pred_boxes:
        return 0.0, 0.0
    
    # Greedy matching
    matched_gts = set()
    tp = 0
    
    for pred_box in pred_boxes:
        best_iou = 0.0
        best_gt_idx = -1
        
        for gt_idx, gt_box in enumerate(gt_boxes):
            if gt_idx in matched_gts:
                continue
            
            iou = calculate_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        if best_iou >= iou_threshold and best_gt_idx != -1:
            tp += 1
            matched_gts.add(best_gt_idx)
    
    precision = tp / len(pred_boxes) if pred_boxes else 0.0
    recall = tp / len(gt_boxes) if gt_boxes else 0.0
    
    return precision, recall


def _compute_repeat_averages(all_results: Dict) -> Dict:
    """Compute average metrics for repeated experiments (detect repeat_n pattern).
    
    Args:
        all_results: All results dictionary
    
    Returns:
        Averaged results dictionary
    """
    # Group results by base name
    groups = defaultdict(list)
    
    for filename, metrics in all_results.items():
        # Extract base name (remove repeat_n suffix)
        if 'repeat_' in filename:
            base_name = filename.rsplit('_repeat_', 1)[0]
        else:
            base_name = filename.rsplit('.json', 1)[0]
        
        groups[base_name].append((filename, metrics))
    
    # Compute average for each group
    averaged_results = {}
    
    for base_name, group in groups.items():
        if len(group) == 1:
            # Only one result, use directly
            averaged_results[group[0][0]] = group[0][1]
        else:
            # Multiple results, compute average
            avg_metrics = _average_metrics(group)
            avg_filename = f"{base_name}_avg.json"
            averaged_results[avg_filename] = avg_metrics
    
    return averaged_results


def _average_metrics(metric_list: List[Tuple[str, Dict]]) -> Dict:
    """Compute average of multiple metrics.
    
    Args:
        metric_list: [(filename, metrics), ...] list
    
    Returns:
        Averaged metrics dictionary
    """
    all_ious = []
    all_precisions_025 = []
    all_recalls_025 = []
    all_f1_scores_025 = []
    all_precisions_050 = []
    all_recalls_050 = []
    all_f1_scores_050 = []
    all_precisions_075 = []
    all_recalls_075 = []
    all_f1_scores_075 = []
    all_map_25 = []
    all_map_50 = []
    all_map_75 = []
    all_map = []
    
    for _, metrics in metric_list:
        all_ious.append(metrics['iou'])
        all_precisions_025.append(metrics['iou_at_0.25']['precision'])
        all_recalls_025.append(metrics['iou_at_0.25']['recall'])
        all_f1_scores_025.append(metrics['iou_at_0.25']['f1_score'])
        all_precisions_050.append(metrics['iou_at_0.50']['precision'])
        all_recalls_050.append(metrics['iou_at_0.50']['recall'])
        all_f1_scores_050.append(metrics['iou_at_0.50']['f1_score'])
        all_precisions_075.append(metrics['iou_at_0.75']['precision'])
        all_recalls_075.append(metrics['iou_at_0.75']['recall'])
        all_f1_scores_075.append(metrics['iou_at_0.75']['f1_score'])
        all_map_25.append(metrics['mAP']['mAP@25'])
        all_map_50.append(metrics['mAP']['mAP@50'])
        all_map_75.append(metrics['mAP']['mAP@75'])
        all_map.append(metrics['mAP']['mAP'])
    
    return {
        'iou': np.mean(all_ious),
        'iou_at_0.25': {
            'precision': np.mean(all_precisions_025),
            'recall': np.mean(all_recalls_025),
            'f1_score': np.mean(all_f1_scores_025),
        },
        'iou_at_0.50': {
            'precision': np.mean(all_precisions_050),
            'recall': np.mean(all_recalls_050),
            'f1_score': np.mean(all_f1_scores_050),
        },
        'iou_at_0.75': {
            'precision': np.mean(all_precisions_075),
            'recall': np.mean(all_recalls_075),
            'f1_score': np.mean(all_f1_scores_075),
        },
        'mAP': {
            'mAP@25': np.mean(all_map_25),
            'mAP@50': np.mean(all_map_50),
            'mAP@75': np.mean(all_map_75),
            'mAP': np.mean(all_map)
        },
        'num_samples': metric_list[0][1].get('num_samples', 0)
    }





def evaluate_results(result_json_files: List[str], 
                    ground_truth_file: str,
                    output_file: str = None,
                    average: bool = False) -> Dict:
    """Evaluate multiple result files.
    
    Args:
        result_json_files: List of result JSON file paths
        ground_truth_file: GT JSON file path (NOVA_test_len_806.json)
        output_file: Output file path (optional)
        average: Whether to average results (detect repeat_n pattern)
    
    Returns:
        Dictionary with all evaluation metrics
    """
    
    # Load GT
    print(f"Loading ground truth from {ground_truth_file}...")
    with open(ground_truth_file, 'r') as f:
        gt_data = json.load(f)
    
    # Build GT dict: sample_id -> GT answer
    gt_dict = {}
    for idx, sample in enumerate(gt_data):
        if not sample or 'messages' not in sample:
            gt_dict[idx] = None
            continue
        
        # Get answer from assistant message
        assistant_msg = None
        for msg in sample.get('messages', []):
            if msg.get('role') == 'assistant':
                assistant_msg = msg.get('content', '')
                break
        
        gt_dict[idx] = assistant_msg
    
    print(f"Loaded {len([x for x in gt_dict.values() if x is not None])} GT samples\n")
    
    # Evaluate each result file
    all_results = {}
    
    for result_file in result_json_files:
        print(f"Evaluating {Path(result_file).name}...")
        
        with open(result_file, 'r') as f:
            result_data = json.load(f)
        
        # Compute metrics
        metrics = compute_metrics(result_data, gt_dict)
        # Use full path as key to prevent conflicts
        all_results[str(result_file)] = metrics
        
        print(f"  Mean IoU: {metrics['iou']:.4f}")
        print(f"  IoU@0.25 - Precision: {metrics['iou_at_0.25']['precision']:.4f}, Recall: {metrics['iou_at_0.25']['recall']:.4f}, F1: {metrics['iou_at_0.25']['f1_score']:.4f}")
        print(f"  IoU@0.50 - Precision: {metrics['iou_at_0.50']['precision']:.4f}, Recall: {metrics['iou_at_0.50']['recall']:.4f}, F1: {metrics['iou_at_0.50']['f1_score']:.4f}")
        print(f"  IoU@0.75 - Precision: {metrics['iou_at_0.75']['precision']:.4f}, Recall: {metrics['iou_at_0.75']['recall']:.4f}, F1: {metrics['iou_at_0.75']['f1_score']:.4f}")
        print(f"  mAP@0.50: {metrics['mAP']['mAP@50']:.4f}, mAP@0.75: {metrics['mAP']['mAP@75']:.4f}, mAP: {metrics['mAP']['mAP']:.4f}\n")
    
    # If average mode enabled, compute average for each experiment
    if average:
        all_results = _compute_repeat_averages(all_results)
    
    print("\n" + "="*100)
    print("Summary Results @ IoU 0.25")
    print("="*100)
    
    summary_025 = {'precision': [], 'recall': [], 'f1_score': [], 'mAP@25': []}
    for filename, metrics in sorted(all_results.items()):
        m = metrics['iou_at_0.25']
        is_prompt_avg = '_avg.json' in filename
        marker = " (AVG)" if is_prompt_avg else ""
        mAP_25 = metrics['mAP']['mAP@25'] if 'mAP' in metrics else 0.0
        print(f"{filename:50s} | P: {m['precision']:.4f} | R: {m['recall']:.4f} | F1: {m['f1_score']:.4f} | mAP: {mAP_25:.4f}{marker}")
        summary_025['precision'].append(m['precision'])
        summary_025['recall'].append(m['recall'])
        summary_025['f1_score'].append(m['f1_score'])
        summary_025['mAP@25'].append(mAP_25)
    print("-"*100)
    print(f"Average @0.25    | P: {np.mean(summary_025['precision']):.4f} | R: {np.mean(summary_025['recall']):.4f} | F1: {np.mean(summary_025['f1_score']):.4f} | mAP: {np.mean(summary_025['mAP@25']):.4f}")
    
    print("\n" + "="*100)
    print("Summary Results @ IoU 0.50 (with mAP)")
    print("="*100)
    
    summary_050 = {'precision': [], 'recall': [], 'f1_score': [], 'mAP@50': []}
    for filename, metrics in sorted(all_results.items()):
        m = metrics['iou_at_0.50']
        is_prompt_avg = '_avg.json' in filename
        marker = " (AVG)" if is_prompt_avg else ""
        mAP_50 = metrics['mAP']['mAP@50']
        print(f"{filename:50s} | P: {m['precision']:.4f} | R: {m['recall']:.4f} | F1: {m['f1_score']:.4f} | mAP: {mAP_50:.4f}{marker}")
        summary_050['precision'].append(m['precision'])
        summary_050['recall'].append(m['recall'])
        summary_050['f1_score'].append(m['f1_score'])
        summary_050['mAP@50'].append(mAP_50)
    print("-"*100)
    print(f"Average @0.50    | P: {np.mean(summary_050['precision']):.4f} | R: {np.mean(summary_050['recall']):.4f} | F1: {np.mean(summary_050['f1_score']):.4f} | mAP: {np.mean(summary_050['mAP@50']):.4f}")
    
    print("\n" + "="*100)
    print("Summary Results @ IoU 0.75 (with mAP)")
    print("="*100)
    
    summary_075 = {'precision': [], 'recall': [], 'f1_score': [], 'mAP@75': []}
    for filename, metrics in sorted(all_results.items()):
        m = metrics['iou_at_0.75']
        is_prompt_avg = '_avg.json' in filename
        marker = " (AVG)" if is_prompt_avg else ""
        mAP_75 = metrics['mAP']['mAP@75']
        print(f"{filename:50s} | P: {m['precision']:.4f} | R: {m['recall']:.4f} | F1: {m['f1_score']:.4f} | mAP: {mAP_75:.4f}{marker}")
        summary_075['precision'].append(m['precision'])
        summary_075['recall'].append(m['recall'])
        summary_075['f1_score'].append(m['f1_score'])
        summary_075['mAP@75'].append(mAP_75)
    print("-"*100)
    print(f"Average @0.75    | P: {np.mean(summary_075['precision']):.4f} | R: {np.mean(summary_075['recall']):.4f} | F1: {np.mean(summary_075['f1_score']):.4f} | mAP: {np.mean(summary_075['mAP@75']):.4f}")
    
    # Save results
    if output_file:
        with open(output_file, 'w') as f:
            json.dump({
                'individual_results': all_results,
                'average_metrics': {
                    'iou_at_0.25': {
                        'precision': float(np.mean(summary_025['precision'])),
                        'recall': float(np.mean(summary_025['recall'])),
                        'f1_score': float(np.mean(summary_025['f1_score']))
                    },
                    'iou_at_0.50': {
                        'precision': float(np.mean(summary_050['precision'])),
                        'recall': float(np.mean(summary_050['recall'])),
                        'f1_score': float(np.mean(summary_050['f1_score'])),
                        'mAP@50': float(np.mean(summary_050['mAP@50']))
                    },
                    'iou_at_0.75': {
                        'precision': float(np.mean(summary_075['precision'])),
                        'recall': float(np.mean(summary_075['recall'])),
                        'f1_score': float(np.mean(summary_075['f1_score'])),
                        'mAP@75': float(np.mean(summary_075['mAP@75']))
                    },
                    'mAP_overall': {
                        'mAP@50': float(np.mean(summary_050['mAP@50'])),
                        'mAP@75': float(np.mean(summary_075['mAP@75'])),
                        'mAP_avg': float((np.mean(summary_050['mAP@50']) + np.mean(summary_075['mAP@75'])) / 2)
                    }
                }
            }, f, indent=2)
        print(f"\nResults saved to {output_file}")
    
    return all_results


def compute_metrics(result_data: Dict, gt_dict: Dict) -> Dict:
    """Compute metrics for a single result file.
    
    Args:
        result_data: Result JSON data
        gt_dict: GT dictionary (sample_id -> GT answer)
    
    Returns:
        Dictionary with metrics
    """
    
    ious = []
    all_predictions = []
    all_ground_truths = []
    
    # For three different IoU thresholds
    precisions_025 = []
    recalls_025 = []
    f1_scores_025 = []
    
    precisions_050 = []
    recalls_050 = []
    f1_scores_050 = []
    
    precisions_075 = []
    recalls_075 = []
    f1_scores_075 = []
    
    results = result_data.get('results', {})
    
    for sample_id_str, result in results.items():
        # Extract sample ID
        try:
            sample_id = int(sample_id_str.split('_')[-1])
        except:
            continue
        
        # Get prediction answer
        pred_answer = result.get('answer', '')
        pred_boxes = parse_boxes_from_output(pred_answer)
        # Ignore label, only keep bbox
        pred_boxes = [item['bbox_2d'] for item in pred_boxes if isinstance(item['bbox_2d'], list) and len(item['bbox_2d']) == 4]
        
        # Get GT answer
        gt_answer = gt_dict.get(sample_id)
        if gt_answer is None:
            continue
        
        gt_boxes = parse_boxes_from_output(gt_answer)
        # Ignore label, only keep bbox
        gt_boxes = [item['bbox_2d'] for item in gt_boxes if isinstance(item['bbox_2d'], list) and len(item['bbox_2d']) == 4]
        
        # Compute IoU
        iou_score = compute_best_iou(pred_boxes, gt_boxes)
        ious.append(iou_score)
        
        # Collect data for mAP calculation
        all_predictions.append(pred_boxes)
        all_ground_truths.append(gt_boxes)
        
        # Compute IoU@0.25 Precision and Recall
        precision_025, recall_025 = compute_precision_recall(pred_boxes, gt_boxes, iou_threshold=0.25)
        precisions_025.append(precision_025)
        recalls_025.append(recall_025)
        if precision_025 + recall_025 > 0:
            f1_025 = 2 * (precision_025 * recall_025) / (precision_025 + recall_025)
        else:
            f1_025 = 0.0
        f1_scores_025.append(f1_025)
        
        # Compute IoU@0.50 Precision and Recall
        precision_050, recall_050 = compute_precision_recall(pred_boxes, gt_boxes, iou_threshold=0.50)
        precisions_050.append(precision_050)
        recalls_050.append(recall_050)
        if precision_050 + recall_050 > 0:
            f1_050 = 2 * (precision_050 * recall_050) / (precision_050 + recall_050)
        else:
            f1_050 = 0.0
        f1_scores_050.append(f1_050)
        
        # Compute IoU@0.75 Precision and Recall
        precision_075, recall_075 = compute_precision_recall(pred_boxes, gt_boxes, iou_threshold=0.75)
        precisions_075.append(precision_075)
        recalls_075.append(recall_075)
        if precision_075 + recall_075 > 0:
            f1_075 = 2 * (precision_075 * recall_075) / (precision_075 + recall_075)
        else:
            f1_075 = 0.0
        f1_scores_075.append(f1_075)
    
    # Compute mAP at different thresholds
    mAP_25 = calculate_map(all_predictions, all_ground_truths, iou_threshold=0.25)
    mAP_50 = calculate_map(all_predictions, all_ground_truths, iou_threshold=0.50)
    mAP_75 = calculate_map(all_predictions, all_ground_truths, iou_threshold=0.75)
    
    mAP_results = {
        'mAP@25': mAP_25,
        'mAP@50': mAP_50,
        'mAP@75': mAP_75,
        'mAP': np.mean([mAP_25, mAP_50, mAP_75])
    }
    
    return {
        'iou': np.mean(ious) if ious else 0.0,
        'iou_at_0.25': {
            'precision': np.mean(precisions_025) if precisions_025 else 0.0,
            'recall': np.mean(recalls_025) if recalls_025 else 0.0,
            'f1_score': np.mean(f1_scores_025) if f1_scores_025 else 0.0,
        },
        'iou_at_0.50': {
            'precision': np.mean(precisions_050) if precisions_050 else 0.0,
            'recall': np.mean(recalls_050) if recalls_050 else 0.0,
            'f1_score': np.mean(f1_scores_050) if f1_scores_050 else 0.0,
        },
        'iou_at_0.75': {
            'precision': np.mean(precisions_075) if precisions_075 else 0.0,
            'recall': np.mean(recalls_075) if recalls_075 else 0.0,
            'f1_score': np.mean(f1_scores_075) if f1_scores_075 else 0.0,
        },
        'mAP': mAP_results,
        'num_samples': len(ious)
    }

def calculate_map(predictions_list: List[List[List[int]]], 
                  ground_truths_list: List[List[List[int]]], 
                  iou_threshold: float = 0.5) -> float:
    """Calculate mAP (Mean Average Precision).
    
    Args:
        predictions_list: Predicted bboxes [[[x1, y1, x2, y2], ...], ...]
        ground_truths_list: GT bboxes [[[x1, y1, x2, y2], ...], ...]
        iou_threshold: IoU threshold (default 0.5 for mAP50)
    
    Returns:
        mAP value (0-1)
    """
    if len(predictions_list) == 0 or len(ground_truths_list) == 0:
        return 0.0
    
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    # For each image compute metrics
    for predictions, ground_truths in zip(predictions_list, ground_truths_list):
        if len(ground_truths) == 0:
            total_fp += len(predictions)
            continue
        
        if len(predictions) == 0:
            total_fn += len(ground_truths)
            continue
        
        # Greedy matching: find highest IoU GT for each prediction
        matched_gts = set()
        
        for pred in predictions:
            best_iou = 0.0
            best_gt_idx = -1
            
            for gt_idx, gt in enumerate(ground_truths):
                if gt_idx in matched_gts:
                    continue
                
                iou = calculate_iou(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = gt_idx
            
            # TP if IoU > threshold, else FP
            if best_iou >= iou_threshold:
                total_tp += 1
                matched_gts.add(best_gt_idx)
            else:
                total_fp += 1
        
        # Unmatched ground truths are FN
        total_fn += len(ground_truths) - len(matched_gts)
    
    # Compute precision and recall
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    
    # mAP is harmonic mean of precision and recall
    if precision + recall == 0:
        return 0.0
    
    map_score = 2 * (precision * recall) / (precision + recall)
    return map_score
