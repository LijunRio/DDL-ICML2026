__all__ = [
    'calculate_iou',
    'parse_boxes_from_output',
    'parse_ground_truth',
    'calculate_map',
    'calculate_map50',
    'calculate_map30',
]



import json
import re
from typing import List


def calculate_iou(bbox1: List[int], bbox2: List[int]) -> float:
    """
    Calculate IoU (Intersection over Union) of two bounding boxes
    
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


# def parse_boxes_from_output(output: str) -> List[List[int]]:
#     """
#     从模型输出中提取边界框
    
#     Args:
#         output: 模型生成的文本
    
#     Returns:
#         [[x1, y1, x2, y2], ...] 形式的边界框列表
#     """
#     try:
#         # 移除代码块标记
#         text = re.sub(r'```json\s*', '', output)
#         text = re.sub(r'```+\s*', '', text)
        
#         # 尝试提取 JSON
#         json_match = re.search(r'\[.*\]', text, re.DOTALL)
#         if not json_match:
#             return []
        
#         json_str = json_match.group(0)
#         data = json.loads(json_str)
        
#         boxes = []
#         if isinstance(data, list):
#             for item in data:
#                 if isinstance(item, dict) and 'bbox_2d' in item:
#                     bbox = item['bbox_2d']
#                     if len(bbox) == 4 and all(isinstance(x, (int, float)) for x in bbox):
#                         boxes.append([int(x) for x in bbox])
#                 elif isinstance(item, list) and len(item) == 4:
#                     boxes.append([int(x) for x in item])
        
#         return boxes
#     except:
#         return []



# def parse_boxes_from_output(text):
#     """Extract findings and bounding boxes from prediction text"""
#     if not text or text.strip() == "":
#         return [{"label": "None", "bbox_2d": [0, 0, 0, 0]}]
    
#     results = []
    

#     # Method 1: Try parsing entire text as JSON array
#     try:
#         cleaned_text = re.sub(r'<[^>]*>', '', text)  # Remove HTML tags
#         cleaned_text = re.sub(r'```json\s*', '', cleaned_text)  # Remove json code block start
#         cleaned_text = re.sub(r'```\s*$', '', cleaned_text)  # Remove code block end
#         cleaned_text = cleaned_text.strip()
        
#         json_data = json.loads(cleaned_text)
#         if isinstance(json_data, list):
#             for item in json_data:
#                 if isinstance(item, dict) and 'label' in item and 'bbox_2d' in item:
#                     results.append({
#                         "label": item['label'],
#                         "bbox_2d": item['bbox_2d']
#                     })
#         if results:
#             return results
#     except (json.JSONDecodeError, ValueError):
#         pass
    
#     # text = cleaned_text
#     # Method 2: Regex pattern for {"bbox_2d": [...], "label": "..."}
#     object_pattern = r'\{\s*"bbox_2d"\s*:\s*\[\s*([^\]]+)\s*\]\s*,\s*"label"\s*:\s*"([^"]+)"\s*\}'
#     matches = re.findall(object_pattern, text)
#     for match in matches:
#         bbox_str, label = match
#         try:
#             bbox_2d = [int(x.strip()) for x in bbox_str.split(',')]
#             if len(bbox_2d) == 4:
#                 results.append({"label": label, "bbox_2d": bbox_2d})
#         except ValueError:
#             continue
    
#     if results:
#         return results
    
    
#     # Method 3: Regex pattern for "label": "...", "bbox_2d": [...]
#     pattern = r'"label"\s*:\s*"([^"]+)"\s*,\s*"bbox_2d"\s*:\s*\[\s*([^\]]+)\s*\]'
#     matches = re.findall(pattern, text)
#     for match in matches:
#         label, bbox_str = match
#         try:
#             bbox_2d = [int(x.strip()) for x in bbox_str.split(',')]
#             if len(bbox_2d) == 4:
#                 results.append({"label": label, "bbox_2d": bbox_2d})
#         except ValueError:
#             continue
#     # import pdb; pdb.set_trace()
#     # If no valid extractions found, return default no_output
#     return results if results else [{"label": "None", "bbox_2d": [0, 0, 0, 0] }]


def parse_boxes_from_output(text):
    """Extract all bbox_2d and label more robustly from model output"""
    if not text or text.strip() == "":
        return [{"label": "None", "bbox_2d": [0, 0, 0, 0]}]
    results = []

    # 1. Try direct JSON parsing (first replace single quotes with double quotes)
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
        # Try replacing single quotes with double quotes then parse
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

    # 2. Use regex to extract all bbox_2d and label (không yêu cầu thứ tự)
    pattern = r'"bbox_2d"\s*:\s*\[\s*([^\]]+)\s*\][^}]*"label"\s*:\s*"([^"]+)"'
    matches = re.findall(pattern, text)
    for bbox_str, label in matches:
        try:
            bbox_2d = [int(x.strip()) for x in bbox_str.split(',')]
            if len(bbox_2d) == 4:
                results.append({"label": label, "bbox_2d": bbox_2d})
        except Exception:
            continue

    # 3. Try label first, then bbox_2d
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
    """
    Extract bounding boxes from ground truth label string
    
    Args:
        label_str: String like "[[133, 0, 259, 156]]"
    
    Returns:
        List of bounding boxes in format [[x1, y1, x2, y2], ...]
    """
    try:
        # 将字符串转换为列表
        boxes = json.loads(label_str)
        if isinstance(boxes, list) and len(boxes) > 0:
            return boxes
        return []
    except:
        return []


def calculate_map(predictions_list: List[List[List[int]]], 
                  ground_truths_list: List[List[List[int]]], 
                  iou_threshold: float = 0.5) -> float:
    """
    Calculate mAP (Mean Average Precision)
    
    Args:
        predictions_list: List of prediction bounding boxes [[[x1, y1, x2, y2], ...], ...]
        ground_truths_list: List of ground truth bounding boxes [[[x1, y1, x2, y2], ...], ...]
        iou_threshold: IoU threshold, default 0.5 (mAP50), can be 0.3 (mAP30) etc.
    
    Returns:
        mAP value (0-1)
    """
    if len(predictions_list) == 0 or len(ground_truths_list) == 0:
        return 0.0
    
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    # For each image calculate
    for predictions, ground_truths in zip(predictions_list, ground_truths_list):
        if len(ground_truths) == 0:
            total_fp += len(predictions)
            continue
        
        if len(predictions) == 0:
            total_fn += len(ground_truths)
            continue
        
        # Greedy matching: for each prediction, find highest IoU ground truth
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
            
            # If IoU > threshold then TP, else FP
            if best_iou >= iou_threshold:
                total_tp += 1
                matched_gts.add(best_gt_idx)
            else:
                total_fp += 1
        
        # Unmatched ground truths are FN
        total_fn += len(ground_truths) - len(matched_gts)
    
    # Calculate precision and recall
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    
    # mAP takes harmonic mean of precision and recall
    if precision + recall == 0:
        return 0.0
    
    map_score = 2 * (precision * recall) / (precision + recall)
    return map_score


def calculate_map50(predictions_list: List[List[List[int]]], 
                    ground_truths_list: List[List[List[int]]]) -> float:
    """Calculate mAP50 (IoU=0.5)"""
    return calculate_map(predictions_list, ground_truths_list, iou_threshold=0.5)


def calculate_map30(predictions_list: List[List[List[int]]], 
                    ground_truths_list: List[List[List[int]]]) -> float:
    """Calculate mAP30 (IoU=0.3)"""
    return calculate_map(predictions_list, ground_truths_list, iou_threshold=0.3)
