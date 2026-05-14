"""
Evaluator module
"""

import json
from typing import Dict, List, Tuple, Optional

from modules.evluate import calculate_map
from modules.utils import get_image_size
from modules.logger import get_logger

logger = get_logger(__name__)


class Evaluator:
    """Evaluate model outputs"""
    
    def __init__(self):
        """Initialize evaluator"""
        self.image_size_cache = {}
    
    def extract_ground_truth(self, sample: Dict) -> List[List[int]]:
        """Extract ground truth bounding boxes from sample"""
        try:
            if 'messages' in sample:
                for msg in sample['messages']:
                    if msg.get('role') == 'assistant':
                        content = msg.get('content', '')
                        if isinstance(content, str):
                            try:
                                data = json.loads(content)
                                if isinstance(data, list):
                                    return data
                            except:
                                pass
            
            # If there's a gt field
            if 'gt' in sample:
                gt = sample['gt']
                # If gt is a JSON string, parse it
                if isinstance(gt, str):
                    try:
                        gt = json.loads(gt)
                    except:
                        pass
                if isinstance(gt, list):
                    return gt
            
            return []
        except Exception as e:
            print(f"⚠️ Failed to extract ground truth: {e}")
            return []
    
    def normalize_bbox(self, bbox: List[int], image_width: int = 476,
                      image_height: int = 476) -> List[int]:
        """Convert normalized coordinates (0-1000) to pixel coordinates"""
        x1, y1, x2, y2 = bbox
        pixel_bbox = [
            int(x1 * image_width / 1000),
            int(y1 * image_height / 1000),
            int(x2 * image_width / 1000),
            int(y2 * image_height / 1000)
        ]
        return pixel_bbox
    
    def get_image_size(self, image_path: str, path_from: Optional[str] = None,
                      path_to: Optional[str] = None) -> Tuple[int, int]:
        """Get or retrieve cached image dimensions"""
        if image_path in self.image_size_cache:
            return self.image_size_cache[image_path]
        
        width, height = get_image_size(image_path, path_from, path_to)
        self.image_size_cache[image_path] = (width, height)
        return width, height
    
    def evaluate_batch(self, infer_results: List[Dict], coord_mode: str = 'pixel',
                      path_from: str = None, path_to: str = None) -> Tuple[List[float], List[Dict]]:
        """
        Evaluate inference results for a batch
        
        Args:
            infer_results: List of inference results
            coord_mode: Coordinate mode ('pixel' or 'normalize')
            path_from: Source path prefix
            path_to: Target path prefix
        
        Returns:
            (list of scores, list of errors)
        """
        scores = []
        errors = []
        
        # Statistics
        no_target_count = 0
        no_gt_count = 0
        zero_score_count = 0
        
        for result in infer_results:
            sample = result['sample']
            pred_boxes_raw = result['parsed_boxes']
            gt_boxes = self.extract_ground_truth(sample)
            
            # Convert pred_boxes format
            pred_boxes = []
            if isinstance(pred_boxes_raw, list):
                for item in pred_boxes_raw:
                    if isinstance(item, dict) and 'bbox_2d' in item:
                        bbox = item['bbox_2d']
                        if isinstance(bbox, list) and len(bbox) == 4:
                            pred_boxes.append(bbox)
                    elif isinstance(item, list) and len(item) == 4:
                        pred_boxes.append(item)
            
            # Check "no target" case
            if len(pred_boxes) == 0 and len(gt_boxes) == 0:
                no_target_count += 1
            elif len(gt_boxes) == 0:
                no_gt_count += 1
            
            # Coordinate conversion
            if coord_mode == 'normalize' and pred_boxes:
                img_width, img_height = self.get_image_size(
                    result['image_path'], path_from, path_to
                )
                pred_boxes = [
                    self.normalize_bbox(bbox, img_width, img_height)
                    for bbox in pred_boxes
                ]
            
            # Calculate mAP@0.5
            try:
                score = calculate_map([pred_boxes], [gt_boxes], iou_threshold=0.5)
            except Exception as e:
                score = 0.0
            
            if score == 0.0:
                zero_score_count += 1
            
            scores.append(score)
            
            # Evaluation logging
            logger.debug(f"Sample{result['sample_idx']}: {result['image_path']}")
            logger.debug(f"  Model output (first 200 chars): {result['answer'][:200]}")
            logger.debug(f"  Num pred boxes: {len(pred_boxes)}, coordinates: {pred_boxes[:3] if pred_boxes else 'None'}")
            logger.debug(f"  Num GT boxes: {len(gt_boxes)}, coordinates: {gt_boxes[:3] if gt_boxes else 'None'}")
            logger.debug(f"  mAP@0.5: {score:.4f}")
            
            # Error analysis
            if score < 0.2:
                error_info = {
                    'sample_idx': result['sample_idx'],
                    'image_path': result['image_path'],
                    'sample': result['sample'],
                    'pred_boxes': pred_boxes,
                    'gt_boxes': gt_boxes,
                    'score': score,
                    'error_type': self._classify_error(pred_boxes, gt_boxes)
                }
                errors.append(error_info)
        
        # Batch-level diagnostics
        batch_size = len(infer_results)
        if batch_size > 0:
            logger.debug(f"\n   Batch diagnostics:")
            logger.debug(f"     - Total samples: {batch_size}")
            logger.debug(f"     - Correct 'no target' prediction: {no_target_count}")
            logger.debug(f"     - Incorrect 'has target' (sample has no GT): {no_gt_count}")
            logger.debug(f"     - Zero score samples: {zero_score_count} ({100*zero_score_count/batch_size:.1f}%)")
            logger.debug(f"     - Low score samples (<0.2): {len(errors)} ({100*len(errors)/batch_size:.1f}%)")
        
        return scores, errors
    
    @staticmethod
    def _classify_error(pred_boxes: List, gt_boxes: List) -> str:
        """Classify error type"""
        if len(pred_boxes) == 0 and len(gt_boxes) > 0:
            return "missing_boxes"
        elif len(pred_boxes) > 0 and len(gt_boxes) == 0:
            return "false_positives"
        elif len(pred_boxes) > len(gt_boxes):
            return "too_many_boxes"
        else:
            return "misaligned_boxes"
    
    def select_worst_cases(self, errors: List[Dict], k: int = 20) -> List[Dict]:
        """Select worst k error samples"""
        if not errors:
            return []
        
        sorted_errors = sorted(errors, key=lambda x: x['score'])
        return sorted_errors[:min(k, len(sorted_errors))]
