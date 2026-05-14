import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float
    
    def to_array(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2])
    
    @classmethod
    def from_array(cls, arr: np.ndarray) -> 'BBox':
        return cls(arr[0], arr[1], arr[2], arr[3])


@dataclass
class AugmentationTransform:
    aug_type: str  # 'rotation', 'scale', 'crop', 'flip'
    params: Dict
    image: np.ndarray  # 增强后的图像
    transform_matrix: Optional[np.ndarray] = None  # 用于逆变换


class TTAAugmentor:
    def __init__(self, keep_original: bool = True):
        self.keep_original = keep_original
    
    def augment_image(self, image: np.ndarray) -> List[Tuple[np.ndarray, AugmentationTransform]]:
        augmented_images = []
        h, w = image.shape[:2]
        
        if self.keep_original:
            transform = AugmentationTransform(
                aug_type='original',
                params={},
                image=image.copy()
            )
            augmented_images.append((image.copy(), transform))
        
        for angle in [3, -3]:
            aug_img, transform = self._rotate_image(image, angle, h, w)
            augmented_images.append((aug_img, transform))
        
        for scale in [0.9, 1.1]:
            aug_img, transform = self._scale_image(image, scale, h, w)
            augmented_images.append((aug_img, transform))
        
        for tx, ty in [(20, 20), (-20, -20)]:  
            aug_img, transform = self._translate_image(image, tx, ty, h, w)
            augmented_images.append((aug_img, transform))
        
        aug_img, transform = self._flip_image(image, h, w)
        augmented_images.append((aug_img, transform))
        
        return augmented_images
    
    def _rotate_image(
        self,
        image: np.ndarray,
        angle: float,
        h: int,
        w: int
    ) -> Tuple[np.ndarray, AugmentationTransform]:

        center = (w / 2, h / 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        cos_angle = np.abs(rotation_matrix[0, 0])
        sin_angle = np.abs(rotation_matrix[0, 1])
        new_w = int((h * sin_angle) + (w * cos_angle))
        new_h = int((h * cos_angle) + (w * sin_angle))
        
        rotation_matrix[0, 2] += (new_w / 2) - center[0]
        rotation_matrix[1, 2] += (new_h / 2) - center[1]
        
        rotated = cv2.warpAffine(
            image,
            rotation_matrix,
            (new_w, new_h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        
        transform = AugmentationTransform(
            aug_type='rotation',
            params={'angle': angle, 'original_size': (h, w)},
            image=rotated,
            transform_matrix=rotation_matrix
        )
        
        return rotated, transform
    
    def _scale_image(
        self,
        image: np.ndarray,
        scale: float,
        h: int,
        w: int
    ) -> Tuple[np.ndarray, AugmentationTransform]:

        new_h = int(h * scale)
        new_w = int(w * scale)
        
        scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        if scale < 1.0:
            padded = np.full_like(image, 128)  
            start_y = (h - new_h) // 2
            start_x = (w - new_w) // 2
            padded[start_y:start_y + new_h, start_x:start_x + new_w] = scaled
            result = padded
            crop_offset = (start_x, start_y)
        else:
            start_y = (new_h - h) // 2
            start_x = (new_w - w) // 2
            result = scaled[start_y:start_y + h, start_x:start_x + w]
            crop_offset = (-start_x, -start_y)
        
        transform = AugmentationTransform(
            aug_type='scale',
            params={'scale': scale, 'original_size': (h, w), 'offset': crop_offset},
            image=result
        )
        
        return result, transform
    
    def _crop_image(
        self,
        image: np.ndarray,
        h: int,
        w: int,
        max_crop_ratio: float = 0.05
    ) -> Tuple[np.ndarray, AugmentationTransform]:
        crop_h = int(h * max_crop_ratio)
        crop_w = int(w * max_crop_ratio)
        
        top = np.random.randint(0, crop_h + 1)
        bottom = np.random.randint(0, crop_h + 1)
        left = np.random.randint(0, crop_w + 1)
        right = np.random.randint(0, crop_w + 1)
        
        cropped = image[top:h - bottom, left:w - right]
        new_h, new_w = cropped.shape[:2]
        
        padded = np.full_like(image, 128)  
        start_y = top
        start_x = left
        padded[start_y:start_y + new_h, start_x:start_x + new_w] = cropped
        
        transform = AugmentationTransform(
            aug_type='crop',
            params={
                'top': top,
                'bottom': bottom,
                'left': left,
                'right': right,
                'original_size': (h, w)
            },
            image=padded
        )
        
        return padded, transform
    
    def _translate_image(
        self,
        image: np.ndarray,
        tx: int,
        ty: int,
        h: int,
        w: int
    ) -> Tuple[np.ndarray, AugmentationTransform]:
       
        translation_matrix = np.float32([
            [1, 0, tx],
            [0, 1, ty]
        ])
        
        translated = cv2.warpAffine(
            image,
            translation_matrix,
            (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        
        transform = AugmentationTransform(
            aug_type='translate',
            params={'tx': tx, 'ty': ty, 'original_size': (h, w)},
            image=translated
        )
        
        return translated, transform
    
    def _flip_image(
        self,
        image: np.ndarray,
        h: int,
        w: int
    ) -> Tuple[np.ndarray, AugmentationTransform]:

        flipped = cv2.flip(image, 1) 
        
        transform = AugmentationTransform(
            aug_type='flip',
            params={'direction': 'horizontal', 'original_size': (h, w)},
            image=flipped
        )
        
        return flipped, transform
    
    
    def _transform_bboxes_forward(
        self,
        bboxes: List[Dict],
        transform: AugmentationTransform,
        orig_shape: Tuple[int, int]
    ) -> List[Dict]:
        if transform.aug_type == 'original':
            return bboxes
        
        elif transform.aug_type == 'rotation':
            return self._forward_rotation(bboxes, transform, orig_shape)
        
        elif transform.aug_type == 'scale':
            return self._forward_scale(bboxes, transform, orig_shape)
        
        elif transform.aug_type == 'translate':
            return self._forward_translate(bboxes, transform, orig_shape)
        
        elif transform.aug_type == 'flip':
            return self._forward_flip(bboxes, transform, orig_shape)
        
        else:
            return bboxes
    
    def _forward_rotation(
        self,
        bboxes: List[Dict],
        transform: AugmentationTransform,
        orig_shape: Tuple[int, int]
    ) -> List[Dict]:
        angle = transform.params['angle']
        h, w = orig_shape
        center = (w / 2, h / 2)
        
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        cos_angle = np.abs(rotation_matrix[0, 0])
        sin_angle = np.abs(rotation_matrix[0, 1])
        new_w = int((h * sin_angle) + (w * cos_angle))
        new_h = int((h * cos_angle) + (w * sin_angle))
        
        rotation_matrix[0, 2] += (new_w / 2) - center[0]
        rotation_matrix[1, 2] += (new_h / 2) - center[1]
        
        transformed_bboxes = []
        for bbox in bboxes:
            corners = np.array([
                [bbox['x1'], bbox['y1'], 1],
                [bbox['x2'], bbox['y1'], 1],
                [bbox['x2'], bbox['y2'], 1],
                [bbox['x1'], bbox['y2'], 1]
            ]).T
            
            transformed_corners = rotation_matrix @ corners

            new_x = transformed_corners[0]
            new_y = transformed_corners[1]
            
            new_x1 = np.clip(np.min(new_x), 0, new_w)
            new_y1 = np.clip(np.min(new_y), 0, new_h)
            new_x2 = np.clip(np.max(new_x), 0, new_w)
            new_y2 = np.clip(np.max(new_y), 0, new_h)
            
            if new_x2 > new_x1 and new_y2 > new_y1:
                transformed_bbox = bbox.copy()
                transformed_bbox.update({
                    'x1': float(new_x1),
                    'y1': float(new_y1),
                    'x2': float(new_x2),
                    'y2': float(new_y2)
                })
                transformed_bboxes.append(transformed_bbox)
        
        return transformed_bboxes
    
    def _forward_scale(
        self,
        bboxes: List[Dict],
        transform: AugmentationTransform,
        orig_shape: Tuple[int, int]
    ) -> List[Dict]:
        scale = transform.params['scale']
        offset = transform.params['offset']
        h, w = orig_shape
        
        transformed_bboxes = []
        for bbox in bboxes:
            new_x1 = bbox['x1'] * scale
            new_y1 = bbox['y1'] * scale
            new_x2 = bbox['x2'] * scale
            new_y2 = bbox['y2'] * scale

            new_x1 += offset[0]
            new_y1 += offset[1]
            new_x2 += offset[0]
            new_y2 += offset[1]
            
            new_x1 = np.clip(new_x1, 0, w)
            new_y1 = np.clip(new_y1, 0, h)
            new_x2 = np.clip(new_x2, 0, w)
            new_y2 = np.clip(new_y2, 0, h)
            
            if new_x2 > new_x1 and new_y2 > new_y1:
                transformed_bbox = bbox.copy()
                transformed_bbox.update({
                    'x1': float(new_x1),
                    'y1': float(new_y1),
                    'x2': float(new_x2),
                    'y2': float(new_y2)
                })
                transformed_bboxes.append(transformed_bbox)
        
        return transformed_bboxes
    
    def _forward_translate(
        self,
        bboxes: List[Dict],
        transform: AugmentationTransform,
        orig_shape: Tuple[int, int]
    ) -> List[Dict]:
        tx = transform.params['tx']
        ty = transform.params['ty']
        h, w = orig_shape
        
        transformed_bboxes = []
        for bbox in bboxes:
            new_x1 = bbox['x1'] + tx
            new_y1 = bbox['y1'] + ty
            new_x2 = bbox['x2'] + tx
            new_y2 = bbox['y2'] + ty
            
            new_x1 = np.clip(new_x1, 0, w)
            new_y1 = np.clip(new_y1, 0, h)
            new_x2 = np.clip(new_x2, 0, w)
            new_y2 = np.clip(new_y2, 0, h)
            
            if new_x2 > new_x1 and new_y2 > new_y1:
                transformed_bbox = bbox.copy()
                transformed_bbox.update({
                    'x1': float(new_x1),
                    'y1': float(new_y1),
                    'x2': float(new_x2),
                    'y2': float(new_y2)
                })
                transformed_bboxes.append(transformed_bbox)
        
        return transformed_bboxes
    
    def _forward_flip(
        self,
        bboxes: List[Dict],
        transform: AugmentationTransform,
        orig_shape: Tuple[int, int]
    ) -> List[Dict]:
        h, w = orig_shape
        
        transformed_bboxes = []
        for bbox in bboxes:
            new_x1 = w - bbox['x2']
            new_x2 = w - bbox['x1']
            new_y1 = bbox['y1']
            new_y2 = bbox['y2']
            
            transformed_bbox = bbox.copy()
            transformed_bbox.update({
                'x1': float(new_x1),
                'y1': float(new_y1),
                'x2': float(new_x2),
                'y2': float(new_y2)
            })
            transformed_bboxes.append(transformed_bbox)
        
        return transformed_bboxes
    
    def inverse_transform_bboxes(
        self,
        bboxes: List[Dict],
        transform: AugmentationTransform
    ) -> List[Dict]:
        if transform.aug_type == 'original':
            return bboxes
        
        elif transform.aug_type == 'rotation':
            return self._inverse_rotation(bboxes, transform)
        
        elif transform.aug_type == 'scale':
            return self._inverse_scale(bboxes, transform)
        
        elif transform.aug_type == 'translate':
            return self._inverse_translate(bboxes, transform)
        
        elif transform.aug_type == 'flip':
            return self._inverse_flip(bboxes, transform)
        
        else:
            return bboxes
    
    def _inverse_rotation(
        self,
        bboxes: List[Dict],
        transform: AugmentationTransform
    ) -> List[Dict]:
        angle = transform.params['angle']
        orig_h, orig_w = transform.params['original_size']
        
        center = (orig_w / 2, orig_h / 2)
        inverse_rotation_matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)
        
        cos_angle = np.abs(np.cos(np.radians(angle)))
        sin_angle = np.abs(np.sin(np.radians(angle)))
        new_w = int((orig_h * sin_angle) + (orig_w * cos_angle))
        new_h = int((orig_h * cos_angle) + (orig_w * sin_angle))
        new_center = (new_w / 2, new_h / 2)
        
        inverse_rotation_matrix[0, 2] += center[0] - new_center[0]
        inverse_rotation_matrix[1, 2] += center[1] - new_center[1]
        
        inverse_bboxes = []
        for bbox in bboxes:
            corners = np.array([
                [bbox['x1'], bbox['y1'], 1],
                [bbox['x2'], bbox['y1'], 1],
                [bbox['x2'], bbox['y2'], 1],
                [bbox['x1'], bbox['y2'], 1]
            ]).T
            
            transformed_corners = inverse_rotation_matrix @ corners
            
            new_x = transformed_corners[0]
            new_y = transformed_corners[1]
            
            new_x1 = np.clip(np.min(new_x), 0, orig_w)
            new_y1 = np.clip(np.min(new_y), 0, orig_h)
            new_x2 = np.clip(np.max(new_x), 0, orig_w)
            new_y2 = np.clip(np.max(new_y), 0, orig_h)
            
            inverse_bbox = bbox.copy()
            inverse_bbox.update({
                'x1': float(new_x1),
                'y1': float(new_y1),
                'x2': float(new_x2),
                'y2': float(new_y2)
            })
            inverse_bboxes.append(inverse_bbox)
        
        return inverse_bboxes
    
    def _inverse_scale(
        self,
        bboxes: List[Dict],
        transform: AugmentationTransform
    ) -> List[Dict]:
        scale = transform.params['scale']
        offset = transform.params['offset']
        orig_h, orig_w = transform.params['original_size']
        
        inverse_bboxes = []
        for bbox in bboxes:
            new_x1 = bbox['x1'] - offset[0]
            new_y1 = bbox['y1'] - offset[1]
            new_x2 = bbox['x2'] - offset[0]
            new_y2 = bbox['y2'] - offset[1]
            
            inv_scale = 1.0 / scale
            new_x1 *= inv_scale
            new_y1 *= inv_scale
            new_x2 *= inv_scale
            new_y2 *= inv_scale
            
            new_x1 = np.clip(new_x1, 0, orig_w)
            new_y1 = np.clip(new_y1, 0, orig_h)
            new_x2 = np.clip(new_x2, 0, orig_w)
            new_y2 = np.clip(new_y2, 0, orig_h)
            
            inverse_bbox = bbox.copy()
            inverse_bbox.update({
                'x1': float(new_x1),
                'y1': float(new_y1),
                'x2': float(new_x2),
                'y2': float(new_y2)
            })
            inverse_bboxes.append(inverse_bbox)
        
        return inverse_bboxes
    
    def _inverse_translate(
        self,
        bboxes: List[Dict],
        transform: AugmentationTransform
    ) -> List[Dict]:

        tx = transform.params['tx']
        ty = transform.params['ty']
        orig_h, orig_w = transform.params['original_size']
        
        inverse_bboxes = []
        for bbox in bboxes:
            new_x1 = bbox['x1'] - tx
            new_y1 = bbox['y1'] - ty
            new_x2 = bbox['x2'] - tx
            new_y2 = bbox['y2'] - ty
            
            new_x1 = np.clip(new_x1, 0, orig_w)
            new_y1 = np.clip(new_y1, 0, orig_h)
            new_x2 = np.clip(new_x2, 0, orig_w)
            new_y2 = np.clip(new_y2, 0, orig_h)
            
            inverse_bbox = bbox.copy()
            inverse_bbox.update({
                'x1': float(new_x1),
                'y1': float(new_y1),
                'x2': float(new_x2),
                'y2': float(new_y2)
            })
            inverse_bboxes.append(inverse_bbox)
        
        return inverse_bboxes
    
    def _inverse_crop(
        self,
        bboxes: List[Dict],
        transform: AugmentationTransform
    ) -> List[Dict]:
        """逆裁剪 bbox"""
        top = transform.params['top']
        left = transform.params['left']
        
        inverse_bboxes = []
        for bbox in bboxes:
            new_x1 = bbox['x1'] - left
            new_y1 = bbox['y1'] - top
            new_x2 = bbox['x2'] - left
            new_y2 = bbox['y2'] - top
    
            orig_h, orig_w = transform.params['original_size']
            new_x1 = np.clip(new_x1, 0, orig_w)
            new_y1 = np.clip(new_y1, 0, orig_h)
            new_x2 = np.clip(new_x2, 0, orig_w)
            new_y2 = np.clip(new_y2, 0, orig_h)
            
            inverse_bbox = bbox.copy()
            inverse_bbox.update({
                'x1': float(new_x1),
                'y1': float(new_y1),
                'x2': float(new_x2),
                'y2': float(new_y2)
            })
            inverse_bboxes.append(inverse_bbox)
        
        return inverse_bboxes
    
    def _inverse_flip(
        self,
        bboxes: List[Dict],
        transform: AugmentationTransform
    ) -> List[Dict]:
        orig_h, orig_w = transform.params['original_size']
        
        inverse_bboxes = []
        for bbox in bboxes:
            new_x1 = orig_w - bbox['x2']
            new_x2 = orig_w - bbox['x1']
            new_y1 = bbox['y1']
            new_y2 = bbox['y2']
            
            inverse_bbox = bbox.copy()
            inverse_bbox.update({
                'x1': float(new_x1),
                'y1': float(new_y1),
                'x2': float(new_x2),
                'y2': float(new_y2)
            })
            inverse_bboxes.append(inverse_bbox)
        
        return inverse_bboxes
    
    
    
    @staticmethod
    def merge_bboxes(
        all_aug_bboxes: List[Tuple[List[Dict], AugmentationTransform]],
        nms_threshold: float = 0.3,
        confidence_threshold: float = 0.5
    ) -> Dict:
        all_bboxes = []
        
        for aug_bboxes, transform in all_aug_bboxes:
            if not aug_bboxes:
                continue
            inverse_bboxes = TTAAugmentor().inverse_transform_bboxes(aug_bboxes, transform)
            all_bboxes.extend(inverse_bboxes)
        
        if not all_bboxes:
            return {
                'merged_bboxes': [],
                'voting_scores': [],
                'detection_count': []
            }
        
        merged_bboxes = TTAAugmentor._cluster_bboxes_by_iou(all_bboxes, iou_threshold=0.3)
        
        return {
            'merged_bboxes': merged_bboxes,
            'voting_scores': [bbox.get('confidence', 0.0) for bbox in merged_bboxes],
            'detection_count': [bbox.get('vote_count', 1) for bbox in merged_bboxes]
        }
    
    @staticmethod
    def _cluster_bboxes_by_iou(
        bboxes: List[Dict],
        iou_threshold: float = 0.3
    ) -> List[Dict]:

        if not bboxes:
            return []
        
        sorted_indices = sorted(
            range(len(bboxes)),
            key=lambda i: (bboxes[i]['x2'] - bboxes[i]['x1']) * (bboxes[i]['y2'] - bboxes[i]['y1']),
            reverse=True
        )
        
        clusters = []
        used = set()
        
        for idx in sorted_indices:
            if idx in used:
                continue
            
            cluster = [bboxes[idx]]
            used.add(idx)
            
            for other_idx in sorted_indices:
                if other_idx in used or other_idx == idx:
                    continue
                
                iou = TTAAugmentor._compute_iou(bboxes[idx], bboxes[other_idx])
                if iou > iou_threshold:
                    cluster.append(bboxes[other_idx])
                    used.add(other_idx)
            
            merged_bbox = TTAAugmentor._average_bboxes(cluster)
            clusters.append(merged_bbox)
        
        return clusters
    
    @staticmethod
    def _compute_iou(bbox1: Dict, bbox2: Dict) -> float:
        x1_inter = max(bbox1['x1'], bbox2['x1'])
        y1_inter = max(bbox1['y1'], bbox2['y1'])
        x2_inter = min(bbox1['x2'], bbox2['x2'])
        y2_inter = min(bbox1['y2'], bbox2['y2'])
        
        if x2_inter < x1_inter or y2_inter < y1_inter:
            return 0.0
        
        inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        bbox1_area = (bbox1['x2'] - bbox1['x1']) * (bbox1['y2'] - bbox1['y1'])
        bbox2_area = (bbox2['x2'] - bbox2['x1']) * (bbox2['y2'] - bbox2['y1'])
        union_area = bbox1_area + bbox2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    @staticmethod
    def _average_bboxes(bboxes: List[Dict]) -> Dict:
        avg_x1 = np.mean([bbox['x1'] for bbox in bboxes])
        avg_y1 = np.mean([bbox['y1'] for bbox in bboxes])
        avg_x2 = np.mean([bbox['x2'] for bbox in bboxes])
        avg_y2 = np.mean([bbox['y2'] for bbox in bboxes])
        
        avg_bbox = bboxes[0].copy()
        avg_bbox.update({
            'x1': float(avg_x1),
            'y1': float(avg_y1),
            'x2': float(avg_x2),
            'y2': float(avg_y2),
            'vote_count': len(bboxes),
            'confidence': np.mean([bbox.get('confidence', 0.5) for bbox in bboxes])
        })
        
        return avg_bbox
