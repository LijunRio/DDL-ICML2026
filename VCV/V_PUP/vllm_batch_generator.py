import os
import json
import argparse
import re
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime
import traceback
import tempfile

import torch
import cv2
import numpy as np
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from tta_augmentor import TTAAugmentor, AugmentationTransform
from tools import parse_boxes_from_output


class VLLMBatchGenerator:
    """Universal multimodal batch processing generator"""
    
    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        gpu_memory_utilization: float = 0.98,
        max_tokens: int = 8192,
        batch_size: int = 64,
        temperature: float = 0.1,
        top_p: float = 1.0,
        max_gen_tokens: int = 512,
        output_dir: str = './output',
        tensor_parallel_size: Optional[int] = None,
        image_path_replacement: Optional[Dict[str, str]] = None,
        use_tta: bool = False,
        bbox_format: str = 'pixel',
        bbox_norm_range: int = 1000,
    ):
        self.model_path = model_path
        self.gpu_memory_utilization = gpu_memory_utilization
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.temperature = temperature
        self.top_p = top_p
        self.max_gen_tokens = max_gen_tokens
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.use_tta = use_tta
        self.bbox_format = bbox_format  # 'pixel' or 'normalized'
        self.bbox_norm_range = bbox_norm_range  # Normalization range, e.g., 1000
        
        # Auto-detect GPU count if not specified
        if tensor_parallel_size is None:
            self.tensor_parallel_size = torch.cuda.device_count()
        else:
            self.tensor_parallel_size = max(1, tensor_parallel_size)
        
        self.image_path_replacement = image_path_replacement or {"from": "", "to": ""}
        
        # TTA augmentor
        self.tta_augmentor = TTAAugmentor(keep_original=True) if use_tta else None
        
        self._llm = None
        self._processor = None
        self._gen_params = None
    
    def init_model(self):
        """Initialize model and processor"""
        if self._llm is not None:
            return
        
        print("Loading model...")
        print(f"   Using {self.tensor_parallel_size} GPU(s)")
        
        self._llm = LLM(
            model=self.model_path,
            gpu_memory_utilization=self.gpu_memory_utilization,
            tensor_parallel_size=self.tensor_parallel_size,
            pipeline_parallel_size=1,
            max_model_len=self.max_tokens,
            dtype="bfloat16",
            enforce_eager=True,
            limit_mm_per_prompt={"image": 1, "video": 1},
        )
        self._processor = AutoProcessor.from_pretrained(self.model_path)
        self._gen_params = SamplingParams(
            temperature=0,
            top_p=1,
            n=1,
            max_tokens=self.max_gen_tokens,
            seed = 0
        )
        print("Model loaded successfully!")
    
    def fix_image_path(self, image_path: str) -> str:
        """Fix image path"""
        if self.image_path_replacement["from"] in image_path:
            return image_path.replace(
                self.image_path_replacement["from"],
                self.image_path_replacement["to"]
            )
        return image_path
    
    def load_dataset(self, data_path: str) -> List[Dict]:
        """Load dataset"""
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
            if not isinstance(dataset, list):
                raise ValueError("Dataset should be a list format")
            print(f"Dataset loaded successfully, {len(dataset)} samples")
            return dataset
        except Exception as e:
            print(f"Failed to load dataset: {e}")
            return []
    
    def extract_sample_info(self, sample: Dict) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Extract question, image path and ground truth from sample"""
        try:
            messages = sample.get('messages', [])
            images = sample.get('images', [])
            
            if not messages or not images:
                return None, None, None
            
            user_message = None
            assistant_message = None
            for msg in messages:
                if msg.get('role') == 'user':
                    user_message = msg
                elif msg.get('role') == 'assistant':
                    assistant_message = msg
            
            if not user_message:
                return None, None, None
            
            question = user_message.get('content', '')
            if not question:
                return None, None, None
            
            image_path = images[0]
            image_path = self.fix_image_path(image_path)
            
            # Extract ground truth
            ground_truth = None
            if assistant_message:
                gt_text = assistant_message.get('content', '')
                if gt_text:
                    ground_truth = gt_text
            
            return question, image_path, ground_truth
        except Exception as e:
            print(f"Failed to extract sample info: {e}")
            return None, None, None
    
    def prepare_multimodal_batch(self, questions: list, image_paths: list):
        """Prepare batch multimodal inputs"""
        if self._processor is None:
            self.init_model()
        
        from qwen_vl_utils import process_vision_info
        
        prompts = []
        mm_data_list = []
        
        for question, image_path in zip(questions, image_paths):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            
            prompt = self._processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            prompts.append(prompt)
            
            image_inputs, video_inputs = process_vision_info(messages)
            mm_data = {}
            if image_inputs is not None:
                mm_data["image"] = image_inputs
            mm_data_list.append(mm_data)
        
        return prompts, mm_data_list
    
    def generate_answers_batch(self, questions: list, image_paths: list) -> list:
        """Batch generate answers"""
        if self._llm is None:
            self.init_model()
        
        try:
            prompts, mm_data_list = self.prepare_multimodal_batch(questions, image_paths)
            
            llm_inputs = [
                {
                    "prompt": prompt,
                    "multi_modal_data": mm_data,
                }
                for prompt, mm_data in zip(prompts, mm_data_list)
            ]
            
            outputs_batch = self._llm.generate(llm_inputs, sampling_params=self._gen_params)
            answers = [o.outputs[0].text.strip() for o in outputs_batch]
            return answers
        except Exception as e:
            print(f"Batch generation error: {e}")
            traceback.print_exc()
            return ["Generation failed"] * len(questions)
    
    def generate_answers_batch_with_tta(
        self,
        questions: list,
        image_paths: list,
        prompt: Optional[str] = None
    ) -> List[Dict]:

        if not self.use_tta or self.tta_augmentor is None:
            print("Warning: TTA not enabled")
            return []
        
        # Step 1: Load all original images and generate augmented versions
        sample_aug_data = []  # Store: [(sample_idx, aug_idx, aug_image, transform, question, h_orig, w_orig), ...]
        
        for sample_idx, (image_path, question) in enumerate(zip(image_paths, questions)):
            # If custom prompt provided, override question
            if prompt and prompt.strip():
                question = prompt
            
            if not os.path.exists(image_path):
                print(f"   Warning sample {sample_idx}: image not found: {image_path}")
                continue
            
            # Read original image
            original_image = cv2.imread(image_path)
            if original_image is None:
                print(f"   Warning sample {sample_idx}: failed to read image: {image_path}")
                continue
            
            # Convert to RGB
            original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
            h_orig, w_orig = original_image.shape[:2]
            
            # Generate augmented images
            aug_images_with_transforms = self.tta_augmentor.augment_image(original_image)
            
            for aug_idx, (aug_image, transform) in enumerate(aug_images_with_transforms):
                sample_aug_data.append({
                    'sample_idx': sample_idx,
                    'image_path': image_path,
                    'aug_idx': aug_idx,
                    'aug_image': aug_image,
                    'transform': transform,
                    'question': question,
                    'h_orig': h_orig,
                    'w_orig': w_orig
                })
        
        print(f"   Generated {len(sample_aug_data)} augmented versions (from {len(image_paths)} samples)")
        
        # Step 2: Batch inference on all augmented versions
        print(f"   Batch inference in progress (batch_size={min(self.batch_size, len(sample_aug_data))})", flush=True)
        
        aug_answers = []  # Store answer for each augmented version
        
        # Create temporary directory for storing augmented images
        with tempfile.TemporaryDirectory(dir=self.output_dir) as temp_dir:
            for batch_start in range(0, len(sample_aug_data), self.batch_size):
                batch_end = min(batch_start + self.batch_size, len(sample_aug_data))
                batch_data = sample_aug_data[batch_start:batch_end]
                
                # Prepare batch inputs
                batch_aug_images = []
                batch_temp_paths = []
                
                for data in batch_data:
                    aug_image = data['aug_image']
                    # Save to temp directory
                    temp_aug_path = os.path.join(temp_dir, f"tta_aug_{data['sample_idx']}_{data['aug_idx']}.jpg")
                    cv2.imwrite(temp_aug_path, cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR))
                    batch_temp_paths.append(temp_aug_path)
                    batch_aug_images.append(aug_image)
                
                # Get corresponding questions
                batch_questions = [data['question'] for data in batch_data]
                
                try:
                    # Batch inference
                    answers = self.generate_answers_batch(batch_questions, batch_temp_paths)
                    aug_answers.extend(answers)
                    
                finally:
                    # Comment out manual deletion: tempfile will handle it automatically
                    pass
        
        print(" OK")
        
        # Step 3: Inverse transform and organize results
        print(f"   Inverse transform in progress...", flush=True)
        
        # Organize results by sample index
        results_by_sample = {}
        
        for aug_idx, (data, answer) in enumerate(zip(sample_aug_data, aug_answers)):
            sample_idx = data['sample_idx']
            
            if sample_idx not in results_by_sample:
                results_by_sample[sample_idx] = {
                    'image_path': data['image_path'],
                    'question': data['question'],
                    'original_image_shape': (data['h_orig'], data['w_orig']),
                    'augmentation_results': []
                }
            
            # Parse bbox
            bboxes = self._parse_bboxes_from_answer(answer)
            
            # Convert coordinate format
            h_aug, w_aug = data['aug_image'].shape[:2]
            bboxes = self._denormalize_bboxes(bboxes, h_aug, w_aug)
            
            # Inverse transform bbox back to original image coordinates
            # Convert to dict format for tta_augmentor use
            bboxes_dict = self._bboxes_array_to_dict(bboxes)
            inverse_bboxes_dict = self.tta_augmentor.inverse_transform_bboxes(
                bboxes_dict,
                data['transform']
            )
            # Convert back to array format
            inverse_bboxes = self._bboxes_dict_to_array(inverse_bboxes_dict)
            
            # Save results
            results_by_sample[sample_idx]['augmentation_results'].append({
                'aug_type': data['transform'].aug_type,
                'aug_params': data['transform'].params,
                'raw_answer': answer,
                'raw_bboxes': bboxes,
                'inverse_bboxes': inverse_bboxes
            })
        
        print(" OK")
        
        # Convert to list format
        tta_results = []
        for sample_idx in sorted(results_by_sample.keys()):
            result = results_by_sample[sample_idx]
            result['num_augmentations'] = len(result['augmentation_results'])
            tta_results.append(result)
        
        print(f"   TTA inference complete: {len(tta_results)} samples")
        
        return tta_results
    
    def _parse_bboxes_from_answer(self, answer: str) -> List[Dict]:
        # Use powerful parsing function from tools.py
        parsed_boxes = parse_boxes_from_output(answer)
        
        bboxes = []
        for item in parsed_boxes:
            bbox_2d = item.get('bbox_2d', [0, 0, 0, 0])
            
            if len(bbox_2d) != 4:
                continue
            
            # Convert to standard format [x1, y1, x2, y2]
            x1, y1, x2, y2 = bbox_2d
            
            # Ensure x1 < x2, y1 < y2
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1
            
            bbox = [
                float(x1),
                float(y1),
                float(x2),
                float(y2)
            ]
            
            bboxes.append(bbox)
        
        return bboxes
    
    def _denormalize_bboxes(
        self,
        bboxes: List[Dict],
        image_h: int,
        image_w: int
    ) -> List[Dict]:
        """
        Convert normalized coordinates to pixel coordinates
        
        Args:
            bboxes: list of bboxes (normalized coordinates)
            image_h: image height
            image_w: image width
        
        Returns:
            converted bbox list (pixel coordinates)
        """
        if self.bbox_format != 'normalized':
            return bboxes  # If already pixel coordinates, return directly
        
        denormalized_bboxes = []
        for bbox in bboxes:
            # Map from [0, norm_range] to [0, image_size]
            scale_x = image_w / self.bbox_norm_range
            scale_y = image_h / self.bbox_norm_range
            
            x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
            
            denorm_bbox = [
                np.clip(x1 * scale_x, 0, image_w),
                np.clip(y1 * scale_y, 0, image_h),
                np.clip(x2 * scale_x, 0, image_w),
                np.clip(y2 * scale_y, 0, image_h)
            ]
            
            denormalized_bboxes.append(denorm_bbox)
        
        return denormalized_bboxes
    
    def _bboxes_array_to_dict(self, bboxes: List[List]) -> List[Dict]:
        """
        Convert bbox from array format [x1, y1, x2, y2] to dict format {x1: ..., y1: ..., x2: ..., y2: ...}
        For compatibility with tta_augmentor's inverse transform method
        """
        dict_bboxes = []
        for bbox in bboxes:
            dict_bbox = {
                'x1': bbox[0],
                'y1': bbox[1],
                'x2': bbox[2],
                'y2': bbox[3]
            }
            dict_bboxes.append(dict_bbox)
        return dict_bboxes
    
    def _bboxes_dict_to_array(self, bboxes: List[Dict]) -> List[List]:
        """
        Convert bbox from dict format {x1: ..., y1: ..., x2: ..., y2: ...} back to array format [x1, y1, x2, y2]
        """
        array_bboxes = []
        for bbox in bboxes:
            array_bbox = [
                bbox['x1'],
                bbox['y1'],
                bbox['x2'],
                bbox['y2']
            ]
            array_bboxes.append(array_bbox)
        return array_bboxes
    
    def process_dataset_with_tta(
        self,
        data_path: str,
        prompt: Optional[str] = None,
        output_file: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Batch process dataset with TTA (lesion detection)
        
        Simplified version: only inference + inverse transform, save all results, no merging
        
        Args:
            data_path: dataset path
            prompt: custom prompt (optional, overrides questions in dataset if provided, otherwise uses questions from dataset)
            output_file: output file path
        """
        if self._llm is None:
            self.init_model()
        
        print("=" * 70)
        print("Multimodal TTA batch processing (lesion detection)")
        if prompt and prompt.strip():
            print(f"Using custom prompt to override questions in dataset")
        else:
            print(f"Using questions from dataset")
        print("=" * 70 + "\n")
        
        dataset = self.load_dataset(data_path)
        if not dataset:
            return {}
        
        summary_file = output_file or self.output_dir / "tta_results.json"
        
        summary_data = {
            "data_path": data_path,
            "prompt": prompt,
            "mode": "TTA (inference + inverse transform)",
            "total_samples": len(dataset),
            "processed_samples": 0,
            "results": {}
        }
        
        for batch_start in range(0, len(dataset), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(dataset))
            batch_samples = dataset[batch_start:batch_end]
            batch_idx = batch_start // self.batch_size + 1
            num_batches = (len(dataset) + self.batch_size - 1) // self.batch_size
            
            print(f"\n Batch {batch_idx}/{num_batches} (samples {batch_start + 1}-{batch_end})")
            print("-" * 70)
            
            batch_questions = []
            batch_image_paths = []
            batch_valid_indices = []
            batch_ground_truths = []
            
            for local_idx, sample in enumerate(batch_samples):
                global_idx = batch_start + local_idx
                question, image_path, ground_truth = self.extract_sample_info(sample)
                
                if question is None or image_path is None:
                    print(f"   Warning sample {global_idx}: format error or missing information")
                    continue
                
                # Override with custom prompt if provided
                if prompt and prompt.strip():
                    question = prompt
                
                if not os.path.exists(image_path):
                    print(f"   Warning sample {global_idx}: image not found")
                    continue
                
                batch_questions.append(question)
                batch_image_paths.append(image_path)
                batch_valid_indices.append(global_idx)
                batch_ground_truths.append(ground_truth)
            
            if not batch_questions:
                print(f"   Warning: no valid samples in this batch\n")
                continue
            
            print(f"   OK valid samples: {len(batch_questions)}/{len(batch_samples)}")
            print(f"   Inference in progress...", end="", flush=True)
            
            # TTA inference
            tta_results = self.generate_answers_batch_with_tta(batch_questions, batch_image_paths, prompt=prompt)
            print(" OK")
            
            print("   Saving results...", end="", flush=True)
            
            for result_idx, result in enumerate(tta_results):
                image_path = result['image_path']
                ground_truth = batch_ground_truths[result_idx] if result_idx < len(batch_ground_truths) else None
                
                # Use sample path as key
                sample_key = f"sample_{len(summary_data['results'])}"
                
                # Build augmented results dict for this sample
                augmentation_dict = {}
                for aug_idx, aug_result in enumerate(result['augmentation_results']):
                    aug_type = aug_result['aug_type']
                    aug_params = aug_result['aug_params']
                    
                    # Remove original_size (redundant)
                    if 'original_size' in aug_params:
                        aug_params = {k: v for k, v in aug_params.items() if k != 'original_size'}
                    
                    # Generate unique key: aug_type + params info
                    if aug_type == 'original':
                        aug_key = 'original'
                    else:
                        # Add index to avoid duplicates
                        aug_key = f"{aug_type}_{aug_idx}"
                    
                    augmentation_dict[aug_key] = {
                        'aug_type': aug_type,
                        'pred_text': aug_result['raw_answer'],
                        'raw_bboxes': aug_result['raw_bboxes'],
                        'inverse_bboxes': aug_result['inverse_bboxes'],
                        'aug_params': aug_params
                    }
                
                # Save sample results
                summary_data["results"][sample_key] = {
                    "sample_index": len(summary_data['results']),
                    "image_path": image_path,
                    "original_image_shape": result['original_image_shape'],
                    "num_augmentations": result['num_augmentations'],
                    "ground_truth": ground_truth,
                    "augmentation": augmentation_dict
                }
                
                summary_data["processed_samples"] = len(summary_data["results"])
            
            # Save summary
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary_data, f, indent=2, ensure_ascii=False)
            
            print(" OK\n")
        
        print("=" * 70)
        print(f"TTA processing complete! Success: {summary_data['processed_samples']}/{len(dataset)}")
        print(f"   Output file: {summary_file}")
        print(f"   Contains inverse transform results for all augmented versions")
        print("=" * 70 + "\n")
        
        return summary_data
    
    def process_dataset(
        self,
        data_path: str,
        prompt: str,
        output_file: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Batch process dataset (single-round inference)
        
        Args:
            data_path: dataset path
            prompt: custom prompt (must be provided for all samples)
            output_file: output file path
        
        Returns:
            analysis results dict
        """
        if self._llm is None:
            self.init_model()
        
        # Check if prompt is empty
        if not prompt or not prompt.strip():
            raise ValueError("Error: must provide --prompt parameter in normal mode!")
        
        print("=" * 70)
        print("Multimodal batch processing generation (single-round inference)")
        print("=" * 70 + "\n")
        
        dataset = self.load_dataset(data_path)
        if not dataset:
            return {}
        
        summary_file = output_file or self.output_dir / "analysis_summary.json"
        summary_data = {
            "data_path": data_path,
            "prompt": prompt,
            "total_samples": len(dataset),
            "processed_samples": 0,
            "results": {}
        }
        
        for batch_start in range(0, len(dataset), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(dataset))
            batch_samples = dataset[batch_start:batch_end]
            batch_idx = batch_start // self.batch_size + 1
            num_batches = (len(dataset) + self.batch_size - 1) // self.batch_size
            
            print(f"\n Batch {batch_idx}/{num_batches} (samples {batch_start + 1}-{batch_end})")
            print("-" * 70)
            
            batch_questions = []
            batch_image_paths = []
            batch_valid_indices = []
            batch_ground_truths = []
            
            for local_idx, sample in enumerate(batch_samples):
                global_idx = batch_start + local_idx
                question, image_path, ground_truth = self.extract_sample_info(sample)
                
                if question is None or image_path is None:
                    print(f"   Warning sample {global_idx}: format error or missing information")
                    continue
                
                if not os.path.exists(image_path):
                    print(f"   Warning sample {global_idx}: image not found")
                    continue
                
                batch_questions.append(question)
                batch_image_paths.append(image_path)
                batch_valid_indices.append(global_idx)
                batch_ground_truths.append(ground_truth)
            
            if not batch_questions:
                print(f"   Warning: no valid samples in this batch\n")
                continue
            
            print(f"   OK valid samples: {len(batch_questions)}/{len(batch_samples)}")
            print(f"   Inference in progress...", end="", flush=True)
            
            # Use unified prompt
            round_questions = [prompt] * len(batch_questions)
            answers = self.generate_answers_batch(round_questions, batch_image_paths)
            print(" OK")
            
            print("   Saving results...", end="", flush=True)
            
            for local_idx, global_idx in enumerate(batch_valid_indices):
                result = {
                    "sample_index": global_idx,
                    "image_path": batch_image_paths[local_idx],
                    "original_question": batch_questions[local_idx],
                    "answer": answers[local_idx],
                    "ground_truth": batch_ground_truths[local_idx]
                }
                
                summary_data["results"][f"sample_{global_idx}"] = result
                summary_data["processed_samples"] = len(summary_data["results"])
            
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary_data, f, indent=2, ensure_ascii=False)
            
            print(" OK\n")
        
        print("=" * 70)
        print(f"Processing complete! Success: {summary_data['processed_samples']}/{len(dataset)}")
        print(f"   Output file: {summary_file}")
        print("=" * 70 + "\n")
        
        return summary_data["results"]


def main():
    """Command line entry point"""
    parser = argparse.ArgumentParser(
        description="Universal multimodal batch processing generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  # Automatically use all available GPUs
  python vllm_batch_generator.py \\
    --data-path /path/to/data.json \\
    --prompt "Analyze this medical image"
  
  # Specify 4 GPUs
  python vllm_batch_generator.py \\
    --data-path /path/to/data.json \\
    --prompt "Analyze this medical image" \\
    --tensor-parallel-size 4
        """
    )
    
    parser.add_argument('--data-path', type=str, required=True,
                        help='Dataset JSON file path')
    parser.add_argument('--prompt', type=str, default=None,
                        help='Custom prompt (optional)')
    parser.add_argument('--model-path', type=str, default='Qwen/Qwen2.5-VL-3B-Instruct',
                        help='Model path')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--temperature', type=float, default=0.1,
                        help='Generation temperature')
    parser.add_argument('--top-p', type=float, default=1.0,
                        help='Sampling parameter')
    parser.add_argument('--max-gen-tokens', type=int, default=512,
                        help='Max tokens to generate')
    parser.add_argument('--max-tokens', type=int, default=8192,
                        help='Max context length')
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.9,
                        help='GPU memory utilization')
    parser.add_argument('--tensor-parallel-size', type=int, default=None,
                        help='Tensor parallel GPU count')
    parser.add_argument('--output-dir', type=str, default='./output',
                        help='Output directory')
    parser.add_argument('--output-file', type=str, default=None,
                        help='Output file path')
    parser.add_argument('--image-path-from', type=str, default='',
                        help='Image path replacement: source path')
    parser.add_argument('--image-path-to', type=str, default='',
                        help='Image path replacement: target path')
    parser.add_argument('--use-tta', action='store_true', default=False,
                        help='Enable Test-Time Augmentation mode')
    parser.add_argument('--bbox-format', type=str, choices=['pixel', 'normalized'], default='pixel',
                        help='BBox coordinate format')
    parser.add_argument('--bbox-norm-range', type=int, default=1000,
                        help='BBox normalization range')
    
    args = parser.parse_args()
    
    # Configure path replacement
    image_path_replacement = None
    if args.image_path_from or args.image_path_to:
        image_path_replacement = {
            "from": args.image_path_from,
            "to": args.image_path_to
        }
    
    # Create generator
    generator = VLLMBatchGenerator(
        model_path=args.model_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_tokens=args.max_tokens,
        batch_size=args.batch_size,
        temperature=args.temperature,
        top_p=args.top_p,
        max_gen_tokens=args.max_gen_tokens,
        tensor_parallel_size=args.tensor_parallel_size,
        output_dir=args.output_dir,
        image_path_replacement=image_path_replacement,
        use_tta=args.use_tta,
        bbox_format=args.bbox_format,
        bbox_norm_range=args.bbox_norm_range,
    )
    
    # Process dataset
    if args.use_tta:
        results = generator.process_dataset_with_tta(
            data_path=args.data_path,
            prompt=args.prompt,
            output_file=args.output_file
        )
    else:
        results = generator.process_dataset(
            data_path=args.data_path,
            prompt=args.prompt,
            output_file=args.output_file
        )
    
    return results


if __name__ == "__main__":
    main()