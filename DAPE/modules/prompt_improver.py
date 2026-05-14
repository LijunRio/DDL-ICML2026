#!/usr/bin/env python3
"""
Prompt improvement module - Extracted prompt optimization logic

Contains:
1. PromptVisualizer: Generate visualization images for error cases
2. PromptImprover: Call Meta-LLM to improve prompt
"""

import json
import os
import re
from typing import Dict, List, Any, Optional
from pathlib import Path
from datetime import datetime

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    ImageDraw = None

import requests
import base64
from io import BytesIO


# ============================================================================
# 1. PromptVisualizer - Visualization generator
# ============================================================================

class PromptVisualizer:
    """Generate visualization images for error cases"""
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Args:
            output_dir: Visualization output directory
        """
        self.output_dir = output_dir
        if output_dir:
            output_dir.mkdir(parents=True, exist_ok=True)
    
    def visualize_error_case(self, image_path: str, pred_boxes: List, 
                            gt_boxes: List, error_type: str, 
                            score: float) -> Optional[Image.Image]:
        """
        Generate visualization image for error case
        
        Args:
            image_path: Image file path
            pred_boxes: List of prediction boxes [[x1,y1,x2,y2], ...]
            gt_boxes: List of GT boxes [[x1,y1,x2,y2], ...]
            error_type: Error type
            score: mAP score
        
        Returns:
            PIL Image object
        """
        if not HAS_PIL:
            print(f"⚠️ PIL not installed, cannot generate visualization")
            return None
        
        try:
            img = Image.open(image_path).convert('RGB')
            draw = ImageDraw.Draw(img, 'RGBA')
            
            # Draw prediction boxes (red)
            for i, box in enumerate(pred_boxes):
                if len(box) >= 4:
                    x1, y1, x2, y2 = box[:4]
                    draw.rectangle([x1, y1, x2, y2], outline='red', width=3)
                    draw.rectangle([x1, y1, x2, y2], fill=(255, 0, 0, 40))
                    label_text = f"Pred-{i+1}"
                    label_bbox = draw.textbbox((x1, y1), label_text)
                    label_width = label_bbox[2] - label_bbox[0]
                    label_height = label_bbox[3] - label_bbox[1]
                    draw.rectangle([x1, y1 - label_height - 4, x1 + label_width + 4, y1], 
                                  fill=(255, 0, 0, 180))
                    draw.text((x1 + 2, y1 - label_height - 2), label_text, fill='white')
            
            # Draw GT boxes (green)
            for i, box in enumerate(gt_boxes):
                if len(box) >= 4:
                    x1, y1, x2, y2 = box[:4]
                    draw.rectangle([x1, y1, x2, y2], outline='green', width=3)
                    draw.rectangle([x1, y1, x2, y2], fill=(0, 255, 0, 40))
                    label_text = f"GT-{i+1}"
                    label_bbox = draw.textbbox((x2, y1), label_text)
                    label_width = label_bbox[2] - label_bbox[0]
                    label_height = label_bbox[3] - label_bbox[1]
                    draw.rectangle([x2 - label_width - 4, y1 - label_height - 4, x2, y1], 
                                  fill=(0, 180, 0, 180))
                    draw.text((x2 - label_width - 2, y1 - label_height - 2), label_text, fill='white')
            
            # Add title
            title = f"Error: {error_type} | mAP@0.5: {score:.4f}"
            title_bbox = draw.textbbox((0, 0), title)
            title_height = title_bbox[3] - title_bbox[1] + 4
            draw.rectangle([0, 0, title_bbox[2] + 4, title_height], fill=(0, 0, 0, 200))
            draw.text((2, 2), title, fill='white')
            
            # Add legend
            legend_text = "Red=Pred | Green=Ground Truth"
            legend_y = img.height - 25
            draw.rectangle([0, legend_y, 250, img.height], fill=(0, 0, 0, 200))
            draw.text((5, legend_y + 3), legend_text, fill='white')
            
            return img
        
        except Exception as e:
            print(f"❌ Visualization generation failed: {e}")
            return None
    
    def save_visualization(self, img: Image.Image, epoch: int, case_idx: int,
                          error_type: str, score: float) -> Optional[Path]:
        """Save visualization image"""
        if not self.output_dir or img is None:
            return None
        
        try:
            filename = f"epoch{epoch}_case{case_idx:02d}_{error_type}_map{score:.3f}.png"
            filepath = self.output_dir / filename
            img.save(str(filepath))
            return filepath
        except Exception as e:
            print(f"⚠️ Failed to save visualization: {e}")
            return None
    
    @staticmethod
    def image_to_base64(pil_image) -> str:
        """Convert PIL Image to Base64 string"""
        if pil_image is None:
            return ""
        try:
            buffer = BytesIO()
            pil_image.save(buffer, format="PNG")
            buffer.seek(0)
            img_str = base64.b64encode(buffer.read()).decode()
            return img_str
        except Exception as e:
            print(f"❌ Image encoding failed: {e}")
            return ""


# ============================================================================
# 2. PromptImprover - Call Meta-LLM to improve prompt
# ============================================================================

class PromptImprover:
    """Call LLM via API to generate improved prompts"""
    def __init__(self, api_base: str = "http://localhost:8000/v1",
                 model_name: str = "Qwen/Qwen2.5-VL-72B-Instruct",
                 api_key: str = "dummy", temperature: float = 0.7,
                 use_vision: bool = True):
        """
        Args:
            api_base: API base URL
            model_name: Model name
            api_key: API key
            temperature: Temperature parameter
            use_vision: Whether to use vision information
        """
        self.api_base = api_base
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.use_vision = use_vision
    
    def improve(self, current_prompt: str, epoch: int, epoch_avg_score: float,
                worst_cases: List[Dict], error_summary: Dict,
                visualizations: List[str] = None) -> Optional[str]:
        """
        Call Meta-LLM to improve prompt
        
        Args:
            current_prompt: Current prompt
            epoch: Epoch number
            epoch_avg_score: Average score for epoch
            worst_cases: Worst error cases
            error_summary: Error statistics
            visualizations: List of Base64 visualization images
        
        Returns:
            Improved prompt
        """
        visualizations = visualizations or []
        
        # Build meta-prompt text
        error_stats_text = ""
        for error_type, count in error_summary.get('error_types', {}).items():
            error_stats_text += f"  - {error_type}: {count} cases\n"
        
        worst_cases_text = ""
        for i, case in enumerate(worst_cases[:3]):
            worst_cases_text += f"\nExample {i+1}:\n"
            worst_cases_text += f"  - Error type: {case.get('error_type', 'unknown')}\n"
            worst_cases_text += f"  - mAP@0.5: {case.get('score', 0):.4f}\n"
            worst_cases_text += f"  - Number of prediction boxes: {len(case.get('pred_boxes', []))}\n"
            worst_cases_text += f"  - Number of GT boxes: {len(case.get('gt_boxes', []))}\n"
        
        text_content = f"""You are an expert prompt engineer specializing in medical image analysis.

Your task is to improve a prompt for detecting abnormal areas in medical images. 
## Current Performance
- Epoch: {epoch}
- Average mAP@0.5: {epoch_avg_score:.4f}
- Total Errors Analyzed: {error_summary.get('total_errors', 0)}

## Current Prompt
{current_prompt}

Please analyze the visualization images above showing the error patterns and bounding box misalignments.

## Task
Analyze the errors above and generate an IMPROVED prompt that:
1. First analyze why these mistakes were made
2. How to improve it? Tell more precisely what abnormal areas would be or the visual appearance in the image?
3. Optimize the original prompt.
4. You can also change some words in the original prompt, like return bounding boxes of any abnormal areas, like tumor, white mass, to help the model to more precisely locate the anomaly.
5. Make sure the new prompt should not be too long.

## Output Format
You should output your analysis process wrapped in <Analysis> tags
<Analysis>
[Your Analysis here]
</Analysis>

You MUST output the improved prompt wrapped in <IMPROVED_PROMPT> tags:

<IMPROVED_PROMPT>
[Your improved prompt here]
</IMPROVED_PROMPT>
"""
        
        # Build message content
        content = [{"type": "text", "text": text_content}]
        
        # Add visualization images
        if self.use_vision and visualizations:
            for i, img_b64 in enumerate(visualizations[:3]):
                if img_b64:
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_b64}"
                        }
                    })
        
        messages = [{"role": "user", "content": content}]
        
        print(f"      [🔧 API call] Base: {self.api_base}", flush=True)
        print(f"      [🔧 API call] Model: {self.model_name}", flush=True)
        print(f"      [🔧 API call] Vision: {self.use_vision}", flush=True)
        
        try:
            response = requests.post(
                f"{self.api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": 8124,
                    "top_p": 0.9
                },
                timeout=120
            )
            
            if response.status_code == 200:
                result = response.json()
                response_text = result['choices'][0]['message']['content']
                improved_prompt = self._extract_prompt(response_text)
                if improved_prompt:
                    print(f"      ✅ Prompt improvement successful", flush=True)
                    return improved_prompt
            
            print(f"      ❌ API error: {response.status_code}", flush=True)
            return None
        
        except Exception as e:
            print(f"      ❌ Exception: {str(e)[:100]}", flush=True)
            return None
    
    @staticmethod
    def _extract_prompt(response: str) -> Optional[str]:
        """Extract improved prompt from LLM response"""
        patterns = [
            r'<IMPROVED_PROMPT>(.*?)</IMPROVED_PROMPT>',
            r'<improved_prompt>(.*?)</improved_prompt>',
            r'<PROMPT>(.*?)</PROMPT>',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response, re.DOTALL | re.IGNORECASE)
            if match:
                prompt = match.group(1).strip()
                if len(prompt) > 10:
                    return prompt
        
        return None


if __name__ == "__main__":
    print("✅ Prompt improvement module loaded")
    print("   - PromptVisualizer: Generate visualization for error cases")
    print("   - PromptImprover: Call Meta-LLM to improve prompt")
