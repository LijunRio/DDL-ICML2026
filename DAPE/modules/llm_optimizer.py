"""
LLM-based optimizer module for DAPE framework
"""

import re
import time
import requests
from pathlib import Path
from typing import Dict, List, Optional

from modules.prompt_improver import PromptImprover
from modules.utils import get_timestamp, append_jsonl
from modules.logger import get_logger

logger = get_logger(__name__)


class LLMOptimizer:
    """Use Meta-LLM to learn prompt distribution and generate new prompts"""
    
    def __init__(self, api_base: str = "http://localhost:8000/v1",
                 model_name: str = "Qwen/Qwen2.5-VL-72B-Instruct",
                 api_key: str = "dummy", temperature: float = 0.7,
                 use_vision: bool = True, output_dir: str = None):
        """
        Args:
            api_base: API base URL
            model_name: Model name
            api_key: API key
            temperature: Temperature parameter
            use_vision: Whether to use vision information
            output_dir: Output directory (for logs)
        """
        self.prompt_improver = PromptImprover(
            api_base=api_base,
            model_name=model_name,
            api_key=api_key,
            temperature=temperature,
            use_vision=use_vision
        )
        self.output_dir = Path(output_dir) if output_dir else None
        self._run_timestamp = get_timestamp()
    
    def analyze_distribution(self, base_text: str, base_score: float,
                            better_prompts: List[str], worse_prompts: List[str],
                            better_scores: List[float], worse_scores: List[float],
                            iteration: int) -> Optional[str]:
        """
        Comparative analysis based on base prompt
        
        Args:
            base_text: Text of base prompt
            base_score: Score of base prompt
            better_prompts: List of high-performance prompts
            worse_prompts: List of low-performance prompts
            better_scores: List of high-performance scores
            worse_scores: List of low-performance scores
            iteration: Current iteration number
        
        Returns:
            Improved prompt
        """
        worse_better_than_base = all(s >= base_score for s in worse_scores)
        
        if worse_better_than_base:
            analysis_prompt = f"""You are analyzing prompts for medical image analysis tasks. All candidate prompts perform better than the baseline, so analyze what makes them successful and generate an even better version.

BASE PROMPT (Baseline Reference):
Score: {base_score:.4f}
---
{base_text}
---

BEST PERFORMING PROMPTS (Currently Highest Quality):
{self._format_comparison_prompts(better_prompts, better_scores, base_score, "best")}

RELATIVELY WEAKER PROMPTS (Still Better than Base, but Less Effective):
{self._format_comparison_prompts(worse_prompts, worse_scores, base_score, "weaker")}

YOUR TASK:
1. Analyze what makes the best prompts work so well
2. Identify the key success factors in both prompt sets
3. Understand what distinguishes the best from the weaker ones
4. Generate ONE improved prompt that combines the best elements and addresses any remaining weaknesses

Output in this format:
<ANALYSIS>
[Analysis of what makes these prompts successful and how to improve further]
</ANALYSIS>

<IMPROVED_PROMPT>
[Your improved prompt incorporating best elements from both sets]
</IMPROVED_PROMPT>
"""
        else:
            analysis_prompt = f"""You are analyzing prompts for medical image analysis tasks. Your task is to understand what makes some prompts work better and others worse, then generate an improved version.

BASE PROMPT (Performance Reference):
Score: {base_score:.4f}
---
{base_text}
---

HIGH PERFORMANCE PROMPTS (What Works Well):
{self._format_comparison_prompts(better_prompts, better_scores, base_score, "better")}

LOW PERFORMANCE PROMPTS (What Doesn't Work):
{self._format_comparison_prompts(worse_prompts, worse_scores, base_score, "worse")}

YOUR TASK:
1. Analyze the key differences between high and low performing prompts
2. Identify what specific elements in high-performance prompts contribute to success
3. Understand what aspects in low-performance prompts hurt performance
4. Based on these insights, generate ONE improved prompt that incorporates successful elements while avoiding failures.
5. The output prompt should also like the success prompt, avoid too long.

Output in this format:
<IMPROVED_PROMPT>
[Your improved prompt incorporating successful elements and avoiding pitfalls]
</IMPROVED_PROMPT>
"""
        
        messages = [{"role": "user", "content": [{"type": "text", "text": analysis_prompt}]}]
        
        print(f"🔄 Analyzing prompt differences with TPE optimizer (iteration {iteration})...", flush=True)
        
        max_retries = 3
        for retry in range(max_retries):
            response = requests.post(
                f"{self.prompt_improver.api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.prompt_improver.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.prompt_improver.model_name,
                    "messages": messages,
                    "temperature": self.prompt_improver.temperature,
                    "max_tokens": 2048,
                    "top_p": 0.9
                },
                timeout=180
            )
            
            # Log API call
            api_call_record = {
                'iteration': iteration,
                'retry': retry,
                'timestamp': get_timestamp(),
                'input': {
                    'model': self.prompt_improver.model_name,
                    'temperature': self.prompt_improver.temperature,
                    'max_tokens': 2048,
                    'top_p': 0.9,
                },
                'response': {
                    'status_code': response.status_code,
                }
            }
            
            self._save_api_call(api_call_record)
            
            if response.status_code == 200:
                result = response.json()
                
                if 'choices' not in result or not result['choices']:
                    print(f"❌ Invalid API response format: {result}")
                    continue
                
                response_text = result['choices'][0]['message']['content']
                
                # Extract improved prompt
                improved_prompt = self._extract_improved_prompt(response_text)
                if improved_prompt:
                    print(f"✅ Generated improved prompt")
                    return improved_prompt
                else:
                    print(f"⚠️ Failed to extract improved prompt from LLM response")
                    print(f"   Response: {response_text[:200]}")
                    continue
            
            elif response.status_code == 429:
                print(f"⚠️ API rate limited (429), retrying after wait... ({retry + 1}/{max_retries})")
                time.sleep(15 * (retry + 1))
                continue
            
            elif response.status_code >= 500:
                print(f"❌ Server error ({response.status_code})")
                print(f"   Error message: {response.text[:200]}")
                if retry < max_retries - 1:
                    print(f"   Retrying ({retry + 1}/{max_retries})")
                    time.sleep(10)
                    continue
                else:
                    return None
            
            else:
                print(f"❌ API error ({response.status_code})")
                print(f"   Error content: {response.text[:200]}")
                if retry < max_retries - 1:
                    print(f"   Retrying ({retry + 1}/{max_retries})")
                    time.sleep(5)
                    continue
                else:
                    return None
        
        return None
    
    @staticmethod
    def _format_comparison_prompts(prompts: List[str], scores: List[float], 
                                   base_score: float, comparison_type: str) -> str:
        """Format comparison prompts"""
        result = ""
        for i, (prompt, score) in enumerate(zip(prompts, scores)):
            diff = score - base_score
            sign = "+" if diff >= 0 else ""
            result += f"\nExample {i+1} (Score: {score:.4f}, Δ vs Base: {sign}{diff:.4f}):\n"
            result += f"{prompt}\n"
        return result
    
    @staticmethod
    def _extract_improved_prompt(response: str) -> Optional[str]:
        """Extract improved prompt from LLM response"""
        match = re.search(r'<IMPROVED_PROMPT>(.*?)</IMPROVED_PROMPT>', response, re.DOTALL | re.IGNORECASE)
        
        if match:
            improved = match.group(1).strip()
            if improved:
                return improved
        
        return None
    
    def _save_api_call(self, record: Dict) -> None:
        """Save API call records to JSONL file"""
        if not self.output_dir:
            return
        
        logs_dir = self.output_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        api_log_file = logs_dir / f"api_calls_{self._run_timestamp}.jsonl"
        
        append_jsonl(record, api_log_file)
