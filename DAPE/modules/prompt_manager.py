"""
Prompt manager module
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
from modules.utils import ensure_dir, read_text_file, write_text_file, save_json
from modules.prompt_improver import PromptImprover


class PromptManager:
    """Manage prompt loading/saving/version control"""
    
    def __init__(self, instructions_dir: str, output_dir: str):
        """Initialize Prompt manager
        
        Args:
            instructions_dir: Directory for prompt instruction files
            output_dir: Output directory
        """
        self.instructions_dir = Path(instructions_dir)
        self.output_dir = ensure_dir(Path(output_dir))
        
        self.prompts = {}
        self.scores = {}
        self.history = []
    
    def load_base_prompt(self) -> str:
        """Load base prompt from base.txt"""
        base_file = self.instructions_dir / "base.txt"
        if not base_file.exists():
            raise FileNotFoundError(f"Cannot find base.txt: {base_file}")
        
        prompt = read_text_file(base_file)
        self.prompts['base'] = prompt
        print(f"✓ Loaded base prompt: {len(prompt)} characters")
        return prompt
    
    def load_variant_prompts(self) -> Dict[str, str]:
        """Load all variant prompts from varients/ subdirectory"""
        variants = {}
        variants_dir = self.instructions_dir / "varients"
        
        if not variants_dir.exists():
            variants_dir.mkdir(parents=True, exist_ok=True)
        
        # Load existing variants
        for file in variants_dir.glob("*.txt"):
            try:
                prompt = read_text_file(file)
                name = file.stem
                variants[name] = prompt
                self.prompts[name] = prompt
                print(f"✓ Loaded variant prompt '{name}': {len(prompt)} characters")
            except Exception as e:
                print(f"⚠️ Failed to load {file.name}: {e}")
        
        return variants
    
    def generate_initial_variants_if_needed(self, base_prompt: str, llm_config: Dict) -> Dict[str, str]:
        """Generate initial variant prompts using LLM if varients directory is empty
        
        Args:
            base_prompt: The base prompt to use for generating variants
            llm_config: Configuration dict with 'meta_llm_api_base', 'meta_llm_model', 'meta_llm_api_key'
        
        Returns:
            Dictionary of generated variants
        """
        variants_dir = self.instructions_dir / "varients"
        
        # Check if variants already exist
        existing_variants = list(variants_dir.glob("*.txt"))
        if existing_variants:
            print(f"✓ Variants directory already has {len(existing_variants)} prompts, skipping generation")
            return {}
        
        print("\n🔄 Generating initial variants using LLM...")
        
        try:
            # Initialize PromptImprover with same config as llm_optimizer
            improver = PromptImprover(
                api_base=llm_config.get('meta_llm_api_base', 'http://localhost:8000/v1'),
                model_name=llm_config.get('meta_llm_model', 'Qwen/Qwen2.5-VL-72B-Instruct'),
                api_key=llm_config.get('meta_llm_api_key', 'dummy'),
                temperature=0.7,
                use_vision=False
            )
            
            # Load phase0 meta instruction
            meta_instructions_dir = self.instructions_dir.parent / "meta_instructions"
            phase0_file = meta_instructions_dir / "phase0_init_variants.txt"
            
            if not phase0_file.exists():
                print(f"⚠️ Meta instruction file not found: {phase0_file}")
                return {}
            
            phase0_prompt = read_text_file(phase0_file)
            
            # Prepare the prompt for LLM
            generation_prompt = phase0_prompt.replace("[VANILLA_INSTRUCTION]", base_prompt)
            
            # Call LLM using PromptImprover
            import requests
            response = requests.post(
                f"{improver.api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {improver.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": improver.model_name,
                    "messages": [{"role": "user", "content": [{"type": "text", "text": generation_prompt}]}],
                    "temperature": improver.temperature,
                    "max_tokens": 2048,
                    "top_p": 0.9
                },
                timeout=180
            )
            
            if response.status_code != 200:
                print(f"❌ LLM API error ({response.status_code}): {response.text[:200]}")
                return {}
            
            result = response.json()
            if 'choices' not in result or not result['choices']:
                print(f"❌ Invalid API response: {result}")
                return {}
            
            response_text = result['choices'][0]['message']['content']
            
            # Parse variants from response
            variants = self._parse_variants_from_response(response_text)
            
            # Save generated variants
            for name, content in variants.items():
                try:
                    variant_file = variants_dir / f"{name}.txt"
                    write_text_file(content, variant_file)
                    print(f"✓ Generated and saved variant '{name}': {len(content)} characters")
                except Exception as e:
                    print(f"⚠️ Failed to save variant '{name}': {e}")
            
            return variants
        
        except Exception as e:
            print(f"❌ Failed to generate variants: {e}")
            import traceback
            traceback.print_exc()
            return {}
    
    def _parse_variants_from_response(self, response_text: str) -> Dict[str, str]:
        """Parse variant prompts from LLM response
        
        Expected format:
        Variant 1: [STRATEGY: ...]
        [prompt content here]
        
        Variant 2: [STRATEGY: ...]
        [prompt content here]
        """
        variants = {}
        
        # Split by "Variant N:"
        pattern = r'Variant\s+(\d+):\s*\[STRATEGY:\s*([^\]]+)\](.*?)(?=Variant\s+\d+:|$)'
        matches = re.finditer(pattern, response_text, re.DOTALL | re.IGNORECASE)
        
        for i, match in enumerate(matches):
            variant_num = match.group(1)
            strategy = match.group(2).strip()
            prompt_content = match.group(3).strip()
            
            # Use strategy as variant name, fallback to variant_N
            variant_name = strategy.lower().replace(" ", "_") if strategy else f"variant_{variant_num}"
            
            # Clean up common naming
            variant_name = variant_name.split('_strategy')[0]  # Remove "_strategy" suffix if present
            
            if prompt_content:
                variants[variant_name] = prompt_content
        
        # If no variants found with the expected pattern, try simple line-based parsing
        if not variants:
            print("⚠️ Could not parse variants with standard pattern, attempting fallback parsing...")
            lines = response_text.split('\n')
            current_variant = None
            current_content = []
            
            for line in lines:
                if line.startswith('Variant') and ':' in line:
                    if current_variant and current_content:
                        variants[current_variant] = '\n'.join(current_content).strip()
                    current_variant = f"variant_{len(variants) + 1}"
                    current_content = []
                elif current_variant and line.strip():
                    current_content.append(line)
            
            if current_variant and current_content:
                variants[current_variant] = '\n'.join(current_content).strip()
        
        return variants
    
    def save_prompt(self, name: str, prompt: str, metadata: Dict = None) -> Path:
        """Save prompt to file
        
        Args:
            name: Prompt name
            prompt: Prompt content
            metadata: Metadata
        
        Returns:
            Path of saved file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"prompt_{name}_{timestamp}.txt"
        filepath = self.output_dir / filename
        
        write_text_file(prompt, filepath)
        
        if metadata:
            meta_filepath = self.output_dir / f"meta_{name}_{timestamp}.json"
            save_json(metadata, meta_filepath)
        
        self.history.append({
            'name': name,
            'timestamp': timestamp,
            'filepath': str(filepath),
            'metadata': metadata
        })
        
        print(f"✓ Saved prompt: {filepath}")
        return filepath
    
    def update_score(self, prompt_name: str, score: float) -> None:
        """Update score of prompt"""
        self.scores[prompt_name] = score
