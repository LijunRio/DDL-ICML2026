#!/usr/bin/env python3


from pathlib import Path

# ============================================================================
# Base path configuration
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_ROOT = PROJECT_ROOT / "datasets" / "nova"
OUTPUT_ROOT = Path(__file__).parent / "dape_results"

# ============================================================================
# DAPE search configuration
# ============================================================================

DAPE_CONFIG = {
    # ========== Dataset configuration ==========
    'dev_data_path': '/home/june/Code/ICML-prepare/datasets/nova/converted_data_100.json',
    
    # ========== Target model configuration ==========
    'target_model_path': '/home/june/cache/huggingface_checkpoints/Qwen2.5-VL-3B-Instruct',
    
    # Inference parameters
    'batch_size': 32,
    'temperature': 0.0,  # Ensure result consistency
    'top_p': 1.0,
    'max_gen_tokens': 512,
    'max_tokens': 4096,  # Reduced from 8192 to fit 72B model GPU memory
    'seed': 0,
    
    # GPU configuration
    'gpu_memory_utilization': 0.95,  # Increased from 0.9 to get more memory
    'tensor_parallel_size': None,
    
    # Path substitution
    'image_path_replacement': {
        'from': '/home/june/datasets/nova',
        'to': '/home/june/datasets/nova'
    },
    
    # ========== Evaluation configuration ==========
    'coord_mode': 'pixel',
    'path_from': '/home/june/datasets/nova',
    'path_to': '/home/june/datasets/nova',
    
    # ========== Meta-LLM configuration (for analyzing prompts) ==========
    'meta_llm_api_base': "https://openrouter.ai/api/v1",
    'meta_llm_model': 'google/gemini-3-flash-preview',
    'meta_llm_api_key': 'Your-API-Key',
    'meta_llm_temperature': 0.7,  # Allow diversity
    'meta_llm_use_vision': False,  # Vision not used in TPE for now
    
    # ========== TPE search parameters ==========
    'num_iterations': 20,           # Number of iterations
    'top_k': 3,                    # Select Top-K best prompts
    'bottom_k': 3,                 # Select Bottom-K worst prompts
    'max_patience': 20,             # Early stopping patience
    'instructions_dir': str(Path(__file__).parent / 'instructions'),
    'meta_instructions_dir': str(Path(__file__).parent / 'meta_instructions'),
    'output_dir': str(OUTPUT_ROOT),
}

# ============================================================================
# Configuration selector
# ============================================================================

import copy

def get_config() -> dict:
    """
    Get configuration
    
    Returns:
        Configuration dictionary
    """
    return copy.deepcopy(DAPE_CONFIG)


# ============================================================================
# Configuration validation
# ============================================================================

def validate_config(config: dict) -> bool:
    """
    Validate configuration validity
    
    Args:
        config: Configuration dictionary
    
    Returns:
        Whether it is valid
    """
    required_keys = [
        'target_model_path',
        'dev_data_path',
        'meta_llm_api_base',
        'meta_llm_model',
        'meta_llm_api_key',
        'instructions_dir',
        'output_dir'
    ]
    
    missing_keys = [key for key in required_keys if key not in config]
    
    if missing_keys:
        print(f"❌ Configuration missing required parameters: {missing_keys}")
        return False
    
    # Check file paths
    dev_path = Path(config['dev_data_path'])
    if not dev_path.exists():
        print(f"❌ Dev dataset path does not exist: {dev_path}")
        return False
    
    instructions_dir = Path(config['instructions_dir'])
    if not (instructions_dir / 'base.txt').exists():
        print(f"❌ base.txt does not exist: {instructions_dir / 'base.txt'}")
        return False
    
    return True

