"""
DAPE module package
"""

# Immediately disable DEBUG logs from third-party libraries
import logging
logging.getLogger('PIL').setLevel(logging.WARNING)
logging.getLogger('PIL.PngImagePlugin').setLevel(logging.WARNING)
logging.getLogger('transformers').setLevel(logging.WARNING)
logging.getLogger('torch').setLevel(logging.WARNING)
logging.getLogger('vllm').setLevel(logging.WARNING)
logging.getLogger('cv2').setLevel(logging.WARNING)

from modules.prompt_manager import PromptManager
from modules.data_manager import DataManager
from modules.target_model import TargetModelRunner
from modules.evaluator import Evaluator
from modules.population import PromptPopulation
from modules.llm_optimizer import LLMOptimizer

# Backward compatibility
TPEOptimizer = LLMOptimizer

__all__ = [
    'PromptManager',
    'DataManager',
    'TargetModelRunner',
    'Evaluator',
    'PromptPopulation',
    'LLMOptimizer',
    'TPEOptimizer',  # Backward compatibility alias
]
