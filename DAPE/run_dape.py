#!/usr/bin/env python3
import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime

# Add project paths
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).parent))

# Import DAPE optimization framework
from dape_gen import DAPEOptimizer
from dape_config import get_config, validate_config

# ============================================================================
# Logging configuration
# ============================================================================

def setup_logging(log_dir: Path):
    """Setup logging system - output to console only"""
    # Create logger
    logger = logging.getLogger('DAPE')
    logger.setLevel(logging.INFO)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)
    
    # Add handler
    logger.addHandler(console_handler)
    
    return logger, None


# ============================================================================
# Main function
# ============================================================================

def main():
    """Main function"""
    
    # Command line arguments
    parser = argparse.ArgumentParser(
        description='DAPE (Data-Aware Prompt Evolution) Prompt optimization framework',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Usage examples:
  python run_dape.py                                 # Use default config
  python run_dape.py -n 10                           # Custom iteration count
  python run_dape.py --api-key YOUR_KEY              # Custom API key
        """
    )
    
    parser.add_argument(
        '-n', '--iterations',
        type=int,
        default=None,
        help='Number of iterations (overrides config file)'
    )
    parser.add_argument(
        '--api-key',
        type=str,
        default=None,
        help='Meta-LLM API key (overrides config file)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory (overrides config file)'
    )
    parser.add_argument(
        '--model-path',
        type=str,
        default=None,
        help='Target model path (overrides config file)'
    )
    parser.add_argument(
        '-d', '--data',
        type=str,
        default=None,
        help='Dataset path (overrides config file)'
    )
    parser.add_argument(
        '--image-path-from',
        type=str,
        default=None,
        help='Image path replacement source (overrides config file)'
    )
    parser.add_argument(
        '--image-path-to',
        type=str,
        default=None,
        help='Image path replacement target (overrides config file)'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_dir = Path(__file__).parent / 'logs'
    logger, log_file = setup_logging(log_dir)
    
    try:
        logger.info("="*70)
        logger.info("DAPE Prompt Optimization Framework starting")
        logger.info("="*70)
        
        # Load config
        logger.info(f"\n[1/5] Loading configuration")
        config = get_config()
        
        # Override config
        if args.iterations:
            config['num_iterations'] = args.iterations
            logger.info(f"   Override: num_iterations = {args.iterations}")
        
        if args.api_key:
            config['meta_llm_api_key'] = args.api_key
            logger.info(f"   Override: meta_llm_api_key")
        
        if args.output_dir:
            config['output_dir'] = args.output_dir
            logger.info(f"   Override: output_dir = {args.output_dir}")
        
        if args.model_path:
            config['target_model_path'] = args.model_path
            logger.info(f"   Override: target_model_path = {args.model_path}")
        
        if args.data:
            config['dev_data_path'] = args.data
            logger.info(f"   Override: dataset path = {args.data}")
        
        if args.image_path_from:
            config['image_path_replacement']['from'] = args.image_path_from
            logger.info(f"   Override: image_path_replacement.from = {args.image_path_from}")
        
        if args.image_path_to:
            config['image_path_replacement']['to'] = args.image_path_to
            logger.info(f"   Override: image_path_replacement.to = {args.image_path_to}")
        
        # Validate config
        logger.info(f"\n[2/5] Validating configuration")
        if not validate_config(config):
            logger.error("❌ Configuration validation failed")
            return 1
        
        logger.info("   ✓ All configuration is valid")
        
        # Print config summary
        logger.info(f"\nConfiguration summary:")
        logger.info(f"  - Iterations: {config['num_iterations']}")
        logger.info(f"  - Batch size: {config['batch_size']}")
        logger.info(f"  - Target model: {config['target_model_path']}")
        logger.info(f"  - Meta-LLM: {config['meta_llm_model']}")
        logger.info(f"  - Output directory: {config['output_dir']}")
        logger.info(f"  - Log file: {log_file}")
        
        # Create DAPE optimizer
        logger.info(f"\n[3/5] Initializing DAPE optimization framework")
        searcher = DAPEOptimizer(config)
        logger.info("   ✓ Framework initialization completed")
        
        # Run optimization
        logger.info(f"\n[4/5] Running DAPE optimization")
        
        best_prompt, best_score = searcher.run_search(
            num_iterations=config['num_iterations']
        )
        
        logger.info(f"\n[5/5] Saving results")
        
        # Save best prompt
        prompt_path = searcher.prompt_manager.save_prompt(
            'best_dape',
            best_prompt,
            metadata={
                'score': best_score,
                'method': 'dape_optimization',
                'num_iterations': config['num_iterations'],
                'timestamp': datetime.now().isoformat(),
                'log_file': str(log_file),
            }
        )
        
        logger.info(f"\n{'='*70}")
        logger.info("✅ DAPE optimization experiment completed successfully!")
        logger.info(f"{'='*70}")
        logger.info(f"\nFinal results:")
        logger.info(f"  - Best score: {best_score:.4f}")
        logger.info(f"  - Save location: {prompt_path}")
        logger.info(f"  - Log location: {log_file}")
        logger.info(f"\nBest prompt preview:")
        logger.info(f"{best_prompt[:300]}...")
        
        return 0
    
    except KeyboardInterrupt:
        logger.warning("\n⚠️ User interrupted experiment")
        return 130
    
    except Exception as e:
        logger.error(f"\n❌ Experiment failed: {type(e).__name__}: {e}")
        logger.debug(f"\nDetailed error:", exc_info=True)
        return 1


# ============================================================================
# Entry point
# ============================================================================

if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
