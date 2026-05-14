
import json
import traceback
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple
from datetime import datetime

# Immediately disable third-party library DEBUG logs (before import)
logging.getLogger('PIL').setLevel(logging.WARNING)
logging.getLogger('PIL.PngImagePlugin').setLevel(logging.WARNING)
logging.getLogger('transformers').setLevel(logging.WARNING)
logging.getLogger('torch').setLevel(logging.WARNING)
logging.getLogger('vllm').setLevel(logging.WARNING)
logging.getLogger('cv2').setLevel(logging.WARNING)

from modules import (
    PromptManager, DataManager, TargetModelRunner,
    Evaluator, PromptPopulation, LLMOptimizer
)
from modules.utils import ensure_dir, save_json, append_jsonl, get_timestamp
from modules.logger import setup_logging, get_logger

logger = get_logger(__name__)


class DAPEOptimizer:
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize DAPE Framework
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.output_dir = ensure_dir(Path(config['output_dir']))
        
        # Setup logging
        setup_logging(self.output_dir / "logs")
        
        print("\n" + "="*70)
        print("Initializing DAPE Prompt Optimization Framework")
        print("="*70)
        
        # Initialize components
        print("\n[1/6] Loading prompts...")
        self.prompt_manager = PromptManager(
            config['instructions_dir'],
            str(self.output_dir)
        )
        base_prompt = self.prompt_manager.load_base_prompt()
        variants = self.prompt_manager.load_variant_prompts()
        
        # Generate initial variants if none exist
        if not variants:
            print("\n⚠️ No variants found, generating initial variants using LLM...")
            llm_config = {
                'meta_llm_api_base': config.get('meta_llm_api_base', 'http://localhost:8000/v1'),
                'meta_llm_model': config.get('meta_llm_model', 'Qwen/Qwen2.5-VL-72B-Instruct'),
                'meta_llm_api_key': config.get('meta_llm_api_key', 'dummy'),
            }
            generated_variants = self.prompt_manager.generate_initial_variants_if_needed(
                base_prompt, llm_config
            )
            if generated_variants:
                variants.update(generated_variants)
                print(f"✓ Generated {len(generated_variants)} variants successfully")
            else:
                print("⚠️ Failed to generate variants from LLM, proceeding with base prompt only")
        
        print("\n[2/6] Loading data...")
        self.data_manager = DataManager(
            config['dev_data_path']  # train, dev, test use the same dataset
        )
        
        print("\n[3/6] Initializing target model...")
        self.target_runner = TargetModelRunner(
            config['target_model_path'],
            gpu_memory_utilization=config.get('gpu_memory_utilization', 0.9),
            batch_size=config.get('batch_size', 64),
            tensor_parallel_size=config.get('tensor_parallel_size'),
            image_path_replacement=config.get('image_path_replacement')
        )
        self.target_runner.init_model(
            temperature=config.get('temperature', 0.0),
            top_p=config.get('top_p', 1.0),
            max_gen_tokens=config.get('max_gen_tokens', 512),
            seed=config.get('seed', 42)
        )
        
        print("\n[4/6] Initializing evaluator...")
        self.evaluator = Evaluator()
        
        print("\n[5/6] Initializing LLM optimizer...")
        self.llm_optimizer = LLMOptimizer(
            api_base=config.get('meta_llm_api_base', 'http://localhost:8000/v1'),
            model_name=config.get('meta_llm_model', 'Qwen/Qwen2.5-VL-72B-Instruct'),
            api_key=config.get('meta_llm_api_key', 'dummy'),
            temperature=config.get('meta_llm_temperature', 0.7),
            use_vision=config.get('meta_llm_use_vision', True),
            output_dir=str(self.output_dir)
        )
        
        print("\n[6/6] Initializing prompt population...")
        self.population = PromptPopulation()
        self.population.add_prompt('base', base_prompt, source='base.txt')
        for name, prompt in variants.items():
            self.population.add_prompt(name, prompt, source='variant')
        
        print("\n✅ Ready!\n")
    
    def run_search(self, num_iterations: int = 5) -> Tuple[str, float]:
        """Execute DAPE optimization"""
        print("\n" + "="*70)
        print("Starting DAPE Prompt Optimization")
        print("="*70)
        
        best_prompt = self.population.population['base']['text']
        best_score = None
        max_patience = self.config.get('max_patience', 10)
        consecutive_no_improvement = 0
        convergence_history = []
        
        for iteration in range(num_iterations):
            print(f"\n{'='*70}")
            print(f"Iteration {iteration + 1}/{num_iterations}")
            print(f"{'='*70}")
            
            self._current_iteration = iteration
            
            try:
                # Step 0: Evaluate all prompts at initialization
                if iteration == 0:
                    print("\n[Step 0] Evaluating initial prompt population...")
                    self._evaluate_all_prompts()
                    top_prompts_list = self.population.get_top_prompts(k=1)
                    if top_prompts_list:
                        best_score = top_prompts_list[0][1].get('score', 0.0)
                        best_prompt = top_prompts_list[0][1].get('text', best_prompt)
                        print(f"\n   Initial baseline score: {best_score:.4f}")
                
                # Step 1: Get base prompt performance
                print("\n[Step 1] Getting Base Prompt performance and selecting comparison samples...")
                base_data = self.population.population.get('base', {})
                base_score = base_data.get('score', 0.0)
                base_text = base_data.get('text', '')
                print(f"   📍 Base Prompt score (reference): {base_score:.4f}")
                
                stats = self.population.get_distribution_stats()
                print(f"\n   Population statistics:")
                print(f"     - Count: {stats.get('count', 0)}")
                print(f"     - Mean score: {stats.get('mean', 0):.4f}")
                print(f"     - Max score: {stats.get('max', 0):.4f}")
                print(f"     - Min score: {stats.get('min', 0):.4f}")
                
                # Step 2: Select comparison samples
                all_non_base = [
                    (name, data) for name, data in self.population.population.items()
                    if name != 'base'
                ]
                all_non_base_sorted = sorted(all_non_base, key=lambda x: x[1].get('score', 0), reverse=True)
                
                if len(all_non_base_sorted) == 0:
                    print("⚠️ No other prompts available in population, skipping this iteration")
                    continue
                
                k = min((iteration // 2) + 1, len(all_non_base_sorted) // 2)
                print(f"\n   🔄 Dynamic comparison strategy: Iteration {iteration + 1} → Selecting Top-{k} vs Bottom-{k}")
                
                better_prompts = all_non_base_sorted[:k]
                worse_prompts = list(reversed(all_non_base_sorted))[:k]
                
                better_names = [p[0] for p in better_prompts]
                better_data = [p[1] for p in better_prompts]
                better_scores = [d.get('score', 0) for d in better_data]
                
                worse_names = [p[0] for p in worse_prompts]
                worse_data = [p[1] for p in worse_prompts]
                worse_scores = [d.get('score', 0) for d in worse_data]
                
                print(f"\n   ✅ High-performance prompts (Top-{k}):")
                for i, (name, score) in enumerate(zip(better_names, better_scores)):
                    diff = score - base_score
                    sign = "+" if diff >= 0 else ""
                    print(f"     {i+1}. {name}: {score:.4f} (vs base: {sign}{diff:.4f})")
                
                print(f"\n   ⚠️ Low-performance prompts (Bottom-{k}):")
                for i, (name, score) in enumerate(zip(worse_names, worse_scores)):
                    diff = score - base_score
                    sign = "+" if diff >= 0 else ""
                    print(f"     {i+1}. {name}: {score:.4f} (vs base: {sign}{diff:.4f})")
                
                # Step 3: Analyze distribution and generate new prompt
                print("\n[Step 2] Analyzing prompt differences and optimizing based on Base...")
                new_prompt = self.llm_optimizer.analyze_distribution(
                    base_text=base_text,
                    base_score=base_score,
                    better_prompts=[d['text'] for d in better_data],
                    worse_prompts=[d['text'] for d in worse_data],
                    better_scores=better_scores,
                    worse_scores=worse_scores,
                    iteration=iteration + 1
                )
                
                if new_prompt is None:
                    print("⚠️ Meta-LLM did not return a valid prompt, skipping this iteration")
                    consecutive_no_improvement += 1
                    print(f"   (Consecutive failures: {consecutive_no_improvement}/{max_patience})")
                    if consecutive_no_improvement >= max_patience:
                        print(f"\n⚠️ Meta-LLM failed {consecutive_no_improvement} times consecutively, stopping search")
                        break
                    continue
                
                # Step 4: Evaluate new prompt
                print("\n[Step 3] Evaluating new prompt...")
                new_score = self._evaluate_prompt(new_prompt)
                
                self.population.add_prompt(
                    f'dape_gen_{iteration}',
                    new_prompt,
                    score=new_score,
                    source='dape_generated'
                )
                
                print(f"\n   New prompt score: {new_score:.4f}")
                
                # Step 5: Update best prompt
                if new_score > best_score:
                    improvement = new_score - best_score
                    best_score = new_score
                    best_prompt = new_prompt
                    consecutive_no_improvement = 0
                    print(f"   ✨ Found better prompt! Score improved from {best_score - improvement:.4f} to {best_score:.4f} "
                          f"(+{improvement:.4f})")
                else:
                    consecutive_no_improvement += 1
                    print(f"   No improvement (Score: {new_score:.4f} vs Best: {best_score:.4f}) "
                          f"(Consecutive no improvement: {consecutive_no_improvement}/{max_patience} iterations)")
                    if consecutive_no_improvement >= max_patience:
                        print(f"\n⚠️ No improvement for {consecutive_no_improvement} iterations, stopping search early")
                        break
                
                # Step 6: Update population generation
                self.population.generation += 1
                
                # Step 7: Display updated population statistics
                print(f"\n[Step 4] Updated population statistics:")
                updated_stats = self.population.get_distribution_stats()
                updated_top = self.population.get_top_prompts(k=3)
                updated_bottom = self.population.get_bottom_prompts(k=3)
                
                print(f"   Updated population statistics:")
                print(f"     - Count: {updated_stats.get('count', 0)}")
                print(f"     - Mean score: {updated_stats.get('mean', 0):.4f}")
                print(f"     - Max score: {updated_stats.get('max', 0):.4f}")
                print(f"     - Min score: {updated_stats.get('min', 0):.4f}")
                print(f"     - Std dev: {updated_stats.get('std', 0):.4f}")
                print(f"     - Top-3 std dev: {updated_stats.get('top_3_std', 0):.6f} (convergence metric)")
                print(f"     - Top-5 std dev: {updated_stats.get('top_5_std', 0):.6f}")
                print(f"   New Top-3 Prompts:")
                for i, (name, data) in enumerate(updated_top):
                    print(f"     {i+1}. {name}: {data.get('score', 0):.4f}")
                print(f"   New Bottom-3 Prompts:")
                for i, (name, data) in enumerate(updated_bottom):
                    print(f"     {i+1}. {name}: {data.get('score', 0):.4f}")
                
                # Step 8: Detect convergence
                convergence_status = self._check_convergence(updated_stats, iteration)
                convergence_history.append(convergence_status)
                
                if convergence_status['is_converged']:
                    print(f"\n   🔴 Convergence detected:")
                    print(f"      - Top-3 std dev: {convergence_status['top_3_std']:.6f} (Threshold: {convergence_status['threshold']:.6f})")
                    print(f"      - Reason: {convergence_status['reason']}")
                    print(f"      - Recommendation: {convergence_status['recommendation']}")
                else:
                    print(f"\n   ✓ No convergence detected, Top-3 std = {convergence_status['top_3_std']:.6f}")
                
            except Exception as e:
                print(f"\n❌ Error in iteration {iteration + 1}: {e}")
                traceback.print_exc()
                continue
        
        # Final results
        print("\n" + "="*70)
        print("✅ DAPE optimization completed!")
        print("="*70)
        print(f"\nBest prompt score: {best_score:.4f}")
        print(f"Best prompt preview:\n{best_prompt[:200]}...")
        
        self._save_population()
        self._save_convergence_report(convergence_history)
        
        return best_prompt, best_score
    
    def _check_convergence(self, stats: Dict, iteration: int) -> Dict:
        """Detect if converged"""
        top_3_std = stats.get('top_3_std', 0)
        top_3_scores = stats.get('top_3_scores', [])
        convergence_threshold = self.config.get('convergence_threshold', 0.0001)
        is_converged = top_3_std < convergence_threshold
        
        reason = ""
        recommendation = ""
        
        if is_converged:
            if len(top_3_scores) >= 3:
                score_diff = max(top_3_scores) - min(top_3_scores)
                if score_diff < 0.00001:
                    reason = "Top-3 scores identical (difference < 0.00001)"
                    recommendation = "★ Strong recommendation: Converged. Meta-LLM has no gradient signal. Consider stopping search or enabling exploration strategy."
                else:
                    reason = f"Top-3 scores very close (std dev {top_3_std:.6f})"
                    recommendation = "☆ Recommendation: Top-3 clustered, gradient information very weak."
        else:
            reason = "No convergence detected"
            recommendation = "Continue normal search"
        
        convergence_record = {
            'iteration': iteration,
            'is_converged': is_converged,
            'top_3_std': top_3_std,
            'top_3_scores': top_3_scores,
            'threshold': convergence_threshold,
            'reason': reason,
            'recommendation': recommendation,
            'timestamp': datetime.now().isoformat()
        }
        
        self._save_convergence_record(convergence_record)
        return convergence_record
    
    def _save_convergence_record(self, record: Dict) -> None:
        """Save convergence records in real-time"""
        if not hasattr(self, '_convergence_log_file'):
            self._convergence_log_file = self.output_dir / f"convergence_log_{get_timestamp()}.jsonl"
        
        iteration = record.get('iteration', -1)
        top_3 = self.population.get_top_prompts(k=3)
        bottom_3 = self.population.get_bottom_prompts(k=3)
        
        complete_record = {
            **record,
            'prompts_snapshot': {
                'top_3': [
                    {
                        'name': name,
                        'text': data.get('text', ''),
                        'score': data.get('score'),
                        'source': data.get('source')
                    }
                    for name, data in top_3
                ],
                'bottom_3': [
                    {
                        'name': name,
                        'text': data.get('text', ''),
                        'score': data.get('score'),
                        'source': data.get('source')
                    }
                    for name, data in bottom_3
                ]
            }
        }
        
        try:
            append_jsonl(complete_record, self._convergence_log_file)
        except Exception as e:
            print(f"⚠️ Failed to save convergence record: {e}")
    
    def _save_convergence_report(self, convergence_history: List[Dict]) -> None:
        """Save convergence diagnostic report"""
        timestamp = get_timestamp()
        report_file = self.output_dir / f"convergence_report_{timestamp}.json"
        
        final_history = convergence_history
        if hasattr(self, '_convergence_log_file') and self._convergence_log_file.exists():
            final_history = []
            try:
                with open(self._convergence_log_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            final_history.append(json.loads(line))
            except Exception as e:
                print(f"⚠️ Failed to read convergence log: {e}")
                final_history = convergence_history
        
        report = {
            'timestamp': timestamp,
            'total_iterations': len(final_history),
            'convergence_detected': any(c.get('is_converged', False) for c in final_history),
            'first_convergence_at': next((c['iteration'] for c in final_history if c.get('is_converged')), None),
            'convergence_history': final_history,
            'final_summary': {
                'reason': final_history[-1]['reason'] if final_history else 'N/A',
                'recommendation': final_history[-1]['recommendation'] if final_history else 'N/A'
            }
        }
        
        save_json(report, report_file)
        
        print(f"\n📊 Convergence diagnostic report saved to: {report_file}")
        
        if report['convergence_detected']:
            first_conv_iter = report['first_convergence_at']
            print(f"\n🔴 Convergence detection summary:")
            print(f"   - First convergence detected at iteration: {first_conv_iter}")
            print(f"   - Final recommendation: {report['final_summary']['recommendation']}")
        else:
            print(f"\n✓ No convergence detected during search, maintaining diversity")
    
    def _evaluate_all_prompts(self) -> None:
        """Evaluate all existing prompts"""
        for name, data in self.population.population.items():
            if data.get('score') is None:
                print(f"   Evaluating '{name}'...", end="", flush=True)
                try:
                    score = self._evaluate_prompt(data['text'])
                    self.population.population[name]['score'] = score
                    print(f" ✓ Score: {score:.4f}")
                except Exception as e:
                    print(f" ✗ Error: {e}")
                    self.population.population[name]['score'] = 0.0
    
    def _save_population(self) -> None:
        """Save population information"""
        timestamp = get_timestamp()
        population_file = self.output_dir / f"population_{timestamp}.json"
        
        population_data = {
            'timestamp': timestamp,
            'generation': self.population.generation,
            'population': {}
        }
        
        for name, data in self.population.population.items():
            population_data['population'][name] = {
                'text': data.get('text', ''),
                'score': data.get('score'),
                'source': data.get('source'),
                'generation': data.get('generation')
            }
        
        
        save_json(population_data, population_file)
        print(f"\n💾 Population info saved to: {population_file}")
    
    def _evaluate_prompt(self, prompt: str) -> float:
        """Evaluate a single prompt"""
        all_scores = []
        total_samples = 0
        
        prompt_hash = str(hash(prompt))[-8:]
        prompt_name = f"prompt_{prompt_hash}"
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Starting Prompt Evaluation")
        logger.info(f"Prompt: {prompt}...")
        logger.info(f"{'='*60}")
        
        try:
            for mini_batch, batch_idx, total_batches in self.data_manager.get_dev_iterator(
                self.config.get('batch_size', 32)
            ):
                infer_results = self.target_runner.infer_batch(mini_batch, prompt)
                
                if not infer_results:
                    print(f"     Batch {batch_idx + 1}/{total_batches}: 0 valid samples", end="\r", flush=True)
                    continue
                
                self._save_inference_results(infer_results, getattr(self, '_current_iteration', 0), prompt_name)
                
                batch_scores, _ = self.evaluator.evaluate_batch(
                    infer_results,
                    coord_mode=self.config.get('coord_mode', 'pixel'),
                    path_from=self.config.get('path_from'),
                    path_to=self.config.get('path_to')
                )
                all_scores.extend(batch_scores)
                total_samples += len(infer_results)
                
                batch_avg = sum(batch_scores) / len(batch_scores) if batch_scores else 0.0
                logger.info(f"Batch {batch_idx + 1}/{total_batches}: {len(infer_results)} samples, "
                           f"avg mAP: {batch_avg:.4f}, overall avg: {sum(all_scores) / len(all_scores):.4f}")
                
                print(f"     Progress: {batch_idx + 1}/{total_batches} | "
                      f"Evaluated: {total_samples} samples | "
                      f"Current avg mAP: {sum(all_scores) / len(all_scores):.4f}", 
                      end="\r", flush=True)
            
            avg_score = sum(all_scores) / len(all_scores) if all_scores else 0.0
            logger.info(f"\n{'='*60}")
            logger.info(f"Evaluation completed! Total samples: {total_samples}, Final avg mAP@0.5: {avg_score:.4f}")
            logger.info(f"{'='*60}\n")
            
            print(f"     Completed! Total samples: {total_samples} | Final mAP@0.5: {avg_score:.4f}          ")
            return avg_score
        
        except Exception as e:
            logger.error(f"Evaluation failed: {e}", exc_info=True)
            print(f"\n     ❌ Evaluation failed: {e}")
            return 0.0
    
    def _save_inference_results(self, results: List[Dict], iteration: int, prompt_name: str) -> None:
        """Save inference results"""
        if not hasattr(self, '_inference_results_dir'):
            self._inference_results_dir = self.output_dir / "inference_results"
            self._inference_results_dir.mkdir(parents=True, exist_ok=True)
        
        safe_prompt_name = prompt_name.replace('/', '_').replace(' ', '_')[:30]
        results_file = self._inference_results_dir / f"inference_iter{iteration:02d}_{safe_prompt_name}.jsonl"
        
        try:
            for result in results:
                save_record = {
                    'iteration': iteration,
                    'prompt_name': prompt_name,
                    'timestamp': datetime.now().isoformat(),
                    'sample_idx': result['sample_idx'],
                    'image_path': result['image_path'],
                    'answer': result['answer'],
                    'parsed_boxes': result['parsed_boxes']
                }
                append_jsonl(save_record, results_file)
        except Exception as e:
            print(f"⚠️ Failed to save inference results: {e}")
