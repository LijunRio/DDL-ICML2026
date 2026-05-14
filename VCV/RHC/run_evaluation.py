#!/usr/bin/env python3
"""Evaluation script with CSV generation."""

import json
import re
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from evluate import evaluate_results

def parse_filename(filename):
    """Parse model and prompt from filename.
    
    Example:
        Qwen2.5-VL-32B-Instruct_base_repeat1.json
    
    Returns:
        (model, prompt) tuple
    """
    # Remove .json suffix
    name = filename.replace('.json', '')
    
    # Remove _repeatN suffix
    if '_repeat' in name:
        name = name.rsplit('_repeat', 1)[0]
    
    # Model ends with "Instruct", prompt comes after _
    match = re.match(r'(Qwen[\d\.\-VL]+B-Instruct)_(.*)', name)
    
    if match:
        model = match.group(1)
        prompt = match.group(2)
    else:
        model = name
        prompt = 'default'
    
    return model, prompt

def build_csv(evaluation_json_path, csv_output_path):
    """Build CSV from evaluation results JSON."""
    
    # Load evaluation results
    with open(evaluation_json_path, 'r') as f:
        results = json.load(f)
    
    individual_results = results['individual_results']
    
    # Group by model and prompt
    grouped = defaultdict(list)
    
    for filename, metrics in individual_results.items():
        model, prompt = parse_filename(filename)
        grouped[(model, prompt)].append(metrics)
    
    # Compute average metrics for each group
    data = []
    for (model, prompt), metrics_list in sorted(grouped.items()):
        # Compute average metrics
        avg_metrics = {
            'iou_at_0.25': {
                'precision': np.mean([m['iou_at_0.25']['precision'] for m in metrics_list]),
                'recall': np.mean([m['iou_at_0.25']['recall'] for m in metrics_list]),
                'f1_score': np.mean([m['iou_at_0.25']['f1_score'] for m in metrics_list]),
            },
            'iou_at_0.50': {
                'precision': np.mean([m['iou_at_0.50']['precision'] for m in metrics_list]),
                'recall': np.mean([m['iou_at_0.50']['recall'] for m in metrics_list]),
                'f1_score': np.mean([m['iou_at_0.50']['f1_score'] for m in metrics_list]),
            },
            'iou_at_0.75': {
                'precision': np.mean([m['iou_at_0.75']['precision'] for m in metrics_list]),
                'recall': np.mean([m['iou_at_0.75']['recall'] for m in metrics_list]),
                'f1_score': np.mean([m['iou_at_0.75']['f1_score'] for m in metrics_list]),
            },
            'mAP': {
                'mAP@25': np.mean([m['mAP']['mAP@25'] for m in metrics_list]),
                'mAP@50': np.mean([m['mAP']['mAP@50'] for m in metrics_list]),
                'mAP@75': np.mean([m['mAP']['mAP@75'] for m in metrics_list]),
                'mAP': np.mean([m['mAP']['mAP'] for m in metrics_list]),
            }
        }
        
        row = {
            'Model': model,
            'Prompt': prompt,
            # IoU@0.25
            'P@0.25': round(avg_metrics['iou_at_0.25']['precision'], 4),
            'R@0.25': round(avg_metrics['iou_at_0.25']['recall'], 4),
            'F1@0.25': round(avg_metrics['iou_at_0.25']['f1_score'], 4),
            # IoU@0.50
            'P@0.50': round(avg_metrics['iou_at_0.50']['precision'], 4),
            'R@0.50': round(avg_metrics['iou_at_0.50']['recall'], 4),
            'F1@0.50': round(avg_metrics['iou_at_0.50']['f1_score'], 4),
            # IoU@0.75
            'P@0.75': round(avg_metrics['iou_at_0.75']['precision'], 4),
            'R@0.75': round(avg_metrics['iou_at_0.75']['recall'], 4),
            'F1@0.75': round(avg_metrics['iou_at_0.75']['f1_score'], 4),
            # mAP
            'mAP@25': round(avg_metrics['mAP']['mAP@25'], 4),
            'mAP@50': round(avg_metrics['mAP']['mAP@50'], 4),
            'mAP@75': round(avg_metrics['mAP']['mAP@75'], 4),
            'mAP_avg': round(avg_metrics['mAP']['mAP'], 4),
        }
        
        data.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Define model size order
    model_order = {
        'Qwen2.5-VL-3B-Instruct': 0,
        'Qwen2.5-VL-7B-Instruct': 1,
        'Qwen2.5-VL-32B-Instruct': 2,
        'Qwen2.5-VL-72B-Instruct': 3,
    }
    
    # Sort by model size and prompt
    df['model_order'] = df['Model'].map(model_order).fillna(99)
    df = df.sort_values(['model_order', 'Prompt']).reset_index(drop=True)
    df = df.drop(columns=['model_order'])
    
    # Save as CSV
    df.to_csv(csv_output_path, index=False)
    
    # Print statistics
    print(f"\n✓ CSV saved to {csv_output_path}")
    print(f"✓ Total rows: {len(df)}")
    print(f"✓ Models: {df['Model'].nunique()}")
    print(f"✓ Prompts: {df['Prompt'].nunique()}")
    print(f"✓ Model list:")
    for model in sorted(df['Model'].unique()):
        print(f"  - {model}")
    print(f"\n✓ Prompt list:")
    for prompt in sorted(df['Prompt'].unique()):
        print(f"  - {prompt}")
    
    print("\nPreview (first 10 rows):")
    print(df.head(10).to_string())
    print("\nPreview (last 5 rows):")
    print(df.tail(5).to_string())

if __name__ == "__main__":
    # Result directory and file paths
    results_dir = Path("./final_outputs/Qwen2.5-VL-3B-Instruct")
    gt_file = "/u/home/lj0/Code/ICML25/datasets/train_test_split/BrainTumor_test_len_293.json"
    output_json = "./final_outputs/evaluation_results_BTD.json"
    output_csv = "./final_outputs/results_avg.csv"

    # Check if GT file exists
    if not Path(gt_file).exists():
        print(f"❌ GT file not found: {gt_file}")
        print("Please update the path in this script")
        exit(1)
    
    # Find all result JSON files
    result_files = sorted([str(f) for f in results_dir.glob("*.json")])
    
    if not result_files:
        print(f"❌ No result files found in {results_dir}")
        exit(1)
    
    print(f"✅ Found {len(result_files)} result files")
    print(f"✅ GT file: {gt_file}\n")
    
    # Run evaluation
    print("=" * 80)
    print("Step 1: Evaluating results...")
    print("=" * 80)
    results = evaluate_results(
        result_files,
        gt_file,
        output_file=output_json,
        average=True
    )
    
    # Build CSV
    print("\n" + "=" * 80)
    print("Step 2: Building CSV from evaluation results...")
    print("=" * 80)
    build_csv(output_json, output_csv)
    
    print("\n" + "=" * 80)
    print("✅ Done! Both evaluation and CSV generation completed.")
    print("=" * 80)
