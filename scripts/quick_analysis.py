#!/usr/bin/env python3
"""Quick analysis of evaluation results using available metrics."""
import json

with open('out/robustness_evaluation.json') as f:
    data = json.load(f)

print("=" * 80)
print("QUICK EVALUATION ANALYSIS")
print("=" * 80)

# Overall stats
overall = data.get('overall_statistics', {})
print("\n📊 OVERALL STATISTICS")
print("-" * 80)
if 'macro_f1' in overall:
    print(f"Macro F1: {overall['macro_f1']['mean']:.4f} ± {overall['macro_f1']['std']:.4f}")
    print(f"  Range: {overall['macro_f1']['min']:.4f} - {overall['macro_f1']['max']:.4f}")
if 'accuracy' in overall:
    print(f"Accuracy: {overall['accuracy']['mean']:.4f} ± {overall['accuracy']['std']:.4f}")
    print(f"  Range: {overall['accuracy']['min']:.4f} - {overall['accuracy']['max']:.4f}")

# Per-dataset analysis
print("\n📈 PER-DATASET RESULTS")
print("-" * 80)

fast_path_sources = ['KNOWN_ID', 'STATIC_MAP', 'P2P_DEFAULT', 'CROWD_TEXT']
ml_sources = ['MODEL_PREDICTION', 'pattern_rule']

total_samples = 0
total_fast_path = 0
total_ml = 0
total_accuracy = 0
datasets_with_gt = 0

for result in data.get('dataset_results', []):
    dataset = result.get('dataset', 'unknown')
    has_gt = result.get('has_ground_truth', False)
    accuracy = result.get('accuracy', 0.0)
    source_dist = result.get('source_distribution', {})
    num_samples = result.get('num_samples', 0)
    
    if has_gt:
        datasets_with_gt += 1
        total_accuracy += accuracy
    
    total_samples += num_samples
    
    fast_path_count = sum(source_dist.get(s, {}).get('count', 0) for s in fast_path_sources)
    ml_count = sum(source_dist.get(s, {}).get('count', 0) for s in ml_sources)
    
    total_fast_path += fast_path_count
    total_ml += ml_count
    
    if has_gt:
        print(f"\n{dataset}:")
        print(f"  Samples: {num_samples}")
        print(f"  Accuracy: {accuracy*100:.1f}%")
        print(f"  Fast-Path: {fast_path_count} ({fast_path_count/num_samples*100:.1f}%)")
        print(f"  ML Pipeline: {ml_count} ({ml_count/num_samples*100:.1f}%)")
        print(f"  Source Distribution: {source_dist}")

print("\n" + "=" * 80)
print("🚀 PRODUCTION METRICS SUMMARY")
print("=" * 80)
print(f"Total Samples: {total_samples:,}")
print(f"Fast-Path Coverage: {total_fast_path/total_samples*100:.1f}% ({total_fast_path:,} transactions)")
print(f"ML Pipeline Coverage: {total_ml/total_samples*100:.1f}% ({total_ml:,} transactions)")
if datasets_with_gt > 0:
    print(f"Average Accuracy (datasets with GT): {total_accuracy/datasets_with_gt*100:.1f}%")
print("=" * 80)

