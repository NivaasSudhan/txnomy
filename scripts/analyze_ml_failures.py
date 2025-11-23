#!/usr/bin/env python3
"""Analyze ML pipeline failures by category."""
import json
import os
from collections import defaultdict

def analyze_ml_failures():
    """Analyze ML pipeline failures from evaluation results."""
    
    with open('out/robustness_evaluation.json') as f:
        data = json.load(f)
    
    print("=" * 80)
    print("ML PIPELINE FAILURE ANALYSIS")
    print("=" * 80)
    
    ml_sources = ['MODEL_PREDICTION', 'pattern_rule']
    
    # Collect failures by category
    failures_by_category = defaultdict(lambda: {
        'total': 0,
        'correct': 0,
        'incorrect': 0,
        'confidences': []
    })
    
    predictions_by_category = defaultdict(lambda: {
        'correct': defaultdict(int),
        'incorrect': defaultdict(int)
    })
    
    for result in data.get('dataset_results', []):
        if not result.get('has_ground_truth', False):
            continue
        
        predictions = result.get('predictions', [])
        sources = result.get('sources', [])
        confidences = result.get('confidences', [])
        
        # Get ground truth - need to reconstruct from accuracy metrics
        # For now, we'll use the per-class metrics if available
        per_class = result.get('per_class_metrics', {})
        
        # Try to get actual ground truth from predictions structure
        # Since we don't have ground truth in the JSON, we'll analyze predictions
        # and use confusion matrix if available
        
        confusion_matrix = result.get('confusion_matrix', {})
        if confusion_matrix:
            # Analyze confusion matrix
            print(f"\nDataset: {result.get('dataset', 'unknown')}")
            print(f"  Accuracy: {result.get('accuracy', 0)*100:.1f}%")
            print(f"  ML Pipeline Coverage: ", end='')
            
            ml_count = sum(
                result.get('source_distribution', {}).get(s, {}).get('count', 0)
                for s in ml_sources
            )
            total = result.get('num_samples', 0)
            print(f"{ml_count/total*100:.1f}% ({ml_count}/{total})")
    
    # Analyze per-class metrics
    print("\n\nPER-CLASS METRICS (ML Pipeline)")
    print("-" * 80)
    
    all_per_class = defaultdict(lambda: {
        'precision': [],
        'recall': [],
        'f1': [],
        'support': []
    })
    
    for result in data.get('dataset_results', []):
        if not result.get('has_ground_truth', False):
            continue
        
        per_class = result.get('per_class_metrics', {})
        ml_count = sum(
            result.get('source_distribution', {}).get(s, {}).get('count', 0)
            for s in ml_sources
        )
        
        if ml_count > 0 and per_class:
            for category, metrics in per_class.items():
                all_per_class[category]['precision'].append(metrics.get('precision', 0))
                all_per_class[category]['recall'].append(metrics.get('recall', 0))
                all_per_class[category]['f1'].append(metrics.get('f1', 0))
                all_per_class[category]['support'].append(metrics.get('support', 0))
    
    # Print summary
    print("\nCategory Performance (Average across datasets):")
    print(f"{'Category':<20} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<12}")
    print("-" * 80)
    
    for category in sorted(all_per_class.keys()):
        metrics = all_per_class[category]
        if metrics['precision']:
            avg_precision = sum(metrics['precision']) / len(metrics['precision'])
            avg_recall = sum(metrics['recall']) / len(metrics['recall'])
            avg_f1 = sum(metrics['f1']) / len(metrics['f1'])
            total_support = sum(metrics['support'])
            
            print(f"{category:<20} {avg_precision:<12.3f} {avg_recall:<12.3f} {avg_f1:<12.3f} {total_support:<12.0f}")
    
    # Identify worst performing categories
    print("\n\nWORST PERFORMING CATEGORIES")
    print("-" * 80)
    worst_categories = sorted(
        all_per_class.items(),
        key=lambda x: sum(x[1]['f1']) / len(x[1]['f1']) if x[1]['f1'] else 0
    )[:10]
    
    for category, metrics in worst_categories:
        if metrics['f1']:
            avg_f1 = sum(metrics['f1']) / len(metrics['f1'])
            print(f"{category}: F1 = {avg_f1:.3f}")

if __name__ == '__main__':
    analyze_ml_failures()


