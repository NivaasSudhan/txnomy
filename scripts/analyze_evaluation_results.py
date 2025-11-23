#!/usr/bin/env python3
"""
Analyze robustness evaluation results.
Focuses on:
1. Accuracy by source (fast-path vs ML)
2. Confidence calibration
3. Fast-path coverage
4. ML accuracy
"""
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

def load_evaluation_results(filepath: str = 'out/robustness_evaluation.json') -> dict:
    """Load evaluation results from JSON file."""
    if not os.path.exists(filepath):
        print(f"❌ Results file not found: {filepath}")
        return None
    
    with open(filepath, 'r') as f:
        return json.load(f)

def analyze_by_source(results: dict) -> Dict[str, dict]:
    """Analyze accuracy by pipeline source."""
    source_stats = defaultdict(lambda: {
        'total': 0,
        'correct': 0,
        'accuracy': 0.0,
        'confidence_sum': 0.0,
        'confidence_count': 0,
        'low_confidence': 0,
        'high_confidence': 0
    })
    
    # Handle list structure (dataset_results is a list)
    dataset_list = results.get('dataset_results', [])
    if not dataset_list:
        # Try dict structure
        datasets = results.get('datasets', {})
        dataset_list = [{'dataset': k, **v} for k, v in datasets.items()]
    
    for dataset_data in dataset_list:
        if 'predictions' not in dataset_data:
            continue
        
        predictions = dataset_data['predictions']
        sources = dataset_data.get('sources', [])
        confidences = dataset_data.get('confidences', [])
        
        # Get ground truth if available
        ground_truth = None
        if 'ground_truth' in dataset_data:
            ground_truth = dataset_data['ground_truth']
        elif dataset_data.get('has_ground_truth', False):
            # Try to reconstruct from accuracy metrics
            # We can't calculate per-source accuracy without ground truth
            continue
        
        if not ground_truth or len(ground_truth) != len(predictions):
            continue
        
        for i, (pred_category, truth) in enumerate(zip(predictions, ground_truth)):
            source = sources[i] if i < len(sources) else 'UNKNOWN'
            confidence = confidences[i] if i < len(confidences) else 0.0
            
            source_stats[source]['total'] += 1
            source_stats[source]['confidence_sum'] += confidence
            source_stats[source]['confidence_count'] += 1
            
            if confidence < 0.5:
                source_stats[source]['low_confidence'] += 1
            elif confidence >= 0.7:
                source_stats[source]['high_confidence'] += 1
            
            if pred_category == truth:
                source_stats[source]['correct'] += 1
    
    # Calculate accuracies
    for source in source_stats:
        stats = source_stats[source]
        if stats['total'] > 0:
            stats['accuracy'] = stats['correct'] / stats['total']
        if stats['confidence_count'] > 0:
            stats['mean_confidence'] = stats['confidence_sum'] / stats['confidence_count']
    
    return dict(source_stats)

def analyze_fast_path_coverage(results: dict) -> dict:
    """Analyze fast-path coverage (Moat + StaticMap + P2P + Crowd-Text)."""
    fast_path_sources = ['KNOWN_ID', 'STATIC_MAP', 'P2P_DEFAULT', 'CROWD_TEXT']
    ml_sources = ['MODEL_PREDICTION', 'pattern_rule']
    
    total_transactions = 0
    fast_path_count = 0
    ml_count = 0
    other_count = 0
    
    fast_path_correct = 0
    fast_path_total = 0
    ml_correct = 0
    ml_total = 0
    
    # Handle list structure
    dataset_list = results.get('dataset_results', [])
    if not dataset_list:
        datasets = results.get('datasets', {})
        dataset_list = [{'dataset': k, **v} for k, v in datasets.items()]
    
    for dataset_data in dataset_list:
        if 'predictions' not in dataset_data:
            continue
        
        predictions = dataset_data['predictions']
        sources = dataset_data.get('sources', [])
        
        # Get ground truth if available
        ground_truth = None
        if 'ground_truth' in dataset_data:
            ground_truth = dataset_data['ground_truth']
        elif dataset_data.get('has_ground_truth', False):
            # Can't calculate accuracy without ground truth
            continue
        
        if not ground_truth or len(ground_truth) != len(predictions):
            continue
        
        for i, (pred_category, truth) in enumerate(zip(predictions, ground_truth)):
            source = sources[i] if i < len(sources) else 'UNKNOWN'
            
            total_transactions += 1
            
            if source in fast_path_sources:
                fast_path_count += 1
                fast_path_total += 1
                if pred_category == truth:
                    fast_path_correct += 1
            elif source in ml_sources:
                ml_count += 1
                ml_total += 1
                if pred_category == truth:
                    ml_correct += 1
            else:
                other_count += 1
    
    fast_path_coverage = (fast_path_count / total_transactions * 100) if total_transactions > 0 else 0
    ml_coverage = (ml_count / total_transactions * 100) if total_transactions > 0 else 0
    
    fast_path_accuracy = (fast_path_correct / fast_path_total * 100) if fast_path_total > 0 else 0
    ml_accuracy = (ml_correct / ml_total * 100) if ml_total > 0 else 0
    
    return {
        'total_transactions': total_transactions,
        'fast_path_coverage': fast_path_coverage,
        'ml_coverage': ml_coverage,
        'other_coverage': (other_count / total_transactions * 100) if total_transactions > 0 else 0,
        'fast_path_accuracy': fast_path_accuracy,
        'ml_accuracy': ml_accuracy,
        'fast_path_count': fast_path_count,
        'ml_count': ml_count,
        'other_count': other_count,
        'fast_path_correct': fast_path_correct,
        'ml_correct': ml_correct
    }

def analyze_confidence_calibration(results: dict) -> dict:
    """Analyze confidence calibration."""
    confidence_bins = {
        'very_high': {'range': (0.9, 1.0), 'correct': 0, 'total': 0},
        'high': {'range': (0.7, 0.9), 'correct': 0, 'total': 0},
        'medium': {'range': (0.5, 0.7), 'correct': 0, 'total': 0},
        'low': {'range': (0.0, 0.5), 'correct': 0, 'total': 0}
    }
    
    all_confidences = []
    all_correct = []
    
    # Handle list structure
    dataset_list = results.get('dataset_results', [])
    if not dataset_list:
        datasets = results.get('datasets', {})
        dataset_list = [{'dataset': k, **v} for k, v in datasets.items()]
    
    for dataset_data in dataset_list:
        if 'predictions' not in dataset_data:
            continue
        
        predictions = dataset_data['predictions']
        ground_truth = dataset_data.get('ground_truth', [])
        
        if not ground_truth:
            continue
        
        confidences = dataset_data.get('confidences', [])
        
        for i, (pred_category, truth) in enumerate(zip(predictions, ground_truth)):
            confidence = confidences[i] if i < len(confidences) else 0.0
            is_correct = (pred_category == truth)
            
            all_confidences.append(confidence)
            all_correct.append(is_correct)
            
            # Bin by confidence
            for bin_name, bin_data in confidence_bins.items():
                min_conf, max_conf = bin_data['range']
                if min_conf <= confidence < max_conf or (bin_name == 'very_high' and confidence == 1.0):
                    bin_data['total'] += 1
                    if is_correct:
                        bin_data['correct'] += 1
    
    # Calculate calibration metrics
    calibration = {}
    for bin_name, bin_data in confidence_bins.items():
        if bin_data['total'] > 0:
            accuracy = bin_data['correct'] / bin_data['total']
            calibration[bin_name] = {
                'accuracy': accuracy,
                'total': bin_data['total'],
                'correct': bin_data['correct'],
                'expected_range': f"{bin_data['range'][0]:.1f}-{bin_data['range'][1]:.1f}"
            }
    
    # Overall calibration
    if all_confidences:
        mean_confidence = sum(all_confidences) / len(all_confidences)
        mean_accuracy = sum(all_correct) / len(all_correct)
        calibration['overall'] = {
            'mean_confidence': mean_confidence,
            'mean_accuracy': mean_accuracy,
            'calibration_error': abs(mean_confidence - mean_accuracy)
        }
    
    return calibration

def print_analysis_report(results: dict):
    """Print comprehensive analysis report."""
    print("=" * 80)
    print("ROBUSTNESS EVALUATION ANALYSIS")
    print("=" * 80)
    
    # 1. Fast-Path Coverage
    print("\n📊 FAST-PATH COVERAGE")
    print("-" * 80)
    coverage = analyze_fast_path_coverage(results)
    print(f"Total Transactions: {coverage['total_transactions']:,}")
    print(f"\nFast-Path Coverage: {coverage['fast_path_coverage']:.1f}% ({coverage['fast_path_count']:,} transactions)")
    print(f"  - Accuracy: {coverage['fast_path_accuracy']:.1f}%")
    print(f"\nML Pipeline Coverage: {coverage['ml_coverage']:.1f}% ({coverage['ml_count']:,} transactions)")
    print(f"  - Accuracy: {coverage['ml_accuracy']:.1f}%")
    print(f"\nOther Sources: {coverage['other_coverage']:.1f}% ({coverage['other_count']:,} transactions)")
    
    # 2. Accuracy by Source
    print("\n📈 ACCURACY BY SOURCE")
    print("-" * 80)
    source_stats = analyze_by_source(results)
    
    # Sort by total count (descending)
    sorted_sources = sorted(source_stats.items(), key=lambda x: x[1]['total'], reverse=True)
    
    for source, stats in sorted_sources:
        if stats['total'] == 0:
            continue
        print(f"\n{source}:")
        print(f"  Total: {stats['total']:,}")
        print(f"  Accuracy: {stats['accuracy']*100:.1f}% ({stats['correct']:,}/{stats['total']:,})")
        if stats['confidence_count'] > 0:
            print(f"  Mean Confidence: {stats['mean_confidence']:.3f}")
            print(f"  Low Confidence (<0.5): {stats['low_confidence']:,} ({stats['low_confidence']/stats['total']*100:.1f}%)")
            print(f"  High Confidence (≥0.7): {stats['high_confidence']:,} ({stats['high_confidence']/stats['total']*100:.1f}%)")
    
    # 3. Confidence Calibration
    print("\n🎯 CONFIDENCE CALIBRATION")
    print("-" * 80)
    calibration = analyze_confidence_calibration(results)
    
    for bin_name, bin_data in calibration.items():
        if bin_name == 'overall':
            print(f"\nOverall:")
            print(f"  Mean Confidence: {bin_data['mean_confidence']:.3f}")
            print(f"  Mean Accuracy: {bin_data['mean_accuracy']:.3f}")
            print(f"  Calibration Error: {bin_data['calibration_error']:.3f}")
        else:
            print(f"\n{bin_name.replace('_', ' ').title()} ({bin_data['expected_range']}):")
            print(f"  Accuracy: {bin_data['accuracy']*100:.1f}%")
            print(f"  Total: {bin_data['total']:,}")
    
    # 4. Production Metrics Summary
    print("\n🚀 PRODUCTION METRICS SUMMARY")
    print("-" * 80)
    print(f"Fast-Path Coverage: {coverage['fast_path_coverage']:.1f}%")
    print(f"Fast-Path Accuracy: {coverage['fast_path_accuracy']:.1f}%")
    print(f"ML Pipeline Accuracy: {coverage['ml_accuracy']:.1f}%")
    print(f"Overall Accuracy: {(coverage['fast_path_correct'] + coverage.get('ml_correct', 0)) / coverage['total_transactions'] * 100:.1f}%")
    
    # Calculate weighted average accuracy
    if coverage['total_transactions'] > 0:
        fast_path_correct = coverage.get('fast_path_correct', 0)
        ml_correct = coverage.get('ml_correct', 0)
        weighted_accuracy = (
            (fast_path_correct / coverage['total_transactions']) * (coverage['fast_path_coverage'] / 100) +
            (ml_correct / coverage['total_transactions']) * (coverage['ml_coverage'] / 100)
        ) * 100
        print(f"Weighted Accuracy: {weighted_accuracy:.1f}%")
    
    print("\n" + "=" * 80)

if __name__ == '__main__':
    results = load_evaluation_results()
    if results:
        print_analysis_report(results)
    else:
        print("❌ Could not load evaluation results. Please run evaluation first.")

