#!/usr/bin/env python3
"""
Monitor ML accuracy over time to track improvements from new embeddings.
Tracks accuracy by source, category, and confidence levels.
"""
import os
import sys
import json
import django
from datetime import datetime
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../apps/svc-classifier'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier

def run_evaluation_sample(max_samples=500):
    """Run evaluation on a sample of transactions."""
    # Load a test dataset
    import pandas as pd
    
    dataset_paths = [
        'datasets/generated/transactions_test.csv',
        'datasets/realistic_txnomy/transactions_complete.csv',
    ]
    
    all_results = []
    
    for dataset_path in dataset_paths:
        full_path = os.path.join(os.path.dirname(__file__), '..', dataset_path)
        if not os.path.exists(full_path):
            continue
        
        try:
            df = pd.read_csv(full_path, nrows=max_samples)
            if 'category' not in df.columns and 'category_l1' not in df.columns:
                continue
            
            ground_truth_col = 'category' if 'category' in df.columns else 'category_l1'
            transaction_col = 'transaction_string' if 'transaction_string' in df.columns else 'description'
            
            if transaction_col not in df.columns:
                continue
            
            classifier = HybridClassifier()
            
            for idx, row in df.iterrows():
                transaction = str(row[transaction_col])
                ground_truth = str(row[ground_truth_col]) if pd.notna(row[ground_truth_col]) else None
                
                if not ground_truth:
                    continue
                
                result = classifier.classify(transaction)
                
                all_results.append({
                    'transaction': transaction,
                    'predicted': result.get('category', 'Unknown'),
                    'ground_truth': ground_truth,
                    'source': result.get('source', 'UNKNOWN'),
                    'confidence': result.get('confidence', 0.0),
                    'correct': result.get('category', 'Unknown') == ground_truth
                })
        except Exception as e:
            print(f"Error processing {dataset_path}: {e}")
            continue
    
    return all_results

def calculate_metrics(results):
    """Calculate accuracy metrics from results."""
    if not results:
        return {}
    
    total = len(results)
    correct = sum(1 for r in results if r['correct'])
    accuracy = correct / total if total > 0 else 0.0
    
    # By source
    by_source = defaultdict(lambda: {'total': 0, 'correct': 0})
    for r in results:
        source = r['source']
        by_source[source]['total'] += 1
        if r['correct']:
            by_source[source]['correct'] += 1
    
    source_accuracies = {
        source: (stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0)
        for source, stats in by_source.items()
    }
    
    # By category
    by_category = defaultdict(lambda: {'total': 0, 'correct': 0})
    for r in results:
        category = r['ground_truth']
        by_category[category]['total'] += 1
        if r['correct']:
            by_category[category]['correct'] += 1
    
    category_accuracies = {
        cat: (stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0)
        for cat, stats in by_category.items()
    }
    
    # By confidence level
    by_confidence = {
        'high': {'total': 0, 'correct': 0},  # >= 0.7
        'medium': {'total': 0, 'correct': 0},  # 0.5-0.7
        'low': {'total': 0, 'correct': 0}     # < 0.5
    }
    
    for r in results:
        conf = r['confidence']
        if conf >= 0.7:
            level = 'high'
        elif conf >= 0.5:
            level = 'medium'
        else:
            level = 'low'
        
        by_confidence[level]['total'] += 1
        if r['correct']:
            by_confidence[level]['correct'] += 1
    
    confidence_accuracies = {
        level: (stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0)
        for level, stats in by_confidence.items()
    }
    
    # ML pipeline specific
    ml_results = [r for r in results if r['source'] in ['MODEL_PREDICTION', 'pattern_rule']]
    ml_total = len(ml_results)
    ml_correct = sum(1 for r in ml_results if r['correct'])
    ml_accuracy = ml_correct / ml_total if ml_total > 0 else 0.0
    
    return {
        'timestamp': datetime.now().isoformat(),
        'total_samples': total,
        'overall_accuracy': accuracy,
        'ml_pipeline_accuracy': ml_accuracy,
        'ml_pipeline_coverage': ml_total / total if total > 0 else 0.0,
        'by_source': source_accuracies,
        'by_category': category_accuracies,
        'by_confidence': confidence_accuracies,
        'source_distribution': {source: stats['total'] for source, stats in by_source.items()}
    }

def save_metrics(metrics, output_dir='out'):
    """Save metrics to file for tracking over time."""
    output_path = Path(output_dir) / 'ml_accuracy_history.json'
    
    history = []
    if output_path.exists():
        with open(output_path, 'r') as f:
            history = json.load(f)
    
    history.append(metrics)
    
    # Keep last 50 entries
    history = history[-50:]
    
    with open(output_path, 'w') as f:
        json.dump(history, f, indent=2)
    
    return output_path

def print_report(metrics):
    """Print monitoring report."""
    print("=" * 80)
    print("ML ACCURACY MONITORING REPORT")
    print("=" * 80)
    print(f"Timestamp: {metrics['timestamp']}")
    print(f"Total Samples: {metrics['total_samples']}")
    print(f"\nOverall Accuracy: {metrics['overall_accuracy']*100:.1f}%")
    print(f"ML Pipeline Accuracy: {metrics['ml_pipeline_accuracy']*100:.1f}%")
    print(f"ML Pipeline Coverage: {metrics['ml_pipeline_coverage']*100:.1f}%")
    
    print("\n📊 Accuracy by Source:")
    print("-" * 80)
    for source, accuracy in sorted(metrics['by_source'].items(), key=lambda x: x[1], reverse=True):
        count = metrics['source_distribution'].get(source, 0)
        print(f"  {source:<20} {accuracy*100:>6.1f}% ({count} samples)")
    
    print("\n📈 Accuracy by Category:")
    print("-" * 80)
    for category, accuracy in sorted(metrics['by_category'].items(), key=lambda x: x[1], reverse=True):
        print(f"  {category:<20} {accuracy*100:>6.1f}%")
    
    print("\n🎯 Accuracy by Confidence Level:")
    print("-" * 80)
    for level, accuracy in metrics['by_confidence'].items():
        print(f"  {level:<10} {accuracy*100:>6.1f}%")
    
    print("\n" + "=" * 80)

if __name__ == '__main__':
    print("Running ML accuracy monitoring...")
    print("This may take a few minutes...\n")
    
    results = run_evaluation_sample(max_samples=500)
    if not results:
        print("❌ No results generated. Check dataset paths.")
        sys.exit(1)
    
    metrics = calculate_metrics(results)
    output_path = save_metrics(metrics)
    print_report(metrics)
    
    print(f"\n✓ Metrics saved to: {output_path}")
    print("\n💡 Tip: Run this script periodically to track improvements over time")


