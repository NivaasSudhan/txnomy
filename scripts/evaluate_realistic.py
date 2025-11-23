#!/usr/bin/env python3
"""
Evaluation script for realistic dataset with sanitation layer improvements.
Evaluates TXNomy classifier with new pipeline (Cleaner + StaticMap + Transport Nerf).
"""
import sys
import os
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, classification_report
)
from collections import Counter, defaultdict

# Setup Django
import django
from pathlib import Path

# Add paths
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'apps' / 'svc-classifier'))
sys.path.insert(0, str(project_root / 'libs'))

# Configure Django settings
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

# Now import the classifier
from core.services import HybridClassifier


def evaluate_dataset(csv_path: str, sample_size: int = None, output_dir: str = "out"):
    """
    Evaluate classifier on realistic dataset with new pipeline.
    
    Args:
        csv_path: Path to transactions_complete.csv
        sample_size: Optional sample size for quick evaluation
        output_dir: Directory to save results
    """
    print(f"\n{'='*80}")
    print("TXNomy Classifier Evaluation on Realistic Dataset")
    print("(With Sanitation Layer: Cleaner + StaticMap + Transport Nerf)")
    print(f"{'='*80}\n")
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Load dataset
    print(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} transactions")
    
    # Sample if needed
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)
        print(f"Using sample of {sample_size} transactions")
    
    # Extract data
    # Handle different column names
    if 'description' in df.columns:
        descriptions = df['description'].tolist()
    elif 'transaction_string' in df.columns:
        descriptions = df['transaction_string'].tolist()
    else:
        raise ValueError(f"Dataset must have 'description' or 'transaction_string' column. Found: {list(df.columns)}")
    
    # Handle both 'category' and 'category_l1' column names
    if 'category_l1' in df.columns:
        ground_truth = df['category_l1'].tolist()
    elif 'category' in df.columns:
        ground_truth = df['category'].tolist()
    else:
        raise ValueError(f"Dataset must have either 'category' or 'category_l1' column. Found: {list(df.columns)}")
    
    # Extract amounts if available
    amounts = None
    if 'amount' in df.columns:
        amounts = df['amount'].tolist()
    
    # Initialize classifier
    print("\nInitializing classifier...")
    classifier = HybridClassifier()
    print("Classifier initialized!")
    
    # Classify all transactions
    print(f"\nClassifying {len(descriptions)} transactions...")
    predictions = []
    confidences = []
    sources = []  # Track classification source
    merchant_clean_names = []
    
    for i, desc in enumerate(descriptions):
        if (i + 1) % 100 == 0:
            print(f"  Progress: {i+1}/{len(descriptions)} ({(i+1)/len(descriptions)*100:.1f}%)")
        
        try:
            # Pass amount if available
            if amounts is not None:
                result = classifier.classify(desc, amount=amounts[i])
            else:
                result = classifier.classify(desc)
            
            # Handle both dict and object results
            if isinstance(result, dict):
                predictions.append(result.get('category', 'Unknown'))
                confidences.append(result.get('confidence', 0.0))
                sources.append(result.get('source', 'MODEL_PREDICTION'))
                merchant_clean_names.append(result.get('merchant_clean_name', None))
            else:
                predictions.append(getattr(result, 'category', 'Unknown'))
                confidences.append(getattr(result, 'confidence', 0.0))
                sources.append(getattr(result, 'source', 'MODEL_PREDICTION'))
                merchant_clean_names.append(getattr(result, 'merchant_clean_name', None))
        except Exception as e:
            print(f"  Error classifying transaction {i}: {e}")
            predictions.append('Unknown')
            confidences.append(0.0)
            sources.append('ERROR')
            merchant_clean_names.append(None)
    
    print("Classification complete!\n")
    
    # Calculate overall metrics
    accuracy = accuracy_score(ground_truth, predictions)
    f1_macro = f1_score(ground_truth, predictions, average='macro', zero_division=0)
    precision_macro = precision_score(ground_truth, predictions, average='macro', zero_division=0)
    recall_macro = recall_score(ground_truth, predictions, average='macro', zero_division=0)
    
    # Per-class metrics
    unique_labels = sorted(set(ground_truth + predictions))
    f1_per_class = f1_score(ground_truth, predictions, average=None, labels=unique_labels, zero_division=0)
    precision_per_class = precision_score(ground_truth, predictions, average=None, labels=unique_labels, zero_division=0)
    recall_per_class = recall_score(ground_truth, predictions, average=None, labels=unique_labels, zero_division=0)
    
    # Create per-class dictionary
    per_class_metrics = {}
    for i, label in enumerate(unique_labels):
        per_class_metrics[label] = {
            'f1': float(f1_per_class[i]),
            'precision': float(precision_per_class[i]),
            'recall': float(recall_per_class[i]),
        }
    
    # Accuracy by source
    source_accuracy = {}
    source_counts = Counter(sources)
    for source in set(sources):
        source_indices = [i for i, s in enumerate(sources) if s == source]
        if source_indices:
            source_gt = [ground_truth[i] for i in source_indices]
            source_pred = [predictions[i] for i in source_indices]
            source_acc = accuracy_score(source_gt, source_pred)
            source_accuracy[source] = {
                'accuracy': float(source_acc),
                'count': len(source_indices),
                'percentage': len(source_indices) / len(sources) * 100
            }
    
    # Confusion matrix
    cm = confusion_matrix(ground_truth, predictions, labels=unique_labels)
    
    # Print results
    print("="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(f"\nOverall Metrics:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Macro F1: {f1_macro:.4f}")
    print(f"  Precision: {precision_macro:.4f}")
    print(f"  Recall:    {recall_macro:.4f}")
    
    print(f"\nAccuracy by Source:")
    for source, metrics in sorted(source_accuracy.items(), key=lambda x: x[1]['count'], reverse=True):
        print(f"  {source:20s}: {metrics['accuracy']:.4f} ({metrics['count']:5d} transactions, {metrics['percentage']:5.1f}%)")
    
    print(f"\nPer-Class F1 Scores:")
    for label, metrics in sorted(per_class_metrics.items(), key=lambda x: x[1]['f1'], reverse=True):
        print(f"  {label:20s}: F1={metrics['f1']:.4f}, P={metrics['precision']:.4f}, R={metrics['recall']:.4f}")
    
    # Save results to JSON
    results = {
        'overall': {
            'accuracy': float(accuracy),
            'macro_f1': float(f1_macro),
            'precision': float(precision_macro),
            'recall': float(recall_macro),
        },
        'per_class': per_class_metrics,
        'source_accuracy': source_accuracy,
        'source_counts': dict(source_counts),
        'total_transactions': len(descriptions),
    }
    
    output_file = output_path / 'evaluation_results_sanitation.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {output_file}")
    
    # Save classification report
    report_file = output_path / 'classification_report.txt'
    with open(report_file, 'w') as f:
        f.write("TXNomy Classification Report (Realistic Dataset)\n")
        f.write("="*80 + "\n\n")
        f.write(classification_report(ground_truth, predictions, labels=unique_labels))
        f.write("\n\nConfusion Matrix:\n")
        f.write("="*80 + "\n")
        f.write(f"{'Actual\\Predicted':20s}")
        for label in unique_labels:
            f.write(f"{label[:15]:15s}")
        f.write("\n")
        for i, label in enumerate(unique_labels):
            f.write(f"{label[:20]:20s}")
            for j, _ in enumerate(unique_labels):
                f.write(f"{cm[i][j]:15d}")
            f.write("\n")
    
    print(f"✓ Classification report saved to {report_file}")
    
    # Compare with baseline (if baseline file exists)
    baseline_file = output_path / 'evaluation_results_baseline.json'
    if baseline_file.exists():
        print("\n" + "="*80)
        print("COMPARISON WITH BASELINE")
        print("="*80)
        with open(baseline_file, 'r') as f:
            baseline = json.load(f)
        
        baseline_f1 = baseline.get('overall', {}).get('macro_f1', 0.0)
        improvement = f1_macro - baseline_f1
        improvement_pct = (improvement / baseline_f1 * 100) if baseline_f1 > 0 else 0
        
        print(f"\nBaseline Macro F1: {baseline_f1:.4f}")
        print(f"Current Macro F1:  {f1_macro:.4f}")
        print(f"Improvement:       {improvement:+.4f} ({improvement_pct:+.1f}%)")
        
        if f1_macro >= 0.70:
            print("\n✅ TARGET ACHIEVED: F1 >= 0.70")
        else:
            print(f"\n⚠️  TARGET NOT MET: F1 = {f1_macro:.4f} (target: >= 0.70)")
    else:
        print(f"\n⚠️  Baseline file not found at {baseline_file}")
        print("   To create baseline, run evaluation before sanitation layer improvements")
    
    return results


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate TXNomy classifier on realistic dataset')
    parser.add_argument(
        '--dataset',
        type=str,
        default='datasets/realistic_txnomy/transactions_complete.csv',
        help='Path to transactions_complete.csv'
    )
    parser.add_argument(
        '--sample-size',
        type=int,
        default=None,
        help='Sample size for quick evaluation (default: full dataset)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='out',
        help='Output directory for results (default: out)'
    )
    
    args = parser.parse_args()
    
    evaluate_dataset(args.dataset, args.sample_size, args.output_dir)


