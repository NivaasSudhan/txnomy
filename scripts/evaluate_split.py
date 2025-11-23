#!/usr/bin/env python3
"""
Split-Aware Evaluation Script

Evaluates classifier on the 40% test split (unseen data) to measure F1 > 0.90 target.
Tracks pipeline paths and measures impact of Reliability Layer and Memory Layer.

Usage:
    python scripts/evaluate_split.py
"""
import sys
import os
import pandas as pd
import numpy as np
import json
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, classification_report
)
import django

# Setup Django
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'apps' / 'svc-classifier'))
sys.path.insert(0, str(project_root / 'libs'))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier


def load_test_split():
    """Load test split indices and filter dataset."""
    # Load split indices
    split_file = project_root / 'out' / 'train_test_split.json'
    if not split_file.exists():
        print(f"❌ Split file not found: {split_file}")
        print("   Run scripts/mine_dataset_intelligence.py first")
        return None, None
    
    with open(split_file, 'r') as f:
        split_data = json.load(f)
    
    # Load full dataset
    dataset_path = project_root / 'datasets' / 'realistic_txnomy' / 'transactions_complete.csv'
    df = pd.read_csv(dataset_path)
    
    # Filter to test set
    test_indices = split_data['test_indices']
    test_df = df.iloc[test_indices].copy()
    
    print(f"✓ Loaded test split: {len(test_df)} transactions")
    return test_df, split_data


def evaluate_classifier(test_df):
    """Evaluate classifier on test set."""
    print("\n" + "="*80)
    print("Evaluating Classifier on Test Split")
    print("="*80)
    
    # Initialize classifier
    print("\nInitializing classifier...")
    classifier = HybridClassifier()
    print("✓ Classifier initialized!")
    
    # Classify all transactions
    print(f"\nClassifying {len(test_df)} transactions...")
    results = []
    source_counts = Counter()
    confidence_distribution = []
    
    for idx, row in test_df.iterrows():
        if (len(results) + 1) % 200 == 0:
            print(f"  Progress: {len(results) + 1}/{len(test_df)} ({(len(results)+1)/len(test_df)*100:.1f}%)")
        
        try:
            result = classifier.classify(row['description'], amount=row.get('amount'))
            results.append({
                'id': row['id'],
                'actual': row['category_l1'],
                'predicted': result['category'],
                'confidence': result['confidence'],
                'source': result.get('source', 'UNKNOWN'),
                'description': row['description'],
                'merchant_name': row.get('merchant_name', ''),
                'upi_id': row.get('upi_id_masked', ''),
            })
            source_counts[result.get('source', 'UNKNOWN')] += 1
            confidence_distribution.append(result['confidence'])
        except Exception as e:
            print(f"  Error classifying {row['id']}: {e}")
            results.append({
                'id': row['id'],
                'actual': row['category_l1'],
                'predicted': 'ERROR',
                'confidence': 0.0,
                'source': 'ERROR',
                'description': row['description'],
                'merchant_name': row.get('merchant_name', ''),
                'upi_id': row.get('upi_id_masked', ''),
            })
    
    results_df = pd.DataFrame(results)
    
    # Calculate metrics
    y_true = results_df['actual']
    y_pred = results_df['predicted']
    
    # Get all unique categories
    all_categories = sorted(set(y_true.unique()) | set(y_pred.unique()))
    
    # Overall metrics
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    
    # Per-class metrics
    per_class_metrics = classification_report(
        y_true, y_pred,
        output_dict=True,
        zero_division=0,
        labels=all_categories
    )
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=all_categories)
    
    # Source accuracy
    source_accuracy = {}
    for source in source_counts.keys():
        source_df = results_df[results_df['source'] == source]
        if len(source_df) > 0:
            source_accuracy[source] = {
                'count': len(source_df),
                'accuracy': accuracy_score(source_df['actual'], source_df['predicted']),
                'percentage': len(source_df) / len(results_df) * 100
            }
    
    # Distribution analysis
    actual_dist = Counter(y_true)
    predicted_dist = Counter(y_pred)
    
    # Confidence statistics
    confidence_stats = {
        'mean': float(np.mean(confidence_distribution)),
        'std': float(np.std(confidence_distribution)),
        'min': float(np.min(confidence_distribution)),
        'max': float(np.max(confidence_distribution)),
        'median': float(np.median(confidence_distribution)),
        'low_confidence_count': sum(1 for c in confidence_distribution if c < 0.5),
        'medium_confidence_count': sum(1 for c in confidence_distribution if 0.5 <= c < 0.7),
        'high_confidence_count': sum(1 for c in confidence_distribution if c >= 0.7),
    }
    
    return {
        'overall_metrics': {
            'macro_f1': float(macro_f1),
            'weighted_f1': float(weighted_f1),
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'total_transactions': len(results_df),
        },
        'per_class_metrics': per_class_metrics,
        'confusion_matrix': {
            'labels': all_categories,
            'matrix': cm.tolist(),
        },
        'source_accuracy': source_accuracy,
        'source_counts': dict(source_counts),
        'distribution_analysis': {
            'actual_distribution': dict(actual_dist),
            'predicted_distribution': dict(predicted_dist),
        },
        'confidence_stats': confidence_stats,
        'results_df': results_df,
    }


def generate_report(evaluation_results, output_dir='out'):
    """Generate evaluation report."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # JSON report
    json_data = evaluation_results.copy()
    # Remove DataFrame from JSON (not serializable)
    if 'results_df' in json_data:
        del json_data['results_df']
    
    json_path = output_path / 'split_evaluation_results.json'
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2, default=str)
    print(f"\n✓ JSON report saved: {json_path}")
    
    # Markdown report
    md_path = output_path / 'split_evaluation_report.md'
    with open(md_path, 'w') as f:
        f.write("# Split Evaluation Report: Test Set (40%)\n\n")
        f.write(f"**Generated:** {pd.Timestamp.now().isoformat()}\n\n")
        
        # Overall Metrics
        overall = evaluation_results['overall_metrics']
        f.write("## Overall Metrics\n\n")
        f.write(f"- **Macro F1:** {overall['macro_f1']:.4f} {'✅' if overall['macro_f1'] >= 0.90 else '❌'}\n")
        f.write(f"- **Weighted F1:** {overall['weighted_f1']:.4f}\n")
        f.write(f"- **Accuracy:** {overall['accuracy']:.4f}\n")
        f.write(f"- **Precision:** {overall['precision']:.4f}\n")
        f.write(f"- **Recall:** {overall['recall']:.4f}\n")
        f.write(f"- **Total Transactions:** {overall['total_transactions']}\n\n")
        
        # Target Check
        f.write("## Target Achievement\n\n")
        if overall['macro_f1'] >= 0.90:
            f.write("✅ **SUCCESS: Macro F1 ≥ 0.90**\n\n")
        else:
            f.write(f"❌ **Target not met: Macro F1 = {overall['macro_f1']:.4f} (target: ≥ 0.90)**\n\n")
            f.write(f"**Gap:** {0.90 - overall['macro_f1']:.4f}\n\n")
        
        # Per-Class Performance
        f.write("## Per-Class Performance\n\n")
        f.write("| Category | Precision | Recall | F1-Score | Support |\n")
        f.write("|----------|-----------|--------|----------|---------|\n")
        
        per_class = evaluation_results['per_class_metrics']
        for category in sorted([k for k in per_class.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]):
            metrics = per_class[category]
            f.write(f"| {category} | {metrics['precision']:.3f} | {metrics['recall']:.3f} | {metrics['f1-score']:.3f} | {int(metrics['support'])} |\n")
        
        f.write(f"\n| **Macro Avg** | - | - | {per_class['macro avg']['f1-score']:.3f} | - |\n")
        f.write(f"| **Weighted Avg** | {per_class['weighted avg']['precision']:.3f} | {per_class['weighted avg']['recall']:.3f} | {per_class['weighted avg']['f1-score']:.3f} | - |\n\n")
        
        # Pipeline Path Analysis
        f.write("## Pipeline Path Analysis\n\n")
        f.write("### Source Distribution\n\n")
        f.write("| Source | Count | Percentage | Accuracy |\n")
        f.write("|--------|-------|------------|----------|\n")
        
        source_counts = evaluation_results['source_counts']
        source_accuracy = evaluation_results['source_accuracy']
        total = sum(source_counts.values())
        
        for source, count in sorted(source_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = count / total * 100
            accuracy = source_accuracy.get(source, {}).get('accuracy', 0)
            f.write(f"| {source} | {count} | {percentage:.1f}% | {accuracy:.3f} |\n")
        
        f.write("\n**Key Observations:**\n")
        fast_paths = ['STATIC_MAP', 'KNOWN_ID', 'CROWD_TEXT']
        fast_path_usage = sum(source_counts.get(s, 0) for s in fast_paths) / total * 100
        f.write(f"- **Fast-path usage (STATIC_MAP + KNOWN_ID + CROWD_TEXT):** {fast_path_usage:.1f}%\n")
        if fast_path_usage >= 20:
            f.write("  ✅ Fast-path usage target met (≥20%)\n")
        else:
            f.write(f"  ❌ Fast-path usage below target (need ≥20%, got {fast_path_usage:.1f}%)\n")
        
        # Distribution Analysis
        f.write("\n## Distribution Analysis\n\n")
        f.write("### Actual vs Predicted Distribution\n\n")
        f.write("| Category | Actual | Predicted | Difference |\n")
        f.write("|----------|--------|-----------|------------|\n")
        
        actual_dist = evaluation_results['distribution_analysis']['actual_distribution']
        predicted_dist = evaluation_results['distribution_analysis']['predicted_distribution']
        
        all_cats = sorted(set(list(actual_dist.keys()) + list(predicted_dist.keys())))
        for category in all_cats:
            actual = actual_dist.get(category, 0)
            predicted = predicted_dist.get(category, 0)
            diff = predicted - actual
            f.write(f"| {category} | {actual} | {predicted} | {diff:+d} |\n")
        
        # Confidence Analysis
        f.write("\n## Confidence Distribution\n\n")
        conf_stats = evaluation_results['confidence_stats']
        f.write(f"- **Mean Confidence:** {conf_stats['mean']:.3f}\n")
        f.write(f"- **Median Confidence:** {conf_stats['median']:.3f}\n")
        f.write(f"- **Low Confidence (<0.5):** {conf_stats['low_confidence_count']} ({conf_stats['low_confidence_count']/overall['total_transactions']*100:.1f}%)\n")
        f.write(f"- **Medium Confidence (0.5-0.7):** {conf_stats['medium_confidence_count']} ({conf_stats['medium_confidence_count']/overall['total_transactions']*100:.1f}%)\n")
        f.write(f"- **High Confidence (≥0.7):** {conf_stats['high_confidence_count']} ({conf_stats['high_confidence_count']/overall['total_transactions']*100:.1f}%)\n\n")
        
        # Confusion Matrix
        f.write("## Confusion Matrix\n\n")
        f.write("```\n")
        cm = evaluation_results['confusion_matrix']
        labels = cm['labels']
        matrix = cm['matrix']
        
        # Header
        f.write("Actual\\Predicted")
        for label in labels:
            f.write(f"\t{label[:10]}")
        f.write("\n")
        
        # Rows
        for i, label in enumerate(labels):
            f.write(f"{label[:10]}")
            for j in range(len(labels)):
                f.write(f"\t{matrix[i][j]}")
            f.write("\n")
        
        f.write("```\n")
    
    print(f"✓ Markdown report saved: {md_path}")
    
    # Confusion matrix text file
    cm_path = output_path / 'split_confusion_matrix.txt'
    with open(cm_path, 'w') as f:
        f.write("Confusion Matrix (Test Split)\n")
        f.write("="*80 + "\n\n")
        f.write("Actual\\Predicted")
        for label in labels:
            f.write(f"\t{label}")
        f.write("\n")
        for i, label in enumerate(labels):
            f.write(f"{label}")
            for j in range(len(labels)):
                f.write(f"\t{matrix[i][j]}")
            f.write("\n")
    
    print(f"✓ Confusion matrix saved: {cm_path}")
    
    return json_path, md_path, cm_path


def main():
    """Main evaluation workflow."""
    print("="*80)
    print("Split-Aware Evaluation: Test Set (40%)")
    print("="*80)
    
    # Load test split
    test_df, split_data = load_test_split()
    if test_df is None:
        return
    
    print(f"\nTest split info:")
    print(f"  - Train size: {split_data['train_size']}")
    print(f"  - Test size: {split_data['test_size']}")
    print(f"  - Split seed: {split_data['seed']}")
    
    # Evaluate
    evaluation_results = evaluate_classifier(test_df)
    
    # Generate reports
    print("\n" + "-"*80)
    print("Generating Reports")
    print("-"*80)
    json_path, md_path, cm_path = generate_report(evaluation_results)
    
    # Print summary
    overall = evaluation_results['overall_metrics']
    print("\n" + "="*80)
    print("Evaluation Complete!")
    print("="*80)
    print(f"\nKey Metrics:")
    print(f"  - Macro F1: {overall['macro_f1']:.4f} {'✅' if overall['macro_f1'] >= 0.90 else '❌'}")
    print(f"  - Accuracy: {overall['accuracy']:.4f}")
    print(f"  - Weighted F1: {overall['weighted_f1']:.4f}")
    
    # Source breakdown
    source_counts = evaluation_results['source_counts']
    total = sum(source_counts.values())
    fast_paths = ['STATIC_MAP', 'KNOWN_ID', 'CROWD_TEXT']
    fast_path_usage = sum(source_counts.get(s, 0) for s in fast_paths) / total * 100
    print(f"\nPipeline Paths:")
    print(f"  - Fast-paths (STATIC_MAP + KNOWN_ID + CROWD_TEXT): {fast_path_usage:.1f}%")
    print(f"  - MODEL_PREDICTION: {source_counts.get('MODEL_PREDICTION', 0) / total * 100:.1f}%")
    print(f"  - AMBIGUOUS_MARGIN: {source_counts.get('AMBIGUOUS_MARGIN', 0) / total * 100:.1f}%")
    
    print(f"\nReports saved:")
    print(f"  - {json_path}")
    print(f"  - {md_path}")
    print(f"  - {cm_path}")


if __name__ == '__main__':
    main()


