#!/usr/bin/env python3
"""
Root Cause Analysis: Low Macro F1 Score

Analyzes classification results to identify why F1 scores are low.
Generates detailed report with:
- Per-class confusion analysis
- Prediction distribution vs actual distribution
- Pipeline path usage analysis
- Sample misclassifications
- Recommendations
"""
import sys
import os
import pandas as pd
import numpy as np
import json
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.metrics import confusion_matrix, classification_report
import django

# Setup Django
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'apps' / 'svc-classifier'))
sys.path.insert(0, str(project_root / 'libs'))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier

def analyze_classification_results(dataset_path, sample_size=1000):
    """Run classification and analyze results in detail."""
    print("="*80)
    print("Root Cause Analysis: Low Macro F1 Score")
    print("="*80)
    
    # Load dataset
    print(f"\nLoading dataset: {dataset_path}")
    df = pd.read_csv(dataset_path, nrows=sample_size)
    print(f"Loaded {len(df)} transactions")
    
    # Initialize classifier
    print("\nInitializing classifier...")
    classifier = HybridClassifier()
    print("Classifier initialized!")
    
    # Classify all transactions
    print(f"\nClassifying {len(df)} transactions...")
    results = []
    source_counts = Counter()
    confidence_distribution = []
    
    for idx, row in df.iterrows():
        if (idx + 1) % 100 == 0:
            print(f"  Progress: {idx + 1}/{len(df)} ({(idx+1)/len(df)*100:.1f}%)")
        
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
    from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
    
    # Get all unique categories
    all_categories = sorted(set(results_df['actual'].unique()) | set(results_df['predicted'].unique()))
    
    # Calculate per-class metrics
    y_true = results_df['actual']
    y_pred = results_df['predicted']
    
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    
    # Per-class metrics
    per_class_metrics = classification_report(
        y_true, y_pred, 
        output_dict=True, 
        zero_division=0,
        labels=all_categories
    )
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=all_categories)
    
    # Distribution analysis
    actual_dist = Counter(y_true)
    predicted_dist = Counter(y_pred)
    
    # Analyze misclassifications
    misclassifications = results_df[results_df['actual'] != results_df['predicted']].copy()
    
    # Group by actual category to see what they're being misclassified as
    misclass_by_actual = defaultdict(list)
    for _, row in misclassifications.iterrows():
        misclass_by_actual[row['actual']].append(row['predicted'])
    
    # Group by predicted category to see what's being over-predicted
    misclass_by_predicted = defaultdict(list)
    for _, row in misclassifications.iterrows():
        misclass_by_predicted[row['predicted']].append(row['actual'])
    
    # Analyze pipeline paths
    source_accuracy = {}
    for source in source_counts.keys():
        source_df = results_df[results_df['source'] == source]
        if len(source_df) > 0:
            source_accuracy[source] = {
                'count': len(source_df),
                'accuracy': accuracy_score(source_df['actual'], source_df['predicted']),
                'percentage': len(source_df) / len(results_df) * 100
            }
    
    # Analyze confidence distribution
    confidence_stats = {
        'mean': np.mean(confidence_distribution),
        'std': np.std(confidence_distribution),
        'min': np.min(confidence_distribution),
        'max': np.max(confidence_distribution),
        'median': np.median(confidence_distribution),
        'low_confidence_count': sum(1 for c in confidence_distribution if c < 0.5),
        'medium_confidence_count': sum(1 for c in confidence_distribution if 0.5 <= c < 0.7),
        'high_confidence_count': sum(1 for c in confidence_distribution if c >= 0.7),
    }
    
    # Sample misclassifications by category
    sample_misclass = {}
    for category in sorted(misclass_by_actual.keys()):
        category_misclass = misclassifications[misclassifications['actual'] == category]
        if len(category_misclass) > 0:
            sample_misclass[category] = category_misclass.head(5).to_dict('records')
    
    # Build analysis report
    analysis = {
        'overall_metrics': {
            'macro_f1': float(macro_f1),
            'weighted_f1': float(weighted_f1),
            'accuracy': float(accuracy),
            'total_transactions': len(results_df),
        },
        'per_class_metrics': per_class_metrics,
        'distribution_analysis': {
            'actual_distribution': dict(actual_dist),
            'predicted_distribution': dict(predicted_dist),
            'distribution_difference': {
                cat: predicted_dist.get(cat, 0) - actual_dist.get(cat, 0)
                for cat in all_categories
            }
        },
        'confusion_matrix': {
            'labels': all_categories,
            'matrix': cm.tolist(),
        },
        'misclassification_analysis': {
            'total_misclassifications': len(misclassifications),
            'misclassification_rate': len(misclassifications) / len(results_df),
            'by_actual_category': {
                cat: {
                    'count': len(preds),
                    'most_common_prediction': Counter(preds).most_common(3)
                }
                for cat, preds in misclass_by_actual.items()
            },
            'by_predicted_category': {
                cat: {
                    'count': len(actuals),
                    'most_common_actual': Counter(actuals).most_common(3)
                }
                for cat, actuals in misclass_by_predicted.items()
            },
        },
        'pipeline_analysis': {
            'source_counts': dict(source_counts),
            'source_accuracy': source_accuracy,
        },
        'confidence_analysis': confidence_stats,
        'sample_misclassifications': sample_misclass,
    }
    
    return analysis, results_df

def generate_report(analysis, output_dir='out'):
    """Generate detailed root cause report."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # JSON report
    json_path = output_path / 'f1_root_cause_analysis.json'
    with open(json_path, 'w') as f:
        json.dump(analysis, f, indent=2, default=str)
    print(f"\n✓ JSON report saved: {json_path}")
    
    # Markdown report
    md_path = output_path / 'F1_ROOT_CAUSE_ANALYSIS.md'
    with open(md_path, 'w') as f:
        f.write("# Root Cause Analysis: Low Macro F1 Score\n\n")
        f.write(f"**Generated:** {pd.Timestamp.now().isoformat()}\n\n")
        
        # Executive Summary
        f.write("## Executive Summary\n\n")
        f.write(f"- **Macro F1 Score:** {analysis['overall_metrics']['macro_f1']:.4f}\n")
        f.write(f"- **Weighted F1 Score:** {analysis['overall_metrics']['weighted_f1']:.4f}\n")
        f.write(f"- **Accuracy:** {analysis['overall_metrics']['accuracy']:.4f}\n")
        f.write(f"- **Total Transactions:** {analysis['overall_metrics']['total_transactions']}\n")
        f.write(f"- **Misclassification Rate:** {analysis['misclassification_analysis']['misclassification_rate']:.2%}\n\n")
        
        # Per-Class Performance
        f.write("## Per-Class Performance\n\n")
        f.write("| Category | Precision | Recall | F1-Score | Support |\n")
        f.write("|----------|-----------|--------|----------|---------|\n")
        
        for category in sorted([k for k in analysis['per_class_metrics'].keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]):
            metrics = analysis['per_class_metrics'][category]
            f.write(f"| {category} | {metrics['precision']:.3f} | {metrics['recall']:.3f} | {metrics['f1-score']:.3f} | {int(metrics['support'])} |\n")
        
        f.write(f"\n| **Macro Avg** | - | - | {analysis['per_class_metrics']['macro avg']['f1-score']:.3f} | - |\n")
        f.write(f"| **Weighted Avg** | {analysis['per_class_metrics']['weighted avg']['precision']:.3f} | {analysis['per_class_metrics']['weighted avg']['recall']:.3f} | {analysis['per_class_metrics']['weighted avg']['f1-score']:.3f} | - |\n\n")
        
        # Distribution Analysis
        f.write("## Distribution Analysis\n\n")
        f.write("### Actual vs Predicted Distribution\n\n")
        f.write("| Category | Actual Count | Predicted Count | Difference |\n")
        f.write("|----------|--------------|-----------------|------------|\n")
        
        actual_dist = analysis['distribution_analysis']['actual_distribution']
        predicted_dist = analysis['distribution_analysis']['predicted_distribution']
        diff = analysis['distribution_analysis']['distribution_difference']
        
        for category in sorted(set(list(actual_dist.keys()) + list(predicted_dist.keys()))):
            actual = actual_dist.get(category, 0)
            predicted = predicted_dist.get(category, 0)
            difference = diff.get(category, 0)
            f.write(f"| {category} | {actual} | {predicted} | {difference:+d} |\n")
        
        f.write("\n**Key Observations:**\n")
        over_predicted = [cat for cat, diff_val in diff.items() if diff_val > 50]
        under_predicted = [cat for cat, diff_val in diff.items() if diff_val < -50]
        
        if over_predicted:
            f.write(f"- **Over-predicted categories:** {', '.join(over_predicted)}\n")
        if under_predicted:
            f.write(f"- **Under-predicted categories:** {', '.join(under_predicted)}\n")
        f.write("\n")
        
        # Misclassification Analysis
        f.write("## Misclassification Analysis\n\n")
        f.write(f"**Total Misclassifications:** {analysis['misclassification_analysis']['total_misclassifications']} ({analysis['misclassification_analysis']['misclassification_rate']:.2%})\n\n")
        
        f.write("### What Categories Are Being Misclassified As?\n\n")
        for actual_cat, info in sorted(analysis['misclassification_analysis']['by_actual_category'].items()):
            f.write(f"**{actual_cat}** (misclassified {info['count']} times):\n")
            for pred_cat, count in info['most_common_prediction']:
                f.write(f"  - → {pred_cat}: {count} times\n")
            f.write("\n")
        
        f.write("### What Categories Are Over-Predicting Others?\n\n")
        for pred_cat, info in sorted(analysis['misclassification_analysis']['by_predicted_category'].items()):
            f.write(f"**{pred_cat}** (incorrectly predicted {info['count']} times):\n")
            for actual_cat, count in info['most_common_actual']:
                f.write(f"  - Actually {actual_cat}: {count} times\n")
            f.write("\n")
        
        # Pipeline Analysis
        f.write("## Pipeline Path Analysis\n\n")
        f.write("### Source Distribution\n\n")
        f.write("| Source | Count | Percentage | Accuracy |\n")
        f.write("|--------|-------|------------|----------|\n")
        
        source_counts = analysis['pipeline_analysis']['source_counts']
        source_accuracy = analysis['pipeline_analysis']['source_accuracy']
        total = sum(source_counts.values())
        
        for source, count in sorted(source_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = count / total * 100
            accuracy = source_accuracy.get(source, {}).get('accuracy', 0)
            f.write(f"| {source} | {count} | {percentage:.1f}% | {accuracy:.3f} |\n")
        
        f.write("\n**Key Observations:**\n")
        low_accuracy_sources = [s for s, acc in source_accuracy.items() if acc.get('accuracy', 0) < 0.5 and acc.get('count', 0) > 10]
        if low_accuracy_sources:
            f.write(f"- **Low accuracy sources:** {', '.join(low_accuracy_sources)}\n")
        f.write("\n")
        
        # Confidence Analysis
        f.write("## Confidence Distribution Analysis\n\n")
        conf_stats = analysis['confidence_analysis']
        f.write(f"- **Mean Confidence:** {conf_stats['mean']:.3f}\n")
        f.write(f"- **Median Confidence:** {conf_stats['median']:.3f}\n")
        f.write(f"- **Std Deviation:** {conf_stats['std']:.3f}\n")
        f.write(f"- **Low Confidence (<0.5):** {conf_stats['low_confidence_count']} ({conf_stats['low_confidence_count']/analysis['overall_metrics']['total_transactions']*100:.1f}%)\n")
        f.write(f"- **Medium Confidence (0.5-0.7):** {conf_stats['medium_confidence_count']} ({conf_stats['medium_confidence_count']/analysis['overall_metrics']['total_transactions']*100:.1f}%)\n")
        f.write(f"- **High Confidence (≥0.7):** {conf_stats['high_confidence_count']} ({conf_stats['high_confidence_count']/analysis['overall_metrics']['total_transactions']*100:.1f}%)\n\n")
        
        # Sample Misclassifications
        f.write("## Sample Misclassifications\n\n")
        for category, samples in sorted(analysis['sample_misclassifications'].items()):
            f.write(f"### {category} → (Misclassified)\n\n")
            for i, sample in enumerate(samples[:3], 1):
                f.write(f"**Example {i}:**\n")
                f.write(f"- **Description:** `{sample['description'][:100]}...`\n")
                f.write(f"- **Merchant:** {sample.get('merchant_name', 'N/A')}\n")
                f.write(f"- **UPI ID:** {sample.get('upi_id', 'N/A')}\n")
                f.write(f"- **Actual:** {sample['actual']}\n")
                f.write(f"- **Predicted:** {sample['predicted']}\n")
                f.write(f"- **Confidence:** {sample['confidence']:.3f}\n")
                f.write(f"- **Source:** {sample['source']}\n")
                f.write("\n")
        
        # Root Causes
        f.write("## Root Cause Analysis\n\n")
        
        # Identify root causes
        root_causes = []
        
        # Check for over-prediction
        if over_predicted:
            root_causes.append(f"**Over-prediction:** Categories {', '.join(over_predicted)} are being predicted too often. This suggests the classifier has a bias towards these categories.")
        
        # Check for under-prediction
        if under_predicted:
            root_causes.append(f"**Under-prediction:** Categories {', '.join(under_predicted)} are being predicted too rarely. These categories may need better training data or feature engineering.")
        
        # Check pipeline paths
        if 'MODEL_PREDICTION' in source_counts and source_counts['MODEL_PREDICTION'] > total * 0.8:
            root_causes.append(f"**Heavy reliance on ML pipeline:** {source_counts['MODEL_PREDICTION']/total*100:.1f}% of transactions use MODEL_PREDICTION path, which may have low accuracy. Fast paths (STATIC_MAP, KNOWN_ID) are not being triggered.")
        
        # Check confidence
        if conf_stats['mean'] < 0.5:
            root_causes.append(f"**Low confidence:** Mean confidence is {conf_stats['mean']:.3f}, indicating the classifier is uncertain about most predictions.")
        
        # Check per-class F1 scores
        low_f1_categories = [
            cat for cat, metrics in analysis['per_class_metrics'].items()
            if cat not in ['accuracy', 'macro avg', 'weighted avg'] and metrics.get('f1-score', 0) < 0.3
        ]
        if low_f1_categories:
            root_causes.append(f"**Poor per-class performance:** Categories {', '.join(low_f1_categories)} have F1 scores < 0.3, indicating they are not being classified correctly.")
        
        for i, cause in enumerate(root_causes, 1):
            f.write(f"{i}. {cause}\n\n")
        
        # Recommendations
        f.write("## Recommendations\n\n")
        recommendations = []
        
        if over_predicted:
            recommendations.append(f"**Apply category penalties:** Similar to Transport nerf, apply penalties to {', '.join(over_predicted)} categories when confidence is low.")
        
        if 'MODEL_PREDICTION' in source_counts and source_counts['MODEL_PREDICTION'] > total * 0.8:
            recommendations.append("**Seed the database:** Populate MerchantCategory table with known merchants from the dataset to enable fast-path lookups (KNOWN_ID, CROWD_TEXT).")
            recommendations.append("**Expand StaticMerchantMap:** Add more merchants that actually appear in the dataset to increase STATIC_MAP hit rate.")
        
        if conf_stats['mean'] < 0.5:
            recommendations.append("**Improve ML pipeline:** The semantic classifier needs better embeddings or more training data to increase confidence.")
        
        if low_f1_categories:
            recommendations.append(f"**Improve category-specific features:** Categories {', '.join(low_f1_categories)} need better feature engineering or training examples.")
        
        recommendations.append("**Cold-start handling:** Most transactions are unknown, falling back to ML pipeline. Consider improving cold-start strategy with better taxonomy matching.")
        
        for i, rec in enumerate(recommendations, 1):
            f.write(f"{i}. {rec}\n\n")
    
    print(f"✓ Markdown report saved: {md_path}")
    return json_path, md_path

def main():
    """Main analysis workflow."""
    dataset_path = 'datasets/realistic_txnomy/transactions_complete.csv'
    sample_size = 1000
    
    print("\n" + "="*80)
    print("Root Cause Analysis: Low Macro F1 Score")
    print("="*80)
    
    # Run analysis
    analysis, results_df = analyze_classification_results(dataset_path, sample_size)
    
    # Generate reports
    print("\n" + "-"*80)
    print("Generating Reports")
    print("-"*80)
    json_path, md_path = generate_report(analysis)
    
    print("\n" + "="*80)
    print("Analysis Complete!")
    print("="*80)
    print(f"\nReports saved:")
    print(f"  - {json_path}")
    print(f"  - {md_path}")
    print(f"\nKey Findings:")
    print(f"  - Macro F1: {analysis['overall_metrics']['macro_f1']:.4f}")
    print(f"  - Accuracy: {analysis['overall_metrics']['accuracy']:.4f}")
    print(f"  - Misclassification Rate: {analysis['misclassification_analysis']['misclassification_rate']:.2%}")

if __name__ == '__main__':
    main()


