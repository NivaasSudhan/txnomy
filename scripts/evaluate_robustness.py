#!/usr/bin/env python3
"""
Multi-Dataset Robustness Evaluation Script

Evaluates classifier across multiple datasets with varying characteristics:
- Different category distributions
- Different noise levels
- Different transaction types (UPI-only, merchant names, etc.)
- Different personas/user behaviors

This ensures the model is robust to production data variations.

Usage:
    python scripts/evaluate_robustness.py [--datasets DATASET1,DATASET2,...] [--output-dir out/]
"""
import sys
import os
import pandas as pd
import numpy as np
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from typing import Dict, List, Tuple, Optional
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


# Dataset configurations
DATASET_CONFIGS = {
    'realistic_complete': {
        'path': 'datasets/realistic_txnomy/transactions_complete.csv',
        'description': 'Realistic TXNomy dataset with ground truth (complete)',
        'type': 'production-like',
        'characteristics': ['zipf_merchants', 'crowd_sourced', 'p2p_heavy']
    },
    'realistic_raw': {
        'path': 'datasets/realistic_txnomy/transactions_raw.csv',
        'description': 'Realistic TXNomy dataset without categories (raw input)',
        'type': 'production-like',
        'characteristics': ['zipf_merchants', 'crowd_sourced', 'p2p_heavy'],
        'has_ground_truth': False
    },
    'generated_test': {
        'path': 'datasets/generated/transactions_test.csv',
        'description': 'Synthetic test dataset (balanced distribution)',
        'type': 'synthetic',
        'characteristics': ['balanced', 'clean', 'merchant_names']
    },
    'generated_train': {
        'path': 'datasets/generated/transactions_train.csv',
        'description': 'Synthetic training dataset (balanced distribution)',
        'type': 'synthetic',
        'characteristics': ['balanced', 'clean', 'merchant_names']
    },
    'ambiguous_test': {
        'path': 'datasets/ambiguous/transactions_test.csv',
        'description': 'Ambiguous dataset (100% UPI-only, no merchant names)',
        'type': 'edge_case',
        'characteristics': ['upi_only', 'ambiguous', 'low_confidence']
    },
    'batch_daily_routine': {
        'path': 'datasets/generated/batches/batch_daily_routine.csv',
        'description': 'Daily routine persona batch',
        'type': 'persona',
        'characteristics': ['regular_patterns', 'typical_user']
    },
    'batch_travel_week': {
        'path': 'datasets/generated/batches/batch_travel_week.csv',
        'description': 'Travel week persona batch',
        'type': 'persona',
        'characteristics': ['travel_heavy', 'temporal_variation']
    },
    'batch_student_budget': {
        'path': 'datasets/generated/batches/batch_student_budget.csv',
        'description': 'Student budget persona batch',
        'type': 'persona',
        'characteristics': ['low_value', 'food_heavy', 'budget_constrained']
    },
    'batch_retiree_fixed': {
        'path': 'datasets/generated/batches/batch_retiree_fixed.csv',
        'description': 'Retiree fixed income persona batch',
        'type': 'persona',
        'characteristics': ['recurring', 'utilities_heavy', 'predictable']
    },
    'batch_freelancer_irregular': {
        'path': 'datasets/generated/batches/batch_freelancer_irregular.csv',
        'description': 'Freelancer irregular income persona batch',
        'type': 'persona',
        'characteristics': ['irregular', 'variable_amounts', 'mixed_categories']
    },
    'batch_high_value_txns': {
        'path': 'datasets/generated/batches/batch_high_value_txns.csv',
        'description': 'High-value transactions batch',
        'type': 'edge_case',
        'characteristics': ['high_amounts', 'financial_heavy', 'shopping_heavy']
    },
    'batch_mixed_ambiguous': {
        'path': 'datasets/generated/batches/batch_mixed_ambiguous.csv',
        'description': 'Mixed ambiguous transactions batch',
        'type': 'edge_case',
        'characteristics': ['ambiguous', 'low_confidence', 'mixed']
    },
    'batch_crypto_emerging': {
        'path': 'datasets/generated/batches/batch_crypto_emerging.csv',
        'description': 'Crypto/emerging category batch',
        'type': 'edge_case',
        'characteristics': ['emerging_categories', 'crypto', 'rare']
    },
}


def load_dataset(dataset_key: str, config: Dict) -> Optional[pd.DataFrame]:
    """Load a dataset with error handling."""
    dataset_path = project_root / config['path']
    
    if not dataset_path.exists():
        print(f"   ⚠️  Dataset not found: {dataset_path}")
        return None
    
    try:
        df = pd.read_csv(dataset_path)
        
        # Check required columns
        if 'transaction_string' not in df.columns:
            # Try alternative column names
            if 'transaction_text' in df.columns:
                df = df.rename(columns={'transaction_text': 'transaction_string'})
            elif 'description' in df.columns:
                df = df.rename(columns={'description': 'transaction_string'})
            else:
                print(f"   ⚠️  No transaction_string column found in {dataset_key}")
                return None
        
        # Filter out missing transaction strings
        df = df[df['transaction_string'].notna() & (df['transaction_string'].str.strip() != '')]
        
        if len(df) == 0:
            print(f"   ⚠️  Empty dataset after filtering: {dataset_key}")
            return None
        
        return df
    except Exception as e:
        print(f"   ❌ Error loading {dataset_key}: {e}")
        return None


def get_ground_truth_category(df: pd.DataFrame, dataset_key: str) -> Optional[pd.Series]:
    """Extract ground truth category from dataset."""
    # Try various column names (order matters - try most common first)
    category_cols = [
        'category_l1',  # Most common in our datasets
        'category', 
        'l1_category',
        'ground_truth_category', 
        'label', 
        'true_category',
        'Category',
        'L1_Category',
        'L1_category',
        'Category_L1'
    ]
    
    for col in category_cols:
        if col in df.columns:
            categories = df[col].copy()
            # Check if we have valid categories (not all NaN)
            valid_categories = categories[categories.notna() & (categories.str.strip() != '')]
            if len(valid_categories) > 0:
                # Return the full series (with NaN preserved for alignment)
                return categories
    
    # Special handling: realistic_complete might use different column name
    if dataset_key == 'realistic_complete':
        # Check for merchant_ground_truth or similar
        if 'merchant_category' in df.columns:
            return df['merchant_category']
        # Or check if we need to merge with merchant_ground_truth.csv
        merchant_gt_path = project_root / 'datasets' / 'realistic_txnomy' / 'merchant_ground_truth.csv'
        if merchant_gt_path.exists():
            try:
                merchant_gt = pd.read_csv(merchant_gt_path)
                # Merge with merchant_identifier or merchant_hash
                merge_cols = ['merchant_identifier', 'merchant_hash', 'upi_id']
                for col in merge_cols:
                    if col in df.columns and col in merchant_gt.columns:
                        merged = df.merge(merchant_gt, on=col, how='left')
                        if 'category' in merged.columns:
                            return merged['category']
                        elif 'l1_category' in merged.columns:
                            return merged['l1_category']
            except Exception as e:
                pass
    
    # If explicitly marked as no ground truth, return None
    if 'has_ground_truth' in DATASET_CONFIGS[dataset_key] and not DATASET_CONFIGS[dataset_key].get('has_ground_truth', True):
        return None
    
    # Last attempt: print available columns for debugging
    print(f"   ⚠️  No ground truth category column found in {dataset_key}")
    print(f"   Available columns: {list(df.columns)}")
    return None


def evaluate_dataset(
    classifier: HybridClassifier,
    dataset_key: str,
    config: Dict,
    max_samples: Optional[int] = None
) -> Dict:
    """Evaluate classifier on a single dataset."""
    print(f"\n{'='*80}")
    print(f"Evaluating: {dataset_key}")
    print(f"Description: {config['description']}")
    print(f"{'='*80}")
    
    # Load dataset
    df = load_dataset(dataset_key, config)
    if df is None:
        return None
    
    # Limit samples if requested
    if max_samples and len(df) > max_samples:
        print(f"   Limiting to {max_samples} samples (dataset has {len(df)} samples)")
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
    
    print(f"   Loaded {len(df)} transactions")
    
    # Get ground truth
    ground_truth = get_ground_truth_category(df, dataset_key)
    
    # Classify all transactions (OPTIMIZED: reduce progress printing frequency)
    print(f"   Classifying transactions...")
    predictions = []
    confidences = []
    sources = []
    
    total_count = len(df)
    # Reduce progress printing frequency for large datasets
    progress_interval = max(1000, total_count // 50)  # Print ~50 times total, minimum every 1000
    
    import time
    start_time = time.time()
    
    for idx, row in df.iterrows():
        result = classifier.classify(row['transaction_string'])
        predictions.append(result.get('category', 'Unknown'))
        confidences.append(result.get('confidence', 0.0))
        sources.append(result.get('source', result.get('method', 'UNKNOWN')))
        
        # Progress update (less frequent for large datasets)
        if (idx + 1) % progress_interval == 0 or (idx + 1) == total_count:
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed if elapsed > 0 else 0
            eta = (total_count - (idx + 1)) / rate if rate > 0 else 0
            print(f"     Progress: {idx + 1}/{total_count} ({(idx + 1)/total_count*100:.1f}%) | "
                  f"Rate: {rate:.1f} tx/s | ETA: {eta/60:.1f} min")
    
    total_time = time.time() - start_time
    print(f"   ✓ Classification complete ({total_count} transactions in {total_time:.1f}s, "
          f"{total_count/total_time:.1f} tx/s)")
    
    # Calculate metrics if ground truth available
    results = {
        'dataset': dataset_key,
        'description': config['description'],
        'type': config['type'],
        'characteristics': config['characteristics'],
        'num_samples': len(df),
        'predictions': predictions,
        'confidences': confidences,
        'sources': sources,
        'has_ground_truth': ground_truth is not None,
    }
    
    if ground_truth is not None:
        # Align predictions and ground truth (filter out missing ground truth)
        valid_indices = ground_truth.notna()
        y_true = ground_truth[valid_indices].values
        y_pred = np.array(predictions)[valid_indices.values]
        
        if len(y_true) > 0:
            # Calculate metrics
            accuracy = accuracy_score(y_true, y_pred)
            macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
            weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
            macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
            
            # Per-class metrics
            per_class_metrics = classification_report(
                y_true, y_pred, 
                output_dict=True, 
                zero_division=0
            )
            
            # Confusion matrix
            unique_labels = sorted(list(set(y_true.tolist() + y_pred.tolist())))
            cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
            
            # Calculate P2P Precision (Phase 1 Enhancement)
            # TP_Personal = correctly predicted as Personal
            # FP_Personal = incorrectly predicted as Personal (but should be merchant)
            personal_true = (y_true == 'Personal')
            personal_pred = (y_pred == 'Personal')
            tp_personal = np.sum(personal_true & personal_pred)
            fp_personal = np.sum(~personal_true & personal_pred)
            p2p_precision = tp_personal / (tp_personal + fp_personal) if (tp_personal + fp_personal) > 0 else 0.0
            
            # Calculate P2P Recall
            fn_personal = np.sum(personal_true & ~personal_pred)
            p2p_recall = tp_personal / (tp_personal + fn_personal) if (tp_personal + fn_personal) > 0 else 0.0
            
            # Calculate Merchant Recall
            # Merchant = any category that is NOT Personal
            merchant_true = ~personal_true
            merchant_pred = ~personal_pred
            tp_merchant = np.sum(merchant_true & merchant_pred)
            fn_merchant = np.sum(merchant_true & ~merchant_pred)
            merchant_recall = tp_merchant / (tp_merchant + fn_merchant) if (tp_merchant + fn_merchant) > 0 else 0.0
            
            # Calculate ML-Only F1 (Phase 1 Enhancement)
            # Only evaluate predictions from MODEL_PREDICTION source
            ml_indices = [i for i, src in enumerate(sources) if valid_indices.iloc[i] and src == 'MODEL_PREDICTION']
            if len(ml_indices) > 0:
                ml_y_true = y_true[ml_indices]
                ml_y_pred = y_pred[ml_indices]
                ml_only_f1 = f1_score(ml_y_true, ml_y_pred, average='macro', zero_division=0)
                ml_only_accuracy = accuracy_score(ml_y_true, ml_y_pred)
                ml_only_precision = precision_score(ml_y_true, ml_y_pred, average='macro', zero_division=0)
                ml_only_recall = recall_score(ml_y_true, ml_y_pred, average='macro', zero_division=0)
            else:
                ml_only_f1 = 0.0
                ml_only_accuracy = 0.0
                ml_only_precision = 0.0
                ml_only_recall = 0.0
            
            results.update({
                'accuracy': float(accuracy),
                'macro_f1': float(macro_f1),
                'weighted_f1': float(weighted_f1),
                'macro_precision': float(macro_precision),
                'macro_recall': float(macro_recall),
                'per_class_metrics': per_class_metrics,
                'confusion_matrix': {
                    'matrix': cm.tolist(),
                    'labels': unique_labels
                },
                'num_evaluated': len(y_true),
                # Phase 1 Enhancements
                'p2p_metrics': {
                    'precision': float(p2p_precision),
                    'recall': float(p2p_recall),
                    'tp': int(tp_personal),
                    'fp': int(fp_personal),
                    'fn': int(fn_personal)
                },
                'merchant_metrics': {
                    'recall': float(merchant_recall),
                    'tp': int(tp_merchant),
                    'fn': int(fn_merchant)
                },
                'ml_only_metrics': {
                    'f1': float(ml_only_f1),
                    'accuracy': float(ml_only_accuracy),
                    'precision': float(ml_only_precision),
                    'recall': float(ml_only_recall),
                    'num_predictions': len(ml_indices),
                    'coverage': len(ml_indices) / len(y_true) if len(y_true) > 0 else 0.0
                }
            })
    
    # Source distribution
    source_counts = Counter(sources)
    results['source_distribution'] = {
        source: {
            'count': count,
            'percentage': count / len(sources) * 100
        }
        for source, count in source_counts.items()
    }
    
    # Confidence statistics
    confidences_array = np.array(confidences)
    results['confidence_stats'] = {
        'mean': float(np.mean(confidences_array)),
        'median': float(np.median(confidences_array)),
        'std': float(np.std(confidences_array)),
        'min': float(np.min(confidences_array)),
        'max': float(np.max(confidences_array)),
        'low_confidence_count': int(np.sum(confidences_array < 0.5)),
        'medium_confidence_count': int(np.sum((confidences_array >= 0.5) & (confidences_array < 0.7))),
        'high_confidence_count': int(np.sum(confidences_array >= 0.7)),
    }
    
    return results


def generate_robustness_report(all_results: List[Dict], output_dir: Path):
    """Generate comprehensive robustness report."""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # Filter out None results
    valid_results = [r for r in all_results if r is not None]
    
    if len(valid_results) == 0:
        print("❌ No valid results to report")
        return
    
    # Overall statistics
    datasets_with_ground_truth = [r for r in valid_results if r.get('has_ground_truth', False)]
    
    if len(datasets_with_ground_truth) > 0:
        macro_f1_scores = [r['macro_f1'] for r in datasets_with_ground_truth]
        accuracy_scores = [r['accuracy'] for r in datasets_with_ground_truth]
        
        overall_stats = {
            'num_datasets': len(valid_results),
            'num_datasets_with_ground_truth': len(datasets_with_ground_truth),
            'macro_f1': {
                'mean': float(np.mean(macro_f1_scores)),
                'std': float(np.std(macro_f1_scores)),
                'min': float(np.min(macro_f1_scores)),
                'max': float(np.max(macro_f1_scores)),
                'median': float(np.median(macro_f1_scores)),
            },
            'accuracy': {
                'mean': float(np.mean(accuracy_scores)),
                'std': float(np.std(accuracy_scores)),
                'min': float(np.min(accuracy_scores)),
                'max': float(np.max(accuracy_scores)),
                'median': float(np.median(accuracy_scores)),
            }
        }
    else:
        overall_stats = {
            'num_datasets': len(valid_results),
            'num_datasets_with_ground_truth': 0,
        }
    
    # Generate JSON report
    json_report = {
        'timestamp': timestamp,
        'overall_statistics': overall_stats,
        'dataset_results': valid_results
    }
    
    json_path = output_dir / 'robustness_evaluation.json'
    with open(json_path, 'w') as f:
        json.dump(json_report, f, indent=2)
    print(f"\n✓ JSON report saved: {json_path}")
    
    # Generate Markdown report
    md_path = output_dir / 'robustness_evaluation.md'
    with open(md_path, 'w') as f:
        f.write(f"# Robustness Evaluation Report\n\n")
        f.write(f"**Generated:** {timestamp}\n\n")
        f.write(f"## Overview\n\n")
        f.write(f"This report evaluates classifier robustness across **{len(valid_results)} datasets** with varying characteristics.\n\n")
        
        if overall_stats.get('num_datasets_with_ground_truth', 0) > 0:
            f.write(f"### Overall Performance (Datasets with Ground Truth)\n\n")
            f.write(f"- **Macro F1:** {overall_stats['macro_f1']['mean']:.4f} ± {overall_stats['macro_f1']['std']:.4f}")
            f.write(f" (Range: {overall_stats['macro_f1']['min']:.4f} - {overall_stats['macro_f1']['max']:.4f})\n")
            f.write(f"- **Accuracy:** {overall_stats['accuracy']['mean']:.4f} ± {overall_stats['accuracy']['std']:.4f}")
            f.write(f" (Range: {overall_stats['accuracy']['min']:.4f} - {overall_stats['accuracy']['max']:.4f})\n\n")
        
        f.write(f"## Dataset Results\n\n")
        
        for result in valid_results:
            f.write(f"### {result['dataset']}\n\n")
            f.write(f"**Description:** {result['description']}\n\n")
            f.write(f"**Type:** {result['type']}\n\n")
            f.write(f"**Characteristics:** {', '.join(result['characteristics'])}\n\n")
            f.write(f"**Samples:** {result['num_samples']}\n\n")
            
            if result.get('has_ground_truth', False):
                f.write(f"**Metrics:**\n")
                f.write(f"- Macro F1: {result['macro_f1']:.4f}\n")
                f.write(f"- Accuracy: {result['accuracy']:.4f}\n")
                f.write(f"- Weighted F1: {result['weighted_f1']:.4f}\n")
                f.write(f"- Precision: {result['macro_precision']:.4f}\n")
                f.write(f"- Recall: {result['macro_recall']:.4f}\n\n")
                
                # Phase 1 Enhancements
                if 'p2p_metrics' in result:
                    p2p = result['p2p_metrics']
                    f.write(f"**P2P Metrics:**\n")
                    f.write(f"- Precision: {p2p['precision']:.4f} (TP: {p2p['tp']}, FP: {p2p['fp']})\n")
                    f.write(f"- Recall: {p2p['recall']:.4f} (TP: {p2p['tp']}, FN: {p2p['fn']})\n\n")
                
                if 'merchant_metrics' in result:
                    merch = result['merchant_metrics']
                    f.write(f"**Merchant Metrics:**\n")
                    f.write(f"- Recall: {merch['recall']:.4f} (TP: {merch['tp']}, FN: {merch['fn']})\n\n")
                
                if 'ml_only_metrics' in result:
                    ml = result['ml_only_metrics']
                    f.write(f"**ML-Only Metrics (MODEL_PREDICTION path):**\n")
                    f.write(f"- F1: {ml['f1']:.4f}\n")
                    f.write(f"- Accuracy: {ml['accuracy']:.4f}\n")
                    f.write(f"- Precision: {ml['precision']:.4f}\n")
                    f.write(f"- Recall: {ml['recall']:.4f}\n")
                    f.write(f"- Coverage: {ml['coverage']:.1%} ({ml['num_predictions']} predictions)\n\n")
            
            # Source distribution
            f.write(f"**Pipeline Paths:**\n")
            for source, info in sorted(result['source_distribution'].items(), key=lambda x: x[1]['count'], reverse=True):
                f.write(f"- {source}: {info['count']} ({info['percentage']:.1f}%)\n")
            f.write(f"\n")
            
            # Confidence stats
            conf_stats = result['confidence_stats']
            f.write(f"**Confidence Statistics:**\n")
            f.write(f"- Mean: {conf_stats['mean']:.3f}\n")
            f.write(f"- Median: {conf_stats['median']:.3f}\n")
            f.write(f"- Low (<0.5): {conf_stats['low_confidence_count']} ({conf_stats['low_confidence_count']/result['num_samples']*100:.1f}%)\n")
            f.write(f"- High (≥0.7): {conf_stats['high_confidence_count']} ({conf_stats['high_confidence_count']/result['num_samples']*100:.1f}%)\n\n")
            
            f.write(f"---\n\n")
        
        # Robustness analysis
        f.write(f"## Robustness Analysis\n\n")
        f.write(f"### Performance Across Dataset Types\n\n")
        
        # Group by type
        by_type = defaultdict(list)
        for r in datasets_with_ground_truth:
            by_type[r['type']].append(r['macro_f1'])
        
        for dtype, f1_scores in sorted(by_type.items()):
            f.write(f"- **{dtype}:** {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f} (n={len(f1_scores)})\n")
        f.write(f"\n")
        
        # Characteristics analysis
        f.write(f"### Performance by Characteristics\n\n")
        characteristics_f1 = defaultdict(list)
        for r in datasets_with_ground_truth:
            for char in r['characteristics']:
                characteristics_f1[char].append(r['macro_f1'])
        
        for char, f1_scores in sorted(characteristics_f1.items(), key=lambda x: np.mean(x[1]), reverse=True):
            f.write(f"- **{char}:** {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f} (n={len(f1_scores)})\n")
        f.write(f"\n")
    
    print(f"✓ Markdown report saved: {md_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate classifier robustness across multiple datasets')
    parser.add_argument(
        '--datasets',
        type=str,
        default=None,
        help='Comma-separated list of dataset keys to evaluate (default: all)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='out',
        help='Output directory for reports (default: out/)'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='Maximum samples per dataset (default: all)'
    )
    
    args = parser.parse_args()
    
    # Determine datasets to evaluate
    if args.datasets:
        dataset_keys = [k.strip() for k in args.datasets.split(',')]
        # Filter to only valid keys
        dataset_keys = [k for k in dataset_keys if k in DATASET_CONFIGS]
        if not dataset_keys:
            print(f"❌ No valid dataset keys found")
            return
    else:
        dataset_keys = list(DATASET_CONFIGS.keys())
    
    print(f"\n{'='*80}")
    print(f"Multi-Dataset Robustness Evaluation")
    print(f"{'='*80}")
    print(f"\nEvaluating {len(dataset_keys)} dataset(s):")
    for key in dataset_keys:
        print(f"  - {key}: {DATASET_CONFIGS[key]['description']}")
    
    # Initialize classifier
    print(f"\nInitializing classifier...")
    classifier = HybridClassifier()
    print(f"✓ Classifier initialized!")
    
    # Evaluate each dataset
    output_dir = project_root / args.output_dir
    output_dir.mkdir(exist_ok=True)
    
    all_results = []
    for dataset_key in dataset_keys:
        config = DATASET_CONFIGS[dataset_key]
        result = evaluate_dataset(classifier, dataset_key, config, args.max_samples)
        all_results.append(result)
    
    # Generate reports
    print(f"\n{'='*80}")
    print(f"Generating Reports")
    print(f"{'='*80}")
    generate_robustness_report(all_results, output_dir)
    
    print(f"\n{'='*80}")
    print(f"Evaluation Complete!")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()

