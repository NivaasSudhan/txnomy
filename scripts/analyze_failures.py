#!/usr/bin/env python3
"""
Failure Analysis Script

Identifies high-frequency merchants from evaluation failures.
Generates report of top merchants that should be added to StaticMerchantMap.
"""
import sys
import os
import json
import pandas as pd
from pathlib import Path
from collections import Counter, defaultdict
import argparse

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'apps' / 'svc-classifier'))
sys.path.insert(0, str(project_root / 'libs'))

import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier
from ml_common.utils.extractors import extract_merchant_identifier
from ml_common.utils.cleaners import clean_upi_transaction


def extract_merchant_name(transaction_string: str) -> str:
    """
    Extract merchant name from transaction string.
    
    Args:
        transaction_string: Raw transaction string
        
    Returns:
        Extracted merchant name (or empty string)
    """
    # Try merchant identifier first
    merchant_id = extract_merchant_identifier(transaction_string)
    if merchant_id:
        return merchant_id
    
    # Clean transaction
    cleaned = clean_upi_transaction(transaction_string, remove_ids=False)
    
    # Extract first meaningful word sequence (likely merchant name)
    words = cleaned.upper().split()
    merchant_words = []
    
    for word in words[:8]:  # Check first 8 words
        word_clean = word.strip('.,;:')
        
        # Stop at common separators
        if word_clean.lower() in ['to', 'for', 'via', 'of', 'at', 'in', 'on']:
            break
        
        # Skip amounts, UPI IDs, ref numbers
        if word_clean.isdigit():
            continue
        if '@' in word_clean:
            continue
        if word_clean.startswith(('REF', 'TXN', 'UTR', 'ID')):
            continue
        
        # Accept capitalized words
        if word_clean.isupper() or word_clean.istitle():
            merchant_words.append(word_clean)
    
    return ' '.join(merchant_words) if merchant_words else ''


def analyze_failures(evaluation_json_path: str, dataset_path: str = None, max_samples: int = None):
    """
    Analyze evaluation failures and identify missing merchants.
    
    Args:
        evaluation_json_path: Path to robustness_evaluation.json
        dataset_path: Optional path to transaction dataset
        max_samples: Optional limit on samples to analyze
    """
    print("=" * 80)
    print("Failure Analysis: Identifying Missing Merchants")
    print("=" * 80)
    
    # Load evaluation results
    if not Path(evaluation_json_path).exists():
        print(f"❌ Evaluation file not found: {evaluation_json_path}")
        return None
    
    print(f"\nLoading evaluation results from {evaluation_json_path}...")
    with open(evaluation_json_path, 'r') as f:
        eval_data = json.load(f)
    
    # Find realistic_complete dataset results
    realistic_result = None
    for result in eval_data.get('dataset_results', []):
        if result.get('dataset') == 'realistic_complete' and result.get('has_ground_truth'):
            realistic_result = result
            break
    
    if not realistic_result:
        print("⚠️  No realistic_complete dataset found in evaluation results")
        return None
    
    print(f"✓ Found evaluation results: {realistic_result['num_evaluated']} samples")
    
    # Load dataset to get transaction strings
    if dataset_path and Path(dataset_path).exists():
        print(f"\nLoading dataset from {dataset_path}...")
        df = pd.read_csv(dataset_path)
        if max_samples and len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
        print(f"✓ Loaded {len(df)} transactions")
    else:
        print("⚠️  Dataset path not provided, using evaluation predictions only")
        df = None
    
    # Analyze failures
    print("\n" + "=" * 80)
    print("Analyzing Failures")
    print("=" * 80)
    
    classifier = HybridClassifier()
    failures = []
    merchant_failures = Counter()
    
    # Get predictions and ground truth from evaluation
    predictions = realistic_result.get('predictions', [])
    sources = realistic_result.get('sources', [])
    
    # If we have dataset, match with ground truth
    if df is not None:
        ground_truth_col = None
        for col in ['category', 'category_l1', 'l1_category']:
            if col in df.columns:
                ground_truth_col = col
                break
        
        transaction_col = None
        for col in ['transaction_string', 'description', 'text']:
            if col in df.columns:
                transaction_col = col
                break
        
        if ground_truth_col and transaction_col:
            print(f"\nClassifying transactions to identify failures...")
            for idx, row in df.iterrows():
                if idx >= len(predictions):
                    break
                
                transaction = str(row[transaction_col])
                ground_truth = str(row[ground_truth_col]) if pd.notna(row[ground_truth_col]) else None
                predicted = predictions[idx] if idx < len(predictions) else None
                source = sources[idx] if idx < len(sources) else None
                
                if not ground_truth or not predicted:
                    continue
                
                # Only analyze ML pipeline failures (MODEL_PREDICTION source)
                if source == 'MODEL_PREDICTION' and predicted != ground_truth:
                    merchant_name = extract_merchant_name(transaction)
                    if merchant_name:
                        merchant_failures[merchant_name] += 1
                        failures.append({
                            'transaction': transaction[:100],
                            'merchant': merchant_name,
                            'predicted': predicted,
                            'ground_truth': ground_truth
                        })
                
                if (idx + 1) % 100 == 0:
                    print(f"  Progress: {idx + 1}/{min(len(df), len(predictions))}")
    
    print(f"\n✓ Found {len(failures)} ML pipeline failures")
    print(f"✓ Identified {len(merchant_failures)} unique merchants")
    
    # Rank merchants by failure frequency
    print("\n" + "=" * 80)
    print("Top 50 Merchants by Failure Frequency")
    print("=" * 80)
    
    top_merchants = merchant_failures.most_common(50)
    
    report_lines = []
    report_lines.append("# ML Failure Analysis Report\n\n")
    report_lines.append(f"**Total Failures:** {len(failures)}\n")
    report_lines.append(f"**Unique Merchants:** {len(merchant_failures)}\n\n")
    report_lines.append("## Top 50 Merchants (Missing from StaticMerchantMap)\n\n")
    report_lines.append("| Rank | Merchant | Failures | Category | Status |\n")
    report_lines.append("|------|----------|----------|----------|--------|\n")
    
    for rank, (merchant, count) in enumerate(top_merchants, 1):
        # Try to determine category from failures
        merchant_failures_by_cat = defaultdict(int)
        for fail in failures:
            if fail['merchant'] == merchant:
                merchant_failures_by_cat[fail['ground_truth']] += 1
        
        most_common_category = max(merchant_failures_by_cat.items(), key=lambda x: x[1])[0] if merchant_failures_by_cat else 'Unknown'
        
        print(f"{rank:2d}. {merchant:<30} {count:>3} failures → {most_common_category}")
        report_lines.append(f"| {rank} | {merchant} | {count} | {most_common_category} | TODO |\n")
    
    # Save report
    output_path = project_root / 'out' / 'ml_failure_report.md'
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.writelines(report_lines)
    
    print(f"\n✓ Report saved to: {output_path}")
    
    # Also save JSON for programmatic use
    json_output = {
        'total_failures': len(failures),
        'unique_merchants': len(merchant_failures),
        'top_merchants': [
            {
                'merchant': merchant,
                'failures': count,
                'rank': rank
            }
            for rank, (merchant, count) in enumerate(top_merchants, 1)
        ]
    }
    
    json_path = project_root / 'out' / 'ml_failure_report.json'
    with open(json_path, 'w') as f:
        json.dump(json_output, f, indent=2)
    
    print(f"✓ JSON report saved to: {json_path}")
    
    return json_output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze ML failures and identify missing merchants')
    parser.add_argument(
        '--evaluation-json',
        type=str,
        default='out/baseline/robustness_evaluation.json',
        help='Path to evaluation JSON file'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default='datasets/realistic_txnomy/transactions_complete.csv',
        help='Path to transaction dataset'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='Maximum samples to analyze'
    )
    
    args = parser.parse_args()
    
    analyze_failures(
        args.evaluation_json,
        args.dataset,
        args.max_samples
    )


