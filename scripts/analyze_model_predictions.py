#!/usr/bin/env python3
"""
Analyze MODEL_PREDICTION path misclassifications to understand why F1 is stuck at 0.8767.
"""
import sys
import os
import pandas as pd
import json
from pathlib import Path
from collections import Counter
import django

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'apps' / 'svc-classifier'))
sys.path.insert(0, str(project_root / 'libs'))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier

def main():
    # Load test split
    split_file = project_root / 'out' / 'train_test_split.json'
    with open(split_file, 'r') as f:
        split_data = json.load(f)
    
    dataset_path = project_root / 'datasets' / 'realistic_txnomy' / 'transactions_complete.csv'
    df = pd.read_csv(dataset_path)
    test_indices = split_data['test_indices']
    test_df = df.iloc[test_indices].copy()
    
    # Load evaluation results
    results_file = project_root / 'out' / 'split_evaluation_results.json'
    with open(results_file, 'r') as f:
        results_data = json.load(f)
    
    # Filter to MODEL_PREDICTION only
    classifier = HybridClassifier()
    model_predictions = []
    
    for idx, row in test_df.iterrows():
        try:
            result = classifier.classify(row['description'], amount=row.get('amount'))
            if result.get('source') == 'MODEL_PREDICTION':
                model_predictions.append({
                    'id': row['id'],
                    'actual': row['category_l1'],
                    'predicted': result['category'],
                    'confidence': result['confidence'],
                    'description': row['description'],
                    'merchant_name': row.get('merchant_name', ''),
                    'upi_id': row.get('upi_id_masked', ''),
                    'correct': row['category_l1'] == result['category']
                })
        except:
            pass
    
    mp_df = pd.DataFrame(model_predictions)
    
    print(f"MODEL_PREDICTION transactions: {len(mp_df)}")
    print(f"Accuracy: {mp_df['correct'].mean():.3f}")
    
    # Analyze misclassifications
    misclass = mp_df[~mp_df['correct']]
    print(f"\nMisclassifications: {len(misclass)}")
    
    print("\nActual → Predicted:")
    for (actual, predicted), group in misclass.groupby(['actual', 'predicted']):
        print(f"  {actual} → {predicted}: {len(group)} transactions")
        if len(group) <= 5:
            for _, row in group.iterrows():
                print(f"    - {row['description'][:80]}...")
    
    print("\nConfidence distribution for misclassifications:")
    print(f"  Mean: {misclass['confidence'].mean():.3f}")
    print(f"  Min: {misclass['confidence'].min():.3f}")
    print(f"  Max: {misclass['confidence'].max():.3f}")

if __name__ == '__main__':
    main()


