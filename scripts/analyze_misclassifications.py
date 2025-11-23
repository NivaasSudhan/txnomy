#!/usr/bin/env python3
"""
Deep analysis of misclassifications to identify patterns for Personal/Travel
and missing merchants for StaticMerchantMap expansion.
"""
import sys
import os
import pandas as pd
import json
from pathlib import Path
from collections import Counter, defaultdict
import django
import re

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'apps' / 'svc-classifier'))
sys.path.insert(0, str(project_root / 'libs'))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier

def extract_patterns(descriptions, category):
    """Extract common patterns from descriptions."""
    patterns = {
        'keywords': Counter(),
        'prefixes': Counter(),
        'suffixes': Counter(),
        'amount_ranges': [],
        'upi_patterns': Counter(),
    }
    
    for desc in descriptions:
        desc_upper = desc.upper()
        
        # Common keywords
        keywords = ['RENT', 'MAID', 'LANDLORD', 'GYM', 'SALON', 'FRIEND', 'FAMILY',
                   'HOTEL', 'FLIGHT', 'TRAIN', 'BUS', 'TAXI', 'BOOKING', 'TICKET']
        for kw in keywords:
            if kw in desc_upper:
                patterns['keywords'][kw] += 1
        
        # Prefixes
        if desc_upper.startswith('UPI'):
            patterns['prefixes']['UPI'] += 1
        if desc_upper.startswith('PAYMENT'):
            patterns['prefixes']['PAYMENT'] += 1
        if desc_upper.startswith('TXN'):
            patterns['prefixes']['TXN'] += 1
        
        # UPI patterns
        upi_match = re.search(r'[\w\.-]+@[\w\.-]+', desc)
        if upi_match:
            domain = upi_match.group(0).split('@')[1] if '@' in upi_match.group(0) else ''
            patterns['upi_patterns'][domain] += 1
    
    return patterns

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
    
    # Classify all transactions
    classifier = HybridClassifier()
    all_results = []
    
    print("Classifying test transactions...")
    for idx, row in test_df.iterrows():
        try:
            result = classifier.classify(row['description'], amount=row.get('amount'))
            all_results.append({
                'id': row['id'],
                'actual': row['category_l1'],
                'predicted': result['category'],
                'confidence': result['confidence'],
                'source': result.get('source', 'UNKNOWN'),
                'description': row['description'],
                'merchant_name': row.get('merchant_name', ''),
                'upi_id': row.get('upi_id_masked', ''),
                'amount': row.get('amount', 0),
                'correct': row['category_l1'] == result['category']
            })
        except Exception as e:
            print(f"Error: {e}")
    
    results_df = pd.DataFrame(all_results)
    
    # Focus on MODEL_PREDICTION misclassifications
    model_pred = results_df[results_df['source'] == 'MODEL_PREDICTION']
    misclass = model_pred[~model_pred['correct']]
    
    print(f"\n{'='*80}")
    print("MISCLASSIFICATION ANALYSIS")
    print(f"{'='*80}\n")
    
    # Personal misclassifications
    personal_misclass = misclass[misclass['actual'] == 'Personal']
    print(f"Personal → Food: {len(personal_misclass[personal_misclass['predicted'] == 'Food'])} transactions")
    if len(personal_misclass) > 0:
        print("\nPersonal misclassification examples:")
        for _, row in personal_misclass.head(10).iterrows():
            print(f"  - {row['description'][:80]}...")
            print(f"    Actual: {row['actual']}, Predicted: {row['predicted']}, Confidence: {row['confidence']:.3f}")
        
        patterns = extract_patterns(personal_misclass['description'].tolist(), 'Personal')
        print(f"\nPersonal patterns:")
        print(f"  Keywords: {dict(patterns['keywords'].most_common(10))}")
    
    # Travel misclassifications
    travel_misclass = misclass[misclass['actual'] == 'Travel']
    print(f"\nTravel → Food: {len(travel_misclass[travel_misclass['predicted'] == 'Food'])} transactions")
    if len(travel_misclass) > 0:
        print("\nTravel misclassification examples:")
        for _, row in travel_misclass.head(10).iterrows():
            print(f"  - {row['description'][:80]}...")
            print(f"    Actual: {row['actual']}, Predicted: {row['predicted']}, Confidence: {row['confidence']:.3f}")
        
        patterns = extract_patterns(travel_misclass['description'].tolist(), 'Travel')
        print(f"\nTravel patterns:")
        print(f"  Keywords: {dict(patterns['keywords'].most_common(10))}")
    
    # Transport misclassifications
    transport_misclass = misclass[misclass['actual'] == 'Transport']
    print(f"\nTransport → Food: {len(transport_misclass[transport_misclass['predicted'] == 'Food'])} transactions")
    
    # Entertainment misclassifications
    entertainment_misclass = misclass[misclass['actual'] == 'Entertainment']
    print(f"\nEntertainment → Food: {len(entertainment_misclass[entertainment_misclass['predicted'] == 'Food'])} transactions")
    
    # Financial misclassifications
    financial_misclass = misclass[misclass['actual'] == 'Financial']
    print(f"\nFinancial → Food: {len(financial_misclass[financial_misclass['predicted'] == 'Food'])} transactions")
    
    # Analyze merchant names in misclassifications
    print(f"\n{'='*80}")
    print("MERCHANT NAME ANALYSIS (for StaticMerchantMap expansion)")
    print(f"{'='*80}\n")
    
    # Get merchant names from misclassifications
    misclass_merchants = misclass[misclass['merchant_name'].notna()]['merchant_name'].value_counts()
    print("Top merchant names in misclassifications:")
    for merchant, count in misclass_merchants.head(20).items():
        actual_cats = misclass[misclass['merchant_name'] == merchant]['actual'].value_counts()
        print(f"  {merchant}: {count} misclassifications")
        print(f"    Actual categories: {dict(actual_cats)}")
    
    # Save detailed analysis
    analysis = {
        'personal_misclass': {
            'count': len(personal_misclass),
            'to_food': len(personal_misclass[personal_misclass['predicted'] == 'Food']),
            'examples': personal_misclass[['description', 'actual', 'predicted', 'confidence']].head(20).to_dict('records') if len(personal_misclass) > 0 else []
        },
        'travel_misclass': {
            'count': len(travel_misclass),
            'to_food': len(travel_misclass[travel_misclass['predicted'] == 'Food']),
            'examples': travel_misclass[['description', 'actual', 'predicted', 'confidence']].head(20).to_dict('records') if len(travel_misclass) > 0 else []
        },
        'merchant_names': misclass_merchants.head(30).to_dict()
    }
    
    output_file = project_root / 'out' / 'misclassification_analysis.json'
    with open(output_file, 'w') as f:
        json.dump(analysis, f, indent=2, default=str)
    print(f"\n✓ Detailed analysis saved: {output_file}")

if __name__ == '__main__':
    main()


