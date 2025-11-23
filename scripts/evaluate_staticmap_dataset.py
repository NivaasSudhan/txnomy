#!/usr/bin/env python3
"""
Evaluate classifier on enhanced dataset with StaticMap merchants.
Validates that StaticMap is working correctly in production-like scenarios.
"""
import os
import sys
import django
import pandas as pd
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../apps/svc-classifier'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier

def evaluate_staticmap_dataset(dataset_path, max_samples=1000):
    """Evaluate classifier on dataset with StaticMap merchants."""
    print("=" * 80)
    print("EVALUATING STATICMAP DATASET")
    print("=" * 80)
    
    # Load dataset
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found: {dataset_path}")
        return None
    
    df = pd.read_csv(dataset_path)
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
    
    print(f"\nLoaded {len(df)} transactions from {dataset_path}")
    
    # Find category column
    category_col = None
    for col in ['category', 'category_l1', 'l1_category']:
        if col in df.columns:
            category_col = col
            break
    
    if not category_col:
        print("⚠️  No category column found - cannot calculate accuracy")
        return None
    
    # Find transaction column
    transaction_col = None
    for col in ['transaction_string', 'description', 'text']:
        if col in df.columns:
            transaction_col = col
            break
    
    if not transaction_col:
        print("⚠️  No transaction column found")
        return None
    
    # Classify
    print("\nClassifying transactions...")
    classifier = HybridClassifier()
    
    results = []
    source_counts = defaultdict(int)
    source_correct = defaultdict(int)
    category_counts = defaultdict(lambda: {'total': 0, 'correct': 0})
    
    for idx, row in df.iterrows():
        if (idx + 1) % 100 == 0:
            print(f"  Progress: {idx + 1}/{len(df)} ({(idx+1)/len(df)*100:.1f}%)")
        
        transaction = str(row[transaction_col])
        ground_truth = str(row[category_col]) if pd.notna(row[category_col]) else None
        
        if not ground_truth:
            continue
        
        result = classifier.classify(transaction)
        predicted = result.get('category', 'Unknown')
        source = result.get('source', 'UNKNOWN')
        confidence = result.get('confidence', 0.0)
        
        is_correct = predicted == ground_truth
        
        results.append({
            'transaction': transaction,
            'predicted': predicted,
            'ground_truth': ground_truth,
            'source': source,
            'confidence': confidence,
            'correct': is_correct
        })
        
        source_counts[source] += 1
        if is_correct:
            source_correct[source] += 1
        
        category_counts[ground_truth]['total'] += 1
        if is_correct:
            category_counts[ground_truth]['correct'] += 1
    
    # Calculate metrics
    total = len(results)
    correct = sum(1 for r in results if r['correct'])
    accuracy = correct / total if total > 0 else 0.0
    
    # Source accuracies
    source_accuracies = {}
    for source, count in source_counts.items():
        correct_count = source_correct[source]
        source_accuracies[source] = correct_count / count if count > 0 else 0.0
    
    # Category accuracies
    category_accuracies = {}
    for cat, stats in category_counts.items():
        category_accuracies[cat] = stats['correct'] / stats['total'] if stats['total'] > 0 else 0.0
    
    # Print results
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    
    print(f"\nOverall Accuracy: {accuracy*100:.1f}% ({correct}/{total})")
    
    print("\n📊 Accuracy by Source:")
    print("-" * 80)
    for source in sorted(source_counts.keys(), key=lambda x: source_counts[x], reverse=True):
        count = source_counts[source]
        acc = source_accuracies[source]
        print(f"  {source:<20} {acc*100:>6.1f}% ({source_correct[source]}/{count})")
    
    print("\n📈 Accuracy by Category:")
    print("-" * 80)
    for category in sorted(category_accuracies.keys(), key=lambda x: category_accuracies[x], reverse=True):
        acc = category_accuracies[category]
        total_cat = category_counts[category]['total']
        print(f"  {category:<20} {acc*100:>6.1f}% ({category_counts[category]['correct']}/{total_cat})")
    
    # StaticMap specific analysis
    staticmap_results = [r for r in results if r['source'] == 'STATIC_MAP']
    if staticmap_results:
        staticmap_total = len(staticmap_results)
        staticmap_correct = sum(1 for r in staticmap_results if r['correct'])
        staticmap_accuracy = staticmap_correct / staticmap_total if staticmap_total > 0 else 0.0
        
        print("\n🎯 StaticMap Analysis:")
        print("-" * 80)
        print(f"  StaticMap Usage: {staticmap_total} transactions ({staticmap_total/total*100:.1f}%)")
        print(f"  StaticMap Accuracy: {staticmap_accuracy*100:.1f}% ({staticmap_correct}/{staticmap_total})")
        
        if staticmap_accuracy < 0.95:
            print(f"  ⚠️  StaticMap accuracy below expected 95%+")
            # Show failures
            failures = [r for r in staticmap_results if not r['correct']]
            print(f"  Failures ({len(failures)}):")
            for fail in failures[:5]:
                print(f"    '{fail['transaction'][:50]}' -> {fail['predicted']} (expected: {fail['ground_truth']})")
    else:
        print("\n⚠️  No StaticMap transactions found in results")
        print("  This may indicate:")
        print("    - StaticMap merchants not in dataset")
        print("    - Transactions caught by other fast paths first")
    
    print("\n" + "=" * 80)
    
    return {
        'total': total,
        'accuracy': accuracy,
        'source_accuracies': source_accuracies,
        'category_accuracies': category_accuracies,
        'staticmap_usage': len(staticmap_results),
        'staticmap_accuracy': staticmap_accuracy if staticmap_results else None
    }

if __name__ == '__main__':
    # Evaluate enhanced test dataset
    dataset_path = 'datasets/generated/transactions_test_with_staticmap.csv'
    evaluate_staticmap_dataset(dataset_path, max_samples=1000)


