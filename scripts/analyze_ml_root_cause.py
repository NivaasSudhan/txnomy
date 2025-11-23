#!/usr/bin/env python3
"""
Root cause analysis of ML pipeline failures.
Identifies why ML accuracy is low and not improving.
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

def analyze_ml_root_cause(dataset_path, max_samples=1000):
    """Root cause analysis of ML failures."""
    print("=" * 80)
    print("ML PIPELINE ROOT CAUSE ANALYSIS")
    print("=" * 80)
    
    # Load dataset
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found: {dataset_path}")
        return None
    
    df = pd.read_csv(dataset_path)
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
    
    print(f"\nLoaded {len(df)} transactions")
    
    # Find columns
    category_col = None
    for col in ['category', 'category_l1', 'l1_category']:
        if col in df.columns:
            category_col = col
            break
    
    transaction_col = None
    for col in ['transaction_string', 'description', 'text']:
        if col in df.columns:
            transaction_col = col
            break
    
    if not category_col or not transaction_col:
        print("⚠️  Missing required columns")
        return None
    
    # Classify
    print("\nClassifying transactions...")
    classifier = HybridClassifier()
    
    results = []
    source_distribution = defaultdict(int)
    
    for idx, row in df.iterrows():
        if (idx + 1) % 200 == 0:
            print(f"  Progress: {idx + 1}/{len(df)}")
        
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
        
        source_distribution[source] += 1
    
    # Analysis
    print("\n" + "=" * 80)
    print("SOURCE DISTRIBUTION")
    print("=" * 80)
    total = len(results)
    for source, count in sorted(source_distribution.items(), key=lambda x: x[1], reverse=True):
        pct = count / total * 100
        print(f"  {source:<20} {count:>4} ({pct:>5.1f}%)")
    
    # ML Pipeline Analysis
    ml_results = [r for r in results if r['source'] == 'MODEL_PREDICTION']
    ml_total = len(ml_results)
    ml_correct = sum(1 for r in ml_results if r['correct'])
    ml_accuracy = ml_correct / ml_total if ml_total > 0 else 0.0
    
    print("\n" + "=" * 80)
    print("ML PIPELINE ANALYSIS")
    print("=" * 80)
    print(f"\nML Coverage: {ml_total}/{total} ({ml_total/total*100:.1f}%)")
    print(f"ML Accuracy: {ml_accuracy*100:.1f}% ({ml_correct}/{ml_total})")
    
    if ml_total == 0:
        print("\n⚠️  NO ML PREDICTIONS FOUND!")
        print("   All transactions are being caught by fast paths.")
        print("   This means:")
        print("   - Fast paths are working well (good)")
        print("   - But we can't improve ML accuracy if ML isn't being used")
        return
    
    # Analyze ML failures
    ml_failures = [r for r in ml_results if not r['correct']]
    ml_successes = [r for r in ml_results if r['correct']]
    
    print(f"\nML Failures: {len(ml_failures)}")
    print(f"ML Successes: {len(ml_successes)}")
    
    # Category-wise ML performance
    print("\n📊 Category-wise ML Performance:")
    print("-" * 80)
    category_stats = defaultdict(lambda: {'total': 0, 'correct': 0, 'failures': []})
    
    for result in ml_results:
        cat = result['ground_truth']
        category_stats[cat]['total'] += 1
        if result['correct']:
            category_stats[cat]['correct'] += 1
        else:
            category_stats[cat]['failures'].append(result)
    
    for category in sorted(category_stats.keys(), 
                          key=lambda x: category_stats[x]['total'], 
                          reverse=True):
        stats = category_stats[category]
        total = stats['total']
        correct = stats['correct']
        accuracy = correct / total if total > 0 else 0.0
        
        print(f"\n{category}:")
        print(f"  Total ML predictions: {total}")
        print(f"  Accuracy: {accuracy*100:.1f}% ({correct}/{total})")
        
        if stats['failures']:
            print(f"  Top 3 failures:")
            for fail in stats['failures'][:3]:
                print(f"    '{fail['transaction'][:70]}'")
                print(f"      → Predicted: {fail['predicted']} (conf: {fail['confidence']:.2f})")
    
    # Confidence analysis
    print("\n📈 Confidence Analysis:")
    print("-" * 80)
    
    correct_confidences = [r['confidence'] for r in ml_successes]
    incorrect_confidences = [r['confidence'] for r in ml_failures]
    
    if correct_confidences:
        avg_correct = sum(correct_confidences) / len(correct_confidences)
        print(f"Correct predictions: avg confidence {avg_correct:.2f} (n={len(correct_confidences)})")
    
    if incorrect_confidences:
        avg_incorrect = sum(incorrect_confidences) / len(incorrect_confidences)
        print(f"Incorrect predictions: avg confidence {avg_incorrect:.2f} (n={len(incorrect_confidences)})")
    
    # Misclassification patterns
    print("\n🔍 Misclassification Patterns:")
    print("-" * 80)
    
    misclassification_matrix = defaultdict(lambda: defaultdict(int))
    for fail in ml_failures:
        misclassification_matrix[fail['ground_truth']][fail['predicted']] += 1
    
    print("\nTop Misclassifications:")
    for true_cat in sorted(misclassification_matrix.keys(), 
                          key=lambda x: sum(misclassification_matrix[x].values()), 
                          reverse=True)[:10]:
        total_fails = sum(misclassification_matrix[true_cat].values())
        print(f"\n{true_cat} (total failures: {total_fails}):")
        for pred_cat, count in sorted(misclassification_matrix[true_cat].items(), 
                                     key=lambda x: x[1], reverse=True)[:5]:
            pct = count / total_fails * 100
            print(f"  → {pred_cat}: {count} times ({pct:.1f}%)")
    
    # High confidence failures (most concerning)
    high_conf_failures = [f for f in ml_failures if f['confidence'] > 0.5]
    print(f"\n🚨 High Confidence Failures (>0.5): {len(high_conf_failures)}")
    if high_conf_failures:
        print("  These are the most concerning - model is confident but wrong:")
        for fail in high_conf_failures[:10]:
            print(f"    '{fail['transaction'][:70]}'")
            print(f"      {fail['ground_truth']} → {fail['predicted']} (conf: {fail['confidence']:.2f})")
    
    # Low confidence predictions
    low_conf = [r for r in ml_results if r['confidence'] < 0.3]
    print(f"\n⚠️  Low Confidence Predictions (<0.3): {len(low_conf)}")
    if low_conf:
        print("  These should probably be 'Unknown':")
        for pred in low_conf[:5]:
            print(f"    '{pred['transaction'][:70]}'")
            print(f"      → {pred['predicted']} (conf: {pred['confidence']:.2f})")
    
    print("\n" + "=" * 80)
    print("ROOT CAUSE SUMMARY")
    print("=" * 80)
    print(f"\n1. ML Coverage: {ml_total/total*100:.1f}% - Only {ml_total} out of {total} transactions use ML")
    print(f"2. ML Accuracy: {ml_accuracy*100:.1f}% - Low and not improving")
    print(f"3. High Confidence Failures: {len(high_conf_failures)} - Model is overconfident")
    print(f"4. Low Confidence Predictions: {len(low_conf)} - Model is uncertain")
    
    print("\n💡 Recommendations:")
    print("  1. Improve semantic matching quality (taxonomy embeddings)")
    print("  2. Fix misclassification patterns (see above)")
    print("  3. Add more training data for weak categories")
    print("  4. Tune confidence thresholds")
    print("  5. Improve signal fusion logic")
    
    print("=" * 80)
    
    return {
        'ml_accuracy': ml_accuracy,
        'ml_coverage': ml_total / total if total > 0 else 0.0,
        'ml_total': ml_total,
        'high_conf_failures': len(high_conf_failures),
        'low_conf_predictions': len(low_conf),
        'misclassification_matrix': dict(misclassification_matrix)
    }

if __name__ == '__main__':
    dataset_path = 'datasets/realistic_txnomy/transactions_complete.csv'
    analyze_ml_root_cause(dataset_path, max_samples=1000)


