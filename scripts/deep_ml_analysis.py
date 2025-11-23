#!/usr/bin/env python3
"""
Deep analysis of ML pipeline failures.
Identifies root causes of low ML accuracy.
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

def analyze_ml_failures(dataset_path, max_samples=500):
    """Deep analysis of ML pipeline failures."""
    print("=" * 80)
    print("DEEP ML PIPELINE FAILURE ANALYSIS")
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
    
    ml_failures = []
    ml_successes = []
    category_failures = defaultdict(lambda: {'total': 0, 'correct': 0, 'failures': []})
    confidence_analysis = defaultdict(list)
    
    for idx, row in df.iterrows():
        if (idx + 1) % 100 == 0:
            print(f"  Progress: {idx + 1}/{len(df)}")
        
        transaction = str(row[transaction_col])
        ground_truth = str(row[category_col]) if pd.notna(row[category_col]) else None
        
        if not ground_truth:
            continue
        
        result = classifier.classify(transaction)
        predicted = result.get('category', 'Unknown')
        source = result.get('source', 'UNKNOWN')
        confidence = result.get('confidence', 0.0)
        
        # Focus on ML pipeline failures
        if source == 'MODEL_PREDICTION':
            is_correct = predicted == ground_truth
            
            category_failures[ground_truth]['total'] += 1
            if is_correct:
                category_failures[ground_truth]['correct'] += 1
            else:
                category_failures[ground_truth]['failures'].append({
                    'transaction': transaction[:100],
                    'predicted': predicted,
                    'confidence': confidence
                })
            
            confidence_analysis[ground_truth].append({
                'correct': is_correct,
                'confidence': confidence,
                'predicted': predicted
            })
            
            if not is_correct:
                ml_failures.append({
                    'transaction': transaction,
                    'ground_truth': ground_truth,
                    'predicted': predicted,
                    'confidence': confidence,
                    'reasons': result.get('reasons', [])
                })
            else:
                ml_successes.append({
                    'transaction': transaction[:100],
                    'category': predicted,
                    'confidence': confidence
                })
    
    # Analysis
    print("\n" + "=" * 80)
    print("ML PIPELINE ANALYSIS")
    print("=" * 80)
    
    total_ml = len(ml_failures) + len(ml_successes)
    ml_accuracy = len(ml_successes) / total_ml if total_ml > 0 else 0.0
    
    print(f"\nML Pipeline Performance:")
    print(f"  Total ML predictions: {total_ml}")
    print(f"  Correct: {len(ml_successes)} ({ml_accuracy*100:.1f}%)")
    print(f"  Incorrect: {len(ml_failures)} ({(1-ml_accuracy)*100:.1f}%)")
    
    # Category-wise analysis
    print("\n📊 Category-wise ML Performance:")
    print("-" * 80)
    for category in sorted(category_failures.keys(), 
                          key=lambda x: category_failures[x]['total'], 
                          reverse=True):
        stats = category_failures[category]
        total = stats['total']
        correct = stats['correct']
        accuracy = correct / total if total > 0 else 0.0
        
        print(f"\n{category}:")
        print(f"  Total ML predictions: {total}")
        print(f"  Accuracy: {accuracy*100:.1f}% ({correct}/{total})")
        
        if stats['failures']:
            print(f"  Top 3 failures:")
            for fail in stats['failures'][:3]:
                print(f"    '{fail['transaction']}'")
                print(f"      → Predicted: {fail['predicted']} (conf: {fail['confidence']:.2f})")
    
    # Confidence analysis
    print("\n📈 Confidence Analysis:")
    print("-" * 80)
    for category in sorted(confidence_analysis.keys()):
        confidences = confidence_analysis[category]
        if not confidences:
            continue
        
        correct_conf = [c['confidence'] for c in confidences if c['correct']]
        incorrect_conf = [c['confidence'] for c in confidences if not c['correct']]
        
        if correct_conf:
            avg_correct = sum(correct_conf) / len(correct_conf)
            print(f"{category}:")
            print(f"  Correct predictions: avg conf {avg_correct:.2f} (n={len(correct_conf)})")
        if incorrect_conf:
            avg_incorrect = sum(incorrect_conf) / len(incorrect_conf)
            print(f"  Incorrect predictions: avg conf {avg_incorrect:.2f} (n={len(incorrect_conf)})")
    
    # Common failure patterns
    print("\n🔍 Common Failure Patterns:")
    print("-" * 80)
    
    # What categories are being misclassified as what?
    misclassification_matrix = defaultdict(lambda: defaultdict(int))
    for fail in ml_failures:
        misclassification_matrix[fail['ground_truth']][fail['predicted']] += 1
    
    print("\nTop Misclassifications:")
    for true_cat in sorted(misclassification_matrix.keys(), 
                          key=lambda x: sum(misclassification_matrix[x].values()), 
                          reverse=True)[:5]:
        print(f"\n{true_cat} →")
        for pred_cat, count in sorted(misclassification_matrix[true_cat].items(), 
                                     key=lambda x: x[1], reverse=True)[:3]:
            print(f"  {pred_cat}: {count} times")
    
    # Low confidence predictions
    low_conf_failures = [f for f in ml_failures if f['confidence'] < 0.3]
    print(f"\n⚠️  Low confidence failures (<0.3): {len(low_conf_failures)}")
    if low_conf_failures:
        print("  Sample:")
        for fail in low_conf_failures[:3]:
            print(f"    '{fail['transaction'][:60]}'")
            print(f"      {fail['ground_truth']} → {fail['predicted']} (conf: {fail['confidence']:.2f})")
    
    # High confidence failures (most concerning)
    high_conf_failures = [f for f in ml_failures if f['confidence'] > 0.5]
    print(f"\n🚨 High confidence failures (>0.5): {len(high_conf_failures)}")
    if high_conf_failures:
        print("  Sample:")
        for fail in high_conf_failures[:5]:
            print(f"    '{fail['transaction'][:60]}'")
            print(f"      {fail['ground_truth']} → {fail['predicted']} (conf: {fail['confidence']:.2f})")
            if fail['reasons']:
                print(f"      Reasons: {fail['reasons'][:2]}")
    
    print("\n" + "=" * 80)
    
    return {
        'ml_accuracy': ml_accuracy,
        'total_ml': total_ml,
        'failures': ml_failures,
        'category_failures': dict(category_failures),
        'misclassification_matrix': dict(misclassification_matrix)
    }

if __name__ == '__main__':
    dataset_path = 'datasets/realistic_txnomy/transactions_complete.csv'
    analyze_ml_failures(dataset_path, max_samples=500)


