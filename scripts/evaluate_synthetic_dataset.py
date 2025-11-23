#!/usr/bin/env python3
"""
Standalone evaluation script for synthetic dataset.
Evaluates TXNomy classifier and displays macroF1 score.
"""

import sys
import os
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

# Setup Django before importing anything that uses Django models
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


def evaluate_dataset(csv_path: str, sample_size: int = None):
    """Evaluate classifier on dataset."""
    print(f"\n{'='*80}")
    print("TXNomy Classifier Evaluation on Synthetic Dataset")
    print(f"{'='*80}\n")
    
    # Load dataset
    print(f"Loading dataset from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} transactions")
    
    # Sample if needed
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)
        print(f"Using sample of {sample_size} transactions")
    
    # Extract data
    descriptions = df['description'].tolist()
    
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
    
    for i, desc in enumerate(descriptions):
        if (i + 1) % 1000 == 0:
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
            else:
                predictions.append(getattr(result, 'category', 'Unknown'))
                confidences.append(getattr(result, 'confidence', 0.0))
        except Exception as e:
            print(f"  Error classifying transaction {i}: {e}")
            predictions.append('Unknown')
            confidences.append(0.0)
    
    print("Classification complete!\n")
    
    # Calculate metrics
    accuracy = accuracy_score(ground_truth, predictions)
    f1_macro = f1_score(ground_truth, predictions, average='macro', zero_division=0)
    precision_macro = precision_score(ground_truth, predictions, average='macro', zero_division=0)
    recall_macro = recall_score(ground_truth, predictions, average='macro', zero_division=0)
    
    # Per-category metrics
    categories = sorted(list(set(ground_truth + predictions)))
    per_category = {}
    
    for cat in categories:
        cat_true = [1 if t == cat else 0 for t in ground_truth]
        cat_pred = [1 if p == cat else 0 for p in predictions]
        
        per_category[cat] = {
            'f1': float(f1_score(cat_true, cat_pred, zero_division=0)),
            'precision': float(precision_score(cat_true, cat_pred, zero_division=0)),
            'recall': float(recall_score(cat_true, cat_pred, zero_division=0)),
            'support': int(sum(cat_true))
        }
    
    # Print results
    print(f"{'='*80}")
    print("EVALUATION RESULTS")
    print(f"{'='*80}\n")
    
    print("Overall Metrics:")
    print(f"  Accuracy:          {accuracy:.4f}")
    print(f"  F1 Score (macro):  {f1_macro:.4f} ⭐")
    print(f"  Precision (macro): {precision_macro:.4f}")
    print(f"  Recall (macro):   {recall_macro:.4f}")
    
    print(f"\nConfidence Statistics:")
    print(f"  Average:           {np.mean(confidences):.4f}")
    
    correct_mask = [t == p for t, p in zip(ground_truth, predictions)]
    if any(correct_mask):
        avg_conf_correct = np.mean([c for c, correct in zip(confidences, correct_mask) if correct])
        print(f"  Correct:           {avg_conf_correct:.4f}")
    if not all(correct_mask):
        avg_conf_incorrect = np.mean([c for c, correct in zip(confidences, correct_mask) if not correct])
        print(f"  Incorrect:         {avg_conf_incorrect:.4f}")
    
    print(f"\nPer-Category Performance (sorted by F1):")
    print(f"  {'Category':<20} {'F1':>8} {'Prec':>8} {'Rec':>8} {'Support':>8}")
    print(f"  {'-'*60}")
    
    per_cat = sorted(
        per_category.items(),
        key=lambda x: x[1]['f1'],
        reverse=True
    )
    
    for cat, cat_metrics in per_cat:
        print(
            f"  {cat:<20} {cat_metrics['f1']:>8.4f} "
            f"{cat_metrics['precision']:>8.4f} "
            f"{cat_metrics['recall']:>8.4f} "
            f"{cat_metrics['support']:>8}"
        )
    
    # Error analysis
    errors = sum(1 for t, p in zip(ground_truth, predictions) if t != p)
    print(f"\nError Analysis:")
    print(f"  Total errors: {errors}")
    print(f"  Error rate: {errors/len(ground_truth):.2%}")
    
    # Show some sample errors
    print(f"\nSample Errors (first 5):")
    error_count = 0
    for i, (desc, true, pred, conf) in enumerate(zip(descriptions, ground_truth, predictions, confidences)):
        if true != pred and error_count < 5:
            print(f"  [{error_count+1}] True: {true:15} Pred: {pred:15} (conf: {conf:.2f})")
            print(f"      {desc[:100]}")
            error_count += 1
    
    return {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'per_category': per_category,
        'total_samples': len(ground_truth)
    }


def main():
    """Main function."""
    dataset_path = Path(__file__).parent.parent / "datasets" / "transactions_test.csv"
    
    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}")
        sys.exit(1)
    
    # Evaluate on full test set
    results = evaluate_dataset(str(dataset_path), sample_size=10000)
    
    print(f"\n{'='*80}")
    print(f"🎯 MACRO F1 SCORE: {results['f1_macro']:.4f}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()

