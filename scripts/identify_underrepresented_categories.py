#!/usr/bin/env python3
"""
Identify underrepresented categories that need more training data.
Analyzes existing datasets and suggests data collection priorities.
"""
import os
import sys
import pandas as pd
from collections import Counter
from pathlib import Path

def analyze_dataset_distribution(dataset_path):
    """Analyze category distribution in a dataset."""
    if not os.path.exists(dataset_path):
        return None
    
    try:
        df = pd.read_csv(dataset_path)
        
        # Find category column
        category_col = None
        for col in ['category', 'category_l1', 'l1_category']:
            if col in df.columns:
                category_col = col
                break
        
        if not category_col:
            return None
        
        # Count categories
        category_counts = Counter(df[category_col].dropna())
        total = len(df)
        
        return {
            'total': total,
            'categories': dict(category_counts),
            'distribution': {cat: count/total for cat, count in category_counts.items()}
        }
    except Exception as e:
        print(f"Error analyzing {dataset_path}: {e}")
        return None

def identify_underrepresented(all_distributions):
    """Identify underrepresented categories across all datasets."""
    # Expected distribution (balanced)
    expected_proportion = 1.0 / 15  # 15 categories
    
    # Aggregate distributions
    total_samples = sum(d['total'] for d in all_distributions if d)
    all_categories = set()
    for dist in all_distributions:
        if dist:
            all_categories.update(dist['categories'].keys())
    
    category_totals = Counter()
    for dist in all_distributions:
        if dist:
            for cat, count in dist['categories'].items():
                category_totals[cat] += count
    
    # Calculate proportions
    category_proportions = {
        cat: count / total_samples if total_samples > 0 else 0
        for cat, count in category_totals.items()
    }
    
    # Identify underrepresented (below expected proportion)
    underrepresented = {}
    for cat, proportion in category_proportions.items():
        if proportion < expected_proportion * 0.5:  # Less than 50% of expected
            underrepresented[cat] = {
                'proportion': proportion,
                'expected': expected_proportion,
                'deficit': expected_proportion - proportion,
                'total_samples': category_totals[cat]
            }
    
    return underrepresented, category_proportions

def suggest_data_collection(underrepresented):
    """Suggest data collection priorities."""
    # Sort by deficit (largest deficit first)
    sorted_cats = sorted(
        underrepresented.items(),
        key=lambda x: x[1]['deficit'],
        reverse=True
    )
    
    suggestions = []
    for cat, info in sorted_cats:
        # Estimate samples needed
        current_samples = info['total_samples']
        target_samples = int(current_samples / info['proportion'] * info['expected'])
        needed_samples = max(0, target_samples - current_samples)
        
        suggestions.append({
            'category': cat,
            'current_samples': current_samples,
            'target_samples': target_samples,
            'needed_samples': needed_samples,
            'priority': 'HIGH' if needed_samples > 500 else 'MEDIUM' if needed_samples > 200 else 'LOW'
        })
    
    return suggestions

if __name__ == '__main__':
    print("=" * 80)
    print("IDENTIFYING UNDERREPRESENTED CATEGORIES")
    print("=" * 80)
    
    # Analyze all datasets
    base_dir = Path(__file__).parent.parent
    datasets = [
        'datasets/generated/transactions_test.csv',
        'datasets/generated/transactions_train.csv',
        'datasets/realistic_txnomy/transactions_complete.csv',
    ]
    
    all_distributions = []
    for dataset_path in datasets:
        full_path = base_dir / dataset_path
        if not full_path.exists():
            continue
        
        print(f"\nAnalyzing: {dataset_path}")
        dist = analyze_dataset_distribution(str(full_path))
        if dist:
            all_distributions.append(dist)
            print(f"  Total samples: {dist['total']}")
            print(f"  Categories: {len(dist['categories'])}")
    
    if not all_distributions:
        print("\n❌ No datasets found or analyzed")
        sys.exit(1)
    
    # Identify underrepresented categories
    underrepresented, all_proportions = identify_underrepresented(all_distributions)
    
    print("\n" + "=" * 80)
    print("CATEGORY DISTRIBUTION ANALYSIS")
    print("=" * 80)
    
    print("\nOverall Category Proportions:")
    print("-" * 80)
    for cat, prop in sorted(all_proportions.items(), key=lambda x: x[1], reverse=True):
        print(f"  {cat:<20} {prop*100:>6.2f}%")
    
    print("\n" + "=" * 80)
    print("UNDERREPRESENTED CATEGORIES")
    print("=" * 80)
    
    if not underrepresented:
        print("\n✓ No underrepresented categories found!")
        print("  All categories have sufficient representation.")
    else:
        suggestions = suggest_data_collection(underrepresented)
        
        print(f"\nFound {len(underrepresented)} underrepresented categories:")
        print("-" * 80)
        print(f"{'Category':<20} {'Current':<12} {'Target':<12} {'Needed':<12} {'Priority':<10}")
        print("-" * 80)
        
        for sug in suggestions:
            print(f"{sug['category']:<20} {sug['current_samples']:<12} {sug['target_samples']:<12} {sug['needed_samples']:<12} {sug['priority']:<10}")
        
        # High priority categories
        high_priority = [s for s in suggestions if s['priority'] == 'HIGH']
        if high_priority:
            print("\n🚨 HIGH PRIORITY - Collect Data For:")
            for sug in high_priority:
                print(f"  - {sug['category']}: Need {sug['needed_samples']} more samples")
    
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)
    print("1. Focus data collection on HIGH priority categories")
    print("2. Use synthetic data generation for underrepresented categories")
    print("3. Collect real-world examples from production data")
    print("4. Consider active learning for low-confidence predictions")
    print("=" * 80)


