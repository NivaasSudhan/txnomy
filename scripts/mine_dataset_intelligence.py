#!/usr/bin/env python3
"""
Dataset Intelligence Mining Script

Extracts merchant intelligence from realistic dataset to simulate a mature database.
Mines UPI ID and merchant name mappings from the training split (60%) only.

Usage:
    python scripts/mine_dataset_intelligence.py
"""
import sys
import os
import pandas as pd
import json
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict

# Setup paths
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from ml_common.utils.cleaners import clean_upi_transaction


def split_dataset(df, train_ratio=0.6, seed=42):
    """
    Split dataset into train and test sets deterministically.
    
    Args:
        df: DataFrame with transactions
        train_ratio: Ratio for training set (default 0.6)
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_df, test_df, split_indices)
    """
    # Set random seed for reproducibility
    np.random.seed(seed)
    
    # Shuffle indices
    n = len(df)
    indices = np.arange(n)
    np.random.shuffle(indices)
    
    # Split
    train_size = int(n * train_ratio)
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    
    train_df = df.iloc[train_indices].copy()
    test_df = df.iloc[test_indices].copy()
    
    # Save split indices for consistent evaluation
    split_data = {
        'train_indices': train_indices.tolist(),
        'test_indices': test_indices.tolist(),
        'train_size': len(train_indices),
        'test_size': len(test_indices),
        'seed': seed,
        'train_ratio': train_ratio
    }
    
    return train_df, test_df, split_data


def mine_upi_mappings(df):
    """
    Mine UPI ID to category mappings.
    
    Args:
        df: Training DataFrame
    
    Returns:
        Dict mapping UPI ID to category info
    """
    upi_mappings = {}
    
    # Group by UPI ID
    for upi_id, group in df.groupby('upi_id_masked'):
        if pd.isna(upi_id) or not upi_id:
            continue
        
        # Count category frequencies
        category_counts = Counter(group['category_l1'].dropna())
        
        if not category_counts:
            continue
        
        # Get primary category (most frequent)
        primary_category, count = category_counts.most_common(1)[0]
        total_count = len(group)
        
        # Calculate confidence based on frequency and consistency
        consistency = count / total_count  # How consistent is this UPI ID?
        confidence = min(0.95, 0.70 + (consistency - 0.5) * 0.5)  # Scale to 0.70-0.95
        
        # If very consistent (>80%), boost confidence
        if consistency >= 0.80:
            confidence = min(0.95, 0.80 + (consistency - 0.80) * 0.75)
        
        upi_mappings[upi_id] = {
            'category': primary_category,
            'count': int(count),
            'total_count': int(total_count),
            'confidence': round(confidence, 3),
            'consistency': round(consistency, 3),
            'secondary_categories': dict(category_counts.most_common(3)[1:]) if len(category_counts) > 1 else {}
        }
    
    return upi_mappings


def mine_merchant_mappings(df):
    """
    Mine merchant name to category mappings.
    
    Args:
        df: Training DataFrame
    
    Returns:
        Dict mapping merchant name to category info
    """
    merchant_mappings = {}
    
    # Group by merchant name
    for merchant_name, group in df.groupby('merchant_name'):
        if pd.isna(merchant_name) or not merchant_name:
            continue
        
        # Clean merchant name for matching
        cleaned_name = clean_upi_transaction(str(merchant_name), remove_ids=False)
        normalized_name = cleaned_name.upper().strip()
        
        if not normalized_name:
            continue
        
        # Count category frequencies
        category_counts = Counter(group['category_l1'].dropna())
        
        if not category_counts:
            continue
        
        # Get primary category (most frequent)
        primary_category, count = category_counts.most_common(1)[0]
        total_count = len(group)
        
        # Calculate confidence based on frequency and consistency
        consistency = count / total_count
        confidence = min(0.95, 0.70 + (consistency - 0.5) * 0.5)
        
        # If very consistent (>80%), boost confidence
        if consistency >= 0.80:
            confidence = min(0.95, 0.80 + (consistency - 0.80) * 0.75)
        
        merchant_mappings[normalized_name] = {
            'category': primary_category,
            'count': int(count),
            'total_count': int(total_count),
            'confidence': round(confidence, 3),
            'consistency': round(consistency, 3),
            'original_name': str(merchant_name),
            'cleaned_name': cleaned_name,
            'secondary_categories': dict(category_counts.most_common(3)[1:]) if len(category_counts) > 1 else {}
        }
    
    return merchant_mappings


def main():
    """Main mining workflow."""
    print("="*80)
    print("Dataset Intelligence Mining")
    print("="*80)
    
    # Load dataset
    dataset_path = project_root / 'datasets' / 'realistic_txnomy' / 'transactions_complete.csv'
    print(f"\nLoading dataset: {dataset_path}")
    
    if not dataset_path.exists():
        print(f"❌ Dataset not found: {dataset_path}")
        return
    
    df = pd.read_csv(dataset_path)
    print(f"✓ Loaded {len(df)} transactions")
    
    # Split dataset
    print("\n" + "-"*80)
    print("Splitting Dataset (60% Train / 40% Test)")
    print("-"*80)
    train_df, test_df, split_data = split_dataset(df, train_ratio=0.6, seed=42)
    print(f"✓ Train set: {len(train_df)} transactions")
    print(f"✓ Test set: {len(test_df)} transactions")
    
    # Save split indices
    output_dir = project_root / 'out'
    output_dir.mkdir(exist_ok=True)
    
    split_file = output_dir / 'train_test_split.json'
    with open(split_file, 'w') as f:
        json.dump(split_data, f, indent=2)
    print(f"✓ Split indices saved: {split_file}")
    
    # Mine intelligence from train set only
    print("\n" + "-"*80)
    print("Mining Intelligence (Train Set Only)")
    print("-"*80)
    
    print("\nMining UPI ID mappings...")
    upi_mappings = mine_upi_mappings(train_df)
    print(f"✓ Found {len(upi_mappings)} UPI ID mappings")
    
    print("\nMining merchant name mappings...")
    merchant_mappings = mine_merchant_mappings(train_df)
    print(f"✓ Found {len(merchant_mappings)} merchant name mappings")
    
    # Calculate statistics
    upi_coverage = len(train_df[train_df['upi_id_masked'].isin(upi_mappings.keys())]) / len(train_df) * 100
    merchant_coverage = len(train_df[train_df['merchant_name'].notna() & train_df['merchant_name'].isin([m['original_name'] for m in merchant_mappings.values()])]) / len(train_df) * 100
    
    print(f"\nCoverage Statistics:")
    print(f"  - UPI ID coverage: {upi_coverage:.1f}% of train set")
    print(f"  - Merchant name coverage: {merchant_coverage:.1f}% of train set")
    
    # Build intelligence data
    intelligence_data = {
        'train_size': len(train_df),
        'test_size': len(test_df),
        'split_seed': 42,
        'train_ratio': 0.6,
        'upi_mappings': upi_mappings,
        'merchant_mappings': merchant_mappings,
        'statistics': {
            'total_upi_ids': len(upi_mappings),
            'total_merchants': len(merchant_mappings),
            'upi_coverage_percent': round(upi_coverage, 2),
            'merchant_coverage_percent': round(merchant_coverage, 2)
        }
    }
    
    # Save intelligence data
    intelligence_file = output_dir / 'intelligence_seed.json'
    with open(intelligence_file, 'w') as f:
        json.dump(intelligence_data, f, indent=2, default=str)
    print(f"\n✓ Intelligence data saved: {intelligence_file}")
    
    # Print sample mappings
    print("\n" + "-"*80)
    print("Sample Mappings")
    print("-"*80)
    
    print("\nTop 10 UPI ID Mappings:")
    sorted_upi = sorted(upi_mappings.items(), key=lambda x: x[1]['count'], reverse=True)[:10]
    for upi_id, info in sorted_upi:
        print(f"  {upi_id}: {info['category']} (count={info['count']}, confidence={info['confidence']:.3f})")
    
    print("\nTop 10 Merchant Mappings:")
    sorted_merchants = sorted(merchant_mappings.items(), key=lambda x: x[1]['count'], reverse=True)[:10]
    for merchant, info in sorted_merchants:
        print(f"  {merchant}: {info['category']} (count={info['count']}, confidence={info['confidence']:.3f})")
    
    print("\n" + "="*80)
    print("Mining Complete!")
    print("="*80)
    print(f"\nOutput files:")
    print(f"  - {split_file}")
    print(f"  - {intelligence_file}")


if __name__ == '__main__':
    main()


