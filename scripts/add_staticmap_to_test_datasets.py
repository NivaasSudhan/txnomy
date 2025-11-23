#!/usr/bin/env python3
"""
Add StaticMap merchants to test datasets to validate StaticMap usage.
This helps verify that StaticMap is working correctly in production-like scenarios.
"""
import os
import sys
import pandas as pd
from pathlib import Path

# Import StaticMap
try:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../libs/txnomy-classifier'))
    from txnomy_classifier.classifiers.keyword.knowledge_base import get_static_merchant_map
except ImportError:
    print("Error: Could not import StaticMap")
    sys.exit(1)

def generate_staticmap_transactions():
    """Generate test transactions using StaticMap merchants."""
    static_map = get_static_merchant_map()
    all_merchants = static_map.get_all_merchants()
    
    transactions = []
    
    # Generate transactions for each merchant
    for merchant, category in all_merchants.items():
        # Create various transaction formats
        formats = [
            f"{merchant} ORDER",
            f"Payment to {merchant}",
            f"{merchant} purchase",
            f"UPI payment to {merchant}",
            f"{merchant} transaction",
        ]
        
        for fmt in formats[:2]:  # Use first 2 formats per merchant
            transactions.append({
                'transaction_string': fmt,
                'category': category,
                'category_l1': category,
                'merchant': merchant,
                'amount': 500.0,  # Default amount
            })
    
    return pd.DataFrame(transactions)

def add_to_dataset(dataset_path, output_path, num_samples=100):
    """Add StaticMap transactions to an existing dataset."""
    if not os.path.exists(dataset_path):
        print(f"Dataset not found: {dataset_path}")
        return False
    
    try:
        # Load existing dataset
        df = pd.read_csv(dataset_path)
        
        # Generate StaticMap transactions
        staticmap_df = generate_staticmap_transactions()
        
        # Sample StaticMap transactions
        if len(staticmap_df) > num_samples:
            staticmap_df = staticmap_df.sample(n=num_samples, random_state=42)
        
        # Ensure columns match
        for col in df.columns:
            if col not in staticmap_df.columns:
                staticmap_df[col] = None
        
        # Add StaticMap transactions
        combined_df = pd.concat([df, staticmap_df], ignore_index=True)
        
        # Save
        combined_df.to_csv(output_path, index=False)
        print(f"✓ Added {len(staticmap_df)} StaticMap transactions to {dataset_path}")
        print(f"  Output: {output_path}")
        print(f"  Total transactions: {len(combined_df)}")
        return True
    except Exception as e:
        print(f"Error processing {dataset_path}: {e}")
        return False

if __name__ == '__main__':
    print("=" * 80)
    print("ADDING STATICMAP MERCHANTS TO TEST DATASETS")
    print("=" * 80)
    
    # Test datasets to enhance
    test_datasets = [
        'datasets/generated/transactions_test.csv',
        'datasets/realistic_txnomy/transactions_complete.csv',
    ]
    
    base_dir = Path(__file__).parent.parent
    
    for dataset_path in test_datasets:
        full_path = base_dir / dataset_path
        if not full_path.exists():
            print(f"\n⚠️  Dataset not found: {full_path}")
            continue
        
        output_path = full_path.parent / f"{full_path.stem}_with_staticmap{full_path.suffix}"
        
        print(f"\nProcessing: {dataset_path}")
        success = add_to_dataset(str(full_path), str(output_path), num_samples=50)
        
        if success:
            print(f"  ✓ Created: {output_path}")
    
    print("\n" + "=" * 80)
    print("✓ StaticMap merchants added to test datasets")
    print("\n💡 Use these enhanced datasets for evaluation to validate StaticMap usage")


