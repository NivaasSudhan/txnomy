#!/usr/bin/env python3
"""
Incorporate underrepresented categories training data into existing datasets.
Merges new training data with existing datasets for model retraining.
"""
import os
import sys
import pandas as pd
from pathlib import Path

def incorporate_training_data():
    """Incorporate new training data into existing datasets."""
    print("=" * 80)
    print("INCORPORATING TRAINING DATA")
    print("=" * 80)
    
    base_dir = Path(__file__).parent.parent
    
    # Load new training data
    new_data_path = base_dir / 'datasets' / 'generated' / 'underrepresented_categories.csv'
    if not new_data_path.exists():
        print(f"❌ Training data not found: {new_data_path}")
        print("   Run 'python scripts/generate_training_data.py' first")
        return False
    
    print(f"\nLoading new training data: {new_data_path}")
    new_df = pd.read_csv(new_data_path)
    print(f"  Loaded {len(new_df)} transactions")
    print(f"  Categories: {new_df['category'].value_counts().to_dict()}")
    
    # Load existing training dataset
    existing_path = base_dir / 'datasets' / 'generated' / 'transactions_train.csv'
    if not existing_path.exists():
        print(f"\n⚠️  Existing training dataset not found: {existing_path}")
        print("   Creating new combined dataset...")
        combined_df = new_df.copy()
    else:
        print(f"\nLoading existing training data: {existing_path}")
        existing_df = pd.read_csv(existing_path)
        print(f"  Loaded {len(existing_df)} transactions")
        
        # Merge datasets
        print("\nMerging datasets...")
        
        # Ensure columns match
        for col in existing_df.columns:
            if col not in new_df.columns:
                new_df[col] = None
        
        for col in new_df.columns:
            if col not in existing_df.columns:
                existing_df[col] = None
        
        # Combine
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        print(f"  Combined: {len(combined_df)} transactions")
    
    # Shuffle
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save
    output_path = base_dir / 'datasets' / 'generated' / 'transactions_train_enhanced.csv'
    combined_df.to_csv(output_path, index=False)
    
    print("\n" + "=" * 80)
    print("✓ Training Data Incorporated")
    print("=" * 80)
    print(f"\nOutput: {output_path}")
    print(f"Total Transactions: {len(combined_df)}")
    
    print("\nCategory Distribution:")
    print("-" * 80)
    if 'category' in combined_df.columns:
        for category, count in combined_df['category'].value_counts().items():
            pct = count / len(combined_df) * 100
            print(f"  {category:<20} {count:>6} ({pct:>5.1f}%)")
    elif 'category_l1' in combined_df.columns:
        for category, count in combined_df['category_l1'].value_counts().items():
            pct = count / len(combined_df) * 100
            print(f"  {category:<20} {count:>6} ({pct:>5.1f}%)")
    
    print("\n" + "=" * 80)
    print("💡 Next Steps:")
    print("  1. Use this dataset for model retraining/fine-tuning")
    print("  2. Update taxonomy embeddings with new data")
    print("  3. Re-seed taxonomy: python manage.py seed_taxonomy")
    print("  4. Re-run evaluation to measure improvements")
    print("=" * 80)
    
    return True

if __name__ == '__main__':
    incorporate_training_data()


