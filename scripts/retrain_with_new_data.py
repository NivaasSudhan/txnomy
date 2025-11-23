#!/usr/bin/env python3
"""
Retrain/fine-tune models with enhanced training data.
This script prepares the system for retraining with new data.
"""
import os
import sys
from pathlib import Path

print("=" * 80)
print("MODEL RETRAINING PREPARATION")
print("=" * 80)

base_dir = Path(__file__).parent.parent

# Check if enhanced training data exists
enhanced_data_path = base_dir / 'datasets' / 'generated' / 'transactions_train_enhanced.csv'
if not enhanced_data_path.exists():
    print(f"❌ Enhanced training data not found: {enhanced_data_path}")
    print("   Run 'python scripts/incorporate_training_data.py' first")
    sys.exit(1)

print(f"\n✓ Enhanced training data found: {enhanced_data_path}")

# Check data statistics
import pandas as pd
df = pd.read_csv(enhanced_data_path)
print(f"  Total transactions: {len(df):,}")

if 'category' in df.columns or 'category_l1' in df.columns:
    cat_col = 'category' if 'category' in df.columns else 'category_l1'
    print(f"\nCategory Distribution:")
    print("-" * 80)
    for cat, count in df[cat_col].value_counts().items():
        pct = count / len(df) * 100
        print(f"  {cat:<20} {count:>6} ({pct:>5.1f}%)")

print("\n" + "=" * 80)
print("RETRAINING STEPS")
print("=" * 80)

print("\n1. Re-seed Taxonomy Embeddings:")
print("   python manage.py seed_taxonomy")
print("   (This will use new training data patterns)")

print("\n2. Update VectorDB with New Data:")
print("   - Merchant embeddings from new data")
print("   - Description exemplars from new transactions")
print("   - Taxonomy embeddings (already done via seed_taxonomy)")

print("\n3. Re-run Evaluation:")
print("   python scripts/monitor_ml_accuracy.py")
print("   python scripts/evaluate_staticmap_dataset.py")

print("\n4. Track Improvements:")
print("   python scripts/track_improvements.py")

print("\n" + "=" * 80)
print("💡 Note: Full model retraining requires:")
print("   - Updating taxonomy embeddings (seed_taxonomy)")
print("   - Updating VectorDB with new merchant/description data")
print("   - Re-running evaluations to measure improvements")
print("=" * 80)


