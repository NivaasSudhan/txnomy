#!/usr/bin/env python3
"""
Augment Hard Mode Training Data

If hard_mode_train.csv has insufficient rows, augment with synonym replacement
and slight text variations while preserving category labels.
"""
import sys
import pandas as pd
import random
from pathlib import Path
from typing import Dict, List

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Set random seed for reproducibility
random.seed(42)

# Synonym dictionary for common transaction terms
SYNONYMS = {
    'PAID': ['PAID', 'DEBITED', 'SENT', 'TRANSFERRED', 'PAYMENT'],
    'TO': ['TO', 'FOR', 'AT'],
    'STALL': ['STALL', 'SHOP', 'STORE', 'OUTLET'],
    'RESTAURANT': ['RESTAURANT', 'CAFE', 'HOTEL', 'EATERY'],
    'GROCERIES': ['GROCERIES', 'VEGETABLES', 'SHOPPING', 'PROVISIONS'],
    'FUEL': ['FUEL', 'PETROL', 'DIESEL', 'GAS'],
    'RIDE': ['RIDE', 'TRIP', 'BOOKING', 'CAB'],
    'BILL': ['BILL', 'PAYMENT', 'INVOICE', 'CHARGES'],
    'RENT': ['RENT', 'KIRAYA', 'PAYMENT'],
    'MAINTENANCE': ['MAINTENANCE', 'UPKEEP', 'SERVICE'],
}


def get_synonym(word: str) -> str:
    """Get a random synonym for a word, or return the word itself."""
    word_upper = word.upper()
    for key, synonyms in SYNONYMS.items():
        if key in word_upper:
            return random.choice(synonyms)
    return word


def augment_text(text: str, num_variations: int = 1) -> List[str]:
    """
    Create augmented versions of text using synonym replacement.
    
    Args:
        text: Original text
        num_variations: Number of variations to create
        
    Returns:
        List of augmented text strings
    """
    variations = []
    words = text.split()
    
    for _ in range(num_variations):
        # Create variation by replacing some words with synonyms
        augmented_words = []
        replace_probability = 0.3  # 30% chance to replace each word
        
        for word in words:
            if random.random() < replace_probability and word.isalpha():
                synonym = get_synonym(word)
                augmented_words.append(synonym)
            else:
                augmented_words.append(word)
        
        augmented_text = ' '.join(augmented_words)
        if augmented_text != text:  # Only add if different
            variations.append(augmented_text)
    
    return variations


def augment_hard_mode_data(target_rows: int = 2000):
    """
    Augment hard mode training data to reach target row count.
    
    Args:
        target_rows: Target number of rows (default: 2000)
    """
    print("=" * 80)
    print("Augmenting Hard Mode Training Data")
    print("=" * 80)
    
    input_path = project_root / 'datasets' / 'hard_mode_train.csv'
    
    if not input_path.exists():
        raise FileNotFoundError(f"Hard mode training data not found: {input_path}")
    
    print(f"\n[1/3] Loading hard mode data from {input_path}...")
    df = pd.read_csv(input_path)
    original_count = len(df)
    print(f"  Loaded {original_count} rows")
    
    if original_count >= target_rows:
        print(f"\n✓ Already have {original_count} rows (>= {target_rows}), no augmentation needed")
        return df
    
    print(f"\n[2/3] Augmenting data to reach {target_rows} rows...")
    rows_needed = target_rows - original_count
    
    # Calculate how many variations per row
    variations_per_row = max(1, (rows_needed // original_count) + 1)
    
    augmented_rows = []
    
    # For each original row, create variations
    for idx, row in df.iterrows():
        description = str(row['description'])
        category = row['category']
        
        # Create variations
        variations = augment_text(description, variations_per_row)
        
        for var_text in variations:
            augmented_rows.append({
                'description': var_text,
                'category': category
            })
            
            if len(augmented_rows) >= rows_needed:
                break
        
        if len(augmented_rows) >= rows_needed:
            break
    
    # Combine original and augmented
    augmented_df = pd.DataFrame(augmented_rows)
    combined_df = pd.concat([df, augmented_df], ignore_index=True)
    
    # Shuffle
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Trim to exact target if exceeded
    if len(combined_df) > target_rows:
        combined_df = combined_df.head(target_rows)
    
    print(f"  Added {len(augmented_rows)} augmented rows")
    print(f"  Total rows: {len(combined_df)}")
    
    # Print category distribution
    print("\n[3/3] Final category distribution:")
    category_counts = combined_df['category'].value_counts()
    for cat, count in category_counts.head(10).items():
        print(f"  {cat}: {count} ({count/len(combined_df)*100:.1f}%)")
    
    # Save augmented data
    output_path = project_root / 'datasets' / 'hard_mode_train.csv'
    combined_df.to_csv(output_path, index=False)
    
    print(f"\n{'='*80}")
    print("✓ Augmented Hard Mode Training Data")
    print(f"{'='*80}")
    print(f"Output: {output_path}")
    print(f"Original rows: {original_count}")
    print(f"Augmented rows: {len(augmented_rows)}")
    print(f"Total rows: {len(combined_df)}")
    
    return combined_df


if __name__ == '__main__':
    try:
        df = augment_hard_mode_data(target_rows=2000)
        print(f"\n✅ Success! Augmented hard mode training data to {len(df)} rows")
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

