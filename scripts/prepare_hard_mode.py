#!/usr/bin/env python3
"""
Prepare Hard Mode Training Data

Filters out known merchants and masks IDs to prevent "cheating" by ID memorization.
Creates training data that forces the model to learn from text patterns only.
"""
import sys
import pandas as pd
import re
from pathlib import Path
from typing import Set, List

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'libs' / 'txnomy-classifier'))

# Import StaticMerchantMap
try:
    from txnomy_classifier.classifiers.keyword.knowledge_base import get_static_merchant_map
except ImportError:
    print("Warning: Could not import StaticMerchantMap, using empty set")
    def get_static_merchant_map():
        class EmptyMap:
            MERCHANT_MAP = {}
            def get_all_merchants(self):
                return {}
        return EmptyMap()


def load_known_merchants() -> Set[str]:
    """
    Load all known merchant names from StaticMerchantMap.
    
    Returns:
        Set of merchant names (normalized to uppercase)
    """
    static_map = get_static_merchant_map()
    merchants = static_map.get_all_merchants()
    
    # Normalize to uppercase and add variations
    known_merchants = set()
    for merchant in merchants.keys():
        merchant_upper = merchant.upper()
        known_merchants.add(merchant_upper)
        # Add common variations
        known_merchants.add(merchant_upper.replace(' ', ''))
        known_merchants.add(merchant_upper.replace('-', ''))
        # Add partial matches for common patterns
        words = merchant_upper.split()
        if len(words) > 1:
            known_merchants.add(words[0])  # First word only
    
    print(f"Loaded {len(known_merchants)} known merchant patterns")
    return known_merchants


def clean_text(text: str) -> str:
    """
    Mask IDs and transaction codes in text.
    
    Replaces:
    - Numbers >= 3 digits with [NUM]
    - Transaction codes (UPI, IMPS, TXN, Ref, UTR) with empty string
    - Email-like patterns (@okicici, @ybl, etc.) with [UPI]
    - Transaction reference codes (TXN\\d+, Ref \\d+) with [REF]
    
    Args:
        text: Raw transaction text
        
    Returns:
        Cleaned text with masked IDs
    """
    if not text or pd.isna(text):
        return ""
    
    text = str(text)
    
    # Replace numbers >= 3 digits with [NUM]
    text = re.sub(r'\d{3,}', '[NUM]', text)
    
    # Replace transaction code patterns (case-insensitive)
    text = re.sub(r'\b(UPI|IMPS|TXN|Ref|UTR|NEFT|RTGS)\b', '', text, flags=re.IGNORECASE)
    
    # Replace UPI ID patterns (@okicici, @ybl, @paytm, etc.)
    text = re.sub(r'@\w+', '[UPI]', text, flags=re.IGNORECASE)
    
    # Replace transaction reference codes
    text = re.sub(r'\b(TXN|Ref|UTR|Reference|Txn)\s*:?\s*\d+', '[REF]', text, flags=re.IGNORECASE)
    text = re.sub(r'\b\d+\s*(TXN|Ref|UTR)', '[REF]', text, flags=re.IGNORECASE)
    
    # Replace common patterns like Rs, INR, ₹ followed by [NUM]
    text = re.sub(r'\b(Rs|INR|₹|Rupees?)\s*[:\-]?\s*\[NUM\]', '[AMOUNT]', text, flags=re.IGNORECASE)
    
    # Clean up multiple spaces
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text


def contains_known_merchant(text: str, known_merchants: Set[str]) -> bool:
    """
    Check if text contains any known merchant name.
    
    Args:
        text: Transaction text
        known_merchants: Set of known merchant names (uppercase)
        
    Returns:
        True if text contains a known merchant, False otherwise
    """
    if not text or pd.isna(text):
        return False
    
    text_upper = str(text).upper()
    
    # Check for exact matches or substring matches
    for merchant in known_merchants:
        if merchant in text_upper:
            return True
    
    return False


def has_known_id_pattern(text: str) -> bool:
    """
    Check if text contains known ID patterns (UPI IDs, transaction references).
    
    Args:
        text: Transaction text
        
    Returns:
        True if text contains ID patterns that could be memorized
    """
    if not text or pd.isna(text):
        return False
    
    text = str(text)
    
    # Check for UPI ID patterns
    if re.search(r'@(okicici|ybl|paytm|okaxis|okhdfcbank|oksbi|okbob|ibl|axl|phonepe)', text, re.IGNORECASE):
        return True
    
    # Check for transaction reference patterns
    if re.search(r'\b(TXN|Ref|UTR|Reference)\s*:?\s*\d{6,}', text, re.IGNORECASE):
        return True
    
    return False


def prepare_hard_mode_data():
    """Main function to prepare hard mode training data."""
    print("=" * 80)
    print("Operation Lobotomy: Preparing Hard Mode Training Data")
    print("=" * 80)
    
    # Load known merchants
    print("\n[1/5] Loading known merchants...")
    known_merchants = load_known_merchants()
    
    # Load training data from multiple sources
    print("\n[2/5] Loading training data...")
    data_sources = [
        project_root / 'datasets' / 'generated' / 'transactions_train.csv',
        project_root / 'datasets' / 'realistic_txnomy' / 'transactions_complete.csv',
    ]
    
    all_dataframes = []
    for source_path in data_sources:
        if source_path.exists():
            print(f"  Loading: {source_path}")
            df = pd.read_csv(source_path)
            
            # Find description column
            desc_col = None
            for col in ['description', 'transaction_string']:
                if col in df.columns:
                    desc_col = col
                    break
            
            if desc_col:
                # Find category column
                cat_col = None
                for col in ['category_l1', 'category', 'l1_category']:
                    if col in df.columns:
                        cat_col = col
                        break
                
                if cat_col:
                    # Keep only description and category columns
                    df_filtered = df[[desc_col, cat_col]].copy()
                    df_filtered.columns = ['description', 'category']
                    all_dataframes.append(df_filtered)
                    print(f"    Loaded {len(df_filtered)} rows")
                else:
                    print(f"    Warning: No category column found in {source_path}")
            else:
                print(f"    Warning: No description column found in {source_path}")
        else:
            print(f"  Warning: File not found: {source_path}")
    
    if not all_dataframes:
        raise ValueError("No training data loaded! Check data source paths.")
    
    # Combine all data
    combined_df = pd.concat(all_dataframes, ignore_index=True)
    print(f"\n✓ Combined {len(combined_df)} total rows")
    
    # Filter out rows with known merchants
    print("\n[3/5] Filtering known merchants...")
    original_count = len(combined_df)
    
    # Remove rows with known merchants
    mask_known_merchant = combined_df['description'].apply(
        lambda x: contains_known_merchant(x, known_merchants)
    )
    removed_merchants = mask_known_merchant.sum()
    combined_df = combined_df[~mask_known_merchant].copy()
    print(f"  Removed {removed_merchants} rows with known merchants")
    
    # Remove rows with known ID patterns
    mask_known_id = combined_df['description'].apply(has_known_id_pattern)
    removed_ids = mask_known_id.sum()
    combined_df = combined_df[~mask_known_id].copy()
    print(f"  Removed {removed_ids} rows with known ID patterns")
    
    print(f"  Remaining: {len(combined_df)} rows ({len(combined_df)/original_count*100:.1f}%)")
    
    # Remove empty descriptions
    combined_df = combined_df[combined_df['description'].str.strip().ne('')].copy()
    combined_df = combined_df.dropna(subset=['description', 'category'])
    
    # Mask IDs in remaining rows
    print("\n[4/5] Masking IDs and transaction codes...")
    combined_df['description'] = combined_df['description'].apply(clean_text)
    
    # Remove rows that became empty after masking
    combined_df = combined_df[combined_df['description'].str.strip().ne('')].copy()
    
    print(f"  Masked descriptions in {len(combined_df)} rows")
    
    # Print category distribution
    print("\n[5/5] Category distribution:")
    category_counts = combined_df['category'].value_counts()
    for cat, count in category_counts.head(10).items():
        print(f"  {cat}: {count} ({count/len(combined_df)*100:.1f}%)")
    
    # Save hard mode training data
    output_path = project_root / 'datasets' / 'hard_mode_train.csv'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Keep only description and category columns
    output_df = combined_df[['description', 'category']].copy()
    output_df.to_csv(output_path, index=False)
    
    print(f"\n{'='*80}")
    print("✓ Hard Mode Training Data Created")
    print(f"{'='*80}")
    print(f"Output: {output_path}")
    print(f"Original rows: {original_count}")
    print(f"Hard mode rows: {len(output_df)}")
    print(f"Reduction: {original_count - len(output_df)} rows ({100*(original_count - len(output_df))/original_count:.1f}%)")
    
    # Check if augmentation is needed
    if len(output_df) < 500:
        print(f"\n⚠️  WARNING: Only {len(output_df)} rows - augmentation recommended!")
        print("   Run: python scripts/augment_hard_mode.py")
    
    return output_df


if __name__ == '__main__':
    try:
        df = prepare_hard_mode_data()
        print(f"\n✅ Success! Created hard mode training data with {len(df)} rows")
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

