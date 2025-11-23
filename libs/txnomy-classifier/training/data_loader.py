"""
Data Loader for Fine-Tuning

Generates triplets (anchor, positive, negative) for contrastive learning.
Uses hard negative mining to improve learning efficiency.

Note: MultipleNegativesRankingLoss expects pairs (anchor, positive).
The negative component is dropped when converting to InputExamples.
Hard negative mining is still useful to ensure diverse batches for better learning,
as the loss function automatically treats other samples in the batch as negatives.
"""
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Any
from pathlib import Path
import sys
import os

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root / 'libs' / 'ml-common'))

from ml_common.taxonomy import TaxonomyLoader


def load_training_data(config: Dict[str, Any]) -> pd.DataFrame:
    """
    Load and mix training data from multiple sources.
    
    Args:
        config: Training configuration dictionary
        
    Returns:
        Combined DataFrame with transaction strings and categories
    """
    project_root = Path(__file__).parent.parent.parent.parent
    all_data = []
    
    for source_name, source_config in config['data_sources'].items():
        source_path = project_root / source_config['path']
        weight = source_config['weight']
        
        if not source_path.exists():
            print(f"⚠️  Warning: Data source not found: {source_path}")
            continue
        
        print(f"Loading {source_name} data from {source_path}...")
        df = pd.read_csv(source_path)
        
        # Find category column
        category_col = None
        for col in ['category', 'category_l1', 'l1_category']:
            if col in df.columns:
                category_col = col
                break
        
        # Find transaction column
        transaction_col = None
        for col in ['transaction_string', 'description', 'text']:
            if col in df.columns:
                transaction_col = col
                break
        
        if not category_col or not transaction_col:
            print(f"⚠️  Warning: Missing required columns in {source_name}")
            continue
        
        # Extract relevant columns
        source_data = df[[transaction_col, category_col]].copy()
        source_data.columns = ['transaction_string', 'category']
        source_data = source_data.dropna()
        
        # Sample according to weight
        if weight < 1.0:
            n_samples = int(len(source_data) * weight)
            source_data = source_data.sample(n=min(n_samples, len(source_data)), random_state=42)
        
        all_data.append(source_data)
        print(f"  Loaded {len(source_data)} samples from {source_name}")
    
    if not all_data:
        raise ValueError("No training data loaded!")
    
    # Combine all data
    combined_df = pd.concat(all_data, ignore_index=True)
    combined_df = combined_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\n✓ Total training data: {len(combined_df)} samples")
    print(f"  Category distribution:")
    for cat, count in combined_df['category'].value_counts().head(10).items():
        print(f"    {cat}: {count}")
    
    return combined_df


def get_taxonomy_descriptions() -> Dict[str, str]:
    """
    Load taxonomy category descriptions.
    
    Returns:
        Dictionary mapping category names to descriptions
    """
    try:
        loader = TaxonomyLoader()
        taxonomy = loader.get_category_hierarchy()
        categories = taxonomy.get('categories', [])
        
        descriptions = {}
        for cat in categories:
            name = cat.get('name', '')
            desc = cat.get('description', '')
            descriptions[name] = desc
        
        return descriptions
    except Exception as e:
        print(f"⚠️  Warning: Failed to load taxonomy: {e}")
        return {}


def generate_triplets(
    df: pd.DataFrame,
    taxonomy_descriptions: Dict[str, str],
    batch_size: int = 32
) -> List[Tuple[str, str, str]]:
    """
    Generate triplets for contrastive learning.
    
    Strategy:
    - Anchor: Raw transaction text
    - Positive: Taxonomy description for correct category
    - Negative: Taxonomy description from different category (hard negative mining)
    
    Hard Negative Mining: For each batch, select negative from category with
    highest similarity to anchor (prevents random negatives that are too easy).
    
    Args:
        df: DataFrame with 'transaction_string' and 'category' columns
        taxonomy_descriptions: Dictionary mapping category names to descriptions
        batch_size: Batch size for hard negative mining
        
    Returns:
        List of (anchor, positive, negative) triplets
    """
    triplets = []
    
    # Group by category for hard negative mining
    categories = df['category'].unique()
    
    if len(categories) < 2:
        raise ValueError(f"Need at least 2 categories for triplet generation, found: {len(categories)}")
    
    print(f"\nGenerating triplets...")
    print(f"  Categories: {len(categories)}")
    print(f"  Total samples: {len(df)}")
    
    # Process in batches for hard negative mining
    for batch_start in range(0, len(df), batch_size):
        batch_end = min(batch_start + batch_size, len(df))
        batch_df = df.iloc[batch_start:batch_end]
        
        for idx, row in batch_df.iterrows():
            anchor = str(row['transaction_string']).strip()
            true_category = str(row['category']).strip()
            
            # Skip empty anchors
            if not anchor or not true_category:
                continue
            
            # Positive: Taxonomy description for correct category
            positive = taxonomy_descriptions.get(true_category, true_category).strip()
            if not positive:
                positive = true_category  # Fallback to category name
            
            # Hard Negative Mining: Select negative from same batch
            # Strategy: Pick a category that appears in the batch but is different
            batch_categories = set(batch_df['category'].unique())
            negative_categories = [c for c in batch_categories if str(c).strip() and c != true_category]
            
            if negative_categories:
                # Select most common alternative category in batch (harder negative)
                negative_category = max(negative_categories, 
                                      key=lambda c: (batch_df['category'] == c).sum())
            else:
                # Fallback: Random category from all categories (excluding current)
                other_categories = [c for c in categories if c != true_category]
                if not other_categories:
                    continue  # Skip if no other categories
                negative_category = np.random.choice(other_categories)
            
            negative = taxonomy_descriptions.get(str(negative_category), str(negative_category)).strip()
            if not negative:
                negative = str(negative_category)  # Fallback to category name
            
            triplets.append((anchor, positive, negative))
        
        if (batch_start // batch_size + 1) % 100 == 0:
            print(f"  Progress: {len(triplets)}/{len(df)} triplets")
    
    if len(triplets) == 0:
        raise ValueError("No valid triplets generated! Check data and taxonomy descriptions.")
    
    print(f"✓ Generated {len(triplets)} triplets")
    
    # Check for duplicates (warning only, not critical)
    unique_triplets = set(triplets)
    if len(unique_triplets) < len(triplets):
        print(f"⚠️  Warning: {len(triplets) - len(unique_triplets)} duplicate triplets found")
    
    return triplets


def split_triplets(
    triplets: List[Tuple[str, str, str]],
    train_split: float = 0.7,
    val_split: float = 0.15,
    test_split: float = 0.15
) -> Tuple[List[Tuple[str, str, str]], List[Tuple[str, str, str]], List[Tuple[str, str, str]]]:
    """
    Split triplets into train/val/test sets with shuffling to prevent data leakage.
    
    Args:
        triplets: List of triplets
        train_split: Fraction for training
        val_split: Fraction for validation
        test_split: Fraction for testing
        
    Returns:
        (train_triplets, val_triplets, test_triplets)
    """
    assert abs(train_split + val_split + test_split - 1.0) < 1e-6, "Splits must sum to 1.0"
    
    if len(triplets) == 0:
        raise ValueError("Cannot split empty triplet list")
    
    # Shuffle triplets to prevent data leakage (if data is ordered by category/date)
    shuffled_triplets = triplets.copy()
    np.random.seed(42)  # Ensure reproducibility
    np.random.shuffle(shuffled_triplets)
    
    n = len(shuffled_triplets)
    n_train = int(n * train_split)
    n_val = int(n * val_split)
    
    train_triplets = shuffled_triplets[:n_train]
    val_triplets = shuffled_triplets[n_train:n_train + n_val]
    test_triplets = shuffled_triplets[n_train + n_val:]
    
    print(f"\n✓ Split triplets:")
    print(f"  Train: {len(train_triplets)} ({len(train_triplets)/n*100:.1f}%)")
    print(f"  Val: {len(val_triplets)} ({len(val_triplets)/n*100:.1f}%)")
    print(f"  Test: {len(test_triplets)} ({len(test_triplets)/n*100:.1f}%)")
    
    # Validate splits
    if len(train_triplets) == 0:
        raise ValueError("Training split is empty! Check train_split value.")
    
    return train_triplets, val_triplets, test_triplets


