"""
Category constants and filtering utilities.
Centralizes category definitions to reduce duplication.
"""
from typing import Set, Dict, Any, Optional


# Categories that are not in the evaluation dataset
FILTERED_CATEGORIES: Set[str] = {'Income', 'Education'}

# Categories that are in the evaluation dataset
DATASET_CATEGORIES: Set[str] = {
    'Entertainment', 'Financial', 'Food', 'Health', 'Housing', 
    'Personal', 'Personal Care', 'Shopping', 'Transport', 'Travel', 'Utilities'
}

# All valid categories (for validation)
ALL_CATEGORIES: Set[str] = FILTERED_CATEGORIES | DATASET_CATEGORIES | {'Other'}


def is_filtered_category(category: str) -> bool:
    """Check if category is in filtered set."""
    return category in FILTERED_CATEGORIES


def is_dataset_category(category: str) -> bool:
    """Check if category is in dataset."""
    return category in DATASET_CATEGORIES


def filter_category_scores(
    scores: Dict[str, float],
    min_confidence: float = 0.70,
    prefer_dataset: bool = True
) -> Dict[str, float]:
    """
    Filter category scores, preferring dataset categories.
    
    Args:
        scores: Category scores dict
        min_confidence: Minimum confidence to keep filtered categories
        prefer_dataset: If True, prefer dataset categories over filtered ones
    
    Returns:
        Filtered scores dict
    """
    filtered_scores = {}
    
    for category, score in scores.items():
        if is_filtered_category(category):
            # Only keep filtered categories if confidence is high enough
            if score >= min_confidence:
                filtered_scores[category] = score
        else:
            # Always include dataset categories
            filtered_scores[category] = score
    
    # If prefer_dataset and we have dataset categories, remove filtered ones
    if prefer_dataset and filtered_scores:
        dataset_scores = {cat: score for cat, score in filtered_scores.items() if is_dataset_category(cat)}
        if dataset_scores:
            # Keep only dataset categories
            return dataset_scores
    
    return filtered_scores


def get_best_dataset_category(
    scores: Dict[str, float],
    alt_candidates: Optional[list] = None
) -> Optional[tuple[str, float]]:
    """
    Get best dataset category from scores and alt candidates.
    
    Args:
        scores: Category scores dict
        alt_candidates: Optional list of alt candidate dicts with 'category' and 'score'
    
    Returns:
        Tuple of (category, score) or None if no dataset category found
    """
    dataset_scores = {cat: score for cat, score in scores.items() if is_dataset_category(cat)}
    
    # Also check alt candidates
    if alt_candidates:
        for alt in alt_candidates:
            if isinstance(alt, dict):
                cat = alt.get('category', '')
                score = alt.get('score', 0.0)
            else:
                cat = getattr(alt, 'category', '')
                score = getattr(alt, 'score', 0.0)
            
            if is_dataset_category(cat):
                dataset_scores[cat] = max(dataset_scores.get(cat, 0.0), score)
    
    if not dataset_scores:
        return None
    
    best_category = max(dataset_scores.items(), key=lambda x: x[1])
    return best_category

