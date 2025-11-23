"""
Helper functions for ensemble fusion logic.
Simplifies complex conditionals in signal fusion.
"""
from typing import Dict, Tuple, Optional
from .category_constants import FILTERED_CATEGORIES, DATASET_CATEGORIES, is_filtered_category, is_dataset_category


def calculate_signal_weights(
    pattern_confidence: float,
    keyword_confidence: float,
    semantic_confidence: float,
    pattern_score: float,
    keyword_score: float,
    semantic_score: float,
    ner_score: float,
    crowd_score: float,
    history_score: float,
    pattern_category: str = 'Other',
    keyword_category: str = 'Other',
    semantic_category: str = 'Other'
) -> Tuple[float, str]:
    """
    Calculate final confidence and predicted category based on signal strengths.
    
    Args:
        pattern_confidence: Pattern rule confidence
        keyword_confidence: Keyword classifier confidence
        semantic_confidence: Semantic classifier confidence
        pattern_score: Weighted pattern score
        keyword_score: Weighted keyword score
        semantic_score: Weighted semantic score
        ner_score: Weighted NER score
        crowd_score: Weighted crowd score
        history_score: Weighted history score
        pattern_category: Pattern rule category
        keyword_category: Keyword classifier category
        semantic_category: Semantic classifier category
    
    Returns:
        Tuple of (final_confidence, predicted_category)
    """
    
    # Pattern rules are highest priority
    if pattern_confidence >= 0.85:
        return pattern_score + (keyword_score * 0.5) + (semantic_score * 0.3) + ner_score, pattern_category
    
    # Strong keyword, weak semantic
    if keyword_confidence >= 0.70 and semantic_confidence < 0.50:
        return keyword_score + pattern_score + (semantic_score * 0.5) + ner_score, keyword_category
    
    # Strong semantic, weak keyword
    if semantic_confidence >= 0.60 and keyword_confidence < 0.40:
        return semantic_score + pattern_score + (keyword_score * 0.3) + ner_score, semantic_category
    
    # Both moderate-strong
    if keyword_confidence >= 0.50 and semantic_confidence >= 0.40:
        base_confidence = pattern_score + (keyword_score * 1.2) + (semantic_score * 1.2) + ner_score + crowd_score + history_score
        # Prefer pattern if very strong, otherwise keyword if close to semantic
        if pattern_confidence >= 0.80:
            return base_confidence, pattern_category
        elif keyword_confidence >= semantic_confidence * 0.9:
            return base_confidence, keyword_category
        else:
            return base_confidence, semantic_category
    
    # Both weak
    if keyword_confidence < 0.30 and semantic_confidence < 0.40:
        return _handle_weak_signals(
            keyword_category, keyword_confidence, keyword_score,
            semantic_category, semantic_confidence, semantic_score,
            ner_score
        )
    
    # One moderate, one weak (default case)
    base_confidence = pattern_score + keyword_score + semantic_score + ner_score + crowd_score + history_score
    if pattern_confidence >= 0.70:
        return base_confidence, pattern_category
    elif keyword_confidence >= semantic_confidence:
        return base_confidence, keyword_category
    else:
        return base_confidence, semantic_category


def _handle_weak_signals(
    keyword_category: str,
    keyword_confidence: float,
    keyword_score: float,
    semantic_category: str,
    semantic_confidence: float,
    semantic_score: float,
    ner_score: float
) -> Tuple[float, str]:
    """Handle case where both keyword and semantic signals are weak."""
    if keyword_category == 'Other' and semantic_category == 'Other':
        if keyword_confidence > 0:
            return keyword_score + (semantic_score * 0.3) + ner_score, keyword_category
        elif semantic_confidence > 0:
            return (semantic_score * 1.5) + (keyword_score * 0.2) + ner_score, semantic_category
        else:
            return min(0.30, keyword_score + semantic_score + ner_score), keyword_category if keyword_category != 'Other' else semantic_category
    
    # At least one is not "Other"
    base_confidence = (semantic_score * 1.5) + (keyword_score * 0.2) + ner_score
    
    if keyword_category != 'Other' and semantic_category == 'Other':
        return keyword_score + (semantic_score * 0.3) + ner_score, keyword_category
    elif semantic_category != 'Other' and keyword_category == 'Other':
        return base_confidence, semantic_category
    else:
        return base_confidence, semantic_category if semantic_confidence > keyword_confidence else keyword_category


def apply_category_filtering(
    predicted_category: str,
    final_confidence: float,
    pattern_confidence: float,
    pattern_category: str,
    semantic_category: str,
    semantic_confidence: float,
    semantic_score: float,
    keyword_category: str,
    keyword_confidence: float,
    keyword_score: float,
    ner_score: float,
    min_confidence: float = 0.70
) -> Tuple[str, float]:
    """
    Apply category filtering to prefer dataset categories over filtered ones.
    
    Args:
        predicted_category: Currently predicted category
        final_confidence: Current final confidence
        pattern_confidence: Pattern rule confidence
        pattern_category: Pattern rule category
        semantic_category: Semantic category
        semantic_confidence: Semantic confidence
        semantic_score: Semantic weighted score
        keyword_category: Keyword category
        keyword_confidence: Keyword confidence
        keyword_score: Keyword weighted score
        ner_score: NER weighted score
        min_confidence: Minimum confidence to keep filtered categories
    
    Returns:
        Tuple of (filtered_category, adjusted_confidence)
    """
    # Exempt pattern rules from filtering
    pattern_exempt = pattern_confidence >= 0.85 and predicted_category == pattern_category
    
    if is_filtered_category(predicted_category) and final_confidence < min_confidence and not pattern_exempt:
        # Try to find better dataset category
        if is_dataset_category(semantic_category) and semantic_confidence > keyword_confidence:
            return semantic_category, semantic_score + (keyword_score * 0.3) + ner_score
        elif is_dataset_category(keyword_category) and keyword_confidence > 0.0:
            return keyword_category, keyword_score + (semantic_score * 0.3) + ner_score
        elif not is_filtered_category(semantic_category) and semantic_confidence > keyword_confidence:
            return semantic_category, semantic_score + (keyword_score * 0.3) + ner_score
        elif not is_filtered_category(keyword_category) and keyword_confidence > 0.0:
            return keyword_category, keyword_score + (semantic_score * 0.3) + ner_score
        elif not is_filtered_category(keyword_category) and keyword_confidence > 0.20:
            return keyword_category, keyword_score + (semantic_score * 0.3) + ner_score
        elif not is_filtered_category(semantic_category) and semantic_confidence > 0.20:
            return semantic_category, semantic_score + (keyword_score * 0.3) + ner_score
        else:
            # Default to "Other" with low confidence
            return 'Other', min(0.30, final_confidence)
    
    return predicted_category, final_confidence

