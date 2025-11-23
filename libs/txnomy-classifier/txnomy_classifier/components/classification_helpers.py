"""
Helper functions for classification logic.
Extracts complex conditionals and reduces duplication.
"""
from typing import Dict, List, Any, Optional
from .category_constants import FILTERED_CATEGORIES, DATASET_CATEGORIES, is_filtered_category, is_dataset_category


def filter_keyword_result(
    keyword_result: Dict[str, Any],
    min_confidence: float = 0.80
) -> Dict[str, Any]:
    """
    Filter keyword result to prefer dataset categories.
    
    Args:
        keyword_result: Keyword classification result
        min_confidence: Minimum confidence to keep filtered categories
    
    Returns:
        Filtered keyword result
    """
    keyword_category = keyword_result.get('category', 'Other')
    keyword_confidence = keyword_result.get('confidence', 0)
    
    if is_filtered_category(keyword_category) and keyword_confidence < min_confidence:
        keyword_scores = keyword_result.get('scores', {})
        dataset_scores = {cat: score for cat, score in keyword_scores.items() if is_dataset_category(cat)}
        
        if dataset_scores:
            keyword_category = max(dataset_scores.items(), key=lambda x: x[1])[0]
            keyword_confidence = dataset_scores[keyword_category] * 0.9
            keyword_result['category'] = keyword_category
            keyword_result['confidence'] = keyword_confidence
        else:
            keyword_category = 'Other'
            keyword_result['category'] = 'Other'
            keyword_confidence = max(0.05, keyword_confidence * 0.3)
            keyword_result['confidence'] = keyword_confidence
    
    return keyword_result


def filter_semantic_result(
    semantic_result: Dict[str, Any],
    semantic_output: Any,
    min_confidence: float = 0.85
) -> Dict[str, Any]:
    """
    Filter semantic result to prefer dataset categories.
    
    Args:
        semantic_result: Semantic classification result
        semantic_output: SemanticOutput object
        min_confidence: Minimum confidence to keep filtered categories
    
    Returns:
        Filtered semantic result
    """
    predicted_category = semantic_output.cat_prior
    confidence = semantic_output.conf_sem
    
    if is_filtered_category(predicted_category) and confidence < min_confidence:
        fused_scores = semantic_output.debug.get('fused_scores', {})
        dataset_scores = {cat: score for cat, score in fused_scores.items() if is_dataset_category(cat)}
        
        # Also check alt candidates
        for alt in semantic_output.alt_candidates:
            if is_dataset_category(alt.category):
                dataset_scores[alt.category] = max(dataset_scores.get(alt.category, 0.0), alt.score)
        
        if dataset_scores:
            best_dataset_cat = max(dataset_scores.items(), key=lambda x: x[1])[0]
            best_dataset_score = dataset_scores[best_dataset_cat]
            semantic_result['predicted_category'] = best_dataset_cat
            semantic_result['confidence'] = min(0.70, best_dataset_score * 1.2)
        else:
            semantic_result['predicted_category'] = 'Other'
            semantic_result['confidence'] = min(0.30, confidence * 0.5)
    
    return semantic_result


def extract_strong_keyword_matches(keyword_result: Dict[str, Any]) -> List[str]:
    """
    Extract strong keyword matches (excluding UPI/amount patterns).
    
    Args:
        keyword_result: Keyword classification result
    
    Returns:
        List of strong keyword matches
    """
    matched_for_cat = keyword_result.get('matched_keywords', {}).get(keyword_result.get('category'), [])
    
    # Filter out weak patterns (UPI patterns, amount patterns, etc.)
    weak_patterns = (
        'upi_pattern_',
        'txn_example_upi_',
        'txn_example_amount_',
        'txn_example_multi_match_'
    )
    
    strong_matches = [
        m for m in matched_for_cat
        if not any(m.startswith(pattern) for pattern in weak_patterns)
    ]
    
    return strong_matches


def should_short_circuit_keyword(
    keyword_result: Dict[str, Any],
    semantic_result: Dict[str, Any],
    min_keyword_confidence: float = 0.85,
    max_semantic_confidence: float = 0.40
) -> bool:
    """
    Determine if keyword result should short-circuit (return early).
    
    Args:
        keyword_result: Keyword classification result
        semantic_result: Semantic classification result
        min_keyword_confidence: Minimum keyword confidence to short-circuit
        max_semantic_confidence: Maximum semantic confidence to allow short-circuit
    
    Returns:
        True if should short-circuit
    """
    keyword_confidence = keyword_result.get('confidence', 0)
    semantic_confidence = semantic_result.get('confidence', 0)
    strong_matches = extract_strong_keyword_matches(keyword_result)
    
    return (
        keyword_confidence >= min_keyword_confidence and
        semantic_confidence < max_semantic_confidence and
        len(strong_matches) > 0
    )


def should_prefer_keyword_over_filtered(
    keyword_result: Dict[str, Any],
    semantic_result: Dict[str, Any],
    min_keyword_confidence: float = 0.60
) -> bool:
    """
    Determine if keyword should be preferred over filtered semantic category.
    
    Args:
        keyword_result: Keyword classification result
        semantic_result: Semantic classification result
        min_keyword_confidence: Minimum keyword confidence
    
    Returns:
        True if should prefer keyword
    """
    keyword_category = keyword_result.get('category', 'Other')
    keyword_confidence = keyword_result.get('confidence', 0)
    semantic_predicted = semantic_result.get('predicted_category', 'Other')
    strong_matches = extract_strong_keyword_matches(keyword_result)
    
    return (
        keyword_confidence >= min_keyword_confidence and
        is_dataset_category(keyword_category) and
        is_filtered_category(semantic_predicted) and
        len(strong_matches) > 0
    )


def format_keyword_result(
    keyword_result: Dict[str, Any],
    reason_type: str = "Cold-start classification"
) -> Dict[str, Any]:
    """
    Format keyword result with source, decision, and reasons.
    
    Args:
        keyword_result: Keyword classification result
        reason_type: Type of reason for classification
    
    Returns:
        Formatted keyword result
    """
    keyword_confidence = keyword_result.get('confidence', 0)
    strong_matches = extract_strong_keyword_matches(keyword_result)
    
    keyword_result['source'] = 'keyword_classifier'
    keyword_result['decision'] = 'AUTO' if keyword_confidence >= 0.90 else 'SUGGEST'
    keyword_result['reasons'] = [
        f"Keyword match: {', '.join(strong_matches[:3])}",
        f"Confidence: {keyword_confidence:.0%}",
        reason_type
    ]
    
    return keyword_result


def convert_ner_result_to_dict(ner_result_obj: Any) -> Dict[str, Any]:
    """
    Convert NER result object to dictionary format.
    
    Args:
        ner_result_obj: NERResult object
    
    Returns:
        Dictionary representation
    """
    merchant_name = ner_result_obj.merchant_candidate.name if ner_result_obj.merchant_candidate else ''
    
    return {
        'merchant': merchant_name,
        'confidence': ner_result_obj.merchant_candidate.confidence if ner_result_obj.merchant_candidate else 0.0,
        'spans': [
            {
                'type': s.type.value,
                'text': s.text,
                'start': s.start,
                'end': s.end,
                'conf': s.conf
            }
            for s in ner_result_obj.spans
        ],
        'tokens': ner_result_obj.tokens,
        'conf_ner': ner_result_obj.conf_ner,
        'hint_prior': ner_result_obj.hint_prior.category if ner_result_obj.hint_prior else None,
    }


def convert_semantic_output_to_result(semantic_output: Any) -> Dict[str, Any]:
    """
    Convert semantic output to result dictionary format.
    
    Args:
        semantic_output: SemanticOutput object
    
    Returns:
        Dictionary representation
    """
    fused_scores = semantic_output.debug.get('fused_scores', {})
    category_scores = fused_scores if fused_scores else {semantic_output.cat_prior: semantic_output.conf_sem}
    
    return {
        'predicted_category': semantic_output.cat_prior,
        'confidence': semantic_output.conf_sem,
        'category_scores': category_scores,
        'evidence': [
            {
                'source': item.space.lower().replace('v_', ''),
                'type': 'similar' if item.space == 'V_DESC' else 'match',
                'detail': item.meta.get('merchant_name') or item.meta.get('description', '')[:60] or item.meta.get('category_name', ''),
                'category': item.meta.get('consensus_category') or item.meta.get('category', '') or item.meta.get('category_name', semantic_output.cat_prior),
                'similarity': item.score,
                'weighted_score': item.score,
            }
            for item in semantic_output.support_items
        ],
        'sources': {
            'merchant': sum(1 for item in semantic_output.support_items if item.space == 'V_MER'),
            'description': sum(1 for item in semantic_output.support_items if item.space == 'V_DESC'),
            'taxonomy': sum(1 for item in semantic_output.support_items if item.space == 'V_TAX'),
        },
        'total_evidence': len(semantic_output.support_items),
        'alt_candidates': [{'category': alt.category, 'score': alt.score} 
                          for alt in semantic_output.alt_candidates],
        'debug': semantic_output.debug
    }

