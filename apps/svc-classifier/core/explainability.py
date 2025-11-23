"""
TXNomy Explainability Module
Generates human-readable explanations for classification decisions.
Phase 8: Enhanced explainability with actual feature attributions.
"""
from typing import Dict, List, Any, Optional


def explain_classification(
    transaction_string: str,
    category: str,
    confidence: float,
    context: Dict[str, Any] = None
) -> List[str]:
    """
    Generate explainability reasons for a classification.
    
    Phase 8: Enhanced explainability based on actual signals:
    - Merchant match (if available)
    - Semantic similarity (taxonomy/description matches)
    - NER confidence (if available)
    - Pattern rule match (if available)
    - Community consensus (if available)
    
    Args:
        transaction_string: Original transaction string
        category: Predicted category
        confidence: Confidence score (0-1)
        context: Additional context with classification signals:
            - support_items: List of SupportItem objects
            - alt_candidates: List of alternative categories
            - debug: Debug info with category_scores, fusion_weights, etc.
            - pattern_match: Pattern rule match info (if available)
            - ner_result: NER extraction result (if available)
    
    Returns:
        List of human-readable reason strings
    """
    reasons = []
    
    if context is None:
        context = {}
    
    # Extract signals from context
    support_items = context.get('support_items', [])
    alt_candidates = context.get('alt_candidates', [])
    debug_info = context.get('debug', {})
    pattern_match = context.get('pattern_match')
    ner_result = context.get('ner_result')
    
    # 1. Merchant match (highest priority signal)
    merchant_matches = [item for item in support_items if hasattr(item, 'space') and item.space == 'V_MER']
    if merchant_matches:
        best_merchant = merchant_matches[0]
        merchant_name = best_merchant.meta.get('merchant_name', 'unknown') if hasattr(best_merchant, 'meta') else 'unknown'
        similarity = best_merchant.score if hasattr(best_merchant, 'score') else 0.0
        vote_count = best_merchant.meta.get('vote_count', 0) if hasattr(best_merchant, 'meta') else 0
        
        if vote_count > 0:
            reasons.append(f"Matched known merchant '{merchant_name}' (confirmed by {vote_count} users, similarity: {similarity:.2f})")
        else:
            reasons.append(f"Matched merchant '{merchant_name}' (similarity: {similarity:.2f})")
    
    # 2. Taxonomy match (semantic similarity to category)
    taxonomy_matches = [item for item in support_items if hasattr(item, 'space') and item.space == 'V_TAX']
    if taxonomy_matches:
        best_taxonomy = taxonomy_matches[0]
        similarity = best_taxonomy.score if hasattr(best_taxonomy, 'score') else 0.0
        if similarity > 0.60:
            reasons.append(f"Strong semantic match to '{category}' category (similarity: {similarity:.2f})")
        elif similarity > 0.40:
            reasons.append(f"Moderate semantic match to '{category}' category (similarity: {similarity:.2f})")
        else:
            reasons.append(f"Weak semantic match to '{category}' category (similarity: {similarity:.2f})")
    
    # 3. Description match (similar transaction patterns)
    desc_matches = [item for item in support_items if hasattr(item, 'space') and item.space == 'V_DESC']
    if desc_matches:
        best_desc = desc_matches[0]
        similarity = best_desc.score if hasattr(best_desc, 'score') else 0.0
        snippet = best_desc.meta.get('description', '')[:50] if hasattr(best_desc, 'meta') else ''
        if snippet:
            reasons.append(f"Similar transaction pattern found (similarity: {similarity:.2f})")
    
    # 4. Pattern rule match (if available)
    if pattern_match:
        rule_name = pattern_match.get('rule_name', 'pattern')
        rule_confidence = pattern_match.get('confidence', 0.0)
        if rule_confidence > 0.90:
            reasons.append(f"Matched high-confidence pattern rule: {rule_name} (confidence: {rule_confidence:.2f})")
        else:
            reasons.append(f"Matched pattern rule: {rule_name} (confidence: {rule_confidence:.2f})")
    
    # 5. NER confidence (if available)
    if ner_result:
        ner_confidence = ner_result.get('confidence', 0.0)
        extracted_merchant = ner_result.get('merchant_name', '')
        if extracted_merchant and ner_confidence > 0.70:
            reasons.append(f"Extracted merchant '{extracted_merchant}' via NER (confidence: {ner_confidence:.2f})")
    
    # 6. Community consensus (if available)
    consensus_category = debug_info.get('consensus_category')
    if consensus_category and consensus_category == category:
        vote_count = debug_info.get('vote_count', 0)
        if vote_count > 0:
            reasons.append(f"Community consensus: {vote_count} users confirmed this category")
    
    # 7. Confidence level interpretation
    if confidence >= 0.95:
        reasons.append(f"Very high confidence ({confidence:.0%}) - strong match, auto-accept recommended")
    elif confidence >= 0.85:
        reasons.append(f"High confidence ({confidence:.0%}) - reliable prediction")
    elif confidence >= 0.70:
        reasons.append(f"Moderate confidence ({confidence:.0%}) - review recommended")
    else:
        reasons.append(f"Low confidence ({confidence:.0%}) - manual review required")
    
    # 8. Alternative categories (if confidence is low)
    if confidence < 0.70 and alt_candidates:
        alt_cat = alt_candidates[0]
        alt_score = alt_cat.score if hasattr(alt_cat, 'score') else 0.0
        alt_name = alt_cat.category if hasattr(alt_cat, 'category') else 'unknown'
        if alt_score > 0.20:
            reasons.append(f"Alternative category '{alt_name}' also considered (score: {alt_score:.2f})")
    
    # 9. Cold-start indicator (if applicable)
    if debug_info.get('cold_start', False):
        reasons.append("Cold-start classification (no prior merchant/description matches - using taxonomy similarity)")
    
    # Fallback if no specific signals
    if len(reasons) <= 1:  # Only confidence message
        reasons.insert(0, f"Classified as '{category}' based on transaction pattern analysis")
    
    return reasons


def generate_confidence_interpretation(confidence: float) -> Dict[str, Any]:
    """
    Generate interpretation and recommendations based on confidence score.
    
    Args:
        confidence: Confidence score (0-1)
    
    Returns:
        Dict with interpretation and recommendations
    """
    if confidence >= 0.95:
        level = "very_high"
        interpretation = "Very confident prediction - can be auto-accepted"
        recommendation = "No manual review needed"
    elif confidence >= 0.85:
        level = "high"
        interpretation = "Confident prediction - reliable"
        recommendation = "Minimal review needed"
    elif confidence >= 0.70:
        level = "medium"
        interpretation = "Moderate confidence - some uncertainty"
        recommendation = "Review recommended"
    else:
        level = "low"
        interpretation = "Low confidence - uncertain prediction"
        recommendation = "Manual review required"
    
    return {
        'level': level,
        'interpretation': interpretation,
        'recommendation': recommendation,
        'confidence': confidence,
    }

