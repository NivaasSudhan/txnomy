"""
Ensemble Router for multi-signal fusion.
Combines NER, Semantic, and other signals into final classification decision.
"""
from typing import Dict, List, Any, Tuple
from enum import Enum
from .category_constants import FILTERED_CATEGORIES
from .ensemble_helpers import calculate_signal_weights, apply_category_filtering, _handle_weak_signals


class DecisionType(str, Enum):
    """Classification decision types per PRD."""
    AUTO = "AUTO"  # High confidence, auto-categorize
    SUGGEST = "SUGGEST"  # Medium confidence, suggest to user
    ASK = "ASK"  # Low confidence, ask user


class EnsembleRouter:
    """
    Ensemble router that fuses multiple signals into final classification.
    
    Signal weights (per PRD):
    - Semantic: 0.40 (vector similarity)
    - NER: 0.30 (entity extraction quality)
    - History: 0.25 (user history - future feature)
    - Crowd: 0.05 (community consensus)
    
    Decision thresholds (per PRD):
    - ≥0.85: AUTO (return immediately)
    - 0.60-0.85: SUGGEST (return with review flag)
    - <0.60: ASK (require human review)
    """
    
    # Signal weights (tuned for balanced performance)
    # Pattern rules short-circuit before ensemble (confidence >= 0.95), so not included here
    WEIGHT_KEYWORD = 0.35  # Keyword signal (primary cold-start signal, increased for better keyword matching)
    WEIGHT_SEMANTIC = 0.40  # Semantic / taxonomy signal (strong signal when available)
    WEIGHT_NER = 0.15  # Merchant/NER quality (increased for better merchant extraction)
    WEIGHT_HISTORY = 0.00  # Not implemented yet
    WEIGHT_CROWD = 0.30  # Crowd consensus (when available, should strongly influence result - increased)
    
    # Decision thresholds
    THRESHOLD_AUTO = 0.85
    THRESHOLD_SUGGEST = 0.60
    
    def __init__(self, use_bayesian_fusion: bool = False):
        """
        Initialize Ensemble Router.
        
        Args:
            use_bayesian_fusion: Use Bayesian fusion instead of weighted sum (experimental)
        """
        self.use_bayesian_fusion = use_bayesian_fusion
        if self.use_bayesian_fusion:
            try:
                from .bayesian_fusion import BayesianFusion
                self.bayesian_fuser = BayesianFusion()
            except ImportError:
                # Fallback to standard fusion
                self.use_bayesian_fusion = False
                self.bayesian_fuser = None
        else:
            self.bayesian_fuser = None
    
    def fuse_signals(
        self,
        semantic_result: Dict[str, Any],
        ner_result: Dict[str, Any],
        crowd_result: Dict[str, Any] = None,
        history_result: Dict[str, Any] = None,
        enrichment = None,
        keyword_result: Dict[str, Any] = None,
        pattern_result: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Fuse multiple classification signals into final decision.
        
        Args:
            semantic_result: Result from SemanticRAGLayer
            ner_result: Result from NER extraction
            crowd_result: Optional crowd consensus data
            history_result: Optional user history data (future)
        
        Returns:
            Dict with:
                - category: Final predicted category
                - confidence: Final confidence score (0-1)
                - decision: AUTO/SUGGEST/ASK
                - reasons: List of explanation strings
                - signal_breakdown: Contribution from each signal
                - evidence: Combined evidence from all signals
        """
        # Extract signals
        semantic_category = semantic_result.get('predicted_category', 'Other')
        semantic_confidence = semantic_result.get('confidence', 0.0)
        
        ner_confidence = ner_result.get('confidence', 0.0)
        ner_merchant = ner_result.get('merchant', '')
        
        # Pattern rule signal (high-precision rules, checked first)
        pattern_score = 0.0
        pattern_category = 'Other'
        pattern_confidence = 0.0
        if pattern_result:
            pattern_category = pattern_result.get('category', 'Other')
            pattern_confidence = pattern_result.get('confidence', 0.0)
            # Pattern rules are high-precision - give them strong weight
            pattern_score = pattern_confidence * 0.25  # Strong weight for pattern rules
        
        # Keyword signal (primary cold-start signal)
        keyword_score = 0.0
        keyword_category = 'Other'
        keyword_confidence = 0.0
        if keyword_result:
            keyword_category = keyword_result.get('category', 'Other')
            keyword_confidence = keyword_result.get('confidence', 0.0)
            keyword_score = keyword_confidence * self.WEIGHT_KEYWORD
        
        # Calculate weighted confidence for semantic signal
        semantic_score = semantic_confidence * self.WEIGHT_SEMANTIC
        
        # Calculate NER contribution (minimal weight for cold start)
        ner_score = ner_confidence * self.WEIGHT_NER
        
        # Crowd consensus contribution (if available, but likely None in cold start)
        crowd_score = 0.0
        if crowd_result:
            crowd_confidence = crowd_result.get('confidence', 0.0)
            crowd_score = crowd_confidence * self.WEIGHT_CROWD
        
        # History contribution (not implemented yet)
        history_score = 0.0
        if history_result:
            history_confidence = history_result.get('confidence', 0.0)
            history_score = history_confidence * self.WEIGHT_HISTORY
        
        # Calculate signal weights using helper
        
        # Determine category based on signal strengths (simplified logic)
        if pattern_confidence >= 0.85:
            predicted_category = pattern_category
        elif keyword_confidence >= 0.70 and semantic_confidence < 0.50:
            predicted_category = keyword_category
        elif semantic_confidence >= 0.60 and keyword_confidence < 0.40:
            predicted_category = semantic_category
        elif keyword_confidence >= 0.50 and semantic_confidence >= 0.40:
            predicted_category = pattern_category if pattern_confidence >= 0.80 else (
                keyword_category if keyword_confidence >= semantic_confidence * 0.9 else semantic_category
            )
        elif keyword_confidence < 0.30 and semantic_confidence < 0.40:
            # Use helper for weak signals
            _, predicted_category = _handle_weak_signals(
                keyword_category, keyword_confidence, keyword_score,
                semantic_category, semantic_confidence, semantic_score,
                ner_score
            )
        else:
            predicted_category = (
                pattern_category if pattern_confidence >= 0.70 else
                keyword_category if keyword_confidence >= semantic_confidence else
                semantic_category
            )
        
        # Calculate base confidence
        base_confidence, _ = calculate_signal_weights(
            pattern_confidence=pattern_confidence,
            keyword_confidence=keyword_confidence,
            semantic_confidence=semantic_confidence,
            pattern_score=pattern_score,
            keyword_score=keyword_score,
            semantic_score=semantic_score,
            ner_score=ner_score,
            crowd_score=crowd_score,
            history_score=history_score,
            pattern_category=pattern_category,
            keyword_category=keyword_category,
            semantic_category=semantic_category
        )
        
        # Normalize confidence
        final_confidence = min(max(base_confidence, 0.0), 1.0)
        
        # Apply category filtering
        predicted_category, final_confidence = apply_category_filtering(
            predicted_category=predicted_category,
            final_confidence=final_confidence,
            pattern_confidence=pattern_confidence,
            pattern_category=pattern_category,
            semantic_category=semantic_category,
            semantic_confidence=semantic_confidence,
            semantic_score=semantic_score,
            keyword_category=keyword_category,
            keyword_confidence=keyword_confidence,
            keyword_score=keyword_score,
            ner_score=ner_score
        )
        
        # Also filter semantic/keyword categories if they're filtered with low confidence
        if semantic_category in FILTERED_CATEGORIES and semantic_confidence < 0.60:
            semantic_category = 'Other'
        if keyword_category in FILTERED_CATEGORIES and keyword_confidence < 0.60:
            keyword_category = 'Other'
        
        # Determine decision type
        decision = self._get_decision_type(final_confidence)
        
        # Generate reasons
        reasons = self._generate_reasons(
            semantic_result=semantic_result,
            ner_result=ner_result,
            crowd_result=crowd_result,
            keyword_result=keyword_result,
            final_confidence=final_confidence,
            decision=decision
        )
        
        # Signal breakdown for debugging/explainability
        signal_breakdown = {
            'keyword': {
                'weight': self.WEIGHT_KEYWORD,
                'confidence': keyword_confidence,
                'contribution': keyword_score,
                'category': keyword_category,
            },
            'semantic': {
                'weight': self.WEIGHT_SEMANTIC,
                'confidence': semantic_confidence,
                'contribution': semantic_score,
            },
            'ner': {
                'weight': self.WEIGHT_NER,
                'confidence': ner_confidence,
                'contribution': ner_score,
            },
            'crowd': {
                'weight': self.WEIGHT_CROWD,
                'confidence': crowd_result.get('confidence', 0.0) if crowd_result else 0.0,
                'contribution': crowd_score,
            },
            'history': {
                'weight': self.WEIGHT_HISTORY,
                'confidence': 0.0,  # Not implemented
                'contribution': history_score,
            },
        }
        
        # Combine evidence from all sources
        evidence = []
        
        # Add keyword evidence
        if keyword_result and keyword_result.get('matched_keywords'):
            matched = keyword_result['matched_keywords'].get(keyword_category, [])
            if matched:
                evidence.append({
                    'source': 'keyword',
                    'type': 'keyword_match',
                    'detail': f"Matched keywords: {', '.join(matched[:3])}",
                    'confidence': keyword_confidence,
                    'matched_keywords': matched[:5],
                })
        
        # Add semantic evidence
        if semantic_result.get('evidence'):
            evidence.extend(semantic_result['evidence'][:5])  # Top 5
        
        # Add NER evidence
        if ner_merchant:
            evidence.append({
                'source': 'ner',
                'type': 'merchant_extraction',
                'detail': f"Extracted merchant: {ner_merchant}",
                'confidence': ner_confidence,
            })
        
        # Add crowd evidence
        if crowd_result:
            evidence.append({
                'source': 'crowd',
                'type': 'community_consensus',
                'detail': f"Community consensus: {crowd_result.get('category', 'N/A')}",
                'confidence': crowd_result.get('confidence', 0.0),
                'vote_count': crowd_result.get('vote_count', 0),
            })
        
        return {
            'category': predicted_category,  # Use category from highest signal
            'confidence': float(final_confidence),
            'decision': decision.value,
            'reasons': reasons,
            'signal_breakdown': signal_breakdown,
            'evidence': evidence,
            'sub_category': None,  # TODO: Add sub-category support
        }
    
    def _get_decision_type(self, confidence: float) -> DecisionType:
        """
        Determine decision type based on confidence threshold.
        
        Args:
            confidence: Final confidence score (0-1)
        
        Returns:
            DecisionType enum
        """
        if confidence >= self.THRESHOLD_AUTO:
            return DecisionType.AUTO
        elif confidence >= self.THRESHOLD_SUGGEST:
            return DecisionType.SUGGEST
        else:
            return DecisionType.ASK
    
    def _generate_reasons(
        self,
        semantic_result: Dict[str, Any],
        ner_result: Dict[str, Any],
        crowd_result: Dict[str, Any],
        keyword_result: Dict[str, Any] = None,
        final_confidence: float = 0.0,
        decision: DecisionType = None
    ) -> List[str]:
        """
        Generate human-readable explanation reasons.
        
        Args:
            semantic_result: Semantic RAG result
            ner_result: NER extraction result
            crowd_result: Crowd consensus result
            final_confidence: Final confidence score
            decision: Decision type
        
        Returns:
            List of reason strings
        """
        reasons = []
        
        # Add keyword evidence (primary cold-start signal)
        if keyword_result:
            keyword_confidence = keyword_result.get('confidence', 0.0)
            matched_keywords = keyword_result.get('matched_keywords', {})
            keyword_category = keyword_result.get('category', '')
            if matched_keywords.get(keyword_category):
                keywords_list = matched_keywords[keyword_category][:3]
                reasons.append(
                    f"Keyword match: {', '.join(keywords_list)} → {keyword_category} "
                    f"({keyword_confidence:.0%} confidence)"
                )
        
        # Add top semantic evidence
        semantic_evidence = semantic_result.get('evidence', [])
        if semantic_evidence:
            top_evidence = semantic_evidence[0]
            if top_evidence['source'] == 'merchant':
                reasons.append(
                    f"Matched known merchant: {top_evidence['detail']} "
                    f"({top_evidence['similarity']:.0%} similar)"
                )
            elif top_evidence['source'] == 'description':
                reasons.append(
                    f"Similar transaction pattern found "
                    f"({top_evidence['similarity']:.0%} match)"
                )
            elif top_evidence['source'] == 'taxonomy':
                reasons.append(
                    f"Category semantic match "
                    f"({top_evidence['similarity']:.0%})"
                )
        
        # Add NER information
        ner_merchant = ner_result.get('merchant', '')
        if ner_merchant:
            reasons.append(f"Extracted merchant name: {ner_merchant}")
        
        # Add crowd consensus
        if crowd_result:
            vote_count = crowd_result.get('vote_count', 0)
            if vote_count > 0:
                reasons.append(
                    f"Community consensus: {crowd_result['category']} "
                    f"({vote_count} confirmations)"
                )
        
        # Add confidence summary
        if decision == DecisionType.AUTO:
            reasons.append(
                f"✓ High confidence ({final_confidence:.0%}) - "
                f"auto-categorized"
            )
        elif decision == DecisionType.SUGGEST:
            reasons.append(
                f"⚠️ Moderate confidence ({final_confidence:.0%}) - "
                f"review recommended"
            )
        else:  # ASK
            reasons.append(
                f"❓ Low confidence ({final_confidence:.0%}) - "
                f"manual review required"
            )
        
        # Add source breakdown
        sources = semantic_result.get('sources', {})
        total_evidence = semantic_result.get('total_evidence', 0)
        if total_evidence > 0:
            reasons.append(
                f"Based on {total_evidence} evidence items "
                f"(merchants: {sources.get('merchant', 0)}, "
                f"descriptions: {sources.get('description', 0)}, "
                f"taxonomy: {sources.get('taxonomy', 0)})"
            )
        
        return reasons

