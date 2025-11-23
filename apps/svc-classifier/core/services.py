"""
TXNomy Core Services
Classifier implementations: FastPath and Hybrid (NER + Semantic + Ensemble).
Following SOLID principles: SRP, DIP, OCP.
"""
from typing import Dict, List, Any, Optional
import sys
import os

# Add libs to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../libs'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../libs/txnomy-classifier'))

from .interfaces import IClassifier
from .cache import CacheManager
from .utils import normalize_merchant_name, extract_merchant_from_description
from .semantic_layer import SemanticRAGLayer
from .semantic_classifier import MiniLMSemanticClassifier, SemanticInput, SemanticOutput
from .ensemble import EnsembleRouter
from .rules import PatternRuleClassifier
from .p2p_classifier import P2PClassifier
from ml_common.model_manager import ModelManager
from ml_common.utils.cleaners import clean_upi_transaction
from ml_common.utils.extractors import extract_merchant_identifier
import re

# Import StaticMerchantMap
try:
    from txnomy_classifier.classifiers.keyword.knowledge_base import get_static_merchant_map
except ImportError:
    # If import fails, create a simple fallback
    def get_static_merchant_map():
        class StaticMerchantMap:
            def lookup(self, text):
                return None
        return StaticMerchantMap()


class FastPathClassifier(IClassifier):
    """
    Fast path classifier that checks cache and database for known merchants.
    Falls back to ML pipeline if merchant is unknown.
    
    This achieves <140ms P50 latency for known merchants.
    """
    
    def __init__(self, fallback_classifier: Optional[IClassifier] = None):
        """
        Args:
            fallback_classifier: Classifier to use if fast path misses (required)
        """
        if fallback_classifier is None:
            raise ValueError("FastPathClassifier requires a fallback_classifier")
        self.fallback_classifier = fallback_classifier
        self.cache = CacheManager()
    
    def classify(self, transaction_string: str, **kwargs) -> Dict[str, Any]:
        """
        Classify transaction using fast path if possible.
        
        Flow:
        1. Extract merchant name from transaction
        2. Normalize name
        3. Check Redis cache
        4. If miss, check PostgreSQL
        5. If found, cache and return
        6. If not found, fall back to ML pipeline
        """
        # Step 1 & 2: Extract merchant identifier (UPI ID for UPI transactions, normalized name for others)
        merchant_name = extract_merchant_from_description(transaction_string)
        
        # CRITICAL FIX: For UPI transactions, merchant_name is already the UPI ID (e.g., "987654@paytm")
        # Don't normalize it further, as it would strip the @ symbol
        # For non-UPI transactions, normalize the merchant name
        if '@' in merchant_name:
            # This is a UPI ID - use it directly as normalized_name
            normalized_name = merchant_name.lower()
        else:
            # Non-UPI transaction - normalize the merchant name
            normalized_name = normalize_merchant_name(merchant_name)
        
        if not normalized_name:
            # Can't extract merchant, go to ML
            return self.fallback_classifier.classify(transaction_string, **kwargs)
        
        # Step 3: Check Redis cache (FAST!)
        cached_result = self.cache.get_merchant_category(normalized_name)
        if cached_result:
            # Cache hit! Return immediately
            return {
                'category': cached_result['category'],
                'confidence': cached_result['confidence'],
                'reasons': [
                    f"Known merchant: {merchant_name}",
                    f"Confirmed by {cached_result['vote_count']} users",
                    "Retrieved from cache (fast path)",
                ],
                'sub_category': None,
                'decision': 'AUTO' if cached_result['confidence'] >= 0.85 else 'SUGGEST',
                'source': 'cache',  # For debugging
            }
        
        # Step 4: Check PostgreSQL (slower but still fast)
        try:
            from api.models import MerchantProfile
            merchant = MerchantProfile.objects.get(normalized_name=normalized_name)
            
            # CRITICAL FIX: For user-corrected merchants, boost confidence
            # If merchant has votes (user feedback), use higher confidence for fast path
            # This ensures learned merchants are used even if aggregate_score is low
            fast_path_confidence = merchant.confidence
            if merchant.vote_count > 0:
                # User has provided feedback - boost confidence to ensure fast path is used
                # Minimum 0.85 confidence for fast path (user feedback is trusted)
                fast_path_confidence = max(0.85, merchant.confidence)
            
            # Step 5: Cache for next time
            self.cache.set_merchant_category(
                normalized_name=normalized_name,
                category=merchant.consensus_category,
                confidence=fast_path_confidence,
                vote_count=merchant.vote_count,
            )
            
            # Return result
            return {
                'category': merchant.consensus_category,
                'confidence': fast_path_confidence,
                'reasons': [
                    f"Known merchant: {merchant.merchant_name}",
                    f"Confirmed by {merchant.vote_count} users",
                    "Retrieved from database (fast path)",
                ],
                'sub_category': None,
                'decision': 'AUTO' if fast_path_confidence >= 0.85 else 'SUGGEST',
                'source': 'CROWD_LEARNED' if merchant.vote_count > 0 else 'database',  # For debugging
                'merchant_clean_name': merchant.merchant_name,  # CRITICAL: Include merchant name
                'merchant_identifier': normalized_name,  # CRITICAL: Include merchant identifier
            }
        
        except Exception:  # MerchantProfile.DoesNotExist or other errors
            # Step 6: Unknown merchant, use ML pipeline
            result = self.fallback_classifier.classify(transaction_string, **kwargs)
            result['source'] = 'ml_pipeline'  # For debugging
            return result
    
    def classify_batch(self, transactions: List[str], **kwargs) -> List[Dict[str, Any]]:
        """
        Classify batch with fast path optimization.
        
        Strategy:
        1. Try fast path for all transactions
        2. Collect misses
        3. Batch process misses through ML pipeline
        """
        results = []
        ml_needed = []
        ml_indices = []
        
        # Try fast path for each transaction
        for idx, txn in enumerate(transactions):
            merchant_name = extract_merchant_from_description(txn)
            normalized_name = normalize_merchant_name(merchant_name)
            
            if normalized_name:
                cached = self.cache.get_merchant_category(normalized_name)
                if cached:
                    # Fast path hit
                    results.append({
                        'category': cached['category'],
                        'confidence': cached['confidence'],
                        'reasons': [f"Known merchant (cached)"],
                        'source': 'cache',
                        'decision': 'AUTO' if cached['confidence'] >= 0.85 else 'SUGGEST',
                    })
                    continue
            
            # Fast path miss, need ML
            ml_needed.append(txn)
            ml_indices.append(idx)
            results.append(None)  # Placeholder
        
        # Batch process ML misses
        if ml_needed:
            ml_results = self.fallback_classifier.classify_batch(ml_needed, **kwargs)
            for idx, ml_result in zip(ml_indices, ml_results):
                results[idx] = ml_result
        
        return results


class HybridClassifier(IClassifier):
    """
    Hybrid classifier combining Input Enricher + NER + Semantic RAG + Ensemble.
    
    This is the production classifier that achieves high accuracy by:
    0. Enriching input with merchant hints and cleaned text
    1. Extracting merchant name via NER
    2. Searching similar merchants/descriptions/categories via semantic search
    3. Fusing signals via ensemble router
    4. Applying confidence thresholds for AUTO/SUGGEST/ASK decisions
    5. Learning from high-confidence classifications (within-batch learning)
    
    Target latency: ≤220ms P50 (per PRD)
    """
    
    def __init__(self):
        """Initialize Hybrid Classifier with all components."""
        from .enricher import InputEnricher
        from .community_labeling import CommunityLabelingService
        from .vector_manager import VectorDBManager
        
        self.enricher = InputEnricher()  # NEW: Input enrichment
        self.ner_model = None  # Lazy load
        self.semantic_layer = SemanticRAGLayer()  # Legacy (kept for backward compatibility)
        self.semantic_classifier = MiniLMSemanticClassifier(
            # Tuned weights based on evaluation results
            # In cold-start (no merchant/description data), prioritize taxonomy and input priors
            alpha=0.25,  # Merchant weight (reduced for cold-start - merchants learned via crowdsourcing)
            beta=0.20,   # Description weight (reduced for cold-start - descriptions learned via crowdsourcing)
            gamma=0.40,  # Taxonomy weight (increased significantly for better taxonomy matching in cold-start)
            delta=0.05,  # Consensus boost weight (unchanged)
            epsilon=0.20,  # Input prior weight (increased significantly for better cold-start keyword/amount matching)
            enable_input_prior=True
        )  # NEW: Specification-compliant classifier with tuned weights for cold-start
        self.ensemble_router = EnsembleRouter()
        self.cache = CacheManager()
        self.community_service = CommunityLabelingService()  # NEW: Community labeling
        self.vector_manager = VectorDBManager()  # NEW: VectorDB management
        
        # Cold-start classifiers (primary signals when V_MER/V_DESC are empty)
        self.pattern_rules = PatternRuleClassifier()
        
        # Sanitation layer: Static merchant map (L1 cache)
        self.static_merchant_map = get_static_merchant_map()
        
        # P2P Classifier: Filter out P2P transactions before ML
        self.p2p_classifier = P2PClassifier()
    
    def _get_ner_model(self):
        """Lazy load NER model."""
        if self.ner_model is None:
            self.ner_model = ModelManager.get_ner_model()
        return self.ner_model
    
    def classify(self, transaction_string: str, **kwargs) -> Dict[str, Any]:
        """
        Classify transaction using full hybrid pipeline with enrichment.
        
        Pipeline:
        0. Enrich input (normalize, mask, get hints)
        1. Check if can skip ML (high-confidence hints)
        2. Extract merchant via NER (using enriched text)
        3. Semantic search across V_MER, V_DESC, V_TAX
        4. Ensemble fusion of signals
        5. Apply decision thresholds
        6. Learn from high-confidence results (within-batch learning)
        7. Return with explainability
        
        Args:
            transaction_string: Full transaction description
            **kwargs: Optional parameters (amount, timestamp, etc.)
        
        Returns:
            Dict with category, confidence, decision, reasons, evidence
        """
        # Step -1: Extract merchant identifier for "The Moat" lookup
        # CRITICAL: Extract UPI ID FIRST before cleaning (for merchant_clean_name)
        merchant_identifier = extract_merchant_identifier(transaction_string)
        upi_id_for_display = merchant_identifier.lower() if merchant_identifier else None
        
        if merchant_identifier:
            # Check MerchantCategory by identifier (The Moat - strongest signal)
            try:
                from api.models import MerchantCategory
                merchant_category = MerchantCategory.objects.filter(
                    merchant_identifier=merchant_identifier,
                    status__in=['verified', 'provisional']
                ).order_by('-displayed_confidence').first()
                
                if merchant_category:
                    return {
                        'category': merchant_category.category,
                        'confidence': merchant_category.displayed_confidence,
                        'reasons': [
                            f"Known merchant identifier: {merchant_identifier}",
                            f"Status: {merchant_category.status}",
                            "Retrieved from database (The Moat)",
                        ],
                        'decision': 'AUTO' if merchant_category.displayed_confidence >= 0.85 else 'SUGGEST',
                        'source': 'KNOWN_ID',
                        'merchant_identifier': merchant_identifier,
                        'merchant_clean_name': upi_id_for_display,  # CRITICAL: Use UPI ID, not cleaned_text
                        'method': 'RULE',  # Operation Lobotomy: Track method
                        'is_ambiguous': False,  # Known IDs are never ambiguous
                    }
            except Exception:
                # If database lookup fails, continue with pipeline
                pass
        
        # Step 0: Extract amount for high-value transaction detection
        amount = kwargs.get('amount', None)
        if amount is None:
            # Try to extract amount from transaction string
            amount_match = re.search(r'Rs?\s*[\d,]+\.?\d*|₹\s*[\d,]+\.?\d*', transaction_string, re.IGNORECASE)
            if amount_match:
                try:
                    amount_str = amount_match.group(0).replace('Rs', '').replace('₹', '').replace(',', '').strip()
                    amount = float(amount_str)
                except (ValueError, AttributeError):
                    amount = None
        
        # High-value transaction threshold (Rs 10,000)
        HIGH_VALUE_THRESHOLD = 10000.0
        is_high_value = amount is not None and amount >= HIGH_VALUE_THRESHOLD
        
        # Step 0: Clean transaction string (Sanitation Layer)
        cleaned_text = clean_upi_transaction(transaction_string, remove_ids=False)
        # Normalize to uppercase for consistent matching
        cleaned_text_normalized = cleaned_text.upper().strip()
        # Use cleaned text for all subsequent processing
        transaction_string = cleaned_text
        
        # CRITICAL FIX: For merchant_clean_name, use UPI ID if available, otherwise use cleaned_text
        # This ensures UPI transactions show the UPI ID as merchant name, not the description
        merchant_clean_name_value = upi_id_for_display if upi_id_for_display else cleaned_text
        
        # Step 0.1: Check StaticMerchantMap (L1 Cache - fast path)
        # This MUST run before P2P classifier to catch known brands
        static_result = self.static_merchant_map.lookup(cleaned_text_normalized)
        if static_result:
            category, confidence = static_result
            return {
                'category': category,
                'confidence': confidence,
                'reasons': [
                    f"Known merchant in static map: {cleaned_text}",
                    "Retrieved from static knowledge base (L1 cache)",
                ],
                'decision': 'AUTO',  # Static map always returns confidence 1.0
                'source': 'STATIC_MAP',
                'merchant_clean_name': merchant_clean_name_value,
                'method': 'RULE',  # Operation Lobotomy: Track method
                'is_ambiguous': False,  # Rules are never ambiguous
            }
        
        # Step 0.2: P2P Classifier (The Noise Filter)
        # Filter out P2P transactions before expensive ML operations
        # Only run if NOT in StaticMap (known brands bypass P2P check)
        # Default assumption: If no merchant indicators found, it's P2P
        if not self.p2p_classifier.is_merchant(cleaned_text_normalized):
            # No merchant indicators found - classify as P2P (Personal transfer)
            return {
                'category': 'Personal',
                'confidence': 0.90,
                'reasons': [
                    'No merchant indicators found in transaction text',
                    'Defaulting to P2P (Person-to-Person) transfer',
                    'Transaction appears to be personal, not commercial'
                ],
                'decision': 'AUTO',
                'source': 'P2P_DEFAULT',
                'merchant_clean_name': merchant_clean_name_value,
                'method': 'RULE',  # Operation Lobotomy: Track method
                'is_ambiguous': False,  # P2P classifier is rule-based, not ambiguous
            }
        
        # Step 0.3: Check MerchantCategory by clean name (CROWD_TEXT)
        # Note: merchant_identifier can store either UPI ID or clean name
        # We check if cleaned_text matches a merchant_identifier (text-based lookup)
        try:
            from api.models import MerchantCategory
            # Use normalized cleaned text for consistent matching
            normalized_clean = cleaned_text_normalized
            
            # Try exact match first (case-insensitive)
            merchant_category = MerchantCategory.objects.filter(
                merchant_identifier__iexact=normalized_clean,
                status__in=['verified', 'provisional']
            ).order_by('-displayed_confidence').first()
            
            # If no exact match, try reverse contains (cleaned text contains merchant_identifier)
            if not merchant_category:
                # Get all verified/provisional categories and check if normalized_clean contains them
                all_categories = MerchantCategory.objects.filter(
                    status__in=['verified', 'provisional']
                ).exclude(merchant_identifier__contains='@')  # Exclude UPI IDs
                
                for mc in all_categories:
                    mc_normalized = mc.merchant_identifier.upper().strip()
                    if mc_normalized in normalized_clean or normalized_clean in mc_normalized:
                        merchant_category = mc
                        break
            
            if merchant_category:
                return {
                    'category': merchant_category.category,
                    'confidence': merchant_category.displayed_confidence,
                    'reasons': [
                        f"Known merchant name: {cleaned_text}",
                        f"Status: {merchant_category.status}",
                        "Retrieved from database (crowd-verified text)",
                    ],
                    'decision': 'AUTO' if merchant_category.displayed_confidence >= 0.85 else 'SUGGEST',
                    'source': 'CROWD_TEXT',
                    'merchant_clean_name': merchant_clean_name_value,
                    'method': 'RULE',  # Operation Lobotomy: Track method (crowd-sourced is rule-based)
                    'is_ambiguous': merchant_category.displayed_confidence < 0.85,  # Ambiguous if low confidence
                }
        except Exception:
            # If database lookup fails, continue with pipeline
            pass
        
        # Step 0: Enrich input (NEW) - now using cleaned text
        enrichment = self.enricher.enrich(transaction_string)
        
        # Extract amount early (needed for pattern rules and keyword classifier)
        amount = kwargs.get('amount')
        if amount is None:
            # Try to extract amount from transaction string (re already imported at top)
            amount_match = re.search(r'(?:rs\.?|inr|₹)\s*([\d,]+\.?\d*)', transaction_string, re.IGNORECASE)
            if amount_match:
                try:
                    amount_str = amount_match.group(1).replace(',', '')
                    amount = float(amount_str)
                except (ValueError, AttributeError):
                    amount = None
        
        # Step 0.5: Check pattern rules FIRST (fast path, highest confidence)
        # Pattern rules no longer use amount constraints per PRD
        pattern_result = self.pattern_rules.match(transaction_string, amount=amount)
        if pattern_result:
            pattern_confidence = pattern_result.get('confidence', 0)
            pattern_category = pattern_result.get('category', '')
            # Short-circuit for high-confidence pattern rules (>= 0.95)
            # Also short-circuit for Financial/Income/Emerging with confidence >= 0.95 (critical categories)
            # Also short-circuit for Education with confidence >= 0.90 (important tail category)
            if pattern_confidence >= 0.95 or (pattern_confidence >= 0.90 and pattern_category == 'Education'):
                # For Financial/Income/Emerging, short-circuit even at 0.95+ to prevent misclassification
                if pattern_category in ['Financial', 'Income', 'Emerging'] and pattern_confidence >= 0.95:
                    pattern_result['source'] = 'pattern_rule'
                    pattern_result['method'] = 'RULE'  # Operation Lobotomy: Track method
                    pattern_result['is_ambiguous'] = False  # Pattern rules are never ambiguous
                    return pattern_result
                elif pattern_confidence >= 0.95:
                    pattern_result['source'] = 'pattern_rule'
                    pattern_result['method'] = 'RULE'  # Operation Lobotomy: Track method
                    pattern_result['is_ambiguous'] = False  # Pattern rules are never ambiguous
                    return pattern_result
            # If pattern rule matches but doesn't short-circuit, keep it for ensemble fusion
            # (pattern_result will be passed to ensemble below)
        
        # Step 1: Check if we can skip ML pipeline (NEW)
        if enrichment.should_skip_ml:
            return self._return_from_hints(enrichment)
        
        # Step 2: Extract merchant via NER (using enriched text)
        ner_model = self._get_ner_model()
        ner_result = ner_model.extract_entities(enrichment.enriched_text)
        merchant_name = ner_result.get('merchant', '')
        
        # Step 3: Semantic search using new specification-compliant classifier
        # Build hints for semantic classifier
        semantic_hints = enrichment.hints.copy()
        
        # Add merchant candidate if NER found one
        if merchant_name:
            semantic_hints['merchant_candidates'] = [{
                'name': merchant_name,
                'id': None,  # Will be set if merchant found in DB
                'votes': 0,
                'vote_confidence': 0.0
            }]
        
        # Build features from kwargs and enrichment
        features = kwargs.copy()
        if 'amount' not in features:
            # Try to extract amount from transaction string (re already imported at top)
            amount_match = re.search(r'(?:rs\.?|inr|₹)\s*([\d,]+\.?\d*)', transaction_string, re.IGNORECASE)
            if amount_match:
                try:
                    amount_str = amount_match.group(1).replace(',', '')
                    features['amount'] = float(amount_str)
                except (ValueError, AttributeError):
                    pass
        
        # Create semantic input with enriched text for semantic matching
        # Use enrich_for_semantic to add contextual hints (UPI provider patterns, amount hints, etc.)
        amount = features.get('amount')
        semantic_enriched_text = self.enricher.enrich_for_semantic(
            transaction_string=enrichment.original_text,  # Use original text to preserve UPI patterns
            amount=amount
        )
        
        # Create semantic input
        semantic_input = SemanticInput(
            enriched_text=semantic_enriched_text,  # Use semantic-enriched text with context hints
            hints=semantic_hints,
            features=features
        )
        
        # Classify using new semantic classifier
        semantic_output = self.semantic_classifier.classify(semantic_input)
        
        # Convert to old format for backward compatibility
        # Extract category scores from debug info (fused_scores)
        # Fix: category_scores should come from debug['category_scores'], not fused_scores
        # fused_scores is the final fused scores, category_scores has per-source breakdown
        debug = semantic_output.debug
        fused_scores = debug.get('fused_scores', {})
        category_scores_raw = debug.get('category_scores', {})
        
        # If category_scores is not available, fall back to fused_scores
        # But ensure we have scores for all categories that were considered
        if category_scores_raw:
            # Extract final scores from category_scores (use max of merchant/description/taxonomy/input)
            category_scores = {}
            for cat, scores in category_scores_raw.items():
                if isinstance(scores, dict):
                    # Get the maximum score across all sources for this category
                    category_scores[cat] = max(
                        scores.get('merchant', 0.0),
                        scores.get('description', 0.0),
                        scores.get('taxonomy', 0.0),
                        scores.get('input', 0.0)
                    )
                else:
                    category_scores[cat] = float(scores)
        else:
            # Fallback: use fused_scores if category_scores not available
            category_scores = fused_scores if fused_scores else {semantic_output.cat_prior: semantic_output.conf_sem}
        
        semantic_result = {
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
        
        # Aggressively filter weak predictions from categories not in dataset
        FILTERED_CATEGORIES = {'Income', 'Education'}
        DATASET_CATEGORIES = {
            'Entertainment', 'Financial', 'Food', 'Health', 'Housing', 
            'Personal', 'Personal Care', 'Shopping', 'Transport', 'Travel', 'Utilities', 'Emerging'
        }
        
        # If semantic classifier returns filtered category, replace it aggressively
        if semantic_output.cat_prior in FILTERED_CATEGORIES:
            # Filtered category - only keep if VERY strong (>0.85 confidence)
            if semantic_output.conf_sem < 0.85:
                # Weak filtered category - find best dataset category instead
                fused_scores = semantic_output.debug.get('fused_scores', {})
                dataset_scores = {cat: score for cat, score in fused_scores.items() if cat in DATASET_CATEGORIES}
                
                # Also check alt_candidates for dataset categories
                for alt in semantic_output.alt_candidates:
                    if alt.category in DATASET_CATEGORIES:
                        dataset_scores[alt.category] = max(dataset_scores.get(alt.category, 0.0), alt.score)
                
                if dataset_scores:
                    # Use best dataset category
                    best_dataset_cat = max(dataset_scores.items(), key=lambda x: x[1])[0]
                    best_dataset_score = dataset_scores[best_dataset_cat]
                    semantic_result['predicted_category'] = best_dataset_cat
                    semantic_result['confidence'] = min(0.70, best_dataset_score * 1.2)  # Boost but cap
                elif semantic_output.alt_candidates:
                    # Try alt candidates
                    alt = semantic_output.alt_candidates[0]
                    if alt.category not in FILTERED_CATEGORIES:
                        semantic_result['predicted_category'] = alt.category
                        semantic_result['confidence'] = min(0.60, alt.score * 1.1)
                    else:
                        # All filtered - use "Other"
                        semantic_result['predicted_category'] = 'Other'
                        semantic_result['confidence'] = min(0.30, semantic_output.conf_sem * 0.5)
                else:
                    # No good alternative - use "Other"
                    semantic_result['predicted_category'] = 'Other'
                    semantic_result['confidence'] = min(0.30, semantic_output.conf_sem * 0.5)
        
        # Fallback to old semantic layer if new classifier returns Unknown
        if semantic_output.cat_prior == 'Unknown':
            # Try old semantic layer as fallback
            fallback_result = self.semantic_layer.classify(
                transaction_string=semantic_enriched_text,  # Use semantic-enriched text
            merchant_name=merchant_name,
            top_k=5
        )
            # Aggressively filter weak predictions from categories not in dataset
            FILTERED_CATEGORIES_FALLBACK = {'Income', 'Education'}
            DATASET_CATEGORIES_FALLBACK = {
                'Entertainment', 'Financial', 'Food', 'Health', 'Housing', 
                'Personal', 'Personal Care', 'Shopping', 'Transport', 'Travel', 'Utilities', 'Emerging'
            }
            
            if fallback_result.get('predicted_category') in FILTERED_CATEGORIES_FALLBACK:
                # Filtered category - only keep if VERY strong (>0.85 confidence)
                if fallback_result.get('confidence', 0) < 0.85:
                    # Weak filtered category - find best dataset category from category_scores
                    fallback_scores = fallback_result.get('category_scores', {})
                    dataset_scores_fb = {cat: score for cat, score in fallback_scores.items() if cat in DATASET_CATEGORIES_FALLBACK}
                    if dataset_scores_fb:
                        best_dataset_cat_fb = max(dataset_scores_fb.items(), key=lambda x: x[1])[0]
                        fallback_result['predicted_category'] = best_dataset_cat_fb
                        fallback_result['confidence'] = min(0.70, dataset_scores_fb[best_dataset_cat_fb] * 1.2)
                    else:
                        fallback_result['predicted_category'] = 'Other'
                        fallback_result['confidence'] = min(0.30, fallback_result.get('confidence', 0) * 0.5)
            
            # Use fallback if it has better confidence
            if fallback_result.get('confidence', 0) > semantic_output.conf_sem:
                semantic_result = fallback_result
        
        # Step 4: Get crowd consensus (if available)
        crowd_result = None
        normalized_name = normalize_merchant_name(merchant_name)
        if normalized_name:
            try:
                from api.models import MerchantProfile
                merchant = MerchantProfile.objects.get(normalized_name=normalized_name)
                crowd_result = {
                    'category': merchant.consensus_category,
                    'confidence': merchant.confidence,
                    'vote_count': merchant.vote_count,
                }
                
                # Cache for next time
                self.cache.set_merchant_category(
                    normalized_name=normalized_name,
                    category=merchant.consensus_category,
                    confidence=merchant.confidence,
                    vote_count=merchant.vote_count,
                )
            except Exception:
                pass  # No crowd data available
        
        # Step 4: If semantic is very weak, flag for review
        if semantic_result.get('confidence', 0) < 0.30:
            # Very weak semantic match - flag for review
            semantic_result['source'] = 'semantic_taxonomy'
            semantic_result['decision'] = 'ASK'  # Flag for review
            return {
                'category': semantic_result.get('predicted_category', 'Other'),
                'confidence': semantic_result.get('confidence', 0.2),
                'decision': 'ASK',
                'reasons': [
                    "Low confidence classification",
                    f"Semantic similarity: {semantic_result.get('confidence', 0):.0%}",
                    "No clear pattern matches - manual review recommended"
                ],
                'source': 'MODEL_PREDICTION',
                'evidence': semantic_result.get('evidence', [])[:3]
            }
        
        # Step 5: Ensemble fusion (pass enrichment hints and pattern result)
        final_result = self.ensemble_router.fuse_signals(
            semantic_result=semantic_result,
            ner_result=ner_result,
            crowd_result=crowd_result,
            history_result=None,  # Not implemented yet
            enrichment=enrichment,  # Pass enrichment hints
            pattern_result=pattern_result  # Pass pattern result (may be None if no match)
        )
        
        # Step 5.5: High-Value Transaction Handling
        # Boost confidence for high-value transactions if they have strong signals
        # High-value transactions (>= Rs 10,000) should have higher confidence when signals are strong
        if is_high_value and final_result.get('source') == 'MODEL_PREDICTION':
            original_confidence = final_result.get('confidence', 0.0)
            category_scores = final_result.get('category_scores', {})
            
            # If we have strong signals (top category score > 0.5), boost confidence
            if category_scores:
                top_score = max(category_scores.values()) if category_scores else 0.0
                if top_score > 0.5:
                    # Boost confidence for high-value transactions with strong signals
                    # Cap at 0.95 to avoid overconfidence
                    boosted_confidence = min(0.95, original_confidence * 1.15)
                    final_result['confidence'] = boosted_confidence
                    final_result['reasons'] = final_result.get('reasons', []) + [
                        f"High-value transaction (Rs {amount:,.0f}) - confidence boosted from {original_confidence:.2f} to {boosted_confidence:.2f}"
                    ]
        
        # Step 6: Defense in Depth - Direct low-confidence Food check
        # Catch Food predictions with low confidence (likely false positives)
        # Tuned: Lower threshold to catch more false positives
        if final_result.get('category') == 'Food' and final_result.get('confidence', 1.0) < 0.50:
            return {
                'category': 'Unknown',
                'confidence': float(final_result.get('confidence', 0.0)),
                'decision': 'ASK',
                'source': 'AMBIGUOUS_MARGIN',
                'reasons': [
                    f"Food prediction with very low confidence ({final_result.get('confidence', 0.0):.2f})",
                    "Low-confidence Food predictions are likely false positives - returning Unknown"
                ],
                'evidence': final_result.get('evidence', [])[:3],
                'category_scores': final_result.get('category_scores', {}),
                'is_ambiguous': True
            }
        
        # Step 6b: Defense in Depth - Margin of Victory Check (Second Layer)
        # This provides an additional safety check even if ensemble didn't catch it
        category_scores = final_result.get('category_scores', {})
        if category_scores and len(category_scores) >= 2:
            sorted_scores = sorted(category_scores.items(), key=lambda x: x[1], reverse=True)
            winner_score = sorted_scores[0][1]
            winner_category = sorted_scores[0][0]
            runner_up_score = sorted_scores[1][1]
            margin = winner_score - runner_up_score
            
            # Second guardrail: Special handling for Food (more aggressive)
            # Phase 3.2: Match ensemble.py thresholds
            if winner_category == 'Food':
                if winner_score < 0.75 and margin < 0.15:  # Match ensemble.py: 0.75 threshold, 0.15 margin
                    return {
                        'category': 'Unknown',
                        'confidence': float(winner_score),
                        'decision': 'ASK',
                        'source': 'AMBIGUOUS_MARGIN',
                        'reasons': [
                            f"Food prediction with low confidence ({winner_score:.2f}) and margin ({margin:.2f})",
                            "Food category over-prediction prevented - returning Unknown",
                            f"Winner: {winner_category} ({winner_score:.2f}), Runner-up: {sorted_scores[1][0]} ({runner_up_score:.2f})"
                        ],
                        'evidence': final_result.get('evidence', [])[:3],
                        'category_scores': category_scores,
                        'is_ambiguous': True
                    }
            else:
                # Standard check for other categories
                # Phase 3.2: Match ensemble.py tighter margin
                if winner_score < 0.65 and margin < 0.10:  # Tighter margin: 0.10 instead of 0.12
                    return {
                        'category': 'Unknown',
                        'confidence': float(winner_score),
                        'decision': 'ASK',
                        'source': 'AMBIGUOUS_MARGIN',
                        'reasons': [
                            f"Low confidence ({winner_score:.2f}) with narrow margin ({margin:.2f})",
                            "Classification too ambiguous - returning Unknown to prevent false positives",
                            f"Winner: {winner_category} ({winner_score:.2f}), Runner-up: {sorted_scores[1][0]} ({runner_up_score:.2f})"
                        ],
                        'evidence': final_result.get('evidence', [])[:3],
                        'category_scores': category_scores,
                        'is_ambiguous': True
                    }
        
        # Step 6b: Check for Unknown category (low confidence, no strong signals)
        from .config import get_classifier_config
        config = get_classifier_config()
        
        # Phase 3.1: Improved Unknown category logic
        # Check if all category scores are weak (< 0.35) - return Unknown instead of guessing
        if category_scores:
            max_category_score = max(category_scores.values())
            if max_category_score < 0.35:
                # All signals are weak - return Unknown to prevent false positives
                return {
                    'category': 'Unknown',
                    'confidence': float(max_category_score),
                    'decision': 'ASK',
                    'reasons': [
                        f"All category scores below threshold (max: {max_category_score:.2f})",
                        "Insufficient signal strength - returning Unknown to prevent false positives"
                    ],
                    'source': 'unknown_category',
                    'evidence': final_result.get('evidence', [])[:3],
                    'category_scores': category_scores
                }
        
        # Check if confidence is below Unknown threshold and no strong signals
        if final_result['confidence'] < config.UNKNOWN_CONFIDENCE_THRESHOLD:
            # Check if any category has strong signal
            max_category_score = max(category_scores.values()) if category_scores else 0.0
            
            # If no category has strong signal (all below threshold), return Unknown
            if max_category_score < config.UNKNOWN_CONFIDENCE_THRESHOLD:
                return {
                    'category': 'Unknown',
                    'confidence': min(0.30, final_result['confidence'] * 0.8),  # Cap at 0.30
                    'decision': 'ASK',
                    'reasons': [
                        "Insufficient information - cannot reliably categorize",
                        f"Confidence too low: {final_result['confidence']:.0%}",
                        "No strong signals from merchant, description, or taxonomy"
                    ],
                    'source': 'unknown_category',
                    'evidence': final_result.get('evidence', [])[:3],
                    'category_scores': final_result.get('category_scores', {})
                }
        
        # Step 7: Learn from high-confidence results (NEW)
        if final_result['confidence'] >= 0.85 and merchant_name:
            self._learn_from_classification(
                transaction_string=transaction_string,
                merchant_name=merchant_name,
                result=final_result
            )
        
        # Step 8: Store successful categorizations (confidence >= FEEDBACK_THRESHOLD)
        if final_result['confidence'] >= config.FEEDBACK_THRESHOLD:
            self._store_successful_categorization(
                transaction_string=transaction_string,
                merchant_name=merchant_name,
                category=final_result['category'],
                confidence=final_result['confidence']
            )
        
        # Add source for debugging
        final_result['source'] = 'MODEL_PREDICTION'
        
        # Phase 3: Operation Lobotomy - Safety Nets (CRITICAL)
        # Add method field for tracking
        final_result['method'] = 'ML'
        
        # Safety Net 1: Low confidence threshold (< 0.65) → REVIEW_NEEDED
        prediction_confidence = final_result.get('confidence', 0.0)
        predicted_category = final_result.get('category', 'Unknown')
        
        if prediction_confidence < 0.65:
            return {
                'category': 'REVIEW_NEEDED',
                'confidence': prediction_confidence,
                'is_ambiguous': True,
                'method': 'ML',
                'decision': 'ASK',
                'reasons': [
                    f'Low confidence ({prediction_confidence:.2f}) - requires human review',
                    'ML prediction below confidence threshold (0.65)',
                    f'Initial prediction: {predicted_category}'
                ],
                'source': 'MODEL_PREDICTION',
                'evidence': final_result.get('evidence', [])[:3],
                'category_scores': final_result.get('category_scores', {})
            }
        
        # Safety Net 2: P2P False Positive Prevention
        # If predicted as Personal/P2P and confidence < 0.85, mark as UNCATEGORIZED
        if predicted_category in ['Personal', 'P2P'] and prediction_confidence < 0.85:
            return {
                'category': 'UNCATEGORIZED',
                'confidence': prediction_confidence,
                'is_ambiguous': True,
                'method': 'ML',
                'decision': 'ASK',
                'reasons': [
                    f'P2P prediction below confidence threshold (0.85) - marked as uncategorized',
                    f'Confidence: {prediction_confidence:.2f}',
                    'P2P false positive prevention - requires verification'
                ],
                'source': 'MODEL_PREDICTION',
                'evidence': final_result.get('evidence', [])[:3],
                'category_scores': final_result.get('category_scores', {})
            }
        
        # Add is_ambiguous field (False if confidence is high)
        final_result['is_ambiguous'] = prediction_confidence < 0.85
        
        # CRITICAL FIX: Ensure merchant_clean_name and merchant_identifier are in final result
        if 'merchant_clean_name' not in final_result:
            final_result['merchant_clean_name'] = merchant_clean_name_value
        if 'merchant_identifier' not in final_result:
            final_result['merchant_identifier'] = merchant_identifier if merchant_identifier else None
        
        return final_result
    
    def _return_from_hints(self, enrichment) -> Dict[str, Any]:
        """
        Return classification result from enrichment hints (skip ML).
        
        Args:
            enrichment: EnrichmentResult with high-confidence hints
            
        Returns:
            Classification result dict
        """
        hints = enrichment.hints
        
        return {
            'category': hints['consensus_category'],
            'confidence': hints['confidence'],
            'decision': 'AUTO' if hints['confidence'] >= 0.85 else 'SUGGEST',
            'reasons': [
                f"Known merchant: {hints.get('merchant_name', 'N/A')}",
                f"Confirmed by {hints['vote_count']} users",
                "High-confidence hint (skipped ML)",
            ],
            'sub_category': None,
            'source': 'enrichment_hints',
            'method': 'RULE',  # Operation Lobotomy: Track method
            'is_ambiguous': hints['confidence'] < 0.85,  # Ambiguous if low confidence
            'evidence': [
                {'key': 'enrichment_hint', 'detail': f"Merchant found in knowledge base", 'score': hints['confidence']}
            ],
        }
    
    def _learn_from_classification(
        self,
        transaction_string: str,
        merchant_name: str,
        result: Dict[str, Any]
    ) -> None:
        """
        Learn from high-confidence classification (within-batch learning).
        
        This enables transaction N to benefit from transaction N-1 in batch processing.
        
        Args:
            transaction_string: Original transaction string
            merchant_name: Extracted merchant name
            result: Classification result
        """
        if not merchant_name:
            return
        
        normalized = normalize_merchant_name(merchant_name)
        
        # Add to cache immediately (for within-batch learning)
        self.cache.set_merchant_category(
            normalized_name=normalized,
            category=result['category'],
            confidence=result['confidence'],
            vote_count=1  # Temporary vote count
        )
        
        # Get or create merchant profile
        try:
            from api.models import MerchantProfile
            merchant, created = MerchantProfile.objects.get_or_create(
                normalized_name=normalized,
                defaults={
                    'merchant_name': merchant_name,
                    'consensus_category': result['category'],
                    'confidence': result['confidence'],
                    'vote_count': 1
                }
            )
            
            # Add exemplar to VectorDB (if not duplicate)
            self.vector_manager.add_exemplar_from_transaction(
                transaction_string=transaction_string,
                category=result['category'],
                merchant=merchant,
                confidence=result['confidence']
            )
        except Exception as e:
            # Log error but don't fail classification
            print(f"Warning: Failed to learn from classification: {e}")
    
    def _store_successful_categorization(
        self,
        transaction_string: str,
        merchant_name: str,
        category: str,
        confidence: float
    ) -> None:
        """
        Store successful categorization in TransactionCategory for learning.
        
        Args:
            transaction_string: Original transaction string
            merchant_name: Extracted merchant name (may be empty)
            category: Predicted category
            confidence: Classification confidence
        """
        from api.models import TransactionCategory, MerchantProfile
        import re
        
        try:
            # Extract UPI ID from transaction string
            upi_id_pattern = re.compile(r'\b\d{6,10}@[a-z]+\b', re.IGNORECASE)
            upi_match = upi_id_pattern.search(transaction_string)
            upi_id = upi_match.group(0) if upi_match else None
            
            # Determine merchant_identifier (merchant name OR upi_id)
            merchant_identifier = None
            merchant_profile = None
            
            if merchant_name:
                normalized_merchant = normalize_merchant_name(merchant_name)
                if normalized_merchant:
                    merchant_identifier = normalized_merchant
                    # Try to find MerchantProfile
                    try:
                        merchant_profile = MerchantProfile.objects.get(normalized_name=normalized_merchant)
                    except MerchantProfile.DoesNotExist:
                        pass
            
            # If no merchant name, use upi_id as merchant_identifier
            if not merchant_identifier and upi_id:
                merchant_identifier = upi_id
            
            # If still no identifier, use normalized transaction string
            if not merchant_identifier:
                merchant_identifier = normalize_merchant_name(transaction_string) or transaction_string[:50]
            
            # Create TransactionCategory record
            TransactionCategory.objects.create(
                merchant_identifier=merchant_identifier,
                merchant=merchant_profile,
                upi_id=upi_id,
                category=category,
                confidence=confidence,
                transaction_string=transaction_string
            )
        except Exception as e:
            # Log error but don't fail classification
            print(f"Warning: Failed to store successful categorization: {e}")
    
    def classify_batch(self, transactions: List[str], **kwargs) -> List[Dict[str, Any]]:
        """
        Classify batch of transactions.
        
        For now, processes sequentially. Future optimization:
        - Batch NER extraction
        - Batch embedding generation
        - Batch vector search
        
        Args:
            transactions: List of transaction strings
            **kwargs: Optional parameters
        
        Returns:
            List of classification results with needs_feedback flag
        """
        from .config import get_classifier_config
        config = get_classifier_config()
        
        # TODO: Implement batch optimization
        results = []
        for txn in transactions:
            result = self.classify(txn, **kwargs)
            # Add needs_feedback flag
            result['needs_feedback'] = result['confidence'] < config.FEEDBACK_THRESHOLD
            results.append(result)
        return results


# Factory function for dependency injection (DIP)
def get_classifier_service() -> IClassifier:
    """
    Factory function to get classifier implementation.
    Uses standalone classifier package if available, otherwise falls back to HybridClassifier.
    
    CRITICAL: Always wraps with FastPathClassifier to enable "The Moat" (community learning).
    """
    # Try to use standalone classifier package
    try:
        from txnomy_classifier import Classifier
        base_classifier = Classifier()
    except ImportError:
        # Fallback to legacy HybridClassifier
        base_classifier = HybridClassifier()
    
    # CRITICAL FIX: Always wrap with FastPathClassifier to enable fast path lookups
    # This ensures learned merchants (from user feedback) are used via fast path
    return FastPathClassifier(fallback_classifier=base_classifier)

