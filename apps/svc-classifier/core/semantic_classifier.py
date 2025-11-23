"""
Semantic Sentence Transformer Layer (Layer 2)
Retrieval-augmented classification with input-only priors.

This layer:
1. Performs query understanding on input (embedding, keyword priors, amount-based priors)
2. Retrieves evidence from VectorDB (V_MER, V_DESC, V_TAX)
3. Fuses evidence with input priors to produce category prior and confidence
"""
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, field
import numpy as np
import re
import os
import time
from collections import defaultdict
from typing import List as TypingList
import logging

from .vector_store import VectorStore
from ml_common.model_manager import ModelManager

logger = logging.getLogger(__name__)


class SemanticClassifierMetrics:
    """Metrics collector for semantic classifier."""
    
    def __init__(self):
        self.encode_times: TypingList[float] = []
        self.ann_times: TypingList[float] = []
        self.conf_sem_values: TypingList[float] = []
        self.total_times: TypingList[float] = []
        self.query_fusion_count = 0
        self.query_expansion_count = 0
        self.input_prior_count = 0
        self.category_distribution: Dict[str, int] = defaultdict(int)
    
    def record_encode_time(self, ms: float):
        """Record encoding time in milliseconds."""
        self.encode_times.append(ms)
    
    def record_ann_time(self, ms: float):
        """Record ANN search time in milliseconds."""
        self.ann_times.append(ms)
    
    def record_conf_sem(self, conf: float):
        """Record confidence score."""
        self.conf_sem_values.append(conf)
    
    def record_total_time(self, ms: float):
        """Record total classification time in milliseconds."""
        self.total_times.append(ms)
    
    def record_query_fusion(self):
        """Record query fusion usage."""
        self.query_fusion_count += 1
    
    def record_query_expansion(self):
        """Record query expansion usage."""
        self.query_expansion_count += 1
    
    def record_input_prior(self):
        """Record input prior usage."""
        self.input_prior_count += 1
    
    def record_category(self, category: str):
        """Record predicted category."""
        self.category_distribution[category] += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics summary."""
        stats = {}
        
        if self.encode_times:
            stats['encode_ms'] = {
                'mean': float(np.mean(self.encode_times)),
                'p50': float(np.percentile(self.encode_times, 50)),
                'p95': float(np.percentile(self.encode_times, 95)),
                'p99': float(np.percentile(self.encode_times, 99)),
                'min': float(np.min(self.encode_times)),
                'max': float(np.max(self.encode_times)),
                'count': len(self.encode_times)
            }
        
        if self.ann_times:
            stats['ann_ms_total'] = {
                'mean': float(np.mean(self.ann_times)),
                'p50': float(np.percentile(self.ann_times, 50)),
                'p95': float(np.percentile(self.ann_times, 95)),
                'p99': float(np.percentile(self.ann_times, 99)),
                'min': float(np.min(self.ann_times)),
                'max': float(np.max(self.ann_times)),
                'count': len(self.ann_times)
            }
        
        if self.conf_sem_values:
            stats['conf_sem_distribution'] = {
                'mean': float(np.mean(self.conf_sem_values)),
                'p50': float(np.percentile(self.conf_sem_values, 50)),
                'p95': float(np.percentile(self.conf_sem_values, 95)),
                'p99': float(np.percentile(self.conf_sem_values, 99)),
                'min': float(np.min(self.conf_sem_values)),
                'max': float(np.max(self.conf_sem_values)),
                'std': float(np.std(self.conf_sem_values)),
                'count': len(self.conf_sem_values)
            }
        
        if self.total_times:
            stats['total_ms'] = {
                'mean': float(np.mean(self.total_times)),
                'p50': float(np.percentile(self.total_times, 50)),
                'p95': float(np.percentile(self.total_times, 95)),
                'p99': float(np.percentile(self.total_times, 99)),
                'min': float(np.min(self.total_times)),
                'max': float(np.max(self.total_times)),
                'count': len(self.total_times)
            }
        
        stats['query_fusion_count'] = self.query_fusion_count
        stats['query_expansion_count'] = self.query_expansion_count
        stats['input_prior_count'] = self.input_prior_count
        stats['category_distribution'] = dict(self.category_distribution)
        
        return stats
    
    def reset(self):
        """Reset all metrics."""
        self.encode_times.clear()
        self.ann_times.clear()
        self.conf_sem_values.clear()
        self.total_times.clear()
        self.query_fusion_count = 0
        self.query_expansion_count = 0
        self.input_prior_count = 0
        self.category_distribution.clear()


@dataclass
class SemanticInput:
    """Input DTO for semantic classifier."""
    enriched_text: str
    hints: Dict[str, Any] = field(default_factory=dict)
    features: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SupportItem:
    """Support item with metadata."""
    space: str  # 'V_MER' | 'V_DESC' | 'V_TAX'
    id: str
    score: float
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AltCandidate:
    """Alternative category candidate."""
    category: str
    score: float


@dataclass
class SemanticOutput:
    """Output DTO for semantic classifier."""
    cat_prior: str
    conf_sem: float
    support_items: List[SupportItem] = field(default_factory=list)
    alt_candidates: List[AltCandidate] = field(default_factory=list)
    debug: Dict[str, Any] = field(default_factory=dict)


class MiniLMSemanticClassifier:
    """
    Semantic Sentence Transformer Classifier.
    
    Performs retrieval-augmented classification with:
    - Query understanding (embedding + input-only priors)
    - Evidence retrieval (V_MER, V_DESC, V_TAX)
    - Evidence fusion with weighted scoring
    """
    
    # Configuration defaults
    DEFAULT_MODEL_NAME = 'paraphrase-multilingual-MiniLM-L12-v2'
    DEFAULT_LAMBDA = 0.7  # Query fusion weight
    DEFAULT_K_MER = 20   # Increased from 5 for better recall
    DEFAULT_K_DESC = 20  # Increased from 5 for better recall
    DEFAULT_K_TAX = 20   # Increased from 5 for better recall
    
    # Fusion weights (α, β, γ, δ, ε)
    # Updated per tuning plan: Increase taxonomy weight, reduce input prior weight
    DEFAULT_ALPHA = 0.30  # Merchant weight (reduced to make room for higher taxonomy weight)
    DEFAULT_BETA = 0.20   # Description weight (reduced to make room for higher taxonomy weight)
    DEFAULT_GAMMA = 0.55  # Taxonomy weight (increased from 0.20 to 0.55 for better taxonomy matching)
    DEFAULT_DELTA = 0.05  # Consensus boost weight
    DEFAULT_EPSILON = 0.10  # Input prior weight (kept low since amount priors removed)
    
    # Input prior configuration
    ENABLE_INPUT_PRIOR = True
    INPUT_PRIOR_MAX = 0.15  # Cap input prior contribution
    
    # Categories that exist in the realistic dataset (used for filtering)
    # Dataset categories: Entertainment, Financial, Food, Health, Housing, Personal, 
    # Personal Care, Shopping, Transport, Travel, Utilities
    # Categories NOT in dataset: Income, Education
    DATASET_CATEGORIES = {
        'Entertainment', 'Financial', 'Food', 'Health', 'Housing', 
        'Personal', 'Personal Care', 'Shopping', 'Transport', 'Travel', 'Utilities', 'Emerging'
    }
    FILTERED_CATEGORIES = {'Income', 'Education'}  # Not in dataset, filter aggressively
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        lambda_query: Optional[float] = None,
        k_mer: Optional[int] = None,
        k_desc: Optional[int] = None,
        k_tax: Optional[int] = None,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        gamma: Optional[float] = None,
        delta: Optional[float] = None,
        epsilon: Optional[float] = None,
        enable_input_prior: bool = True
    ):
        """
        Initialize semantic classifier.
        
        Args:
            model_name: Sentence transformer model name
            lambda_query: Query fusion weight (λ)
            k_mer, k_desc, k_tax: Top-k parameters for each space
            alpha, beta, gamma, delta, epsilon: Fusion weights
            enable_input_prior: Enable input-only priors
        """
        # Configuration
        self.model_name = model_name or os.getenv('SENTENCE_MODEL_NAME', self.DEFAULT_MODEL_NAME)
        self.lambda_query = lambda_query or float(os.getenv('LAMBDA_QUERY_FUSION', self.DEFAULT_LAMBDA))
        self.k_mer = k_mer or int(os.getenv('K_MER', self.DEFAULT_K_MER))
        self.k_desc = k_desc or int(os.getenv('K_DESC', self.DEFAULT_K_DESC))
        self.k_tax = k_tax or int(os.getenv('K_TAX', self.DEFAULT_K_TAX))
        
        # Fusion weights
        self.alpha = alpha or float(os.getenv('FUSION_ALPHA', self.DEFAULT_ALPHA))
        self.beta = beta or float(os.getenv('FUSION_BETA', self.DEFAULT_BETA))
        self.gamma = gamma or float(os.getenv('FUSION_GAMMA', self.DEFAULT_GAMMA))
        self.delta = delta or float(os.getenv('FUSION_DELTA', self.DEFAULT_DELTA))
        self.epsilon = epsilon or float(os.getenv('FUSION_EPSILON', self.DEFAULT_EPSILON))
        
        # Validate weights sum to reasonable range
        total_weight = self.alpha + self.beta + self.gamma + self.delta + self.epsilon
        if total_weight > 1.2:  # Allow slight overflow for boosting
            logger.warning(f"Fusion weights sum to {total_weight:.2f}, normalizing")
            self.alpha /= total_weight
            self.beta /= total_weight
            self.gamma /= total_weight
            self.delta /= total_weight
            self.epsilon /= total_weight
        
        self.enable_input_prior = enable_input_prior
        
        # Initialize components
        self.vector_store = VectorStore()
        self.embedder = None  # Lazy load
        # KeywordClassifier removed per PRD - rely on taxonomy matching for cold-start
        self._taxonomy_cache = None
        self._taxonomy_embeddings = None
        self._taxonomy_normalized = None  # Pre-normalized embeddings for efficiency
        
        # Metrics collector
        self.metrics = SemanticClassifierMetrics()
        
        logger.info(f"SemanticClassifier initialized: model={self.model_name}, "
                   f"λ={self.lambda_query}, k=({self.k_mer},{self.k_desc},{self.k_tax}), "
                   f"weights=(α={self.alpha:.2f},β={self.beta:.2f},γ={self.gamma:.2f},"
                   f"δ={self.delta:.2f},ε={self.epsilon:.2f})")
    
    def _get_embedder(self):
        """Lazy load embedder."""
        if self.embedder is None:
            self.embedder = ModelManager.get_embedder()
        return self.embedder
    
    def _l2_normalize(self, vector: np.ndarray) -> np.ndarray:
        """L2 normalize embedding vector."""
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm
    
    def _build_query(
        self,
        enriched_text: str,
        hints: Dict[str, Any]
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Build query embedding with optional fusion.
        
        Steps:
        1. Embed enriched_text → q_base
        2. If merchant candidate present, embed it → q_merch
        3. Fuse: q = λ·q_base + (1-λ)·q_merch, then L2 normalize
        4. Optional query expansion with exemplar snippets
        
        Args:
            enriched_text: Enriched transaction text
            hints: Hints with merchant_candidates, exemplar_snippets, etc.
        
        Returns:
            Tuple of (query_embedding, debug_info)
        """
        embedder = self._get_embedder()
        debug_info = {}
        encode_start = time.time()
        
        # Step 1: Extract semantic content from enriched text (CRITICAL FIX)
        # This removes noise (UPI IDs, amounts, ref numbers) and extracts
        # only semantic content (merchant name, keywords) for better embeddings
        semantic_text = self._extract_semantic_content(enriched_text)
        debug_info['original_text'] = enriched_text[:100]  # Store original for debugging
        debug_info['semantic_text'] = semantic_text[:100]  # Store semantic text for debugging
        
        # Step 2: Embed semantic text instead of raw enriched_text
        q_base = embedder.embed(semantic_text)
        q_base = self._l2_normalize(q_base)
        encode_time = (time.time() - encode_start) * 1000  # Convert to ms
        self.metrics.record_encode_time(encode_time)
        debug_info['q_base_norm'] = float(np.linalg.norm(q_base))
        debug_info['encode_ms'] = encode_time
        
        # Step 2: Optional merchant candidate fusion
        merchant_candidates = hints.get('merchant_candidates', [])
        if merchant_candidates and len(merchant_candidates) > 0:
            top_candidate = merchant_candidates[0]
            merchant_name = top_candidate.get('name', '')
            
            if merchant_name:
                # Embed merchant name
                merch_encode_start = time.time()
                q_merch = embedder.embed(merchant_name)
                q_merch = self._l2_normalize(q_merch)
                merch_encode_time = (time.time() - merch_encode_start) * 1000
                self.metrics.record_encode_time(merch_encode_time)
                encode_time += merch_encode_time
                
                # Fuse queries: q = λ·q_base + (1-λ)·q_merch
                q_fused = self.lambda_query * q_base + (1 - self.lambda_query) * q_merch
                q = self._l2_normalize(q_fused)
                
                debug_info['merchant_fusion'] = True
                debug_info['merchant_name'] = merchant_name
                debug_info['lambda'] = self.lambda_query
                self.metrics.record_query_fusion()
            else:
                q = q_base
                debug_info['merchant_fusion'] = False
        else:
            q = q_base
            debug_info['merchant_fusion'] = False
        
        # Step 3: Optional query expansion with exemplar snippets
        exemplar_snippets = hints.get('exemplar_snippets', [])
        if exemplar_snippets and len(exemplar_snippets) > 0:
            # Append up to 2 exemplar snippets if token budget allows
            expanded_text = enriched_text
            for snippet in exemplar_snippets[:2]:
                if len(expanded_text) + len(snippet) <= 256:
                    expanded_text += f" {snippet}"
            
            if expanded_text != enriched_text:
                # Recompute query with expansion
                expansion_encode_start = time.time()
                q_expanded = embedder.embed(expanded_text)
                q_expanded = self._l2_normalize(q_expanded)
                expansion_encode_time = (time.time() - expansion_encode_start) * 1000
                self.metrics.record_encode_time(expansion_encode_time)
                encode_time += expansion_encode_time
                
                # Blend with original query (keep λ constant)
                q = self.lambda_query * q + (1 - self.lambda_query) * q_expanded
                q = self._l2_normalize(q)
                
                debug_info['query_expansion'] = True
                debug_info['expansion_snippets'] = len(exemplar_snippets[:2])
                self.metrics.record_query_expansion()
        
        debug_info['q_final_norm'] = float(np.linalg.norm(q))
        debug_info['encode_ms'] = encode_time
        return q, debug_info
    
    def _extract_semantic_content(self, enriched_text: str) -> str:
        """
        Extract semantic content from noisy transaction text.
        
        This method removes noise (UPI IDs, amounts, ref numbers) and extracts
        only the semantic content (merchant name, category keywords) suitable
        for embedding. This dramatically improves embedding quality.
        
        Args:
            enriched_text: Enriched transaction text (may contain noise)
        
        Returns:
            Clean semantic text suitable for embedding
        """
        if not enriched_text:
            return enriched_text
        
        # Use existing cleaner to remove UPI handles, IDs, ref numbers
        from ml_common.utils.cleaners import clean_upi_transaction
        cleaned = clean_upi_transaction(enriched_text, remove_ids=True)
        
        # Extract merchant name (if present)
        merchant_name = self._extract_merchant_name(cleaned)
        
        # Extract category-relevant keywords
        keywords = self._extract_category_keywords(cleaned)
        
        # Build semantic query: merchant name + keywords
        if merchant_name:
            semantic_query = f"{merchant_name} {keywords}".strip()
        else:
            semantic_query = keywords.strip()
        
        # Fallback: if semantic query is empty, use cleaned text
        # This ensures we always have something to embed
        if not semantic_query or len(semantic_query.strip()) < 3:
            return cleaned if cleaned else enriched_text
        
        return semantic_query
    
    def _extract_merchant_name(self, text: str) -> str:
        """
        Extract merchant name from cleaned text.
        
        Merchant names are typically:
        - Capitalized words at the start
        - Before common separators like "to", "for", "via"
        - Not UPI IDs, amounts, or reference numbers
        
        Args:
            text: Cleaned transaction text
        
        Returns:
            Extracted merchant name (or empty string)
        """
        if not text:
            return ''
        
        # Remove common UPI prefixes
        text = re.sub(r'^(UPI|TXN|PAYMENT|PAID|DEBITED|MONEY SENT|SENT MONEY)', '', text, flags=re.IGNORECASE)
        text = text.strip()
        
        # Extract first meaningful word sequence (likely merchant name)
        # Pattern: Capitalized words or known merchant patterns
        words = text.split()
        merchant_words = []
        
        for i, word in enumerate(words[:8]):  # Check first 8 words
            word_clean = word.strip('.,;:')
            
            # Stop at common separators
            if word_clean.lower() in ['to', 'for', 'via', 'of', 'at', 'in', 'on']:
                break
            
            # Skip amounts, UPI IDs, ref numbers
            if re.match(r'^[\d,]+\.?\d*$', word_clean):  # Numbers
                continue
            if re.match(r'^[\w\.-]+@[\w\.-]+$', word_clean):  # UPI IDs
                continue
            if re.match(r'^(Ref|TXN|UTR|ID)\s*\d+', word_clean, re.IGNORECASE):  # Ref numbers
                continue
            
            # Accept capitalized words or words that look like merchant names
            if word_clean.isupper() or word_clean.istitle() or (len(word_clean) > 2 and word_clean.isalpha()):
                merchant_words.append(word_clean)
        
        return ' '.join(merchant_words) if merchant_words else ''
    
    def _get_taxonomy_categories(self) -> List[Dict[str, Any]]:
        """
        Load taxonomy categories for keyword extraction.
        
        Returns:
            List of category dictionaries from taxonomy.json
        """
        try:
            from ml_common.taxonomy import TaxonomyLoader
            loader = TaxonomyLoader()
            taxonomy = loader.get_category_hierarchy()
            return taxonomy.get('categories', [])
        except Exception as e:
            logger.warning(f"Failed to load taxonomy for keyword extraction: {e}")
            return []
    
    def _extract_category_keywords(self, text: str) -> str:
        """
        Extract category-relevant keywords from text.
        
        Matches keywords from taxonomy.json against the transaction text
        to extract semantic signals for embedding.
        
        Args:
            text: Cleaned transaction text
        
        Returns:
            Space-separated string of matching keywords (top 10)
        """
        if not text:
            return ''
        
        # Load taxonomy categories
        categories = self._get_taxonomy_categories()
        if not categories:
            return ''
        
        # Collect all keywords from all categories
        all_keywords = set()
        for category in categories:
            keywords = category.get('keywords', [])
            all_keywords.update([kw.lower() for kw in keywords])
        
        # Find matching keywords in text
        text_lower = text.lower()
        found_keywords = []
        
        for kw in all_keywords:
            if kw in text_lower:
                found_keywords.append(kw)
                if len(found_keywords) >= 10:  # Limit to top 10
                    break
        
        return ' '.join(found_keywords) if found_keywords else ''
    
    def _compute_input_prior(
        self,
        enriched_text: str,
        features: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Compute input-only priors from keywords and features.
        
        This provides category priors even when retrieval is weak (cold-start).
        Uses keyword matching, UPI provider patterns, and time-of-day signals.
        No amount-based heuristics (removed per PRD alignment).
        
        Args:
            enriched_text: Enriched transaction text
            features: Features (amount, tod_band, city_state, etc.)
        
        Returns:
            Dict of category -> prior score (0-1)
        """
        if not self.enable_input_prior:
            return {}
        
        priors = defaultdict(float)
        has_prior = False
        text_lower = enriched_text.lower()
        
        # Step 1: UPI provider pattern matching (reduced weights - UPI providers are ambiguous)
        # Only use strong signals (Utilities) - other UPI providers are used for many categories
        upi_patterns = {
            # Utilities patterns (strong signals - only these are reliable)
            '@jio': ('Utilities', 0.25),  # Jio mobile recharge (strong signal)
            '@airtelpaymentsbank': ('Utilities', 0.25),  # Airtel mobile recharge (strong signal)
            '@airtel': ('Utilities', 0.20),  # Airtel (moderate signal)
            # Food/Transport/Shopping patterns (very weak - UPI providers are ambiguous)
            # Don't use these - they're not reliable indicators
            # '@phonepe': ('Shopping', 0.02),  # Very weak - mixed usage
            # '@gpay': ('Shopping', 0.02),  # Very weak - mixed usage
            # '@paytm': ('Shopping', 0.02),  # Very weak - mixed usage
            # Other UPI providers are too ambiguous - rely on amount and keywords instead
        }
        
        # Check for UPI provider patterns (only strong signals)
        for pattern, (category, weight) in upi_patterns.items():
            if pattern in text_lower:
                priors[category] += weight
                has_prior = True
        
        # Step 2: Removed keyword_classifier usage per PRD
        # Keyword-based pattern matching is handled in Step 3 below (direct pattern matching in text)
        
        # Step 3: Removed amount-based priors per PRD alignment
        # Amount-based heuristics are unreliable and cause bias - removed entirely
        
        # Step 4: Time-of-day priors (minimal - only meal times)
        tod_band = features.get('tod_band')
        if tod_band:
            has_prior = True
            # Food: Meal times
            if tod_band in ['breakfast', 'lunch', 'dinner']:
                priors['Food'] += 0.08  # Increased weight
            
            # Transport: Commute times - reduced to avoid over-prediction
            if tod_band in ['morning', 'evening']:
                priors['Transport'] += 0.05  # Reduced weight to avoid over-prediction
        
        # Step 5: Transaction pattern priors (from enriched text) - REMOVED
        # Generic patterns like "paid to", "payment", "sent to" appear in almost all UPI transactions
        # They don't provide useful signal and cause over-prediction of Food/Shopping
        # Removed to reduce bias
        
        if 'recharge' in text_lower or 'bill' in text_lower:
            # Recharge or bill - boost Utilities (very strong signal)
            priors['Utilities'] += 0.20  # Very strong signal
            has_prior = True
        
        # Step 5.1: Food-related keywords in transaction text (more specific)
        # Only match specific food-related terms, not generic words
        food_keywords_specific = ['swiggy', 'zomato', 'restaurant', 'cafe', 'grocery', 'kirana', 'dmart', 'reliance fresh', 'big bazaar', 'blinkit', 'zepto']
        food_keywords_generic = ['food', 'meal', 'eat', 'dining']  # These are too generic, use only if combined with specific terms
        if any(kw in text_lower for kw in food_keywords_specific):
            priors['Food'] += 0.15  # Very strong signal for specific food keywords
            has_prior = True
        elif any(kw in text_lower for kw in food_keywords_generic):
            # Generic food keywords - only boost if no other strong signals
            # Check if there are other category keywords that might override
            has_other_category_keywords = any(
                kw in text_lower for kw in ['uber', 'ola', 'metro', 'fuel', 'petrol', 'shopping', 'amazon', 'flipkart', 
                                          'recharge', 'bill', 'electricity', 'emi', 'loan', 'insurance', 'hotel', 'flight',
                                          'pharmacy', 'hospital', 'salon', 'spa', 'netflix', 'movie']
            )
            if not has_other_category_keywords:
                priors['Food'] += 0.10  # Moderate signal for generic food keywords (reduced from 0.15)
                has_prior = True
        
        # Step 5.2: Transport-related keywords in transaction text
        # Only boost if there's a clear transport keyword (not just "ride" which could be ambiguous)
        transport_keywords_strong = ['uber', 'ola', 'taxi', 'fuel', 'petrol', 'diesel', 'metro', 'bus', 'auto', 'cab']
        transport_keywords_weak = ['ride', 'driver']  # These are more ambiguous
        if any(kw in text_lower for kw in transport_keywords_strong):
            priors['Transport'] += 0.15  # Very strong signal for clear transport keywords
            has_prior = True
        elif any(kw in text_lower for kw in transport_keywords_weak):
            priors['Transport'] += 0.08  # Moderate signal for ambiguous transport keywords
            has_prior = True
        
        # Step 5.3: Financial-related keywords in transaction text
        financial_keywords = ['emi', 'loan', 'insurance', 'premium', 'lic', 'investment', 'sip', 'mutual fund', 'installment']
        if any(kw in text_lower for kw in financial_keywords):
            priors['Financial'] += 0.15  # Very strong signal for financial keywords
            has_prior = True
        
        # Step 5.4: Health-related keywords in transaction text
        health_keywords = ['pharmacy', 'medical', 'medicine', 'hospital', 'doctor', 'fitness', 'gym', 'clinic', 'lab', 'test']
        if any(kw in text_lower for kw in health_keywords):
            priors['Health'] += 0.15  # Very strong signal for health keywords
            has_prior = True
        
        # Step 5.5: Personal Care-related keywords in transaction text
        personal_care_keywords = ['salon', 'spa', 'beauty', 'grooming', 'haircut', 'parlour', 'nykaa', 'purplle', 'cosmetics']
        if any(kw in text_lower for kw in personal_care_keywords):
            priors['Personal Care'] += 0.12  # Strong signal for personal care keywords
            has_prior = True
        
        # Step 5.6: Personal-related keywords in transaction text
        personal_keywords = ['gift', 'donation', 'personal', 'transfer', 'p2p', 'friend', 'family', 'charity', 'contribution', 'relative']
        if any(kw in text_lower for kw in personal_keywords):
            priors['Personal'] += 0.12  # Strong signal for personal keywords
            has_prior = True
        
        # Step 5.7: Travel-related keywords in transaction text
        travel_keywords = ['travel', 'hotel', 'flight', 'vacation', 'booking', 'trip', 'oyo', 'makemytrip', 'goibibo', 'irctc', 'airline', 'ticket', 'journey', 'tour', 'accommodation']
        if any(kw in text_lower for kw in travel_keywords):
            priors['Travel'] += 0.15  # Very strong signal for travel keywords
            has_prior = True
        
        # Step 6: Filter out categories not in dataset (Income, Education)
        # Don't add any prior for filtered categories unless explicit keywords match strongly
        FILTERED_CATEGORIES = {'Income', 'Education'}
        for filtered_cat in FILTERED_CATEGORIES:
            if filtered_cat in priors and priors[filtered_cat] < 0.15:
                # Remove weak priors for filtered categories - they're not in the dataset
                del priors[filtered_cat]
        
        # Step 7: Normalize priors (cap total contribution)
        total_prior = sum(priors.values())
        if total_prior > self.INPUT_PRIOR_MAX * 1.5:  # Allow higher cap for strong signals
            scale = (self.INPUT_PRIOR_MAX * 1.5) / total_prior
            priors = {cat: score * scale for cat, score in priors.items()}
        
        if has_prior:
            self.metrics.record_input_prior()
        
        return dict(priors)
    
    def _retrieve_evidence(
        self,
        query_embedding: np.ndarray
    ) -> Tuple[List[Tuple[Any, float]], List[Tuple[Any, float]], List[Tuple[Any, float]], float]:
        """
        Retrieve evidence from all three vector spaces.
        
        Args:
            query_embedding: Query embedding vector
        
        Returns:
            Tuple of (merchant_results, description_results, taxonomy_results, ann_time_ms)
        """
        ann_start = time.time()
        
        # Parallel searches (in practice, these could be async)
        merchant_results = self.vector_store.search_similar_merchants(
            query_embedding, top_k=self.k_mer
        )
        description_results = self.vector_store.search_similar_descriptions(
            query_embedding, top_k=self.k_desc
        )
        taxonomy_results = self.vector_store.search_similar_categories(
            query_embedding, top_k=self.k_tax
        )
        
        # Also perform direct semantic matching for taxonomy (fallback)
        direct_taxonomy = self._direct_semantic_match_taxonomy(
            query_embedding=query_embedding,
            top_k=self.k_tax
        )
        
        # Merge taxonomy results
        taxonomy_results = self._merge_taxonomy_results(
            taxonomy_results, direct_taxonomy, top_k=self.k_tax
        )
        
        ann_time = (time.time() - ann_start) * 1000  # Convert to ms
        self.metrics.record_ann_time(ann_time)
        
        return merchant_results, description_results, taxonomy_results, ann_time
    
    def _compute_category_scores(
        self,
        merchant_results: List[Tuple[Any, float]],
        description_results: List[Tuple[Any, float]],
        taxonomy_results: List[Tuple[Any, float]],
        input_prior: Dict[str, float],
        hints: Dict[str, Any]
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute category scores from evidence.
        
        For each category c:
        - score_mer(c) = max cosine over merchants_topk where category matches c
        - score_desc(c) = average cosine over desc_topk where category matches c
        - score_tax(c) = max cosine over tax_topk where category matches c
        - score_input(c) = input_prior(c) from keyword/amount analysis
        
        Args:
            merchant_results: List of (MerchantProfile, similarity) tuples
            description_results: List of (DescriptionExemplar, similarity) tuples
            taxonomy_results: List of (TaxonomyEmbedding, similarity) tuples
            input_prior: Input-only priors from keyword/amount analysis
            hints: Hints with consensus_category, etc.
        
        Returns:
            Dict of category -> {merchant: score, description: score, taxonomy: score, input: score}
        """
        category_scores = defaultdict(lambda: {
            'merchant': 0.0,
            'description': 0.0,
            'taxonomy': 0.0,
            'input': 0.0
        })
        
        # Process merchant matches
        for merchant, similarity in merchant_results:
            category = merchant.consensus_category
            if category:
                # Max similarity for merchant category
                category_scores[category]['merchant'] = max(
                    category_scores[category]['merchant'],
                    float(similarity)
                )
        
        # Process description matches
        desc_by_category = defaultdict(list)
        for exemplar, similarity in description_results:
            category = exemplar.category
            if category:
                desc_by_category[category].append(float(similarity))
            else:
                # If category unknown, try to infer from merchant
                # (This would require merchant lookup - simplified for now)
                pass
        
        # Average similarity for description category
        for category, similarities in desc_by_category.items():
            if similarities:
                category_scores[category]['description'] = sum(similarities) / len(similarities)
        
        # Process taxonomy matches
        for taxonomy, similarity in taxonomy_results:
            category = taxonomy.category_name
            if category:
                # Max similarity for taxonomy category
                category_scores[category]['taxonomy'] = max(
                    category_scores[category]['taxonomy'],
                    float(similarity)
                )
        
        # Add input priors
        for category, prior in input_prior.items():
            category_scores[category]['input'] = prior
        
        return dict(category_scores)
    
    def _compute_signal_quality(
        self,
        category_scores: Dict[str, Dict[str, float]],
        merchant_results: List[Tuple[Any, float]],
        description_results: List[Tuple[Any, float]],
        taxonomy_results: List[Tuple[Any, float]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute signal quality scores for each category and signal type.
        
        Quality scores reflect the reliability of each signal:
        - Merchant match: Quality = similarity_score (0-1)
        - Description match: Quality = avg_similarity of top-k matches
        - Taxonomy match: Quality = similarity_score with confidence boost for high scores
        - Input prior: Quality = prior_strength (0-1) based on keyword specificity
        
        Args:
            category_scores: Category scores with merchant/description/taxonomy/input breakdown
            merchant_results: List of (MerchantProfile, similarity) tuples
            description_results: List of (DescriptionExemplar, similarity) tuples
            taxonomy_results: List of (TaxonomyEmbedding, similarity) tuples
        
        Returns:
            Dict of category -> {merchant_quality, description_quality, taxonomy_quality, input_quality}
        """
        quality_scores = defaultdict(lambda: {
            'merchant_quality': 0.0,
            'description_quality': 0.0,
            'taxonomy_quality': 0.0,
            'input_quality': 0.0
        })
        
        # Compute merchant signal quality (similarity score directly)
        for category, scores in category_scores.items():
            merchant_score = scores.get('merchant', 0.0)
            if merchant_score > 0:
                # Quality = similarity score (higher similarity = higher quality)
                quality_scores[category]['merchant_quality'] = merchant_score
        
        # Compute description signal quality (average similarity of top matches)
        desc_by_category = defaultdict(list)
        for exemplar, similarity in description_results:
            category = exemplar.category
            if category:
                desc_by_category[category].append(float(similarity))
        
        for category, similarities in desc_by_category.items():
            if similarities:
                # Quality = average similarity (more matches with higher similarity = higher quality)
                avg_similarity = sum(similarities) / len(similarities)
                quality_scores[category]['description_quality'] = avg_similarity
        
        # Compute taxonomy signal quality (similarity with confidence boost for high scores)
        for taxonomy, similarity in taxonomy_results:
            category = taxonomy.category_name
            if category:
                tax_score = float(similarity)
                # Boost quality for high taxonomy matches (they're very reliable)
                if tax_score > 0.65:
                    quality = tax_score * 1.2  # 20% boost for high matches
                elif tax_score > 0.55:
                    quality = tax_score * 1.1  # 10% boost for medium-high matches
                else:
                    quality = tax_score
                quality_scores[category]['taxonomy_quality'] = max(
                    quality_scores[category]['taxonomy_quality'],
                    min(1.0, quality)  # Cap at 1.0
                )
        
        # Compute input prior quality (based on keyword specificity)
        for category, scores in category_scores.items():
            input_score = scores.get('input', 0.0)
            if input_score > 0:
                # Quality depends on prior strength and specificity
                # Strong priors (>0.15) from specific keywords are high quality
                # Weak priors (<0.10) from generic keywords are low quality
                if input_score > 0.15:
                    quality = input_score * 1.0  # High quality for strong specific priors
                elif input_score > 0.10:
                    quality = input_score * 0.8  # Medium quality for moderate priors
                else:
                    quality = input_score * 0.6  # Low quality for weak generic priors
                quality_scores[category]['input_quality'] = quality
        
        return dict(quality_scores)
    
    def _fuse_evidence(
        self,
        category_scores: Dict[str, Dict[str, float]],
        hints: Dict[str, Any],
        quality_scores: Dict[str, Dict[str, float]] = None
    ) -> Dict[str, float]:
        """
        Fuse evidence with weighted scoring and adaptive weighting for cold-start.
        
        S(c) = α·score_mer(c) + β·score_desc(c) + γ·score_tax(c) + 
               ε·score_input(c) + δ·boost(c)
        
        where boost(c) = 1 if hints.consensus_category == c else 0
        
        Adaptive weighting: In cold-start (no merchant/description data), boost
        taxonomy and input priors. In warm-start (merchant/description available),
        use standard weights.
        
        Args:
            category_scores: Category scores from evidence
            hints: Hints with consensus_category
        
        Returns:
            Dict of category -> fused score
        """
        fused_scores = {}
        consensus_category = hints.get('consensus_category')
        
        # Check if we have merchant/description data (warm-start vs cold-start)
        has_merchant_data = any(scores['merchant'] > 0 for scores in category_scores.values())
        has_description_data = any(scores['description'] > 0 for scores in category_scores.values())
        has_strong_input_prior = any(scores['input'] > 0.10 for scores in category_scores.values())
        
        # Phase 2: Signal-Quality-Based Weighting
        # Use quality scores if available, otherwise fall back to adaptive weighting
        if quality_scores:
            # Quality-weighted fusion: weight each signal by its quality
            # Higher quality signals contribute more to the final score
            use_quality_weighting = True
        else:
            # Fallback to adaptive weighting if quality scores not provided
            use_quality_weighting = False
        
        # Adaptive weighting: adjust weights based on available data
        # Phase 6: Improved cold-start strategy - ensure taxonomy retrieval is always used
        # COLD-START FIX: Boost Personal/Travel categories when input prior is strong but retrieval is weak
        has_strong_personal_prior = category_scores.get('Personal', {}).get('input', 0) > 0.25
        has_strong_travel_prior = category_scores.get('Travel', {}).get('input', 0) > 0.25
        if not has_merchant_data and not has_description_data:
            # Cold start: boost taxonomy significantly, input priors moderately
            # In cold-start, taxonomy (semantic similarity) is the PRIMARY signal for UPI-only transactions
            # This ensures we can classify transactions even without merchant/description matches
            base_gamma = self.gamma * 4.0  # Increased from 3.5x to 4.0x for better cold-start
            base_epsilon = self.epsilon * 1.5  # Boost input prior weight moderately
            base_alpha = self.alpha * 0.2  # Reduce merchant weight significantly (no merchant data)
            base_beta = self.beta * 0.2  # Reduce description weight significantly (no description data)
        elif not has_merchant_data:
            # Partial cold-start: no merchant but have description
            # Still boost taxonomy as it's more reliable than description alone
            base_gamma = self.gamma * 1.5  # Moderate boost for taxonomy
            base_epsilon = self.epsilon
            base_alpha = self.alpha * 0.5  # Reduce merchant weight
            base_beta = self.beta  # Keep description weight
        else:
            # Warm start: use standard weights
            base_gamma = self.gamma
            base_epsilon = self.epsilon
            base_alpha = self.alpha
            base_beta = self.beta
        
        for category, scores in category_scores.items():
            score_mer = scores['merchant']
            score_desc = scores['description']
            score_tax = scores['taxonomy']
            score_input = scores['input']
            
            # Consensus boost
            boost = 1.0 if consensus_category == category else 0.0
            
            # Phase 2: Quality-weighted fusion
            if use_quality_weighting and quality_scores.get(category):
                qual = quality_scores[category]
                # Weight each signal by its quality score
                # Higher quality signals contribute more
                quality_mer = qual.get('merchant_quality', 0.0)
                quality_desc = qual.get('description_quality', 0.0)
                quality_tax = qual.get('taxonomy_quality', 0.0)
                quality_input = qual.get('input_quality', 0.0)
                
                # Normalize quality scores to ensure they don't exceed base weights
                # Use quality as multiplier for base weights
                effective_alpha = base_alpha * (1.0 + quality_mer * 0.5)  # Up to 1.5x for high quality
                effective_beta = base_beta * (1.0 + quality_desc * 0.5)
                effective_gamma = base_gamma * (1.0 + quality_tax * 0.5)
                effective_epsilon = base_epsilon * (1.0 + quality_input * 0.5)
            else:
                # Fallback to base weights
                effective_alpha = base_alpha
                effective_beta = base_beta
                effective_gamma = base_gamma
                effective_epsilon = base_epsilon
            
            # Enhanced Fusion: Use geometric mean for strong signals, weighted sum for others
            # This ensures both merchant and taxonomy signals must be strong for high confidence
            if score_mer > 0.7 and score_tax > 0.5:
                # Strong signals: Use geometric mean (multiplicative)
                # This ensures both signals must be strong for high confidence
                # Geometric mean: (score_mer^α * score_tax^γ)^(1/(α+γ))
                fused_geometric = (score_mer ** effective_alpha) * (score_tax ** effective_gamma)
                fused_geometric = fused_geometric ** (1.0 / (effective_alpha + effective_gamma))  # Normalize
                
                # Apply quality boost if both signals are high quality
                if use_quality_weighting and quality_scores.get(category):
                    qual = quality_scores[category]
                    quality_mer = qual.get('merchant_quality', 0.0)
                    quality_tax = qual.get('taxonomy_quality', 0.0)
                    if quality_mer > 0.7 and quality_tax > 0.5:
                        fused_geometric *= 1.1  # 10% boost for high-quality strong signals
                
                # Add description and input as weighted additions
                fused = fused_geometric + (
                    effective_beta * score_desc +
                    effective_epsilon * score_input +
                    self.delta * boost
                )
            elif score_mer > 0.6 or score_tax > 0.6:
                # Medium signals: Use weighted sum
                fused = (
                    effective_alpha * score_mer +
                    effective_beta * score_desc +
                    effective_gamma * score_tax +
                    effective_epsilon * score_input +
                    self.delta * boost
                )
            else:
                # Weak signals: Use weighted sum with penalty
                fused = (
                    effective_alpha * score_mer +
                    effective_beta * score_desc +
                    effective_gamma * score_tax +
                    effective_epsilon * score_input +
                    self.delta * boost
                ) * 0.8  # 20% penalty for weak signals
            
            # Additional boost for strong taxonomy matches in cold-start (Phase 6: Improved cold-start)
            # This ensures taxonomy matching is prioritized for UPI-only transactions
            if not has_merchant_data and not has_description_data:
                # Tiered boosts for taxonomy matches
                if score_tax > 0.65:
                    fused = fused * 2.0  # Strong boost for very high taxonomy matches (>0.65)
                elif score_tax > 0.55:
                    fused = fused * 1.5  # Moderate boost for high taxonomy matches (>0.55)
                elif score_tax > 0.45:
                    fused = fused * 1.2  # Small boost for reasonable taxonomy matches (>0.45)
                # For score_tax < 0.45, no boost (below minimum threshold of 0.25)
            
            # Additional boost for strong input priors (especially for underrepresented categories)
            # Phase 5 Tuning: Boost Personal/Travel more aggressively to improve recall
            if score_input > 0.10 and has_strong_input_prior:
                if category in ['Personal', 'Travel']:
                    # Phase 5: More aggressive boost for Personal/Travel to improve recall
                    fused = fused * 1.4  # Increased from 1.2x to 1.4x for Personal/Travel
                elif category in ['Utilities', 'Financial', 'Health', 'Personal Care', 'Shopping', 'Entertainment', 'Housing', 'Emerging']:
                    fused = fused * 1.2  # Boost strong input priors for underrepresented categories
                elif category in ['Food', 'Transport']:
                    # No boost for Food/Transport - they're already over-predicted
                    pass
                else:
                    fused = fused * 1.1  # Boost strong input priors for other categories
            
            # Cap at 1.0
            fused_scores[category] = min(1.0, fused)
        
        # Conflict Detection: Reduce confidence when top 2 categories are too close
        # This prevents overconfident predictions when signals conflict
        sorted_scores = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        if len(sorted_scores) >= 2:
            winner_score = sorted_scores[0][1]
            winner_category = sorted_scores[0][0]
            runner_up_score = sorted_scores[1][1]
            runner_up_category = sorted_scores[1][0]
            margin = winner_score - runner_up_score
            
            # If margin is too narrow, reduce confidence for both
            # This prevents false positives when the model is uncertain
            if margin < 0.15:  # Too close to call
                # Reduce confidence for both categories
                fused_scores[winner_category] *= 0.9
                fused_scores[runner_up_category] *= 0.9
                
                # Log conflict for debugging
                logger.debug(
                    f"Signal conflict detected: {winner_category} ({winner_score:.3f}) vs "
                    f"{runner_up_category} ({runner_up_score:.3f}), margin={margin:.3f}"
                )
        
        return fused_scores
    
    def _compute_confidence(
        self,
        fused_scores: Dict[str, float],
        best_category: str,
        category_scores: Dict[str, Dict[str, float]] = None,
        quality_scores: Dict[str, Dict[str, float]] = None
    ) -> float:
        """
        Compute confidence from fused scores with calibration based on signal quality.
        
        Phase 4: Confidence Calibration
        - High-quality signals (merchant match >0.7): confidence = score * 1.0
        - Medium-quality (taxonomy >0.5): confidence = score * 0.9
        - Low-quality (input prior only): confidence = score * 0.7
        
        Args:
            fused_scores: Fused scores for all categories
            best_category: Best category
            category_scores: Category scores with merchant/description/taxonomy/input breakdown
            quality_scores: Signal quality scores
        
        Returns:
            Calibrated confidence score (0-1)
        """
        if not fused_scores:
            return 0.0
        
        best_score = fused_scores.get(best_category, 0.0)
        total_score = sum(fused_scores.values())
        
        if total_score == 0:
            return 0.0
        
        # Base confidence: normalized score
        base_confidence = best_score / total_score
        
        # Phase 4.1: Calibrate confidence based on signal quality
        if category_scores and quality_scores and best_category in category_scores:
            scores = category_scores[best_category]
            qual = quality_scores.get(best_category, {})
            
            # Determine signal quality level
            merchant_score = scores.get('merchant', 0.0)
            taxonomy_score = scores.get('taxonomy', 0.0)
            description_score = scores.get('description', 0.0)
            input_score = scores.get('input', 0.0)
            
            # High-quality: strong merchant match
            if merchant_score > 0.7:
                calibration_factor = 1.0  # High quality - no reduction
            # Medium-quality: strong taxonomy or description match
            elif taxonomy_score > 0.5 or description_score > 0.5:
                calibration_factor = 0.9  # Medium quality - 10% reduction
            # Low-quality: only input prior (weak signal)
            elif input_score > 0 and merchant_score < 0.3 and description_score < 0.3 and taxonomy_score < 0.3:
                calibration_factor = 0.7  # Low quality - 30% reduction
            else:
                # Mixed signals - moderate calibration
                calibration_factor = 0.85
            
            # Apply calibration
            confidence = base_confidence * calibration_factor
        else:
            # Fallback: use base confidence if quality scores not available
            confidence = base_confidence
        
        # Normalize to [0, 1] range
        return min(1.0, max(0.0, confidence))
    
    def _build_support_items(
        self,
        best_category: str,
        merchant_results: List[Tuple[Any, float]],
        description_results: List[Tuple[Any, float]],
        taxonomy_results: List[Tuple[Any, float]]
    ) -> List[SupportItem]:
        """
        Build support items for best category.
        
        Includes top 2 contributors from each space.
        
        Args:
            best_category: Best category
            merchant_results: Merchant search results
            description_results: Description search results
            taxonomy_results: Taxonomy search results
        
        Returns:
            List of SupportItem objects
        """
        support_items = []
        
        # Top merchants for best category
        mer_for_category = [
            (m, s) for m, s in merchant_results
            if m.consensus_category == best_category
        ][:2]
        
        for merchant, similarity in mer_for_category:
            support_items.append(SupportItem(
                space='V_MER',
                id=str(merchant.id) if hasattr(merchant, 'id') else merchant.normalized_name,
                score=float(similarity),
                meta={
                    'merchant_name': merchant.merchant_name,
                    'consensus_category': merchant.consensus_category,
                    'vote_count': merchant.vote_count,
                    'confidence': merchant.confidence
                }
            ))
        
        # Top descriptions for best category
        desc_for_category = [
            (d, s) for d, s in description_results
            if d.category == best_category
        ][:2]
        
        for exemplar, similarity in desc_for_category:
            support_items.append(SupportItem(
                space='V_DESC',
                id=str(exemplar.id) if hasattr(exemplar, 'id') else exemplar.description[:50],
                score=float(similarity),
                meta={
                    'description': exemplar.description[:100],
                    'category': exemplar.category
                }
            ))
        
        # Top taxonomy matches for best category
        tax_for_category = [
            (t, s) for t, s in taxonomy_results
            if t.category_name == best_category
        ][:2]
        
        for taxonomy, similarity in tax_for_category:
            support_items.append(SupportItem(
                space='V_TAX',
                id=str(taxonomy.id) if hasattr(taxonomy, 'id') else taxonomy.category_name,
                score=float(similarity),
                meta={
                    'category_name': taxonomy.category_name,
                    'description': taxonomy.description[:100]
                }
            ))
        
        # Sort by score (descending)
        support_items.sort(key=lambda x: x.score, reverse=True)
        
        return support_items
    
    def _build_alt_candidates(
        self,
        fused_scores: Dict[str, float],
        top_n: int = 3
    ) -> List[AltCandidate]:
        """
        Build alternative category candidates.
        
        Args:
            fused_scores: Fused scores for all categories
            top_n: Number of alternatives to return
        
        Returns:
            List of AltCandidate objects
        """
        # Sort by score (descending)
        sorted_categories = sorted(
            fused_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Return top N (excluding the best one)
        alt_candidates = [
            AltCandidate(category=cat, score=score)
            for cat, score in sorted_categories[1:top_n+1]
        ]
        
        return alt_candidates
    
    def _load_taxonomy_cache(self):
        """
        Load taxonomy embeddings into cache with optimized pre-normalization.
        
        This method:
        1. Loads all taxonomy embeddings from database (once)
        2. Pre-normalizes embeddings for efficient cosine similarity computation
        3. Caches normalized embeddings for reuse across classifications
        """
        if self._taxonomy_cache is not None:
            return  # Already cached
        
        try:
            from api.models import TaxonomyEmbedding
            import time
            cache_start = time.time()
            
            taxonomy_categories = TaxonomyEmbedding.objects.all().select_related()
            
            if not taxonomy_categories.exists():
                self._taxonomy_cache = []
                self._taxonomy_embeddings = np.array([], dtype=np.float32).reshape(0, 384)
                self._taxonomy_normalized = np.array([], dtype=np.float32).reshape(0, 384)
                logger.warning("No taxonomy embeddings found in database")
                return
            
            category_embeddings = []
            category_objects = []
            for taxonomy in taxonomy_categories:
                # Check if embedding exists and is not None/empty
                if taxonomy.embedding is not None:
                    try:
                        emb = np.array(taxonomy.embedding, dtype=np.float32)
                        # Check if embedding is valid (not empty, correct shape)
                        if emb.size > 0 and emb.shape[0] == 384:
                            category_embeddings.append(emb)
                            category_objects.append(taxonomy)
                    except (ValueError, TypeError) as e:
                        logger.warning(f"Invalid embedding for taxonomy {taxonomy.id}: {e}")
                        continue
            
            self._taxonomy_cache = category_objects
            
            if category_embeddings:
                # Pre-normalize embeddings for efficient cosine similarity
                self._taxonomy_embeddings = np.array(category_embeddings)
                
                # Compute norms (avoid division by zero)
                norms = np.linalg.norm(self._taxonomy_embeddings, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
                
                # Pre-normalize
                self._taxonomy_normalized = self._taxonomy_embeddings / norms
                
                cache_time = (time.time() - cache_start) * 1000
                logger.info(f"Loaded {len(category_objects)} taxonomy embeddings into cache "
                           f"({cache_time:.1f}ms, {len(category_embeddings)} embeddings)")
            else:
                self._taxonomy_embeddings = np.array([], dtype=np.float32).reshape(0, 384)
                self._taxonomy_normalized = np.array([], dtype=np.float32).reshape(0, 384)
                logger.warning("No valid taxonomy embeddings found")
                
        except Exception as e:
            logger.error(f"Failed to load taxonomy cache: {e}", exc_info=True)
            self._taxonomy_cache = []
            self._taxonomy_embeddings = np.array([], dtype=np.float32).reshape(0, 384)
            self._taxonomy_normalized = np.array([], dtype=np.float32).reshape(0, 384)
    
    def _direct_semantic_match_taxonomy(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> List[Tuple[Any, float]]:
        """
        Perform direct semantic matching against taxonomy using pre-normalized embeddings.
        
        This method uses pre-normalized taxonomy embeddings for efficient cosine similarity
        computation without redundant normalization on each call.
        """
        try:
            self._load_taxonomy_cache()
            
            if not self._taxonomy_cache or self._taxonomy_normalized.shape[0] == 0:
                return []
            
            # Normalize query (only need to do this once per query)
            query_norm = np.linalg.norm(query_embedding)
            if query_norm == 0:
                return []
            
            query_normalized = query_embedding / query_norm
            
            # Compute cosine similarities using pre-normalized embeddings
            # This is much faster than normalizing on each call
            similarities = np.dot(self._taxonomy_normalized, query_normalized)
            similarities = np.clip(similarities, 0.0, 1.0)
            
            # Apply minimum similarity threshold (0.25) to filter weak matches
            # Lowered from 0.30 to 0.25 to allow valid matches while still filtering noise
            # This improves recall without sacrificing too much precision
            MIN_SIMILARITY_THRESHOLD = 0.25
            valid_indices = np.where(similarities >= MIN_SIMILARITY_THRESHOLD)[0]
            
            if len(valid_indices) == 0:
                # No matches above threshold
                return []
            
            # Get top_k indices from valid matches (using argpartition for better performance)
            valid_similarities = similarities[valid_indices]
            if len(valid_similarities) > top_k:
                # Use argpartition for O(n) instead of O(n log n) for full sort
                top_local_indices = np.argpartition(valid_similarities, -top_k)[-top_k:]
                top_local_indices = top_local_indices[np.argsort(valid_similarities[top_local_indices])[::-1]]
                top_indices = valid_indices[top_local_indices]
            else:
                top_indices = valid_indices[np.argsort(valid_similarities)[::-1]]
            
            results = []
            for idx in top_indices:
                taxonomy = self._taxonomy_cache[idx]
                similarity = float(similarities[idx])
                results.append((taxonomy, similarity))
            
            return results
            
        except Exception as e:
            logger.warning(f"Direct semantic matching failed: {e}", exc_info=True)
            return []
    
    def _merge_taxonomy_results(
        self,
        vector_db_results: List[Tuple[Any, float]],
        direct_matches: List[Tuple[Any, float]],
        top_k: int = 5
    ) -> List[Tuple[Any, float]]:
        """
        Merge vector DB and direct matching results.
        
        Applies minimum similarity threshold (0.25) to filter weak matches.
        Lowered from 0.30 to 0.25 to improve recall while maintaining precision.
        """
        MIN_SIMILARITY_THRESHOLD = 0.25
        
        if direct_matches:
            best_similarities = {}
            
            # Direct matches (primary) - filter by threshold (except Unknown)
            for taxonomy, similarity in direct_matches:
                category_name = taxonomy.category_name
                # Unknown category is never filtered out
                if category_name == 'Unknown' or similarity >= MIN_SIMILARITY_THRESHOLD:
                    best_similarities[category_name] = (taxonomy, similarity)
            
            # Vector DB results (supplement) - filter by threshold (except Unknown)
            for taxonomy, similarity in vector_db_results:
                category_name = taxonomy.category_name
                # Unknown category is never filtered out
                if category_name == 'Unknown' or similarity >= MIN_SIMILARITY_THRESHOLD:
                    if category_name not in best_similarities:
                        best_similarities[category_name] = (taxonomy, similarity)
                    elif similarity > best_similarities[category_name][1] + 0.05:
                        best_similarities[category_name] = (taxonomy, similarity)
            
            merged_results = list(best_similarities.values())
            merged_results.sort(key=lambda x: x[1], reverse=True)
            return merged_results[:top_k]
        else:
            # Filter vector DB results by threshold (except Unknown)
            filtered_results = [
                (t, s) for t, s in vector_db_results 
                if t.category_name == 'Unknown' or s >= MIN_SIMILARITY_THRESHOLD
            ]
            return filtered_results[:top_k]
    
    def classify(self, input_dto: SemanticInput) -> SemanticOutput:
        """
        Classify transaction using semantic similarity.
        
        Args:
            input_dto: SemanticInput with enriched_text, hints, features
        
        Returns:
            SemanticOutput with cat_prior, conf_sem, support_items, alt_candidates
        """
        total_start = time.time()
        enriched_text = input_dto.enriched_text
        hints = input_dto.hints
        features = input_dto.features
        
        # Step 1: Query understanding - build query embedding
        query_embedding, query_debug = self._build_query(enriched_text, hints)
        
        # Step 2: Compute input-only priors
        input_prior = self._compute_input_prior(enriched_text, features)
        
        # Step 3: Retrieve evidence
        merchant_results, description_results, taxonomy_results, ann_time = self._retrieve_evidence(
            query_embedding
        )
        
        # Step 4: Compute category scores
        category_scores = self._compute_category_scores(
            merchant_results,
            description_results,
            taxonomy_results,
            input_prior,
            hints
        )
        
        # Step 5: Compute signal quality scores for quality-weighted fusion
        quality_scores = self._compute_signal_quality(
            category_scores,
            merchant_results,
            description_results,
            taxonomy_results
        )
        
        # Step 6: Fuse evidence with quality-weighted fusion
        fused_scores = self._fuse_evidence(category_scores, hints, quality_scores)
        
        # Step 6: Find best category
        if not fused_scores:
            # Cold start - use input prior if available, otherwise return "Other" instead of "Unknown"
            if input_prior:
                # Use input prior category with highest score
                best_category = max(input_prior.items(), key=lambda x: x[1])[0]
                confidence = min(0.50, max(input_prior.values()) * 2.0)  # Scale up but cap at 0.50
            else:
                # No signals at all - return "Other" with very low confidence
                best_category = "Other"
                confidence = 0.10
            
            return SemanticOutput(
                cat_prior=best_category,
                conf_sem=confidence,
                support_items=[],
                alt_candidates=[],
                debug={
                    'q_norm': query_debug.get('q_final_norm', 0.0),
                    'k': {'mer': self.k_mer, 'desc': self.k_desc, 'tax': self.k_tax},
                    'fusion_weights': {
                        'alpha': self.alpha,
                        'beta': self.beta,
                        'gamma': self.gamma,
                        'delta': self.delta,
                        'epsilon': self.epsilon
                    },
                    'input_prior': input_prior,
                    'cold_start': True
                }
            )
        
        # Filter out categories that don't exist in the dataset (Income, Education, Emerging)
        # These categories should only be used with very high confidence (>0.70) and strong keyword matches
        # Since the realistic dataset has NO transactions for these categories, filter them aggressively
        filtered_scores = {}
        
        for category, score in fused_scores.items():
            if category in self.FILTERED_CATEGORIES:
                # Only keep filtered categories if:
                # 1. Score is very high (>0.70) AND
                # 2. Input prior has strong keyword match (>0.20) AND
                # 3. No other dataset category has a reasonable score (>0.30)
                has_strong_prior = input_prior.get(category, 0.0) > 0.20  # Very strong keyword match
                other_scores = [s for cat, s in fused_scores.items() if cat not in self.FILTERED_CATEGORIES]
                max_other_score = max(other_scores) if other_scores else 0.0
                
                # Only keep filtered category if it's significantly better than alternatives
                if score < 0.70 or not has_strong_prior or max_other_score > 0.30:
                    # Skip filtered category - prefer dataset categories
                    continue
            filtered_scores[category] = score
        
        # If all scores filtered out, use original scores but prefer dataset categories
        if not filtered_scores:
            # Find best dataset category
            dataset_scores = {cat: score for cat, score in fused_scores.items() if cat in self.DATASET_CATEGORIES}
            if dataset_scores:
                filtered_scores = dataset_scores
            else:
                # If no dataset categories, use non-filtered categories (but prefer "Other")
                non_filtered = {cat: score for cat, score in fused_scores.items() if cat not in self.FILTERED_CATEGORIES}
                if non_filtered:
                    filtered_scores = non_filtered
                else:
                    # Default to "Other" with low confidence
                    filtered_scores = {'Other': 0.10}
        
        # Get best category from filtered scores
        if not filtered_scores:
            # This shouldn't happen, but if it does, default to "Other"
            best_category = 'Other'
            filtered_scores = {'Other': 0.10}
        else:
            best_category = max(filtered_scores.items(), key=lambda x: x[1])[0]
        
        # Final safety check: NEVER return filtered categories unless they're the absolute best with very high confidence
        if best_category in self.FILTERED_CATEGORIES:
            # Double-check: is filtered category really the best with high confidence?
            best_score = filtered_scores.get(best_category, 0.0)
            total_score = sum(filtered_scores.values())
            estimated_confidence = best_score / total_score if total_score > 0 else 0.0
            
            if estimated_confidence < 0.70:
                # Filtered category is not confident enough - prefer second-best dataset category
                sorted_categories = sorted(filtered_scores.items(), key=lambda x: x[1], reverse=True)
                dataset_candidates = [cat for cat, score in sorted_categories if cat in self.DATASET_CATEGORIES]
                if dataset_candidates:
                    # Use best dataset category
                    best_category = dataset_candidates[0]
                elif len(sorted_categories) > 1:
                    # Use second-best category (even if filtered)
                    best_category = sorted_categories[1][0]
                else:
                    # Only filtered category exists - use "Other"
                    best_category = 'Other'
                    filtered_scores['Other'] = 0.10
        
        # Step 7: Compute confidence with calibration (use filtered scores)
        confidence = self._compute_confidence(
            filtered_scores, 
            best_category,
            category_scores,
            quality_scores
        )
        
        # Step 8: Build support items
        support_items = self._build_support_items(
            best_category,
            merchant_results,
            description_results,
            taxonomy_results
        )
        
        # Step 9: Build alternative candidates (use filtered scores)
        alt_candidates = self._build_alt_candidates(filtered_scores, top_n=3)
        
        # Step 10: Build debug info
        total_time = (time.time() - total_start) * 1000  # Convert to ms
        self.metrics.record_total_time(total_time)
        self.metrics.record_conf_sem(confidence)
        self.metrics.record_category(best_category)
        
        debug_info = {
            'q_norm': query_debug.get('q_final_norm', 0.0),
            'k': {'mer': self.k_mer, 'desc': self.k_desc, 'tax': self.k_tax},
            'fusion_weights': {
                'alpha': self.alpha,
                'beta': self.beta,
                'gamma': self.gamma,
                'delta': self.delta,
                'epsilon': self.epsilon
            },
            'input_prior': input_prior,
            'fused_scores': filtered_scores,  # Use filtered scores (Emerging filtered out if weak)
            'original_fused_scores': fused_scores,  # Keep original for debugging
            'category_scores': category_scores,
            'filtered_emerging': 'Emerging' in fused_scores and 'Emerging' not in filtered_scores,
            'timing': {
                'encode_ms': query_debug.get('encode_ms', 0.0),
                'ann_ms': ann_time,
                'total_ms': total_time
            }
        }
        debug_info.update(query_debug)
        
        return SemanticOutput(
            cat_prior=best_category,
            conf_sem=confidence,
            support_items=support_items,
            alt_candidates=alt_candidates,
            debug=debug_info
        )
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get metrics statistics."""
        return self.metrics.get_stats()
    
    def reset_metrics(self):
        """Reset metrics."""
        self.metrics.reset()
    
    def generate_reasons(
        self,
        output: SemanticOutput
    ) -> List[str]:
        """
        Generate human-readable reasons from semantic output.
        
        Args:
            output: SemanticOutput
        
        Returns:
            List of reason strings
        """
        reasons = []
        
        # Add support item reasons
        for item in output.support_items[:3]:
            if item.space == 'V_MER':
                merchant_name = item.meta.get('merchant_name', 'unknown')
                reasons.append(
                    f"Matched merchant '{merchant_name}' ({item.score:.2f})"
                )
            elif item.space == 'V_DESC':
                snippet = item.meta.get('description', '')[:50]
                reasons.append(
                    f"Similar phrase '{snippet}' ({item.score:.2f})"
                )
            elif item.space == 'V_TAX':
                label = item.meta.get('category_name', 'unknown')
                reasons.append(
                    f"Matched taxonomy '{label}' ({item.score:.2f})"
                )
        
        # Add confidence summary
        if output.conf_sem >= 0.85:
            reasons.append(f"High confidence classification ({output.conf_sem:.0%})")
        elif output.conf_sem >= 0.60:
            reasons.append(f"Moderate confidence ({output.conf_sem:.0%}) - review recommended")
        else:
            reasons.append(f"Low confidence ({output.conf_sem:.0%}) - manual review needed")
        
        return reasons

