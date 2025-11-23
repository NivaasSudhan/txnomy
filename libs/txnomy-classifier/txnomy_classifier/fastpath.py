"""
FastPath Classifier - Fast path for known merchants.
Checks cache and database before falling back to ML pipeline.
"""
from typing import Dict, Any, Optional
from .interfaces import IClassifier, ICache, IDataStore
from .components.utils import normalize_merchant_name, extract_merchant_from_description


class FastPathClassifier(IClassifier):
    """
    Fast path classifier that checks cache and database for known merchants.
    Falls back to ML pipeline if merchant is unknown.
    
    This achieves <140ms P50 latency for known merchants.
    """
    
    def __init__(
        self,
        fallback_classifier: Optional[IClassifier] = None,
        cache: Optional[ICache] = None,
        data_store: Optional[IDataStore] = None
    ):
        """
        Initialize fast path classifier.
        
        Args:
            fallback_classifier: Classifier to use if fast path misses
            cache: Cache adapter (ICache interface)
            data_store: Data store adapter (IDataStore interface)
        """
        self.fallback_classifier = fallback_classifier
        self.cache = cache
        self.data_store = data_store
    
    def classify(self, transaction_string: str, **kwargs) -> Dict[str, Any]:
        """
        Classify transaction using fast path if possible.
        
        Flow:
        1. Extract merchant name from transaction
        2. Normalize name
        3. Check cache
        4. If miss, check data store
        5. If found, cache and return
        6. If not found, fall back to ML pipeline
        
        Args:
            transaction_string: Transaction description
            **kwargs: Optional parameters
        
        Returns:
            Classification result dict
        """
        # Step 1 & 2: Extract and normalize merchant name
        merchant_name = extract_merchant_from_description(transaction_string)
        normalized_name = normalize_merchant_name(merchant_name)
        
        if not normalized_name:
            # Can't extract merchant, go to ML
            if self.fallback_classifier:
                return self.fallback_classifier.classify(transaction_string, **kwargs)
            return self._default_result(transaction_string)
        
        # Step 3: Check cache (FAST!)
        if self.cache:
            cached_result = self.cache.get_merchant_category(normalized_name)
            if cached_result:
                # Cache hit! Return immediately
                return {
                    'category': cached_result['category'],
                    'confidence': cached_result['confidence'],
                    'reasons': [
                        f"Known merchant: {merchant_name}",
                        f"Confirmed by {cached_result.get('vote_count', 0)} users",
                        "Retrieved from cache (fast path)",
                    ],
                    'sub_category': None,
                    'decision': 'AUTO' if cached_result['confidence'] >= 0.85 else 'SUGGEST',
                    'source': 'cache'
                }
        
        # Step 4: Check data store
        if self.data_store:
            merchant_data = self.data_store.get_merchant_profile(normalized_name)
            if merchant_data:
                # Found in data store! Cache and return
                if self.cache:
                    self.cache.set_merchant_category(
                        normalized_name=normalized_name,
                        category=merchant_data['consensus_category'],
                        confidence=merchant_data['confidence'],
                        vote_count=merchant_data.get('vote_count', 0)
                    )
                
                return {
                    'category': merchant_data['consensus_category'],
                    'confidence': merchant_data['confidence'],
                    'reasons': [
                        f"Known merchant: {merchant_name}",
                        f"Confirmed by {merchant_data.get('vote_count', 0)} users",
                        "Retrieved from data store (fast path)",
                    ],
                    'sub_category': None,
                    'decision': 'AUTO' if merchant_data['confidence'] >= 0.85 else 'SUGGEST',
                    'source': 'data_store'
                }
        
        # Step 5: Fast path miss, fall back to ML
        if self.fallback_classifier:
            return self.fallback_classifier.classify(transaction_string, **kwargs)
        
        return self._default_result(transaction_string)
    
    def classify_batch(self, transactions: list, **kwargs) -> list:
        """
        Classify batch of transactions using fast path optimization.
        
        Args:
            transactions: List of transaction strings
            **kwargs: Optional parameters
        
        Returns:
            List of classification results
        """
        results = []
        ml_needed = []
        ml_indices = []
        
        # Try fast path for each transaction
        for idx, txn in enumerate(transactions):
            merchant_name = extract_merchant_from_description(txn)
            normalized_name = normalize_merchant_name(merchant_name)
            
            if normalized_name:
                # Check cache
                if self.cache:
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
                
                # Check data store
                if self.data_store:
                    merchant_data = self.data_store.get_merchant_profile(normalized_name)
                    if merchant_data:
                        # Fast path hit
                        if self.cache:
                            self.cache.set_merchant_category(
                                normalized_name=normalized_name,
                                category=merchant_data['consensus_category'],
                                confidence=merchant_data['confidence'],
                                vote_count=merchant_data.get('vote_count', 0)
                            )
                        results.append({
                            'category': merchant_data['consensus_category'],
                            'confidence': merchant_data['confidence'],
                            'reasons': [f"Known merchant (data store)"],
                            'source': 'data_store',
                            'decision': 'AUTO' if merchant_data['confidence'] >= 0.85 else 'SUGGEST',
                        })
                        continue
            
            # Fast path miss, need ML
            ml_needed.append(txn)
            ml_indices.append(idx)
            results.append(None)  # Placeholder
        
        # Batch process ML misses
        if ml_needed and self.fallback_classifier:
            ml_results = self.fallback_classifier.classify_batch(ml_needed, **kwargs)
            for idx, ml_result in zip(ml_indices, ml_results):
                results[idx] = ml_result
        else:
            # No fallback, use default
            for idx in ml_indices:
                results[idx] = self._default_result(ml_needed[ml_indices.index(idx)])
        
        return results
    
    def _default_result(self, transaction_string: str) -> Dict[str, Any]:
        """Default result when fast path misses and no fallback."""
        return {
            'category': 'Other',
            'confidence': 0.5,
            'reasons': ['Fast path miss, no fallback classifier'],
            'decision': 'ASK',
            'source': 'fastpath_default'
        }

