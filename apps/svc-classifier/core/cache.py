"""
Cache wrapper for Redis operations.
Provides simple get/set interface with TTL management.
"""
from django.core.cache import cache
from typing import Optional, Any
import hashlib
import json


class CacheManager:
    """
    Manages caching for various TXNomy components.
    Each cache type has a different prefix and TTL.
    """
    
    # Cache key prefixes (for organization)
    PREFIX_MERCHANT = "merchant"      # merchant:{normalized_name}
    PREFIX_NER = "ner"                # ner:{hash}
    PREFIX_EMBEDDING = "embedding"    # embedding:{hash}
    PREFIX_SEMANTIC = "semantic"      # semantic:{hash}
    
    # TTLs (in seconds)
    TTL_MERCHANT = 3600      # 1 hour (merchants don't change often)
    TTL_NER = 3600           # 1 hour (NER results stable)
    TTL_EMBEDDING = 3600     # 1 hour (embeddings don't change)
    TTL_SEMANTIC = 1800      # 30 min (semantic results may update)
    
    @staticmethod
    def _make_key(prefix: str, identifier: str) -> str:
        """
        Create a cache key with prefix.
        Example: "merchant:starbucks" or "ner:abc123"
        """
        return f"{prefix}:{identifier}"
    
    @staticmethod
    def _hash_text(text: str) -> str:
        """
        Create a short hash of text for cache keys.
        Uses MD5 (fast, collision-resistant enough for cache).
        """
        return hashlib.md5(text.encode('utf-8')).hexdigest()[:16]
    
    # --- Merchant Cache ---
    
    @classmethod
    def get_merchant_category(cls, normalized_name: str) -> Optional[dict]:
        """
        Get cached merchant category by normalized name.
        
        Args:
            normalized_name: Lowercase, stripped merchant name
        
        Returns:
            Dict with {category, confidence, vote_count} or None if not cached
        """
        key = cls._make_key(cls.PREFIX_MERCHANT, normalized_name)
        return cache.get(key)
    
    @classmethod
    def set_merchant_category(
        cls, 
        normalized_name: str, 
        category: str, 
        confidence: float,
        vote_count: int
    ) -> None:
        """
        Cache a merchant's category.
        
        Args:
            normalized_name: Lowercase, stripped merchant name
            category: Consensus category
            confidence: Confidence score (0-1)
            vote_count: Number of confirmations
        """
        key = cls._make_key(cls.PREFIX_MERCHANT, normalized_name)
        value = {
            'category': category,
            'confidence': confidence,
            'vote_count': vote_count,
        }
        cache.set(key, value, timeout=cls.TTL_MERCHANT)
    
    @classmethod
    def invalidate_merchant(cls, normalized_name: str) -> None:
        """
        Remove merchant from cache (e.g., after category update).
        """
        key = cls._make_key(cls.PREFIX_MERCHANT, normalized_name)
        cache.delete(key)
    
    # --- NER Cache (will implement later) ---
    
    @classmethod
    def get_ner_result(cls, text: str) -> Optional[dict]:
        """Get cached NER extraction result."""
        key = cls._make_key(cls.PREFIX_NER, cls._hash_text(text))
        return cache.get(key)
    
    @classmethod
    def set_ner_result(cls, text: str, result: dict) -> None:
        """Cache NER extraction result."""
        key = cls._make_key(cls.PREFIX_NER, cls._hash_text(text))
        cache.set(key, result, timeout=cls.TTL_NER)
    
    # --- Embedding Cache (will implement later) ---
    
    @classmethod
    def get_embedding(cls, text: str) -> Optional[list]:
        """Get cached embedding vector."""
        key = cls._make_key(cls.PREFIX_EMBEDDING, cls._hash_text(text))
        cached = cache.get(key)
        if cached:
            return json.loads(cached)  # Deserialize list
        return None
    
    @classmethod
    def set_embedding(cls, text: str, embedding: list) -> None:
        """Cache embedding vector."""
        key = cls._make_key(cls.PREFIX_EMBEDDING, cls._hash_text(text))
        cache.set(key, json.dumps(embedding), timeout=cls.TTL_EMBEDDING)
    
    # --- Semantic Cache (will implement later) ---
    
    @classmethod
    def get_semantic_result(cls, text: str) -> Optional[dict]:
        """Get cached semantic search result."""
        key = cls._make_key(cls.PREFIX_SEMANTIC, cls._hash_text(text))
        return cache.get(key)
    
    @classmethod
    def set_semantic_result(cls, text: str, result: dict) -> None:
        """Cache semantic search result."""
        key = cls._make_key(cls.PREFIX_SEMANTIC, cls._hash_text(text))
        cache.set(key, result, timeout=cls.TTL_SEMANTIC)

