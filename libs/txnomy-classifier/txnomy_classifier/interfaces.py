"""
TXNomy Classifier Interfaces
Abstract interfaces for dependency inversion (DIP).
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional


class IClassifier(ABC):
    """
    Interface for transaction classification.
    """
    
    @abstractmethod
    def classify(self, transaction_string: str | List[str], **kwargs) -> Dict[str, Any] | List[Dict[str, Any]]:
        """
        Classify single transaction or batch of transactions.
        
        Args:
            transaction_string: Single transaction string or list of transaction strings
            **kwargs: Optional parameters (amount, timestamp, etc.)
        
        Returns:
            Single result dict or list of result dicts with:
                - category: Predicted category
                - confidence: Confidence score (0-1)
                - decision: AUTO/SUGGEST/ASK
                - reasons: List of explanation strings
                - evidence: List of evidence items
        """
        pass


class IDataStore(ABC):
    """
    Interface for data store access (abstracts Django/DB dependencies).
    """
    
    @abstractmethod
    def get_merchant_profile(self, normalized_name: str) -> Optional[Dict[str, Any]]:
        """
        Get merchant profile by normalized name.
        
        Args:
            normalized_name: Normalized merchant name
        
        Returns:
            Dict with merchant data or None if not found
        """
        pass
    
    @abstractmethod
    def add_merchant_profile(self, merchant_data: Dict[str, Any]) -> None:
        """
        Add or update merchant profile.
        
        Args:
            merchant_data: Merchant profile data
        """
        pass
    
    @abstractmethod
    def search_vector_store(
        self,
        query_embedding: List[float],
        collection: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search vector store for similar items.
        
        Args:
            query_embedding: Query embedding vector
            collection: Collection name (V_MER, V_DESC, V_TAX)
            top_k: Number of results to return
        
        Returns:
            List of similar items with scores
        """
        pass
    
    @abstractmethod
    def add_exemplar(
        self,
        transaction_string: str,
        category: str,
        merchant_data: Dict[str, Any],
        confidence: float
    ) -> None:
        """
        Add exemplar to vector store for learning.
        
        Args:
            transaction_string: Transaction description
            category: Category label
            merchant_data: Merchant profile data
            confidence: Classification confidence
        """
        pass


class ICache(ABC):
    """
    Interface for cache access (abstracts Redis dependencies).
    """
    
    @abstractmethod
    def get_merchant_category(self, normalized_name: str) -> Optional[Dict[str, Any]]:
        """
        Get cached merchant category.
        
        Args:
            normalized_name: Normalized merchant name
        
        Returns:
            Cached merchant data or None
        """
        pass
    
    @abstractmethod
    def set_merchant_category(
        self,
        normalized_name: str,
        category: str,
        confidence: float,
        vote_count: int = 0
    ) -> None:
        """
        Cache merchant category.
        
        Args:
            normalized_name: Normalized merchant name
            category: Category name
            confidence: Confidence score
            vote_count: Vote count
        """
        pass

