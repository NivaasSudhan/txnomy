"""
TXNomy Core Interfaces
Abstract base classes following DIP (Dependency Inversion Principle).
"""
from abc import ABC, abstractmethod
from typing import Dict, List, Any


class IClassifier(ABC):
    """
    Interface for transaction classification.
    Implementations: HybridClassifier, FastPathClassifier.
    """
    
    @abstractmethod
    def classify(self, transaction_string: str, **kwargs) -> Dict[str, Any]:
        """
        Classify a single transaction.
        
        Args:
            transaction_string: Raw transaction string
            **kwargs: Optional context (amount, merchant_hint, etc.)
        
        Returns:
            Dict with keys: category, confidence, reasons, sub_category (optional)
        """
        pass
    
    @abstractmethod
    def classify_batch(self, transactions: List[str], **kwargs) -> List[Dict[str, Any]]:
        """
        Classify multiple transactions in batch.
        
        Args:
            transactions: List of transaction strings
            **kwargs: Optional batch processing parameters
        
        Returns:
            List of classification results
        """
        pass


class IExplainability(ABC):
    """
    Interface for generating explanations for classification decisions.
    """
    
    @abstractmethod
    def explain(self, transaction_string: str, category: str, confidence: float, **kwargs) -> List[str]:
        """
        Generate human-readable reasons for classification.
        
        Args:
            transaction_string: Original transaction string
            category: Predicted category
            confidence: Confidence score
            **kwargs: Additional context
        
        Returns:
            List of reason strings
        """
        pass


class IPipeline(ABC):
    """
    Interface for batch processing pipeline orchestration.
    """
    
    @abstractmethod
    def process_batch(self, batch_id: str, transactions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Process a batch of transactions through the classification pipeline.
        
        Args:
            batch_id: Unique batch identifier
            transactions: List of transaction dictionaries
        
        Returns:
            Dict with batch processing results and metrics
        """
        pass

