"""
ML Common Interfaces
Abstract base classes for ML components (DIP principle).
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any
import numpy as np


class IEmbedder(ABC):
    """Interface for generating embeddings from text."""
    
    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text string
        
        Returns:
            Embedding vector as numpy array
        """
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of input text strings
        
        Returns:
            2D numpy array of embeddings
        """
        pass


class INERExtractor(ABC):
    """Interface for Named Entity Recognition (merchant extraction)."""
    
    @abstractmethod
    def extract_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract named entities from transaction string.
        
        Args:
            text: Transaction string
        
        Returns:
            Dict with extracted entities (merchant, location, etc.)
        """
        pass
    
    @abstractmethod
    def extract_merchant(self, text: str) -> str:
        """
        Extract merchant name from transaction string.
        
        Args:
            text: Transaction string
        
        Returns:
            Merchant name string
        """
        pass


class ITaxonomyLoader(ABC):
    """Interface for loading and managing category taxonomy."""
    
    @abstractmethod
    def load_taxonomy(self, path: str) -> Dict[str, Any]:
        """
        Load category taxonomy from file.
        
        Args:
            path: Path to taxonomy file (JSON/YAML)
        
        Returns:
            Taxonomy dictionary
        """
        pass
    
    @abstractmethod
    def get_categories(self) -> List[str]:
        """
        Get list of all categories.
        
        Returns:
            List of category names
        """
        pass
    
    @abstractmethod
    def get_category_hierarchy(self) -> Dict[str, Any]:
        """
        Get hierarchical category structure.
        
        Returns:
            Dict representing category hierarchy
        """
        pass

