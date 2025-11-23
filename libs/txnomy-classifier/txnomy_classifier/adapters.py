"""
TXNomy Classifier Adapters
Adapters for Django and generic data stores.
"""
from typing import Dict, List, Any, Optional
from .interfaces import IDataStore, ICache


class DjangoDataStoreAdapter(IDataStore):
    """
    Django adapter for data store access.
    Uses Django models for merchant profiles and vector store.
    """
    
    def __init__(self):
        """Initialize Django adapter (lazy import to avoid Django dependency)."""
        self._merchant_model = None
        self._vector_manager = None
    
    def _get_merchant_model(self):
        """Lazy import MerchantProfile model."""
        if self._merchant_model is None:
            try:
                from api.models import MerchantProfile
                self._merchant_model = MerchantProfile
            except ImportError:
                raise ImportError(
                    "Django models not available. Use GenericDataStoreAdapter for non-Django usage."
                )
        return self._merchant_model
    
    def _get_vector_manager(self):
        """Lazy import VectorDBManager."""
        if self._vector_manager is None:
            try:
                import sys
                import os
                from pathlib import Path
                
                def _find_project_root():
                    """Find the project root directory by looking for common markers."""
                    current = Path(__file__).resolve()
                    markers = ['docker-compose.yml', 'manage.py', 'apps', 'libs']
                    for parent in [current] + list(current.parents):
                        if any((parent / marker).exists() for marker in markers):
                            svc_classifier = parent / 'apps' / 'svc-classifier'
                            if svc_classifier.exists():
                                return str(svc_classifier)
                    for path_str in ['/app/apps/svc-classifier', '/app']:
                        path = Path(path_str)
                        if path.exists():
                            return str(path)
                    return None
                
                project_path = _find_project_root()
                if project_path and project_path not in sys.path:
                    sys.path.insert(0, project_path)
                
                from core.vector_manager import VectorDBManager
                self._vector_manager = VectorDBManager()
            except ImportError:
                # Vector manager not available - return None
                return None
        return self._vector_manager
    
    def get_merchant_profile(self, normalized_name: str) -> Optional[Dict[str, Any]]:
        """
        Get merchant profile by normalized name.
        
        Args:
            normalized_name: Normalized merchant name
        
        Returns:
            Dict with merchant data or None if not found
        """
        try:
            MerchantProfile = self._get_merchant_model()
            merchant = MerchantProfile.objects.get(normalized_name=normalized_name)
            return {
                'id': merchant.id,
                'merchant_name': merchant.merchant_name,
                'normalized_name': merchant.normalized_name,
                'consensus_category': merchant.consensus_category,
                'confidence': merchant.confidence,
                'vote_count': merchant.vote_count,
                'embedding': merchant.embedding,
            }
        except Exception:
            return None
    
    def add_merchant_profile(self, merchant_data: Dict[str, Any]) -> None:
        """
        Add or update merchant profile.
        
        Args:
            merchant_data: Merchant profile data
        """
        try:
            MerchantProfile = self._get_merchant_model()
            merchant, created = MerchantProfile.objects.get_or_create(
                normalized_name=merchant_data['normalized_name'],
                defaults=merchant_data
            )
            if not created:
                # Update existing merchant
                for key, value in merchant_data.items():
                    setattr(merchant, key, value)
                merchant.save()
        except Exception as e:
            # Log error but don't fail
            print(f"Warning: Failed to add merchant profile: {e}")
    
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
        try:
            import sys
            import os
            from pathlib import Path
            
            def _find_project_root():
                """Find the project root directory by looking for common markers."""
                current = Path(__file__).resolve()
                markers = ['docker-compose.yml', 'manage.py', 'apps', 'libs']
                for parent in [current] + list(current.parents):
                    if any((parent / marker).exists() for marker in markers):
                        svc_classifier = parent / 'apps' / 'svc-classifier'
                        if svc_classifier.exists():
                            return str(svc_classifier)
                for path_str in ['/app/apps/svc-classifier', '/app']:
                    path = Path(path_str)
                    if path.exists():
                        return str(path)
                return None
            
            project_path = _find_project_root()
            if project_path and project_path not in sys.path:
                sys.path.insert(0, project_path)
            
            from core.vector_store import VectorStore
            vector_store = VectorStore()
            results = vector_store.search(
                query_embedding=query_embedding,
                collection=collection,
                top_k=top_k
            )
            return [
                {
                    'id': item.get('id'),
                    'score': item.get('score', 0.0),
                    'meta': item.get('meta', {}),
                }
                for item in results
            ]
        except Exception as e:
            print(f"Warning: Vector store search failed: {e}")
            return []
    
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
        try:
            vector_manager = self._get_vector_manager()
            if vector_manager:
                MerchantProfile = self._get_merchant_model()
                merchant, _ = MerchantProfile.objects.get_or_create(
                    normalized_name=merchant_data['normalized_name'],
                    defaults=merchant_data
                )
                vector_manager.add_exemplar_from_transaction(
                    transaction_string=transaction_string,
                    category=category,
                    merchant=merchant,
                    confidence=confidence
                )
        except Exception as e:
            print(f"Warning: Failed to add exemplar: {e}")


class DjangoCacheAdapter(ICache):
    """
    Django adapter for cache access.
    Uses Django's cache framework (Redis backend).
    """
    
    def __init__(self):
        """Initialize Django cache adapter."""
        self._cache = None
    
    def _get_cache(self):
        """Lazy import Django cache."""
        if self._cache is None:
            try:
                from django.core.cache import cache
                self._cache = cache
            except ImportError:
                raise ImportError(
                    "Django cache not available. Use GenericCacheAdapter for non-Django usage."
                )
        return self._cache
    
    def get_merchant_category(self, normalized_name: str) -> Optional[Dict[str, Any]]:
        """
        Get cached merchant category.
        
        Args:
            normalized_name: Normalized merchant name
        
        Returns:
            Cached merchant data or None
        """
        try:
            cache = self._get_cache()
            key = f"merchant:{normalized_name}"
            return cache.get(key)
        except Exception:
            return None
    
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
        try:
            cache = self._get_cache()
            key = f"merchant:{normalized_name}"
            value = {
                'category': category,
                'confidence': confidence,
                'vote_count': vote_count,
            }
            cache.set(key, value, timeout=3600)  # 1 hour TTL
        except Exception as e:
            print(f"Warning: Failed to cache merchant category: {e}")


class GenericDataStoreAdapter(IDataStore):
    """
    Generic adapter for non-Django data stores.
    Can be extended to use SQLAlchemy, raw SQL, etc.
    """
    
    def __init__(self, db_connection=None):
        """
        Initialize generic adapter.
        
        Args:
            db_connection: Database connection (SQLAlchemy, raw SQL, etc.)
        """
        self.db_connection = db_connection
    
    def get_merchant_profile(self, normalized_name: str) -> Optional[Dict[str, Any]]:
        """Get merchant profile (to be implemented based on DB backend)."""
        # TODO: Implement based on db_connection type
        return None
    
    def add_merchant_profile(self, merchant_data: Dict[str, Any]) -> None:
        """Add merchant profile (to be implemented based on DB backend)."""
        # TODO: Implement based on db_connection type
        pass
    
    def search_vector_store(
        self,
        query_embedding: List[float],
        collection: str,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Search vector store (to be implemented based on vector DB backend)."""
        # TODO: Implement based on vector DB backend
        return []
    
    def add_exemplar(
        self,
        transaction_string: str,
        category: str,
        merchant_data: Dict[str, Any],
        confidence: float
    ) -> None:
        """Add exemplar (to be implemented based on DB backend)."""
        # TODO: Implement based on db_connection type
        pass


class GenericCacheAdapter(ICache):
    """
    Generic adapter for non-Django cache.
    Can use Redis directly, in-memory cache, etc.
    """
    
    def __init__(self, cache_backend=None):
        """
        Initialize generic cache adapter.
        
        Args:
            cache_backend: Cache backend (Redis client, dict, etc.)
        """
        self.cache_backend = cache_backend or {}
    
    def get_merchant_category(self, normalized_name: str) -> Optional[Dict[str, Any]]:
        """Get cached merchant category."""
        if isinstance(self.cache_backend, dict):
            return self.cache_backend.get(f"merchant:{normalized_name}")
        # TODO: Implement for Redis client, etc.
        return None
    
    def set_merchant_category(
        self,
        normalized_name: str,
        category: str,
        confidence: float,
        vote_count: int = 0
    ) -> None:
        """Cache merchant category."""
        key = f"merchant:{normalized_name}"
        value = {
            'category': category,
            'confidence': confidence,
            'vote_count': vote_count,
        }
        if isinstance(self.cache_backend, dict):
            self.cache_backend[key] = value
        # TODO: Implement for Redis client, etc.

