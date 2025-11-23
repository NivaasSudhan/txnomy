"""
VectorDB Manager - Incremental updates for real-time learning.

Provides:
- Incremental merchant embedding updates
- Smart exemplar addition with deduplication
- Daily cap enforcement
- Within-batch learning optimization
- Threshold-based updates from Postgres
"""

from datetime import datetime, timedelta, date
from typing import Dict, Any, Optional, List
import numpy as np
from django.utils import timezone
from django.db import transaction
from .vector_store import VectorStore
from ml_common.model_manager import ModelManager
from .cache import CacheManager
from .utils import normalize_merchant_name


class VectorDBManager:
    """
    Manages incremental updates to vector collections.
    Enables within-batch learning.
    """
    
    # Update throttling (avoid updating too frequently)
    MIN_UPDATE_INTERVAL_HOURS = 1
    
    # Exemplar management
    DAILY_EXEMPLAR_CAP = 10  # Per merchant per day
    DUPLICATE_THRESHOLD = 0.97  # Cosine similarity threshold
    MIN_CONFIDENCE_FOR_EXEMPLAR = 0.85
    
    def __init__(self):
        self.vector_store = VectorStore()
        self.embedder = ModelManager.get_embedder()
        self.cache = CacheManager()
    
    def update_merchant_embedding(
        self,
        merchant,
        force: bool = False
    ) -> bool:
        """
        Update merchant embedding in V_MER.
        Called after consensus update.
        
        Args:
            merchant: MerchantProfile instance
            force: Force update even if recently updated
            
        Returns:
            True if updated, False if skipped
        """
        # Check if update needed (throttling)
        if not force:
            now = timezone.now()
            time_since_update = now - merchant.updated_at
            
            if time_since_update < timedelta(hours=self.MIN_UPDATE_INTERVAL_HOURS):
                return False  # Updated recently, skip
        
        # Generate new embedding
        # Combine merchant name and category for better semantic representation
        text_to_embed = f"{merchant.merchant_name} {merchant.consensus_category}"
        embedding = self.embedder.embed(text_to_embed)
        
        # Update in database
        with transaction.atomic():
            merchant.embedding = embedding.tolist()
            merchant.save(update_fields=['embedding', 'updated_at'])
        
        # Invalidate cache to force fresh lookups
        self.cache.invalidate_merchant(merchant.normalized_name)
        
        return True
    
    def add_exemplar_from_transaction(
        self,
        transaction_string: str,
        category: str,
        merchant,
        confidence: float
    ) -> Optional[int]:
        """
        Add new exemplar to V_DESC if:
        - Not duplicate (cosine < 0.97)
        - Confidence > 0.85
        - Daily cap not exceeded
        
        Args:
            transaction_string: Transaction description
            category: Classified category
            merchant: MerchantProfile instance
            confidence: Classification confidence
            
        Returns:
            Exemplar ID if added, None if skipped
        """
        from api.models import DescriptionExemplar
        
        # Check confidence threshold
        if confidence < self.MIN_CONFIDENCE_FOR_EXEMPLAR:
            return None  # Too low confidence
        
        # Check daily cap
        today = date.today()
        today_count = DescriptionExemplar.objects.filter(
            merchant=merchant,
            created_at__date=today
        ).count()
        
        if today_count >= self.DAILY_EXEMPLAR_CAP:
            return None  # Daily cap reached
        
        # Generate embedding
        embedding = self.embedder.embed(transaction_string)
        
        # Check for duplicates
        is_duplicate = self._check_duplicate_exemplar(
            embedding=embedding,
            category=category,
            merchant=merchant
        )
        
        if is_duplicate:
            return None  # Too similar to existing
        
        # Add exemplar
        with transaction.atomic():
            exemplar = DescriptionExemplar.objects.create(
                description=transaction_string,
                embedding=embedding.tolist(),
                category=category,
                merchant=merchant,
                created_at=timezone.now()
            )
        
        return exemplar.id
    
    def _check_duplicate_exemplar(
        self,
        embedding: np.ndarray,
        category: str,
        merchant
    ) -> bool:
        """
        Check if exemplar is duplicate of existing one.
        
        Args:
            embedding: Embedding vector
            category: Category
            merchant: MerchantProfile instance
            
        Returns:
            True if duplicate found, False otherwise
        """
        from api.models import DescriptionExemplar
        
        # Get recent exemplars for this merchant and category
        recent_exemplars = DescriptionExemplar.objects.filter(
            merchant=merchant,
            category=category
        ).order_by('-created_at')[:20]  # Check last 20
        
        if not recent_exemplars:
            return False
        
        # Check similarity with each
        for exemplar in recent_exemplars:
            if exemplar.embedding is None:
                continue
            
            # Calculate cosine similarity
            exemplar_vec = np.array(exemplar.embedding, dtype=np.float32)
            similarity = self._cosine_similarity(embedding, exemplar_vec)
            
            if similarity > self.DUPLICATE_THRESHOLD:
                return True  # Duplicate found
        
        return False
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity (0 to 1)
        """
        # Normalize vectors
        vec1_norm = vec1 / (np.linalg.norm(vec1) + 1e-8)
        vec2_norm = vec2 / (np.linalg.norm(vec2) + 1e-8)
        
        # Dot product
        similarity = np.dot(vec1_norm, vec2_norm)
        
        return float(similarity)
    
    def batch_update_merchant_embeddings(
        self,
        merchant_ids: List[int],
        force: bool = False
    ) -> Dict[str, int]:
        """
        Update embeddings for multiple merchants.
        Useful for batch refresh operations.
        
        Args:
            merchant_ids: List of merchant IDs to update
            force: Force update even if recently updated
            
        Returns:
            Dict with update stats
        """
        from api.models import MerchantProfile
        
        updated_count = 0
        skipped_count = 0
        error_count = 0
        
        for merchant_id in merchant_ids:
            try:
                merchant = MerchantProfile.objects.get(id=merchant_id)
                
                if self.update_merchant_embedding(merchant, force=force):
                    updated_count += 1
                else:
                    skipped_count += 1
                    
            except Exception as e:
                error_count += 1
                # Log error but continue
                print(f"Error updating merchant {merchant_id}: {e}")
        
        return {
            'updated': updated_count,
            'skipped': skipped_count,
            'errors': error_count,
            'total': len(merchant_ids)
        }
    
    def get_exemplar_stats(self, merchant) -> Dict[str, Any]:
        """
        Get statistics about exemplars for a merchant.
        
        Args:
            merchant: MerchantProfile instance
            
        Returns:
            Dict with exemplar stats
        """
        from api.models import DescriptionExemplar
        
        total_count = DescriptionExemplar.objects.filter(merchant=merchant).count()
        
        today = date.today()
        today_count = DescriptionExemplar.objects.filter(
            merchant=merchant,
            created_at__date=today
        ).count()
        
        # Category distribution
        from django.db.models import Count
        category_dist = DescriptionExemplar.objects.filter(
            merchant=merchant
        ).values('category').annotate(count=Count('id'))
        
        return {
            'total_exemplars': total_count,
            'today_exemplars': today_count,
            'daily_cap_remaining': max(0, self.DAILY_EXEMPLAR_CAP - today_count),
            'category_distribution': {
                item['category']: item['count']
                for item in category_dist
            }
        }
    
    def cleanup_old_exemplars(
        self,
        days_old: int = 90,
        keep_min: int = 5
    ) -> int:
        """
        Clean up old exemplars to prevent database bloat.
        Keep at least keep_min exemplars per merchant.
        
        Args:
            days_old: Remove exemplars older than this many days
            keep_min: Minimum exemplars to keep per merchant
            
        Returns:
            Number of exemplars deleted
        """
        from api.models import DescriptionExemplar, MerchantProfile
        from django.db.models import Count
        
        cutoff_date = timezone.now() - timedelta(days=days_old)
        deleted_count = 0
        
        # Get merchants with more than keep_min exemplars
        merchants_with_many = MerchantProfile.objects.annotate(
            exemplar_count=Count('descriptionexemplar')
        ).filter(exemplar_count__gt=keep_min)
        
        for merchant in merchants_with_many:
            # Get old exemplars for this merchant
            old_exemplars = DescriptionExemplar.objects.filter(
                merchant=merchant,
                created_at__lt=cutoff_date
            ).order_by('created_at')
            
            # Calculate how many we can delete
            total_exemplars = DescriptionExemplar.objects.filter(merchant=merchant).count()
            can_delete = total_exemplars - keep_min
            
            if can_delete > 0:
                # Delete oldest ones
                to_delete = old_exemplars[:can_delete]
                count = to_delete.count()
                to_delete.delete()
                deleted_count += count
        
        return deleted_count
    
    def refresh_all_taxonomy_embeddings(self) -> int:
        """
        Refresh all taxonomy embeddings using centroid pooling method.
        Useful after taxonomy updates.
        
        CRITICAL FIX 5: Uses centroid pooling with memory limits.
        
        Returns:
            Number of taxonomy embeddings updated
        """
        import numpy as np
        import re
        from api.models import TaxonomyEmbedding
        
        updated_count = 0
        
        taxonomies = TaxonomyEmbedding.objects.all()
        
        # Limit examples to prevent memory issues (CRITICAL FIX 5)
        MAX_EXAMPLES = 20
        
        for taxonomy in taxonomies:
            examples = taxonomy.examples or []
            
            # Use centroid pooling if examples available, otherwise text-based fallback
            if len(examples) > 0:
                # Prepare texts for embedding
                texts = [f"{taxonomy.category_name}. {taxonomy.description}."]
                texts.extend([str(ex) for ex in examples[:MAX_EXAMPLES]])
                
                # Process in batches to avoid memory issues
                batch_size = 32
                embeddings = []
                
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i+batch_size]
                    batch_embeddings = [self.embedder.embed(text) for text in batch_texts]
                    embeddings.extend(batch_embeddings)
                
                # Convert to numpy array and mean pool (centroid)
                embeddings_array = np.array(embeddings)
                embedding = np.mean(embeddings_array, axis=0)
                
                # Validate embedding (MAJOR FIX 15)
                assert embedding.shape == (384,), f"Expected 384-dim, got {embedding.shape}"
                assert not np.isnan(embedding).any(), "Embedding contains NaN"
                assert not np.isinf(embedding).any(), "Embedding contains Inf"
            else:
                # Fallback to text-based embedding for categories without examples
                text_to_embed = f"{taxonomy.category_name}. {taxonomy.description}."
                embedding = self.embedder.embed(text_to_embed)
            
            # Update
            from django.utils import timezone as tz
            taxonomy.embedding = embedding.tolist()
            # Add embedding_version field if it exists (will need migration)
            if hasattr(taxonomy, 'embedding_version'):
                taxonomy.embedding_version = tz.now().isoformat()
                taxonomy.save(update_fields=['embedding', 'embedding_version'])
            else:
                taxonomy.save(update_fields=['embedding'])
            updated_count += 1
        
        return updated_count


class VectorUpdateScheduler:
    """
    Schedules and triggers VectorDB updates from Postgres.
    Checks thresholds and changes to determine when to update.
    """
    
    def __init__(self):
        self.vector_manager = VectorDBManager()
        self.config = None  # Lazy load to avoid circular import
    
    def _get_config(self):
        """Lazy load config to avoid circular import."""
        if self.config is None:
            from .config import get_classifier_config
            self.config = get_classifier_config()
        return self.config
    
    def check_update_threshold(self, merchant_identifier: str) -> bool:
        """
        Check if VectorDB update is needed for a merchant.
        
        Triggers update if:
        - TransactionCategory count >= VECTOR_UPDATE_THRESHOLD
        - OR MerchantCategory changed (new category OR confidence changed >0.10)
        
        Args:
            merchant_identifier: Merchant identifier (name or upi_id)
            
        Returns:
            True if update needed, False otherwise
        """
        from api.models import TransactionCategory, MerchantCategory
        
        config = self._get_config()
        
        # Check TransactionCategory count
        txn_count = TransactionCategory.objects.filter(
            merchant_identifier=merchant_identifier
        ).count()
        
        if txn_count >= config.VECTOR_UPDATE_THRESHOLD:
            return True
        
        # Check if MerchantCategory changed
        categories = MerchantCategory.objects.filter(
            merchant_identifier=merchant_identifier
        )
        
        for category in categories:
            # Check if confidence changed significantly (>0.10)
            # This is a simplified check - in production, track previous confidence
            if category.aggregate_score > 0 and category.last_seen:
                # If category was recently updated (within last hour), likely changed
                from datetime import timedelta
                if timezone.now() - category.last_seen < timedelta(hours=1):
                    return True
        
        return False
    
    def update_merchant_embedding(self, merchant_identifier: str) -> bool:
        """
        Update merchant embedding from Postgres data.
        
        Args:
            merchant_identifier: Merchant identifier (name or upi_id)
            
        Returns:
            True if updated, False otherwise
        """
        from api.models import MerchantCategory, TransactionCategory, MerchantProfile
        
        # Get primary category
        primary_category = MerchantCategory.objects.filter(
            merchant_identifier=merchant_identifier,
            is_primary=True
        ).first()
        
        if not primary_category:
            return False
        
        # Get merchant profile if available
        merchant = primary_category.merchant
        
        if not merchant:
            # Try to find by normalized name
            from .utils import normalize_merchant_name
            normalized = normalize_merchant_name(merchant_identifier)
            if normalized:
                try:
                    merchant = MerchantProfile.objects.get(normalized_name=normalized)
                except MerchantProfile.DoesNotExist:
                    pass
        
        # Get recent transactions (top 20)
        recent_txns = TransactionCategory.objects.filter(
            merchant_identifier=merchant_identifier
        ).order_by('-created_at')[:20]
        
        # Build text for embedding
        if merchant:
            text_parts = [merchant.merchant_name]
        else:
            # Use upi_id or merchant_identifier
            text_parts = [merchant_identifier]
        
        text_parts.append(primary_category.category)
        
        # Add recent transaction strings as context
        if recent_txns:
            txn_strings = [txn.transaction_string[:50] for txn in recent_txns[:5]]
            text_parts.extend(txn_strings)
        
        text_to_embed = ' '.join(text_parts)
        
        # Generate embedding
        embedding = self.vector_manager.embedder.embed(text_to_embed)
        
        # Update merchant profile if available
        if merchant:
            with transaction.atomic():
                merchant.embedding = embedding.tolist()
                merchant.save(update_fields=['embedding', 'updated_at'])
            return True
        
        return False
    
    def update_description_exemplars(self, merchant_identifier: str) -> int:
        """
        Update description exemplars from TransactionCategory records.
        
        Args:
            merchant_identifier: Merchant identifier (name or upi_id)
            
        Returns:
            Number of exemplars created
        """
        from api.models import TransactionCategory, MerchantProfile, DescriptionExemplar
        from datetime import date
        
        # Get merchant profile if available
        from .utils import normalize_merchant_name
        normalized = normalize_merchant_name(merchant_identifier)
        merchant = None
        if normalized:
            try:
                merchant = MerchantProfile.objects.get(normalized_name=normalized)
            except MerchantProfile.DoesNotExist:
                pass
        
        # Get recent, diverse transactions
        recent_txns = TransactionCategory.objects.filter(
            merchant_identifier=merchant_identifier
        ).order_by('-created_at', '-confidence')[:20]
        
        # Check daily cap
        today = date.today()
        today_count = 0
        if merchant:
            today_count = DescriptionExemplar.objects.filter(
                merchant=merchant,
                created_at__date=today
            ).count()
        
        max_exemplars = min(10, max(0, self.vector_manager.DAILY_EXEMPLAR_CAP - today_count))
        
        created_count = 0
        
        for txn in recent_txns[:max_exemplars]:
            # Check if duplicate
            if merchant:
                is_duplicate = self.vector_manager._check_duplicate_exemplar(
                    embedding=self.vector_manager.embedder.embed(txn.transaction_string),
                    category=txn.category,
                    merchant=merchant
                )
                if is_duplicate:
                    continue
            
            # Create exemplar
            try:
                embedding = self.vector_manager.embedder.embed(txn.transaction_string)
                DescriptionExemplar.objects.create(
                    description=txn.transaction_string,
                    embedding=embedding.tolist(),
                    category=txn.category,
                    merchant=merchant,
                    created_at=timezone.now()
                )
                created_count += 1
            except Exception as e:
                print(f"Error creating exemplar: {e}")
                continue
        
        return created_count

