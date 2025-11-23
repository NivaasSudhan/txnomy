"""
Trust-Weighted Feedback Processing with State Machine
Implements optimistic hybrid approach with reputation tiers, state transitions,
and edge case handling for India/UPI context.
"""
import re
import math
import logging
from datetime import timedelta
from typing import Dict, Any, Optional, List, Tuple
from django.utils import timezone
from django.db import transaction
from django.core.cache import cache
from .config import get_classifier_config
from .utils import normalize_merchant_name

logger = logging.getLogger(__name__)

# UPI ID pattern for extraction
UPI_ID_PATTERN = re.compile(r'\b\d{6,10}@[a-z]+\b', re.IGNORECASE)


class FeedbackProcessor:
    """
    Processes user feedback with trust-weighted reputation system.
    Implements state machine: Provisional → Verified → Contested → Locked
    """
    
    def __init__(self):
        self.config = get_classifier_config()
    
    def calculate_user_reputation(
        self,
        user_id: str,
        was_correct: bool,
        current_reputation: Optional[float] = None
    ) -> Tuple[float, str]:
        """
        Calculate user reputation based on feedback accuracy.
        
        Reputation Tiers:
        - New User: 0.2 (start)
        - Regular User: 1.0 (after 5 correct feedbacks)
        - Power User: 3.0 (after 20 correct feedbacks)
        
        Args:
            user_id: User identifier
            was_correct: Whether the feedback was correct
            current_reputation: Current reputation score (if None, fetch from DB)
            
        Returns:
            Tuple of (new_reputation_score, tier)
        """
        from api.models import UserReputation
        
        # Get or create user reputation
        user_rep, created = UserReputation.objects.get_or_create(
            user_id=user_id,
            defaults={
                'reputation_score': 0.2,
                'tier': 'new',
                'correct_feedbacks': 0,
                'incorrect_feedbacks': 0
            }
        )
        
        if current_reputation is None:
            current_reputation = user_rep.reputation_score
        
        # Update feedback counts
        if was_correct:
            user_rep.correct_feedbacks += 1
            # Increment reputation: +0.1 per correct (max 3.0)
            new_reputation = min(current_reputation + 0.1, 3.0)
        else:
            user_rep.incorrect_feedbacks += 1
            # Decrement reputation: -0.1 per incorrect (min 0.2)
            new_reputation = max(current_reputation - 0.1, 0.2)
        
        # Determine tier based on correct feedbacks
        if user_rep.correct_feedbacks >= self.config.REPUTATION_THRESHOLDS['power']:
            tier = 'power'
            # Ensure reputation is at least power tier minimum
            new_reputation = max(new_reputation, self.config.REPUTATION_TIERS['power'])
        elif user_rep.correct_feedbacks >= self.config.REPUTATION_THRESHOLDS['regular']:
            tier = 'regular'
            # Ensure reputation is at least regular tier minimum
            new_reputation = max(new_reputation, self.config.REPUTATION_TIERS['regular'])
        else:
            tier = 'new'
            # New users start at 0.2
            if created:
                new_reputation = self.config.REPUTATION_TIERS['new']
        
        # Update user reputation
        user_rep.reputation_score = new_reputation
        user_rep.tier = tier
        user_rep.save()
        
        # Cache for fast lookup
        cache_key = f"user_reputation:{user_id}"
        cache.set(cache_key, new_reputation, timeout=86400 * 30)  # 30 days
        
        return new_reputation, tier
    
    def get_user_reputation(self, user_id: str) -> Tuple[float, str]:
        """
        Get user reputation from cache or database.
        
        Args:
            user_id: User identifier
            
        Returns:
            Tuple of (reputation_score, tier)
        """
        from api.models import UserReputation
        
        # Try cache first
        cache_key = f"user_reputation:{user_id}"
        cached_reputation = cache.get(cache_key)
        
        if cached_reputation is not None:
            # Get tier from DB
            try:
                user_rep = UserReputation.objects.get(user_id=user_id)
                return cached_reputation, user_rep.tier
            except UserReputation.DoesNotExist:
                pass
        
        # Get from database
        try:
            user_rep = UserReputation.objects.get(user_id=user_id)
            cache.set(cache_key, user_rep.reputation_score, timeout=86400 * 30)
            return user_rep.reputation_score, user_rep.tier
        except UserReputation.DoesNotExist:
            # New user
            default_reputation = self.config.REPUTATION_TIERS['new']
            cache.set(cache_key, default_reputation, timeout=86400 * 30)
            return default_reputation, 'new'
    
    def update_reputation_on_feedback(
        self,
        user_id: str,
        feedback_id: int,
        was_correct: bool
    ) -> Tuple[float, str]:
        """
        Update reputation on feedback (immediate for high-confidence, batch for low).
        
        Args:
            user_id: User identifier
            feedback_id: Feedback ID
            was_correct: Whether feedback was correct
            
        Returns:
            Tuple of (new_reputation_score, tier)
        """
        from api.models import Feedback
        
        try:
            feedback = Feedback.objects.get(id=feedback_id)
            # Use user_confidence to determine if immediate update
            if feedback.user_confidence >= self.config.IMMEDIATE_FEEDBACK_CONFIDENCE:
                # Immediate update
                return self.calculate_user_reputation(user_id, was_correct)
            else:
                # Batch update (will be processed later)
                # Just return current reputation
                return self.get_user_reputation(user_id)
        except Feedback.DoesNotExist:
            return self.get_user_reputation(user_id)
    
    def check_consensus(
        self,
        merchant_identifier: str,
        category: str
    ) -> bool:
        """
        Check if consensus is reached for a merchant-category pair.
        
        Weighted scoring:
        - Accepted feedbacks: 0.5 × reputation
        - Corrected feedbacks: 1.0 × reputation
        
        Args:
            merchant_identifier: Merchant identifier (name or upi_id)
            category: Category to check
            
        Returns:
            True if weighted count >= CONSENSUS_THRESHOLD
        """
        from api.models import Feedback
        
        feedbacks = Feedback.objects.filter(
            merchant_name=merchant_identifier,
            corrected_category=category,
            processed=False
        )
        
        weighted_count = 0.0
        for feedback in feedbacks:
            # Get user_id from feedback (or extract from transaction_id as fallback)
            user_id = feedback.user_id
            if not user_id:
                # Fallback: try to extract from transaction_id
                if '_' in feedback.transaction_id:
                    user_id = feedback.transaction_id.split('_')[0]
                else:
                    user_id = 'unknown'
            
            reputation, _ = self.get_user_reputation(user_id)
            
            if feedback.accepted:
                # Accepted feedbacks count as 0.5 × reputation
                weighted_count += 0.5 * reputation * feedback.user_confidence
            else:
                # Corrected feedbacks count as 1.0 × reputation
                weighted_count += 1.0 * reputation * feedback.user_confidence
        
        return weighted_count >= self.config.CONSENSUS_THRESHOLD
    
    def _extract_merchant_identifier(
        self,
        merchant_name: Optional[str],
        upi_id: Optional[str],
        transaction_string: str
    ) -> str:
        """
        Extract merchant identifier.
        
        CRITICAL FIX: For UPI transactions, prioritize UPI ID over merchant name.
        This ensures that feedback for "UPI-987654@paytm-Rs 1200-Grocery Store"
        is stored with merchant_identifier="987654@paytm", so future transactions
        with the same UPI ID (without description) can be matched.
        
        Args:
            merchant_name: Extracted merchant name (nullable, may be description text for UPI)
            upi_id: UPI ID (nullable)
            transaction_string: Original transaction string
        
        Returns:
            Merchant identifier (UPI ID if available, otherwise merchant name)
        """
        # CRITICAL: Prioritize UPI ID for UPI transactions (for "The Moat")
        if upi_id:
            return upi_id.lower()
        
        # Try merchant name (which may already be UPI ID if extract_merchant_from_description found it)
        if merchant_name:
            # Check if merchant_name is already a UPI ID (contains @)
            if '@' in merchant_name:
                return merchant_name.lower()
            
            normalized = normalize_merchant_name(merchant_name)
            if normalized:
                return normalized
        
        # Try upi_id
        if upi_id:
            return upi_id
        
        # Extract UPI ID from transaction string
        upi_match = UPI_ID_PATTERN.search(transaction_string)
        if upi_match:
            return upi_match.group(0)
        
        # Fallback: use normalized transaction string
        return normalize_merchant_name(transaction_string) or transaction_string[:50]
    
    def _calculate_time_decay(self, created_at: timezone.datetime) -> float:
        """
        Calculate time decay factor for feedback.
        
        Args:
            created_at: When the feedback was created
            
        Returns:
            Time decay factor (1.0 for recent, <1.0 for old)
        """
        age_days = (timezone.now() - created_at).days
        if age_days <= 0:
            return 1.0
        
        # Exponential decay with half-life at RECENCY_DECAY_DAYS
        decay_factor = math.exp(-age_days / self.config.RECENCY_DECAY_DAYS)
        return decay_factor
    
    def process_feedback(self, feedback_id: int) -> Dict[str, Any]:
        """
        Process single feedback with trust-weighted scoring and state machine.
        
        Args:
            feedback_id: Feedback ID to process
            
        Returns:
            Dict with processing result
        """
        from api.models import Feedback, MerchantCategory, MerchantProfile
        
        try:
            feedback = Feedback.objects.get(id=feedback_id)
        except Feedback.DoesNotExist:
            return {
                'success': False,
                'error': f'Feedback {feedback_id} not found'
            }
        
        # Extract merchant identifier
        merchant_identifier = self._extract_merchant_identifier(
            feedback.merchant_name,
            feedback.upi_id,
            feedback.transaction_string
        )
        
        # Get user reputation
        user_id = feedback.user_id
        if not user_id:
            # Fallback: try to extract from transaction_id
            if '_' in feedback.transaction_id:
                user_id = feedback.transaction_id.split('_')[0]
            else:
                user_id = 'unknown'
        
        user_reputation, user_tier = self.get_user_reputation(user_id)
        
        # Determine category (corrected if provided, otherwise predicted)
        category = feedback.corrected_category if feedback.corrected_category else feedback.predicted_category
        
        # Calculate vote weight: reputation × confidence × time_decay
        time_decay = self._calculate_time_decay(feedback.created_at)
        vote_weight = user_reputation * feedback.user_confidence * time_decay
        
        with transaction.atomic():
            # Get or create MerchantCategory
            merchant_category, created = MerchantCategory.objects.get_or_create(
                merchant_identifier=merchant_identifier,
                category=category,
                defaults={
                    'displayed_confidence': feedback.user_confidence,
                    'verified_confidence': 0.0,
                    'aggregate_score': vote_weight,
                    'status': 'provisional' if feedback.user_confidence >= 0.8 else 'pending',
                    'is_primary': False,
                    'is_secondary': False,
                    'transaction_count': 1,
                    'last_seen': timezone.now()
                }
            )
            
            if not created:
                # Update existing category
                merchant_category.aggregate_score += vote_weight
                merchant_category.transaction_count += 1
                merchant_category.last_seen = timezone.now()
                
                # Apply recency decay to old votes
                self.apply_recency_decay(merchant_category)
            
            # Try to link to MerchantProfile if merchant_name available
            if feedback.merchant_name:
                normalized_merchant = normalize_merchant_name(feedback.merchant_name)
                if normalized_merchant:
                    try:
                        merchant_profile = MerchantProfile.objects.get(normalized_name=normalized_merchant)
                        merchant_category.merchant = merchant_profile
                    except MerchantProfile.DoesNotExist:
                        pass
            
            # Check for conflicts
            conflicting_categories = MerchantCategory.objects.filter(
                merchant_identifier=merchant_identifier,
                aggregate_score__gt=1.0
            ).exclude(category=category)
            
            if conflicting_categories.exists():
                # Mark as contested
                merchant_category.status = 'contested'
                for conflict in conflicting_categories:
                    conflict.status = 'contested'
                    conflict.save()
            
            # Check verification threshold
            if merchant_category.aggregate_score >= 2.5:
                merchant_category.status = 'verified'
                merchant_category.verified_confidence = min(
                    merchant_category.aggregate_score / 3.0,  # Normalize
                    0.99
                )
            
            merchant_category.save()
            
            # CRITICAL FIX: Create/update MerchantProfile for fast path lookup
            # Use merchant_identifier (UPI ID for UPI transactions) as normalized_name
            try:
                merchant_profile, created = MerchantProfile.objects.get_or_create(
                    normalized_name=merchant_identifier.lower(),  # Use UPI ID as normalized_name
                    defaults={
                        'merchant_name': merchant_identifier,  # Display name (UPI ID or merchant name)
                        'consensus_category': category,
                        'confidence': min(merchant_category.aggregate_score / 3.0, 0.99),
                        'vote_count': merchant_category.transaction_count,
                    }
                )
                
                if not created:
                    # Update existing profile with latest consensus
                    merchant_profile.consensus_category = category
                    merchant_profile.confidence = min(merchant_category.aggregate_score / 3.0, 0.99)
                    merchant_profile.vote_count = merchant_category.transaction_count
                    merchant_profile.save()
                
                # Link MerchantCategory to MerchantProfile
                merchant_category.merchant = merchant_profile
                merchant_category.save()
                
                # Invalidate cache for fast path
                from django.core.cache import cache
                cache_key = f"merchant_category:{merchant_identifier.lower()}"
                cache.delete(cache_key)
                
                logger.info(f"Updated MerchantProfile for {merchant_identifier} with category {category}")
            except Exception as e:
                logger.warning(f"Failed to create/update MerchantProfile for {merchant_identifier}: {e}", exc_info=True)
            
            # Update primary/secondary
            self.update_primary_secondary(merchant_identifier)
            
            # Mark feedback as processed
            feedback.processed = True
            feedback.processed_at = timezone.now()
            feedback.save()
            
            # Try immediate taxonomy update (non-blocking) - CRITICAL FIX 7
            if feedback.user_confidence >= 0.8:
                try:
                    update_success = self._update_taxonomy_embedding_immediate(
                        category_name=category,
                        example_text=feedback.transaction_string
                    )
                    
                    if not update_success:
                        # Queue for async processing instead (CRITICAL FIX 7)
                        logger.warning(f"Taxonomy update failed for {category}, queueing for async")
                        # Note: queue_taxonomy_update would be a Celery task (future enhancement)
                except Exception as e:
                    # Log error but continue (don't fail feedback) (CRITICAL FIX 7)
                    logger.error(f"Taxonomy update error for {category}: {e}", exc_info=True)
        
        return {
            'success': True,
            'merchant_identifier': merchant_identifier,
            'category': category,
            'status': merchant_category.status,
            'aggregate_score': merchant_category.aggregate_score,
            'is_primary': merchant_category.is_primary,
            'is_secondary': merchant_category.is_secondary
        }
    
    def apply_recency_decay(self, merchant_category) -> None:
        """
        Apply recency decay to old votes (6 months = 50% reduction).
        Handles "QR Code Swap Problem" (merchants switch QRs).
        
        Args:
            merchant_category: MerchantCategory instance to update
        """
        from api.models import Feedback
        
        six_months_ago = timezone.now() - timedelta(days=self.config.RECENCY_DECAY_DAYS)
        
        # Get all feedbacks for this category
        old_feedbacks = Feedback.objects.filter(
            merchant_name=merchant_category.merchant_identifier,
            corrected_category=merchant_category.category,
            created_at__lt=six_months_ago,
            processed=True
        )
        
        recent_feedbacks = Feedback.objects.filter(
            merchant_name=merchant_category.merchant_identifier,
            corrected_category=merchant_category.category,
            created_at__gte=six_months_ago,
            processed=True
        )
        
        # Calculate old vote weight (with 50% reduction)
        old_vote_weight = 0.0
        for feedback in old_feedbacks:
            user_id = feedback.user_id or (feedback.transaction_id.split('_')[0] if '_' in feedback.transaction_id else 'unknown')
            reputation, _ = self.get_user_reputation(user_id)
            time_decay = self._calculate_time_decay(feedback.created_at)
            weight = reputation * feedback.user_confidence * time_decay
            old_vote_weight += weight * self.config.RECENCY_DECAY_FACTOR  # 50% reduction
        
        # Calculate new vote weight (full weight)
        new_vote_weight = 0.0
        for feedback in recent_feedbacks:
            user_id = feedback.user_id or (feedback.transaction_id.split('_')[0] if '_' in feedback.transaction_id else 'unknown')
            reputation, _ = self.get_user_reputation(user_id)
            time_decay = self._calculate_time_decay(feedback.created_at)
            weight = reputation * feedback.user_confidence * time_decay
            new_vote_weight += weight
        
        # Update aggregate score
        merchant_category.aggregate_score = old_vote_weight + new_vote_weight
        merchant_category.save()
    
    def update_primary_secondary(self, merchant_identifier: str) -> None:
        """
        Update primary (>60%) and secondary (30-60%) categories.
        Handles "General Store Problem" (multiple categories per merchant).
        
        Args:
            merchant_identifier: Merchant identifier
        """
        from api.models import MerchantCategory
        
        categories = MerchantCategory.objects.filter(
            merchant_identifier=merchant_identifier,
            status__in=['verified', 'provisional']
        ).order_by('-aggregate_score')
        
        if not categories:
            return
        
        total_score = sum(c.aggregate_score for c in categories)
        if total_score == 0:
            return
        
        # Primary: >60% of total score
        primary = categories[0]
        primary_ratio = primary.aggregate_score / total_score
        
        if primary_ratio > self.config.PRIMARY_THRESHOLD:
            primary.is_primary = True
            primary.is_secondary = False
            primary.save()
        else:
            primary.is_primary = False
            primary.is_secondary = False
            primary.save()
        
        # Secondary: 30-60% of total score
        for category in categories[1:]:
            ratio = category.aggregate_score / total_score
            if self.config.SECONDARY_THRESHOLD <= ratio < self.config.PRIMARY_THRESHOLD:
                category.is_primary = False
                category.is_secondary = True
                category.save()
            elif ratio < self.config.SECONDARY_THRESHOLD:
                category.is_primary = False
                category.is_secondary = False
                category.save()
    
    def resolve_conflict(self, merchant_identifier: str) -> Optional[Dict[str, Any]]:
        """
        Resolve contested categories.
        Wait for tie-breaker (3rd vote) or highest score wins.
        
        Args:
            merchant_identifier: Merchant identifier
            
        Returns:
            Dict with resolution result or None if still contested
        """
        from api.models import MerchantCategory
        
        contested = MerchantCategory.objects.filter(
            merchant_identifier=merchant_identifier,
            status='contested'
        ).order_by('-aggregate_score')
        
        if contested.count() < 2:
            return None
        
        top_two = list(contested[:2])
        
        # Check if either has reached verification threshold
        for category in top_two:
            if category.aggregate_score >= 2.5:
                category.status = 'verified'
                category.save()
                
                # Mark other as secondary or remove
                other = [c for c in top_two if c != category][0]
                if other.aggregate_score >= 1.0:
                    other.status = 'provisional'
                    other.is_secondary = True
                    other.save()
                else:
                    other.delete()
                
                return {
                    'resolved': True,
                    'winner': category.category,
                    'loser': other.category if other.aggregate_score >= 1.0 else None
                }
        
        # Still contested, wait for more feedback
        return None
    
    def _update_taxonomy_embedding_immediate(self, category_name: str, example_text: str) -> bool:
        """
        Update taxonomy embedding immediately with race condition protection.
        
        CRITICAL FIX 4: Uses database locks to prevent race conditions.
        CRITICAL FIX 7: Non-blocking, doesn't fail feedback processing on error.
        
        Args:
            category_name: Category name to update
            example_text: Transaction example text to add
            
        Returns:
            True if update successful, False otherwise
        """
        import numpy as np
        import re
        from django.db import transaction
        from django.core.cache import cache
        from api.models import TaxonomyEmbedding
        from ml_common.model_manager import ModelManager
        
        try:
            with transaction.atomic():
                # Use select_for_update for row-level lock (CRITICAL FIX 4)
                tax_embedding = TaxonomyEmbedding.objects.select_for_update().get(
                    category_name=category_name
                )
                
            # Clean example text (same pattern as seed_taxonomy.py)
            cleaned_example = str(example_text).upper()
            cleaned_example = re.sub(r'Rs?\s*[\d,]+\.?\d*', 'AMOUNT', cleaned_example, flags=re.IGNORECASE)
            cleaned_example = re.sub(r'[\w\.-]+@[\w\.-]+', 'UPI_ID', cleaned_example)
            cleaned_example = re.sub(r'Ref\s+\d+', 'REF', cleaned_example, flags=re.IGNORECASE)
            cleaned_example = re.sub(r'TXN\s+\d+', 'TXN_ID', cleaned_example, flags=re.IGNORECASE)
            cleaned_example = re.sub(r'UTR\s+\d+', 'UTR', cleaned_example, flags=re.IGNORECASE)
            cleaned_example = re.sub(r'\s+', ' ', cleaned_example).strip()
            
            if not cleaned_example or len(cleaned_example) < 10:
                # Example too short or empty after cleaning
                return False
            
            # Add example atomically (deduplicate)
            examples_list = tax_embedding.examples or []
            if cleaned_example not in examples_list:
                examples_list.append(cleaned_example)
                # Limit to last 50 examples
                examples_list = examples_list[-50:]
                
                # Regenerate embedding using centroid method
                # Limit examples to prevent memory issues (CRITICAL FIX 5)
                MAX_EXAMPLES = 20
                texts = [f"{category_name}. {tax_embedding.description}."]
                texts.extend([str(ex) for ex in examples_list[:MAX_EXAMPLES]])
                
                # Get embedder
                embedder = ModelManager.get_embedder()
                
                # Process in batches to avoid memory issues
                batch_size = 32
                embeddings = []
                
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i+batch_size]
                    batch_embeddings = [embedder.embed(text) for text in batch_texts]
                    embeddings.extend(batch_embeddings)
                
                # Convert to numpy array and mean pool (centroid)
                embeddings_array = np.array(embeddings)
                new_embedding = np.mean(embeddings_array, axis=0)
                
                # Validate embedding (MAJOR FIX 15)
                assert new_embedding.shape == (384,), f"Expected 384-dim, got {new_embedding.shape}"
                assert not np.isnan(new_embedding).any(), "Embedding contains NaN"
                assert not np.isinf(new_embedding).any(), "Embedding contains Inf"
                
                # Update atomically
                tax_embedding.examples = examples_list
                tax_embedding.embedding = new_embedding.tolist()
                # Add embedding_version if field exists (will need migration)
                if hasattr(tax_embedding, 'embedding_version'):
                    from django.utils import timezone
                    tax_embedding.embedding_version = timezone.now().isoformat()
                    tax_embedding.save(update_fields=['examples', 'embedding', 'embedding_version'])
                else:
                    tax_embedding.save(update_fields=['examples', 'embedding'])
                
                # Invalidate cache
                cache.delete(f"taxonomy_embedding:{category_name}")
                
                logger.info(f"Taxonomy embedding updated for {category_name} with new example")
                return True
            else:
                # Example already exists, no update needed
                return True
                    
        except TaxonomyEmbedding.DoesNotExist:
            logger.warning(f"Taxonomy embedding not found for {category_name}")
            return False
        except Exception as e:
            logger.error(f"Taxonomy update failed for {category_name}: {e}", exc_info=True)
            return False
    
    def process_pending_feedbacks(
        self,
        batch_size: int = 100,
        immediate_only: bool = False
    ) -> Dict[str, Any]:
        """
        Process all pending feedbacks in batch.
        
        Args:
            batch_size: Number of feedbacks to process
            immediate_only: Only process high-confidence feedbacks
            
        Returns:
            Dict with processing results
        """
        from api.models import Feedback
        
        query = Feedback.objects.filter(processed=False)
        
        if immediate_only:
            query = query.filter(user_confidence__gte=self.config.IMMEDIATE_FEEDBACK_CONFIDENCE)
        
        pending = list(query[:batch_size])
        
        results = {
            'processed': 0,
            'errors': 0,
            'consensus_reached': 0,
            'conflicts_resolved': 0
        }
        
        for feedback in pending:
            try:
                result = self.process_feedback(feedback.id)
                if result.get('success'):
                    results['processed'] += 1
                    if result.get('status') == 'verified':
                        results['consensus_reached'] += 1
                else:
                    results['errors'] += 1
            except Exception as e:
                results['errors'] += 1
                print(f"Error processing feedback {feedback.id}: {e}")
        
        # Resolve conflicts for processed merchants
        merchant_identifiers = set(
            Feedback.objects.filter(processed=True, processed_at__isnull=False)
            .values_list('merchant_name', flat=True)
            .distinct()
        )
        
        for merchant_id in merchant_identifiers:
            if merchant_id:
                resolution = self.resolve_conflict(merchant_id)
                if resolution and resolution.get('resolved'):
                    results['conflicts_resolved'] += 1
        
        return results

