"""
Community Labeling Service - Real-time feedback processing with consensus.

Provides:
- Feedback storage and processing
- Consensus calculation with reputation + time decay
- Merchant profile updates
- Cache invalidation
- Event-driven updates
"""

import math
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
from collections import defaultdict
from django.utils import timezone
from django.db import transaction
from django.core.cache import cache
from .cache import CacheManager
from .utils import normalize_merchant_name


class CommunityLabelingService:
    """
    Processes user feedback and calculates consensus.
    Updates merchant profiles in real-time.
    """
    
    # Consensus thresholds
    MIN_VOTES_FOR_CONSENSUS = 3
    MIN_AGREEMENT_RATE = 0.7
    
    # Time decay parameters (30-day half-life)
    TIME_DECAY_DAYS = 30
    
    # Reputation bounds
    MIN_REPUTATION = 0.5
    MAX_REPUTATION = 2.0
    DEFAULT_REPUTATION = 1.0
    REPUTATION_INCREMENT = 0.1
    REPUTATION_DECREMENT = 0.05
    
    def __init__(self):
        self.cache = CacheManager()
    
    def process_feedback(
        self,
        transaction_id: str,
        merchant_name: str,
        suggested_category: str,
        user_category: str,
        accepted: bool,
        user_reputation: float = DEFAULT_REPUTATION,
        transaction_string: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process feedback and update consensus.
        
        Flow:
        1. Store feedback in crowdsourced_labels
        2. Calculate consensus for merchant
        3. Update merchant profile if consensus reached
        4. Invalidate cache
        5. Trigger VectorDB update (via vector_manager)
        6. Return consensus result
        
        Args:
            transaction_id: Unique transaction identifier
            merchant_name: Merchant name extracted from transaction
            suggested_category: Category suggested by ML
            user_category: Category chosen by user
            accepted: Whether user accepted suggestion
            user_reputation: User's reputation score (default 1.0)
            transaction_string: Original transaction string (optional)
            
        Returns:
            Dict with consensus result and update status
        """
        from api.models import MerchantProfile, CrowdsourcedLabel
        
        normalized_merchant = normalize_merchant_name(merchant_name)
        
        if not normalized_merchant:
            return {
                'success': False,
                'error': 'Invalid merchant name',
                'consensus_reached': False
            }
        
        # Step 1: Store feedback
        with transaction.atomic():
            # Get or create merchant profile
            merchant, created = MerchantProfile.objects.get_or_create(
                normalized_name=normalized_merchant,
                defaults={
                    'merchant_name': merchant_name,
                    'consensus_category': user_category,
                    'confidence': 0.5,
                    'vote_count': 0
                }
            )
            
            # Store feedback
            label = CrowdsourcedLabel.objects.create(
                merchant=merchant,
                transaction_string=transaction_string or '',
                suggested_category=suggested_category,
                user_category=user_category,
                accepted=accepted,
                reputation_weight=user_reputation,
                created_at=timezone.now()
            )
            
            # Step 2: Calculate consensus
            consensus = self._calculate_consensus(merchant)
            
            # Step 3: Update merchant profile if consensus reached
            updated = False
            if consensus['consensus_reached']:
                merchant.consensus_category = consensus['category']
                merchant.confidence = consensus['confidence']
                merchant.vote_count = consensus['vote_count']
                merchant.updated_at = timezone.now()
                merchant.save()
                updated = True
                
                # Step 4: Invalidate cache
                self.cache.invalidate_merchant(normalized_merchant)
                
                # Step 5: Trigger VectorDB update (will be handled by vector_manager)
                # This is a signal for the caller to update embeddings
        
        return {
            'success': True,
            'merchant_id': merchant.id,
            'consensus_reached': consensus['consensus_reached'],
            'consensus': consensus if consensus['consensus_reached'] else None,
            'profile_updated': updated,
            'label_id': label.id
        }
    
    def _calculate_consensus(self, merchant) -> Dict[str, Any]:
        """
        Calculate consensus for a merchant.
        
        Formula:
        consensus_score = Σ(feedback_weight × time_decay) / total_weight
        
        where:
          feedback_weight = user_reputation × (1.0 if correct else 0.0)
          time_decay = exp(-days_old / 30)  # 30-day half-life
        
        Consensus Threshold:
        - Need ≥3 feedbacks with ≥70% agreement
        - Weighted confidence = agreement_rate × avg_reputation
        
        Args:
            merchant: MerchantProfile instance
            
        Returns:
            Dict with consensus result
        """
        from api.models import CrowdsourcedLabel
        
        labels = CrowdsourcedLabel.objects.filter(merchant=merchant).order_by('-created_at')
        
        if labels.count() < self.MIN_VOTES_FOR_CONSENSUS:
            return {
                'consensus_reached': False,
                'reason': f'Insufficient votes (need {self.MIN_VOTES_FOR_CONSENSUS}, have {labels.count()})'
            }
        
        # Group by category with time-decayed weights
        category_votes = defaultdict(list)
        now = timezone.now()
        
        for label in labels:
            # Calculate time decay
            age_days = (now - label.created_at).days
            time_decay = math.exp(-age_days / self.TIME_DECAY_DAYS)
            
            # Calculate weighted vote
            weight = label.reputation_weight * time_decay
            
            # Add to category votes
            category_votes[label.user_category].append(weight)
        
        if not category_votes:
            return {
                'consensus_reached': False,
                'reason': 'No valid votes found'
            }
        
        # Calculate category scores
        category_scores = {
            cat: sum(weights) / len(weights)
            for cat, weights in category_votes.items()
        }
        
        # Find top category
        top_category = max(category_scores, key=category_scores.get)
        top_score = category_scores[top_category]
        
        # Calculate agreement rate
        total_votes = sum(len(v) for v in category_votes.values())
        top_votes = len(category_votes[top_category])
        agreement_rate = top_votes / total_votes if total_votes > 0 else 0
        
        # Check if consensus reached
        if agreement_rate < self.MIN_AGREEMENT_RATE:
            return {
                'consensus_reached': False,
                'reason': f'Agreement rate too low ({agreement_rate:.2f} < {self.MIN_AGREEMENT_RATE})',
                'top_category': top_category,
                'agreement_rate': agreement_rate
            }
        
        # Calculate final confidence
        # Weighted by both agreement rate and average reputation score
        avg_reputation = sum(
            label.reputation_weight for label in labels
        ) / labels.count()
        
        confidence = min(agreement_rate * top_score, 0.99)
        
        return {
            'consensus_reached': True,
            'category': top_category,
            'confidence': confidence,
            'vote_count': total_votes,
            'agreement_rate': agreement_rate,
            'avg_reputation': avg_reputation,
            'category_distribution': {
                cat: len(votes) for cat, votes in category_votes.items()
            }
        }
    
    def update_user_reputation(
        self,
        user_id: str,
        was_correct: bool,
        current_reputation: float = DEFAULT_REPUTATION
    ) -> float:
        """
        Update user reputation based on feedback accuracy.
        
        Reputation System (Simple MVP):
        - New users: 1.0
        - Early accurate feedback: +0.1 per correct (max 2.0)
        - Incorrect feedback: -0.05 (min 0.5)
        
        Args:
            user_id: User identifier
            was_correct: Whether the feedback was correct
            current_reputation: Current reputation score
            
        Returns:
            Updated reputation score
        """
        if was_correct:
            new_reputation = min(
                current_reputation + self.REPUTATION_INCREMENT,
                self.MAX_REPUTATION
            )
        else:
            new_reputation = max(
                current_reputation - self.REPUTATION_DECREMENT,
                self.MIN_REPUTATION
            )
        
        # Store in cache for quick lookup
        cache_key = f"user_reputation:{user_id}"
        cache.set(cache_key, new_reputation, timeout=86400 * 30)  # 30 days
        
        return new_reputation
    
    def get_user_reputation(self, user_id: str) -> float:
        """
        Get user reputation from cache or default.
        
        Args:
            user_id: User identifier
            
        Returns:
            Reputation score
        """
        cache_key = f"user_reputation:{user_id}"
        reputation = cache.get(cache_key)
        
        if reputation is None:
            return self.DEFAULT_REPUTATION
        
        return reputation
    
    def get_merchant_consensus(self, merchant_name: str) -> Optional[Dict[str, Any]]:
        """
        Get current consensus for a merchant.
        
        Args:
            merchant_name: Merchant name
            
        Returns:
            Consensus dict or None if not found
        """
        from api.models import MerchantProfile
        
        normalized_merchant = normalize_merchant_name(merchant_name)
        
        try:
            merchant = MerchantProfile.objects.get(normalized_name=normalized_merchant)
            return self._calculate_consensus(merchant)
        except MerchantProfile.DoesNotExist:
            return None
    
    def get_merchant_feedback_history(
        self,
        merchant_name: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Get feedback history for a merchant.
        
        Args:
            merchant_name: Merchant name
            limit: Maximum number of feedbacks to return
            
        Returns:
            List of feedback dicts
        """
        from api.models import MerchantProfile, CrowdsourcedLabel
        
        normalized_merchant = normalize_merchant_name(merchant_name)
        
        try:
            merchant = MerchantProfile.objects.get(normalized_name=normalized_merchant)
            labels = CrowdsourcedLabel.objects.filter(
                merchant=merchant
            ).order_by('-created_at')[:limit]
            
            return [
                {
                    'id': label.id,
                    'transaction_string': label.transaction_string,
                    'suggested_category': label.suggested_category,
                    'user_category': label.user_category,
                    'accepted': label.accepted,
                    'reputation_weight': label.reputation_weight,
                    'created_at': label.created_at.isoformat()
                }
                for label in labels
            ]
        except MerchantProfile.DoesNotExist:
            return []

