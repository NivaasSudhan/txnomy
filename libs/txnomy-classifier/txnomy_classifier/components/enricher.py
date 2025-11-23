"""
Input Enricher - Preprocessing layer for transaction classification.

Provides:
- Text normalization and cleaning
- Sensitive data masking (UPI IDs, account numbers, PII)
- Quick merchant lookup for hints
- Boilerplate removal
- Context enrichment for downstream layers
"""

import re
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

# Optional Django imports
try:
    from django.core.cache import cache as django_cache
    DJANGO_AVAILABLE = True
except ImportError:
    DJANGO_AVAILABLE = False
    django_cache = None

from .utils import normalize_merchant_name, extract_merchant_from_description

# Try to import CacheManager (Django-dependent)
import sys
import os
from pathlib import Path

def _find_project_root():
    """Find the project root directory by looking for common markers."""
    current = Path(__file__).resolve()
    # Look for project root markers
    markers = ['docker-compose.yml', 'manage.py', 'apps', 'libs']
    for parent in [current] + list(current.parents):
        # Check if this directory contains project markers
        if any((parent / marker).exists() for marker in markers):
            # Check if apps/svc-classifier exists
            svc_classifier = parent / 'apps' / 'svc-classifier'
            if svc_classifier.exists():
                return str(svc_classifier)
    # Fallback: try common paths
    for path_str in ['/app/apps/svc-classifier', '/app', os.path.join(os.path.dirname(__file__), '../../../../apps/svc-classifier')]:
        path = Path(path_str)
        if path.exists():
            return str(path)
    return None

# Try to import CacheManager
try:
    project_path = _find_project_root()
    if project_path and project_path not in sys.path:
        sys.path.insert(0, project_path)
    from core.cache import CacheManager
    CACHE_MANAGER_AVAILABLE = True
except ImportError:
    CACHE_MANAGER_AVAILABLE = False
    CacheManager = None


@dataclass
class EnrichmentResult:
    """Result of input enrichment."""
    enriched_text: str
    original_text: str
    masked_text: str
    hints: Dict[str, Any]
    should_skip_ml: bool


class InputEnricher:
    """
    Input preprocessing and enrichment layer.
    Runs BEFORE NER to provide clean text and merchant hints.
    """
    
    # Patterns for sensitive data
    UPI_ID_PATTERN = re.compile(r'\b\d{6,10}@[a-z]+\b', re.IGNORECASE)
    ACCOUNT_PATTERN = re.compile(r'\b(?:XXXX|XX)\d{4,6}\b', re.IGNORECASE)
    PHONE_PATTERN = re.compile(r'\+?\d{1,3}[-.\s]?\(?\d{1,4}\)?[-.\s]?\d{1,4}[-.\s]?\d{1,9}')
    AMOUNT_PATTERN = re.compile(r'(?:Rs\.?|INR|₹)\s*[\d,]+\.?\d*', re.IGNORECASE)
    
    # Boilerplate phrases to remove
    BOILERPLATE_PHRASES = [
        r'\bUPI\s+Dr\s+to\b',
        r'\bUPI\s+Cr\s+from\b',
        r'\bUPI\s+Dr\b',
        r'\bUPI\s+Cr\b',
        r'\bUPI\b',
        r'\bPOS\b',
        r'\bDEBIT\b',
        r'\bCREDIT\b',
        r'\bPAYMENT\b',
        r'\bRef\s*:?\s*\w+\b',
        r'\bUTR\s*:?\s*\w+\b',
        r'\bTxn\s*:?\s*\w+\b',
        r'\bsent\s+to\b',
        r'\breceived\s+from\b',
    ]
    
    # High confidence threshold for skipping ML
    SKIP_ML_CONFIDENCE = 0.95
    SKIP_ML_MIN_VOTES = 10
    
    def __init__(self, cache=None, data_store=None):
        """
        Initialize enricher.
        
        Args:
            cache: Optional cache adapter (ICache interface). 
                   If None, tries to use CacheManager if available.
            data_store: Optional data store adapter (IDataStore interface).
                       If None, tries to use Django models if available.
        """
        if cache is not None:
            self.cache = cache
        elif CACHE_MANAGER_AVAILABLE:
            self.cache = CacheManager()
        else:
            self.cache = None  # No cache available
        
        self.data_store = data_store
    
    def enrich(self, transaction_string: str) -> EnrichmentResult:
        """
        Enrich transaction with merchant hints and cleaned text.
        
        Flow:
        1. Normalize text (lowercase, strip whitespace)
        2. Mask sensitive data (UPI IDs, account numbers)
        3. Strip boilerplate ("UPI Dr to", "Rs", etc.)
        4. Quick merchant lookup (cache → DB)
        5. Return enriched text + hints
        
        Args:
            transaction_string: Raw transaction string
            
        Returns:
            EnrichmentResult with enriched text and hints
        """
        if not transaction_string or not transaction_string.strip():
            return self._empty_result(transaction_string)
        
        original_text = transaction_string
        
        # Step 1: Create masked version (for logging/privacy)
        masked_text = self._mask_sensitive_data(transaction_string)
        
        # Step 2: Normalize text
        normalized_text = self._normalize_text(transaction_string)
        
        # Step 3: Remove boilerplate
        cleaned_text = self._remove_boilerplate(normalized_text)
        
        # Step 4: Quick merchant lookup
        merchant_name = extract_merchant_from_description(cleaned_text)
        normalized_merchant = normalize_merchant_name(merchant_name)
        
        hints = self._get_merchant_hints(normalized_merchant)
        
        # Step 5: Determine if we can skip ML
        should_skip_ml = self._should_skip_ml(hints)
        
        return EnrichmentResult(
            enriched_text=cleaned_text,
            original_text=original_text,
            masked_text=masked_text,
            hints=hints,
            should_skip_ml=should_skip_ml
        )
    
    def _normalize_text(self, text: str) -> str:
        """
        Normalize text for consistent processing.
        
        - Lowercase conversion
        - Whitespace normalization
        - Unicode normalization
        """
        # Lowercase
        text = text.lower()
        
        # Normalize unicode (e.g., ₹ → rs)
        text = text.replace('₹', 'rs')
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def _mask_sensitive_data(self, text: str) -> str:
        """
        Mask sensitive data for privacy.
        
        Masks:
        - UPI IDs: 762176@okicici → [UPI_ID]
        - Account numbers: XXXX1234 → [ACCOUNT]
        - Phone numbers: +91-9876543210 → [PHONE]
        - Amounts: Rs 25.50 → [AMOUNT]
        """
        masked = text
        
        # Mask UPI IDs
        masked = self.UPI_ID_PATTERN.sub('[UPI_ID]', masked)
        
        # Mask account numbers
        masked = self.ACCOUNT_PATTERN.sub('[ACCOUNT]', masked)
        
        # Mask phone numbers
        masked = self.PHONE_PATTERN.sub('[PHONE]', masked)
        
        # Mask amounts
        masked = self.AMOUNT_PATTERN.sub('[AMOUNT]', masked)
        
        return masked
    
    def _remove_boilerplate(self, text: str) -> str:
        """
        Remove common boilerplate phrases.
        
        Removes: "UPI Dr to", "UPI Cr from", "Ref", "UTR", etc.
        Keeps: Merchant name, location, meaningful context
        """
        cleaned = text
        
        for pattern in self.BOILERPLATE_PHRASES:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
        
        # Remove amounts (already extracted, not needed for classification)
        cleaned = self.AMOUNT_PATTERN.sub('', cleaned)
        
        # Normalize whitespace again after removal
        cleaned = re.sub(r'\s+', ' ', cleaned)
        cleaned = cleaned.strip()
        
        return cleaned
    
    def enrich_for_semantic(self, transaction_string: str, amount: float = None) -> str:
        """
        Enrich transaction string with context for semantic matching.
        
        Adds contextual hints based on:
        - Amount ranges (e.g., "small amount", "large amount")
        - UPI provider patterns (e.g., "@okicici", "@phonepe")
        - Transaction text patterns (e.g., "paid to", "sent to")
        - Frequency indicators
        
        This enriched text is used for generating semantic embeddings,
        helping match transactions to taxonomy categories even when
        merchant names are absent (UPI-only transactions).
        
        Args:
            transaction_string: Original transaction string
            amount: Transaction amount (optional)
            
        Returns:
            Enriched text with contextual hints for semantic matching
        """
        if not transaction_string:
            return ""
        
        enriched_parts = []
        text_lower = transaction_string.lower()
        
        # Extract UPI provider patterns with category-specific context
        # Only use strong signals (Utilities) - other UPI providers are ambiguous
        upi_providers = {
            # Utilities (strong signals - only these are reliable)
            '@jio': 'jio mobile recharge utilities bill',
            '@airtelpaymentsbank': 'airtel mobile recharge utilities bill',
            '@airtel': 'airtel mobile utilities',
            # Don't add category hints for other UPI providers - they're too ambiguous
            # Amount and transaction patterns are better indicators
        }
        
        # Add UPI provider context with category hints (only for reliable patterns)
        for upi_pattern, context in upi_providers.items():
            if upi_pattern in text_lower:
                enriched_parts.append(context)
        
        # Add amount-based context with category hints (if amount provided)
        if amount:
            # Food: Small-medium amounts (meals, groceries) - very specific ranges
            if 30 <= amount <= 800:
                enriched_parts.append('food meal grocery restaurant transaction')
            elif 800 < amount <= 2000:
                enriched_parts.append('food grocery shopping transaction')
            elif 2000 < amount <= 5000:
                enriched_parts.append('grocery shopping food transaction')
            
            # Transport: Small-medium amounts (rides, fuel) - very specific ranges
            if 20 <= amount <= 500:
                enriched_parts.append('transport ride fuel taxi uber ola transaction')
            elif 500 < amount <= 2000:
                enriched_parts.append('transport fuel topup petrol diesel transaction')
            elif 2000 < amount <= 5000:
                enriched_parts.append('transport fuel purchase large transaction')
            
            # Utilities: Small-medium amounts (bills, recharge) - very specific ranges
            if 50 <= amount <= 1000:
                enriched_parts.append('utilities bill recharge electricity water mobile transaction')
            elif 1000 < amount <= 2000:
                enriched_parts.append('utilities bill payment transaction')
            
            # Shopping: Medium amounts (online shopping, retail)
            if 200 <= amount <= 5000:
                enriched_parts.append('shopping purchase online retail transaction')
            elif 5000 < amount <= 10000:
                enriched_parts.append('shopping large purchase transaction')
            
            # Housing: Large amounts (rent, EMI)
            if amount >= 8000:
                enriched_parts.append('housing rent emi transaction')
            elif amount >= 5000:
                enriched_parts.append('housing rent payment transaction')
            
            # Financial: Large amounts (loans, investments, EMIs)
            if amount >= 5000:
                enriched_parts.append('financial investment loan emi transaction')
            elif amount >= 2000:
                enriched_parts.append('financial payment transaction')
            
            # Generic amount hints (fallback)
            if amount < 100:
                enriched_parts.append('small amount transaction')
            elif amount < 500:
                enriched_parts.append('medium amount transaction')
            elif amount < 2000:
                enriched_parts.append('moderate amount transaction')
            elif amount < 10000:
                enriched_parts.append('large amount transaction')
            else:
                enriched_parts.append('very large amount transaction')
        
        # Add transaction pattern context with category hints
        if 'paid to' in text_lower or 'payment' in text_lower or 'sent to' in text_lower:
            enriched_parts.append('payment transaction')
        if 'received' in text_lower or 'credited' in text_lower:
            enriched_parts.append('receipt transaction income')
        if 'refund' in text_lower:
            enriched_parts.append('refund transaction')
        
        # Add recharge/bill keywords (strong signal for Utilities)
        if 'recharge' in text_lower or 'bill' in text_lower:
            enriched_parts.append('utilities recharge bill')
        
        # Add food-related keywords from transaction text
        food_keywords = ['restaurant', 'food', 'meal', 'grocery', 'kirana', 'swiggy', 'zomato', 'cafe', 'eat']
        if any(kw in text_lower for kw in food_keywords):
            enriched_parts.append('food restaurant meal transaction')
        
        # Add transport-related keywords from transaction text
        transport_keywords = ['uber', 'ola', 'taxi', 'fuel', 'petrol', 'diesel', 'metro', 'bus', 'ride', 'auto']
        if any(kw in text_lower for kw in transport_keywords):
            enriched_parts.append('transport ride fuel transaction')
        
        # Add financial-related keywords from transaction text
        financial_keywords = ['emi', 'loan', 'insurance', 'premium', 'lic', 'investment', 'sip', 'installment']
        if any(kw in text_lower for kw in financial_keywords):
            enriched_parts.append('financial emi loan insurance transaction')
        
        # Add health-related keywords from transaction text
        health_keywords = ['pharmacy', 'medical', 'medicine', 'hospital', 'doctor', 'fitness', 'gym', 'clinic', 'lab', 'test']
        if any(kw in text_lower for kw in health_keywords):
            enriched_parts.append('health pharmacy medical hospital transaction')
        
        # Add personal care-related keywords from transaction text
        personal_care_keywords = ['salon', 'spa', 'beauty', 'grooming', 'haircut', 'parlour', 'nykaa', 'purplle', 'cosmetics']
        if any(kw in text_lower for kw in personal_care_keywords):
            enriched_parts.append('personal care salon spa beauty transaction')
        
        # Add personal-related keywords from transaction text
        personal_keywords = ['gift', 'donation', 'personal', 'transfer', 'p2p', 'friend', 'family', 'charity', 'contribution', 'relative']
        if any(kw in text_lower for kw in personal_keywords):
            enriched_parts.append('personal gift donation transfer transaction')
        
        # Add travel-related keywords from transaction text
        travel_keywords = ['travel', 'hotel', 'flight', 'vacation', 'booking', 'trip', 'oyo', 'makemytrip', 'goibibo', 'irctc', 'airline', 'ticket', 'journey', 'tour', 'accommodation']
        if any(kw in text_lower for kw in travel_keywords):
            enriched_parts.append('travel hotel flight vacation transaction')
        
        # Keep original transaction text but with boilerplate removed
        cleaned = self._remove_boilerplate(self._normalize_text(transaction_string))
        
        # Combine: original cleaned text + contextual hints
        if enriched_parts:
            context_hints = ' '.join(enriched_parts)
            enriched_text = f"{cleaned} {context_hints}"
        else:
            enriched_text = cleaned
        
        return enriched_text.strip()
    
    def _get_merchant_hints(self, normalized_merchant: str) -> Dict[str, Any]:
        """
        Get merchant hints from cache or database.
        
        Returns hints:
        - merchant_found: bool
        - consensus_category: str
        - confidence: float
        - vote_count: int
        - aliases: List[str]
        - exemplar_snippets: List[str]
        """
        if not normalized_merchant:
            return self._empty_hints()
        
        # Try cache first (fastest path)
        if self.cache:
            cached_result = self.cache.get_merchant_category(normalized_merchant)
            if cached_result:
                return {
                    'merchant_found': True,
                    'consensus_category': cached_result['category'],
                    'confidence': cached_result['confidence'],
                    'vote_count': cached_result['vote_count'],
                    'aliases': [],  # Not stored in cache
                    'exemplar_snippets': [],  # Not stored in cache
                    'source': 'cache'
                }
        
        # Try data store adapter (preferred over direct Django access)
        if self.data_store:
            merchant_data = self.data_store.get_merchant_profile(normalized_merchant)
            if merchant_data:
                hints = {
                    'merchant_found': True,
                    'consensus_category': merchant_data['consensus_category'],
                    'confidence': merchant_data['confidence'],
                    'vote_count': merchant_data['vote_count'],
                    'aliases': [],  # TODO: Add aliases to merchant data
                    'exemplar_snippets': [],  # TODO: Get exemplars from data store
                    'source': 'data_store'
                }
                
                # Cache for future lookups
                if self.cache:
                    self.cache.set_merchant_category(
                        normalized_name=normalized_merchant,
                        category=merchant_data['consensus_category'],
                        confidence=merchant_data['confidence'],
                        vote_count=merchant_data['vote_count']
                    )
                
                return hints
        
        # Fallback to Django models only if data_store not provided (for backward compatibility)
        try:
            from api.models import MerchantProfile, DescriptionExemplar
            
            merchant = MerchantProfile.objects.get(normalized_name=normalized_merchant)
            
            # Get exemplar snippets (up to 3)
            exemplars = DescriptionExemplar.objects.filter(
                merchant=merchant
            ).order_by('-created_at')[:3]
            
            exemplar_snippets = [
                ex.description[:50] + '...' if len(ex.description) > 50 else ex.description
                for ex in exemplars
            ]
            
            hints = {
                'merchant_found': True,
                'consensus_category': merchant.consensus_category,
                'confidence': merchant.confidence,
                'vote_count': merchant.vote_count,
                'aliases': [],  # TODO: Add aliases field to MerchantProfile
                'exemplar_snippets': exemplar_snippets,
                'source': 'database'
            }
            
            # Cache for future lookups
            if self.cache:
                self.cache.set_merchant_category(
                    normalized_name=normalized_merchant,
                    category=merchant.consensus_category,
                    confidence=merchant.confidence,
                    vote_count=merchant.vote_count
                )
            
            return hints
            
        except Exception:
            # Merchant not found
            return self._empty_hints()
    
    def _should_skip_ml(self, hints: Dict[str, Any]) -> bool:
        """
        Determine if we can skip ML pipeline based on hints.
        
        Skip if:
        - Merchant found
        - Confidence >= 0.95
        - Vote count >= 10
        """
        if not hints.get('merchant_found'):
            return False
        
        confidence = hints.get('confidence', 0.0)
        vote_count = hints.get('vote_count', 0)
        
        return (
            confidence >= self.SKIP_ML_CONFIDENCE and
            vote_count >= self.SKIP_ML_MIN_VOTES
        )
    
    def _empty_hints(self) -> Dict[str, Any]:
        """Return empty hints structure."""
        return {
            'merchant_found': False,
            'consensus_category': None,
            'confidence': 0.0,
            'vote_count': 0,
            'aliases': [],
            'exemplar_snippets': [],
            'source': None
        }
    
    def _empty_result(self, original_text: str) -> EnrichmentResult:
        """Return empty enrichment result."""
        return EnrichmentResult(
            enriched_text='',
            original_text=original_text or '',
            masked_text='',
            hints=self._empty_hints(),
            should_skip_ml=False
        )

