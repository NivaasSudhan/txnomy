"""
Transaction Normalizer - Pre-processing for NER layer.

Provides:
- Unicode NFKC normalization
- Sensitive data masking (numerics, account numbers)
- Boilerplate stripping
- Merchant separator normalization
- Stop phrase removal per issuer style
"""

import re
import unicodedata
from typing import List, Dict, Optional


class TransactionNormalizer:
    """
    Normalizes transaction text for NER extraction.
    
    Performs:
    - Unicode NFKC normalization
    - Space collapse and boilerplate stripping
    - Numeric masking (>8 digits → <NUM>, account last4 → XX<last4>)
    - Merchant separator normalization ("to/paid to/at/with" → "to")
    - Stop phrase removal per issuer style
    """
    
    # Patterns for sensitive data
    LONG_NUMERIC_PATTERN = re.compile(r'\b\d{9,}\b')  # 9+ digits
    ACCOUNT_LAST4_PATTERN = re.compile(r'\b(?:XXXX|XX|XXXX-)\d{4}\b', re.IGNORECASE)
    UPI_ID_PATTERN = re.compile(r'\b\d{6,10}@[a-z]+\b', re.IGNORECASE)
    REF_CODE_PATTERNS = [
        re.compile(r'\brrn\s*:?\s*\d+\b', re.IGNORECASE),
        re.compile(r'\butr\s*:?\s*\d+\b', re.IGNORECASE),
        re.compile(r'\bref\s*:?\s*\w+\b', re.IGNORECASE),
        re.compile(r'\bref#\s*\w+\b', re.IGNORECASE),
    ]
    
    # Boilerplate phrases to remove
    BOILERPLATE_PHRASES = [
        r'\bupi-?\s*dr\s+to\b',
        r'\bupi-?\s*cr\s+from\b',
        r'\bupi-?\s*dr\b',
        r'\bupi-?\s*cr\b',
        r'\bupi-?\b',
        r'\bimps-?\b',
        r'\bpos\b',
        r'\bdebit\b',
        r'\bcredit\b',
        r'\bpayment\b',
        r'\bsent\s+to\b',
        r'\breceived\s+from\b',
        r'\bpaid\s+to\b',
        r'\bpaid\s+at\b',
    ]
    
    # Merchant separator normalization
    MERCHANT_SEPARATORS = [
        (r'\bpaid\s+to\b', 'to'),
        (r'\bpaid\s+at\b', 'to'),
        (r'\bwith\b', 'to'),
        (r'\bat\b', 'to'),  # Only when followed by merchant name
    ]
    
    # Stop phrases per issuer (common patterns)
    STOP_PHRASES = [
        r'\bvia\s+\w+\b',  # "via phonepe", "via gpay"
        r'\bon\s+\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',  # Dates
        r'\bat\s+\d{1,2}:\d{2}\b',  # Times
    ]
    
    # Currency tokens
    CURRENCY_PATTERN = re.compile(r'\b(?:rs|inr|₹)\b', re.IGNORECASE)
    
    def __init__(self):
        """Initialize normalizer."""
        pass
    
    def normalize(self, raw_norm: str) -> str:
        """
        Normalize transaction text.
        
        Args:
            raw_norm: Normalized description string (already lowercase, boilerplate stripped)
            
        Returns:
            Normalized text ready for NER
        """
        if not raw_norm or not raw_norm.strip():
            return ""
        
        text = raw_norm
        
        # Step 1: Unicode NFKC normalization
        text = unicodedata.normalize('NFKC', text)
        
        # Step 2: Collapse spaces
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        # Step 3: Mask long numerics (>8 digits)
        text = self._mask_long_numerics(text)
        
        # Step 4: Mask account last4 (XX1234 format)
        text = self._mask_account_numbers(text)
        
        # Step 5: Normalize merchant separators
        text = self._normalize_separators(text)
        
        # Step 6: Remove stop phrases
        text = self._remove_stop_phrases(text)
        
        # Step 7: Collapse spaces again
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def mask_sensitive(self, text: str) -> str:
        """
        Mask sensitive data in text.
        
        Args:
            text: Input text
            
        Returns:
            Text with sensitive data masked
        """
        masked = text
        
        # Mask UPI IDs
        masked = self.UPI_ID_PATTERN.sub('<UPI_ID>', masked)
        
        # Mask long numerics
        masked = self._mask_long_numerics(masked)
        
        # Mask account numbers
        masked = self._mask_account_numbers(masked)
        
        return masked
    
    def strip_boilerplate(self, text: str) -> str:
        """
        Strip boilerplate phrases.
        
        Args:
            text: Input text
            
        Returns:
            Text with boilerplate removed
        """
        cleaned = text
        
        for pattern in self.BOILERPLATE_PHRASES:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
        
        # Remove REF_CODE patterns
        for pattern in self.REF_CODE_PATTERNS:
            cleaned = pattern.sub('', cleaned)
        
        # Collapse spaces
        cleaned = re.sub(r'\s+', ' ', cleaned)
        cleaned = cleaned.strip()
        
        return cleaned
    
    def _mask_long_numerics(self, text: str) -> str:
        """Mask numerics with 9+ digits as <NUM>."""
        return self.LONG_NUMERIC_PATTERN.sub('<NUM>', text)
    
    def _mask_account_numbers(self, text: str) -> str:
        """
        Mask account numbers (XX1234 format) as XX<last4>.
        
        Example: XX1234 → XX1234 (keep last4 visible for context)
        """
        def replace_account(match):
            account = match.group(0)
            # Extract last 4 digits
            last4_match = re.search(r'\d{4}$', account)
            if last4_match:
                return f"XX{last4_match.group(0)}"
            return account
        
        return self.ACCOUNT_LAST4_PATTERN.sub(replace_account, text)
    
    def _normalize_separators(self, text: str) -> str:
        """Normalize merchant separators to 'to'."""
        normalized = text
        
        for pattern, replacement in self.MERCHANT_SEPARATORS:
            # Only replace "at" if it's likely a separator (not part of location)
            if 'at' in pattern.lower():
                # More conservative: only replace standalone "at" not followed by common location words
                normalized = re.sub(r'\bat\s+(?!\w+\s+(?:station|road|street|avenue|nagar|pur|bad))\b', replacement, normalized, flags=re.IGNORECASE)
            else:
                normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
        
        return normalized
    
    def _remove_stop_phrases(self, text: str) -> str:
        """Remove stop phrases per issuer style."""
        cleaned = text
        
        for pattern in self.STOP_PHRASES:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
        
        return cleaned


