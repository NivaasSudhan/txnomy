"""
ML Common NER (Named Entity Recognition)
Mock implementation for merchant extraction.
TODO: Replace with actual NER model (spaCy, transformers, etc.).
"""
from typing import Dict, Any, List
import re
from .interfaces import INERExtractor


class MockNERExtractor(INERExtractor):
    """
    Mock NER extractor using simple regex patterns.
    TODO: Replace with spaCy or transformer-based NER model.
    """
    
    def __init__(self):
        """Initialize mock NER extractor."""
        # Simple patterns for demo purposes
        self.location_pattern = re.compile(r'\b[A-Z]{2}\b')  # State codes
        self.amount_pattern = re.compile(r'\$?[\d,]+\.\d{2}')
    
    def extract_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract entities from transaction string.
        TODO: Use actual NER model for proper entity recognition.
        """
        entities = {
            'merchant': self.extract_merchant(text),
            'location': self._extract_location(text),
            'raw_text': text,
        }
        return entities
    
    def extract_merchant(self, text: str) -> str:
        """
        Extract merchant name (simplified heuristic).
        
        CRITICAL FIX: For UPI transactions, prioritize UPI ID as merchant identifier.
        This ensures that "UPI-987654@paytm-Rs 1200-Grocery Store" uses "987654@paytm"
        as the merchant, not "grocery store".
        
        TODO: Use NER model to properly identify ORG entities.
        """
        # CRITICAL: Extract UPI ID first (for "The Moat" - merchant learning)
        from ml_common.utils.extractors import extract_merchant_identifier
        upi_id = extract_merchant_identifier(text)
        
        if upi_id:
            # For UPI transactions, use UPI ID as merchant identifier
            return upi_id.lower()
        
        # For non-UPI transactions, use heuristic extraction
        # Simple heuristic: take first few words before location/numbers
        text = text.strip()
        
        # Remove common prefixes
        for prefix in ['POS ', 'DEBIT ', 'CREDIT ', 'PAYMENT ']:
            if text.startswith(prefix):
                text = text[len(prefix):]
        
        # Take up to first location/number pattern
        parts = text.split()
        merchant_parts = []
        for part in parts:
            if self.location_pattern.match(part) or part.isdigit():
                break
            merchant_parts.append(part)
        
        return ' '.join(merchant_parts[:5]) if merchant_parts else text
    
    def _extract_location(self, text: str) -> str:
        """Extract location from transaction string."""
        match = self.location_pattern.search(text)
        return match.group(0) if match else None


class MBertNERExtractor(INERExtractor):
    """
    mBERT-based NER extractor for merchant extraction.
    
    Uses bert-base-multilingual-cased for token classification.
    This is a simplified implementation for Phase 1.2.
    In production, this would be fine-tuned on transaction data.
    """
    
    def __init__(self):
        """
        Initialize mBERT NER model.
        
        For MVP, we use a rule-based approach with mBERT tokenization.
        TODO: Fine-tune on India-specific UPI transaction data.
        """
        from transformers import AutoTokenizer
        
        self.tokenizer = AutoTokenizer.from_pretrained('bert-base-multilingual-cased')
        
        # Patterns for UPI transactions
        self.upi_pattern = re.compile(r'(\d+)@([a-z]+)')  # 762176@okicici
        self.amount_pattern = re.compile(r'Rs\.?\s*([\d,]+\.?\d*)')  # Rs 170.47
        self.location_pattern = re.compile(r'\b[A-Z]{2}\b')  # State codes like WA, CA
    
    def extract_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract entities from transaction string.
        
        For UPI transactions, we extract:
        - UPI ID (if present)
        - Amount (if present)
        - Merchant name (heuristic extraction)
        - Location (if present)
        
        Args:
            text: Transaction string
        
        Returns:
            Dict with extracted entities
        """
        entities = {
            'merchant': self.extract_merchant(text),
            'upi_id': self._extract_upi_id(text),
            'amount': self._extract_amount(text),
            'location': self._extract_location(text),
            'raw_text': text,
            'confidence': 0.7,  # Heuristic confidence
        }
        return entities
    
    def extract_merchant(self, text: str) -> str:
        """
        Extract merchant name from transaction string.
        
        CRITICAL FIX: For UPI transactions, prioritize UPI ID as merchant identifier.
        This ensures that "UPI-987654@paytm-Rs 1200-Grocery Store" uses "987654@paytm"
        as the merchant, not "grocery store".
        
        Strategy:
        1. Extract UPI ID first (if present, use as merchant)
        2. If no UPI ID, extract merchant name from description:
           - Remove amounts, common prefixes
           - Handle possessive forms ("SINGH'S" → "SINGH")
           - Remove location indicators (state codes, city names)
           - Remove common suffixes ("STORE", "SHOP", "CENTER")
           - Validate extracted name (min length, not just numbers)
           - Take first few meaningful tokens
        
        Args:
            text: Transaction string
        
        Returns:
            Extracted merchant name (UPI ID for UPI transactions, otherwise description text)
        """
        # CRITICAL: Extract UPI ID first (for "The Moat" - merchant learning)
        from ml_common.utils.extractors import extract_merchant_identifier
        upi_id = extract_merchant_identifier(text)
        
        if upi_id:
            # For UPI transactions, use UPI ID as merchant identifier
            return upi_id.lower()
        
        # For non-UPI transactions, extract merchant name from description
        # Remove UPI IDs (shouldn't be here if we got this far, but just in case)
        text = self.upi_pattern.sub('', text)
        
        # Remove amounts
        text = self.amount_pattern.sub('', text)
        
        # Remove common prefixes
        prefixes = ['UPI Dr to', 'UPI', 'POS', 'DEBIT', 'CREDIT', 'PAYMENT', 'Rs', 'sent to', 'Dr to']
        for prefix in prefixes:
            text = re.sub(rf'\b{prefix}\b', '', text, flags=re.IGNORECASE)
        
        # Handle possessive forms ("SINGH'S CENTER" → "SINGH CENTER")
        text = re.sub(r"'[sS]\s+", ' ', text)
        text = re.sub(r"'[sS]$", '', text)  # At end of word
        
        # Remove location indicators (state codes like "KA", "MH", "DL")
        # Common Indian state codes
        state_codes = ['KA', 'MH', 'DL', 'TN', 'GJ', 'UP', 'WB', 'RJ', 'PB', 'HR', 'MP', 'BR', 'AP', 'TS', 'KL', 'OR']
        for code in state_codes:
            text = re.sub(rf'\b{code}\b', '', text, flags=re.IGNORECASE)
        
        # Remove common city names (Indian cities)
        cities = ['BANGALORE', 'MUMBAI', 'DELHI', 'CHENNAI', 'KOLKATA', 'HYDERABAD', 'PUNE', 'AHMEDABAD', 'JAIPUR', 'LUCKNOW']
        for city in cities:
            text = re.sub(rf'\b{city}\b', '', text, flags=re.IGNORECASE)
        
        # Remove common suffixes
        suffixes = ['STORE', 'SHOP', 'CENTER', 'CENTRE', 'MART', 'MARKET', 'BAZAAR', 'CO', 'INC', 'LTD', 'PVT']
        for suffix in suffixes:
            text = re.sub(rf'\b{suffix}\b', '', text, flags=re.IGNORECASE)
        
        # Remove abbreviations (standalone)
        abbreviations = ['PVT', 'LTD', 'CO', 'INC', 'LLP', 'LLC']
        for abbr in abbreviations:
            text = re.sub(rf'\b{abbr}\b', '', text, flags=re.IGNORECASE)
        
        # Remove special characters except spaces and apostrophes (for names like O'Brien)
        text = re.sub(r'[^a-zA-Z0-9\s\']', ' ', text)
        
        # Collapse spaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Take first 3-5 words as merchant name
        words = text.split()
        merchant_words = []
        for word in words[:5]:
            # Skip very short words (except if it's a single word merchant)
            if len(word) > 2 or len(merchant_words) == 0:
                # Skip pure numbers
                if not word.isdigit():
                    merchant_words.append(word)
            if len(merchant_words) >= 4:  # Take up to 4 words
                break
        
        # Validate extracted merchant name
        merchant_name = ' '.join(merchant_words) if merchant_words else text
        
        # Final validation: must be at least 3 characters and not just numbers
        if len(merchant_name) < 3:
            return ''  # Too short to be valid
        
        if merchant_name.replace(' ', '').isdigit():
            return ''  # Just numbers, not a valid merchant name
        
        return merchant_name
    
    def _extract_upi_id(self, text: str) -> str:
        """Extract UPI ID from transaction string."""
        match = self.upi_pattern.search(text)
        return match.group(0) if match else None
    
    def _extract_amount(self, text: str) -> float:
        """Extract amount from transaction string."""
        match = self.amount_pattern.search(text)
        if match:
            amount_str = match.group(1).replace(',', '')
            try:
                return float(amount_str)
            except ValueError:
                return None
        return None
    
    def _extract_location(self, text: str) -> str:
        """Extract location from transaction string."""
        match = self.location_pattern.search(text)
        return match.group(0) if match else None

