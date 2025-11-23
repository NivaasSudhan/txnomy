"""
P2P (Person-to-Person) Classifier
Strict business detection logic to filter out P2P transactions.

Core Philosophy: Default to P2P unless proven otherwise.
Only transactions with clear business indicators (legal suffixes,
business keywords, aggregators, commercial intent) are classified
as merchants. Everything else is P2P.
"""
from typing import Set


class P2PClassifier:
    """
    Classifier that determines if a transaction is a merchant transaction
    or a P2P (person-to-person) transfer.
    
    Returns True ONLY if text contains proof of merchant status.
    Default assumption: If no proof, it's P2P (person).
    """
    
    def __init__(self):
        """Initialize P2P classifier with business detection patterns."""
        # Legal business suffixes (Indian context)
        # These are strong indicators of registered businesses
        self.legal_suffixes: Set[str] = {
            'PVT', 'LTD', 'LIMITED', 'LLP', 'LLC', 'INC', 'CORP',
            'ENTERPRISES', 'VENTURES', 'SOLUTIONS', 'SERVICES',
            'TECHNOLOGIES', 'SYSTEMS', 'CONSULTANTS', 'GROUP'
        }
        
        # Business type keywords (common merchant indicators)
        # These indicate a physical or online business establishment
        self.business_types: Set[str] = {
            'STORE', 'SHOP', 'MART', 'SUPERMARKET', 'MARKET', 'BAZAAR',
            'CLINIC', 'HOSPITAL', 'PHARMACY', 'LAB', 'DIAGNOSTICS',
            'RESTAURANT', 'CAFE', 'HOTEL', 'RESORT', 'LODGE',
            'SALON', 'SPA', 'PARLOUR', 'BEAUTY',
            'GARAGE', 'SERVICE', 'STATION', 'PUMP',  # Auto services
            'CENTER', 'CENTRE', 'MALL', 'COMPLEX',
            'ACADEMY', 'INSTITUTE', 'SCHOOL', 'COLLEGE',
            'BANK', 'FINANCE', 'INSURANCE'
        }
        
        # Payment aggregators (proven merchants)
        # These are payment gateways that only businesses can use
        self.aggregators: Set[str] = {
            'RAZORPAY', 'BILLDESK', 'PAYU', 'CASHFREE', 'PAYTMBIZ',
            'PAYUBIZ', 'BHARATPE', 'PHONEPEBIZ', 'GPAYBIZ',
            'PAYTM BUSINESS', 'PHONEPE BUSINESS', 'GOOGLEPAY BUSINESS'
        }
        
        # Commercial intent keywords (strong merchant signals)
        # These indicate a commercial transaction, not personal
        self.commercial_intent: Set[str] = {
            # Grocery/Shopping
            'VEGETABLES', 'GROCERIES', 'GROCERY', 'SABZI', 'FRUITS',
            'SHOPPING', 'PURCHASE', 'ORDER', 'INVOICE', 'BILL',
            # Services
            'RENT', 'MAINTENANCE', 'SERVICE', 'REPAIR', 'INSTALLATION',
            # Bills & Recharges
            'BILL', 'RECHARGE', 'TOPUP', 'TOP-UP', 'PREPAID', 'POSTPAID',
            # Financial
            'EMI', 'LOAN', 'PREMIUM', 'FEE', 'CHARGES', 'INSTALLMENT',
            # Travel
            'BOOKING', 'TICKET', 'RESERVATION', 'HOTEL', 'FLIGHT',
            # Healthcare
            'MEDICINE', 'MEDICINES', 'PRESCRIPTION', 'CONSULTATION',
            # Education
            'TUITION', 'FEE', 'COURSE', 'TRAINING',
            # Crypto/Blockchain/Emerging (prevent P2P misclassification)
            'CRYPTO', 'CRYPTOCURRENCY', 'BLOCKCHAIN', 'BITCOIN', 'BTC', 'ETH', 'ETHEREUM',
            'NFT', 'DEFI', 'EXCHANGE', 'BINANCE', 'COINBASE', 'WALLET',
            'DIGITAL', 'ASSET', 'TOKEN', 'COIN', 'MINING', 'STAKING'
        }
    
    def is_merchant(self, cleaned_text: str) -> bool:
        """
        Determine if transaction text indicates a merchant (business) transaction.
        
        Returns True ONLY if text contains proof of merchant status.
        Default assumption: If no proof, it's P2P (person).
        
        Args:
            cleaned_text: Cleaned transaction text (should be uppercase for matching)
        
        Returns:
            True if merchant indicators found, False if P2P (default)
        """
        if not cleaned_text:
            return False
        
        # Normalize to uppercase for case-insensitive matching
        text_upper = cleaned_text.upper().strip()
        
        # Check legal suffixes (strongest indicator)
        for suffix in self.legal_suffixes:
            if suffix in text_upper:
                return True
        
        # Check business types
        for business_type in self.business_types:
            if business_type in text_upper:
                return True
        
        # Check aggregators (payment gateways)
        for agg in self.aggregators:
            if agg in text_upper:
                return True
        
        # Check commercial intent keywords
        for intent in self.commercial_intent:
            if intent in text_upper:
                return True
        
        # No proof found = P2P (default assumption)
        return False
    
    def get_merchant_indicators(self, cleaned_text: str) -> list:
        """
        Get list of merchant indicators found in text (for debugging/explainability).
        
        Args:
            cleaned_text: Cleaned transaction text
        
        Returns:
            List of indicator types found (e.g., ['legal_suffix', 'business_type'])
        """
        if not cleaned_text:
            return []
        
        text_upper = cleaned_text.upper().strip()
        indicators = []
        
        # Check each category
        for suffix in self.legal_suffixes:
            if suffix in text_upper:
                indicators.append(f'legal_suffix:{suffix}')
                break
        
        for business_type in self.business_types:
            if business_type in text_upper:
                indicators.append(f'business_type:{business_type}')
                break
        
        for agg in self.aggregators:
            if agg in text_upper:
                indicators.append(f'aggregator:{agg}')
                break
        
        for intent in self.commercial_intent:
            if intent in text_upper:
                indicators.append(f'commercial_intent:{intent}')
                break
        
        return indicators

