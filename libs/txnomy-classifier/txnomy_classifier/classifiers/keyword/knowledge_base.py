"""
Static Merchant Knowledge Base (L1 Cache)
Hardcoded dictionary of Top 50 Indian Merchants for instant classification.
This is checked BEFORE the Semantic model for fast path classification.
"""
from typing import Optional, Tuple


class StaticMerchantMap:
    """
    Static knowledge base of top Indian merchants.
    Provides instant classification (confidence 1.0) for known merchants.
    """
    
    # Top 100-150 Indian Merchants with their categories
    # Based on failure logs, common Indian transaction patterns, and national brand recognition
    # Criteria: National brands, high transaction volume, undisputed category, public knowledge
    MERCHANT_MAP = {
        # Food & Delivery (15 merchants)
        'SWIGGY': 'Food',
        'ZOMATO': 'Food',
        'BLINKIT': 'Food',
        'ZEPTO': 'Food',
        'DUNZO': 'Food',
        'BIGBASKET': 'Food',
        'GROFERS': 'Food',
        'STARBUCKS': 'Food',
        'CAFE COFFEE DAY': 'Food',
        'DOMINOS': 'Food',
        'PIZZA HUT': 'Food',
        'KFC': 'Food',
        'MCDONALDS': 'Food',
        'BURGER KING': 'Food',
        'SUBWAY': 'Food',
        
        # Transport (4 merchants)
        'UBER': 'Transport',
        'OLA': 'Transport',
        'RAPIDO': 'Transport',
        'MERU': 'Transport',
        
        # Financial (12 merchants)
        'ZERODHA': 'Financial',
        'GROWW': 'Financial',
        'UPSTOX': 'Financial',
        'PAYTM MONEY': 'Financial',
        'ET MONEY': 'Financial',
        'KUVERA': 'Financial',
        'PAYTM': 'Financial',
        'PHONEPE': 'Financial',
        'GOOGLE PAY': 'Financial',
        'CRED': 'Financial',
        'SLICE': 'Financial',
        'LAZYPAY': 'Financial',
        
        # Personal Care (3 merchants)
        'NYKAA': 'Personal Care',
        'PURPLLE': 'Personal Care',
        'MYGLAMM': 'Personal Care',
        
        # Entertainment (12 merchants)
        'NETFLIX': 'Entertainment',
        'HOTSTAR': 'Entertainment',
        'PRIME': 'Entertainment',
        'AMAZON PRIME': 'Entertainment',
        'SONY LIV': 'Entertainment',
        'ZEE5': 'Entertainment',
        'SPOTIFY': 'Entertainment',
        'YOUTUBE PREMIUM': 'Entertainment',
        'BOOKMYSHOW': 'Entertainment',
        'PVR': 'Entertainment',
        'INOX': 'Entertainment',
        'EAZYDINER': 'Food',  # Restaurant booking platform
        
        # Shopping (15 merchants)
        'DMART': 'Shopping',
        'AMAZON': 'Shopping',
        'FLIPKART': 'Shopping',
        'MYNTRA': 'Shopping',
        'AJIO': 'Shopping',
        'RELIANCE FRESH': 'Food',  # Grocery store
        'BIG BAZAAR': 'Shopping',
        'CROMA': 'Shopping',
        'VIJAY SALES': 'Shopping',
        'MEESHO': 'Shopping',
        'SNAPDEAL': 'Shopping',
        'LIFESTYLE': 'Shopping',
        'WESTSIDE': 'Shopping',
        'PANTALOONS': 'Shopping',
        'SHOPPERS STOP': 'Shopping',
        'DECATHLON': 'Shopping',
        
        # Health (10 merchants)
        'APOLLO': 'Health',
        'MEDPLUS': 'Health',
        '1MG': 'Health',
        'PHARMEASY': 'Health',
        'PRACTO': 'Health',
        'NETMEDS': 'Health',
        'FORTIS': 'Health',
        'MAX': 'Health',
        'MANIPAL': 'Health',
        'CULTFIT': 'Health',
        
        # Travel (10 merchants)
        'MAKEMYTRIP': 'Travel',
        'OYO': 'Travel',
        'GOIBIBO': 'Travel',
        'CLEARTRIP': 'Travel',
        'IRCTC': 'Travel',
        'REDBUS': 'Travel',
        'INDIGO': 'Travel',
        'SPICEJET': 'Travel',
        'AIR INDIA': 'Travel',
        'VISTARA': 'Travel',
        
        # Utilities (10 merchants)
        'AIRTEL': 'Utilities',
        'JIO': 'Utilities',
        'VODAFONE': 'Utilities',
        'BSNL': 'Utilities',
        'ACT FIBERNET': 'Utilities',
        'ACT': 'Utilities',  # Short form
        'TATA SKY': 'Utilities',
        'DISH TV': 'Utilities',
        'SUN DIRECT': 'Utilities',
        'AIRTEL DTH': 'Utilities',
        
        # Housing (5 merchants)
        'HDFC HOME LOAN': 'Housing',
        'ICICI HOME LOAN': 'Housing',
        'SBI HOME LOAN': 'Housing',
        'LIC HOUSING': 'Housing',
        'PNB HOUSING': 'Housing',
    }
    
    def __init__(self):
        """Initialize the static merchant map."""
        # Normalize keys to uppercase for case-insensitive matching
        self._normalized_map = {
            key.upper(): value for key, value in self.MERCHANT_MAP.items()
        }
    
    def lookup(self, merchant_name: str) -> Optional[Tuple[str, float]]:
        """
        Lookup merchant in static map.
        
        Checks:
        1. Exact match (case-insensitive)
        2. Substring match (merchant name contains map key)
        
        Args:
            merchant_name: Merchant name to lookup (can be cleaned text)
        
        Returns:
            Tuple of (category, confidence=1.0) if found, None otherwise
        """
        if not merchant_name:
            return None
        
        # Normalize input to uppercase for matching
        normalized_input = merchant_name.upper().strip()
        
        # Check exact match first
        if normalized_input in self._normalized_map:
            return (self._normalized_map[normalized_input], 1.0)
        
        # Check substring match (merchant name contains map key)
        for map_key, category in self._normalized_map.items():
            if map_key in normalized_input or normalized_input in map_key:
                return (category, 1.0)
        
        return None
    
    def get_all_merchants(self) -> dict:
        """
        Get all merchants in the map.
        
        Returns:
            Dictionary of merchant_name -> category
        """
        return self.MERCHANT_MAP.copy()


# Singleton instance
_static_merchant_map_instance: Optional[StaticMerchantMap] = None


def get_static_merchant_map() -> StaticMerchantMap:
    """Get singleton StaticMerchantMap instance."""
    global _static_merchant_map_instance
    if _static_merchant_map_instance is None:
        _static_merchant_map_instance = StaticMerchantMap()
    return _static_merchant_map_instance

