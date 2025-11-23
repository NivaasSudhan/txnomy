"""
High-confidence pattern rules for known merchants, brands, and apps.
These rules match before keyword/semantic classification for fast path.
"""
from __future__ import annotations
from typing import Dict, Any, Optional, List
import re
import json
import os


class PatternRuleClassifier:
    """
    Pattern-based classifier for high-confidence merchant/brand/app matching.
    
    These are known patterns that should have very high confidence (>0.95)
    and can skip the ML pipeline.
    
    Supports custom taxonomies by:
    1. Dynamically generating rules from taxonomy.json
    2. Mapping hardcoded rule categories to custom taxonomy categories
    """
    
    def __init__(
        self, 
        taxonomy_path: Optional[str] = None,
        category_mapping: Optional[Dict[str, str]] = None
    ):
        """
        Initialize pattern rules.
        
        Args:
            taxonomy_path: Path to taxonomy.json file (optional, for custom taxonomies)
            category_mapping: Dict mapping standard category names to custom category names
                             (e.g., {"Utilities": "Bills", "Entertainment": "Subscriptions"})
        """
        self.taxonomy_path = taxonomy_path
        self.category_mapping = category_mapping or {}
        self.taxonomy = self._load_taxonomy() if taxonomy_path else None
        
        # Extract category mapping from taxonomy metadata if available
        if self.taxonomy and not self.category_mapping:
            metadata = self.taxonomy.get('metadata', {})
            taxonomy_mapping = metadata.get('category_mapping', {})
            if taxonomy_mapping:
                # Reverse mapping: taxonomy.json has custom -> standard, we need standard -> custom
                self.category_mapping = {v: k for k, v in taxonomy_mapping.items()}
        
        # Build rules
        self.hardcoded_rules = self._build_hardcoded_rules()
        self.dynamic_rules = self._build_dynamic_rules() if self.taxonomy else []
        self.rules = self._merge_rules()
    
    def _load_taxonomy(self) -> Optional[Dict[str, Any]]:
        """
        Load taxonomy from JSON file.
        
        Returns:
            Taxonomy dictionary or None if file not found
        """
        if not self.taxonomy_path:
            return None
        
        try:
            with open(self.taxonomy_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            # Log warning but don't fail - fall back to hardcoded rules only
            import warnings
            warnings.warn(f"Could not load taxonomy from {self.taxonomy_path}: {e}. Using hardcoded rules only.")
            return None
    
    def _build_hardcoded_rules(self) -> 'List[Dict[str, Any]]':
        """
        Build high-confidence pattern rules.
        
        Rules are checked in order - more specific rules should be added first.
        
        Returns:
            List of rule dicts with pattern, category, confidence, and description
        """
        rules = []
        
        # ============================================================================
        # HIGH-PRIORITY RULES (checked first to avoid conflicts)
        # ============================================================================
        
        # Health: medical test/facility patterns (HIGHEST PRIORITY - check BEFORE Utilities/Entertainment/Personal)
        # These must be checked FIRST to prevent "for scan", "for mri", "for blood test" from being misclassified
        health_medical_tests_priority = [
            # Removed "for X" patterns - these expect explicit keyword injection
            'scan', 'ct scan', 'mri', 'blood test', 'xray', 'x-ray',
            'max hospital', 'hospital', 'clinic', 'pharmacy', 'medicals', 'diagnostics'
        ]
        rules.append({
            'patterns': health_medical_tests_priority,
            'category': 'Health',
            'confidence': 0.99,  # Very high confidence - short-circuit
            'description': 'Medical tests and facilities (highest priority)',
            'rule_name': 'health_medical_tests_priority',
            'exclude_patterns': ['internet', 'broadband', 'gas bill', 'electricity', 'topup', 'recharge', 'cinema', 'movie', 'movies', 'show', 'theater', 'theatre', 'concert', 'event', 'store', 'shop', 'merchant', 'kirana', 'shopping', 'purchase', 'buy', 'friend', 'family', 'relative', 'p2p', 'donation', 'charity']  # Exclude Utilities, Entertainment, Shopping, and Personal keywords
        })
        
        # Income: credit/refund patterns (HIGHEST PRIORITY - check BEFORE Financial)
        # These patterns must be checked first to prevent Income from being misclassified as Financial
        income_credit_priority = [
            'credited to', 'credited to a/c', 'credited to account', 'to your account', 'to account',
            'bonus to your account', 'bonus to account', 'allowance to your account', 'allowance to account',
            'salary credit', 'salary credited', 'bonus credited', 'bonus to', 'money bonus',
            'money reward', 'money interest', 'cashback credited', 'reward credited',
            'payment received', 'money received', 'received via', 'upi in', 'cr from',
            'you received', 'received as', 'as dividend', 'as bonus', 'as reward',
            'credited', 'credit', 'allowance', 'dividend', 'interest', 'pension', 'reimbursement'
        ]
        rules.append({
            'patterns': income_credit_priority,
            'category': 'Income',
            'confidence': 0.99,  # Very high confidence - short-circuit
            'description': 'Income credit/refund (highest priority)',
            'rule_name': 'income_credit_priority',
            'exclude_patterns': ['debit', 'debited', 'paid', 'sent', 'dr', 'dr to', 'dr.', 'payment of', 'paid for', 'sent for', 'payment to', 'paid to', 'emi', 'loan', 'installment']  # Exclude debit and financial keywords only (removed 'for' and 'to' as they're too generic)
        })
        
        # Personal: P2P transfers (HIGH PRIORITY - before Financial)
        # "p2p", "sent to friend", "money sent" should be Personal, not Financial
        # BUT: Exclude if merchant keywords are present (canteen, restaurant, store, etc.)
        # Special handling: "for p2p" and "for donation" should win even if Financial keywords present
        personal_p2p_priority = [
            # Removed "for p2p", "for donation", "for charity" - these expect explicit keyword injection
            'p2p transfer', 'p2p payment', 'sent to friend', 'money sent to friend',
            'donation to', 'charity to',
            'paid p2p', 'p2p',
            'friend', 'family', 'relative',
            # COLD-START FIX: Generic UPI P2P patterns (for transactions without merchant context)
            # These match common P2P transaction formats: "Paid Rs X to Y@upi", "Money sent to Y@upi", etc.
            'money sent to', 'paid rs', 'payment rs', 'txn to', 'debited rs'
        ]
        rules.append({
            'patterns': personal_p2p_priority,
            'category': 'Personal',
            'confidence': 0.85,  # Phase 3.3: Lower confidence for generic P2P patterns (was 0.99)
            'description': 'P2P transfer (Personal - high priority)',
            'rule_name': 'personal_p2p_priority',
            'requires_amount': False,  # Don't require amount - pattern is strong enough
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'emi', 'loan', 'insurance', 'investment', 'canteen', 'restaurant', 'store', 'shop', 'merchant', 'kirana', 'hotel', 'food', 'grocery', 'shopping', 'purchase', 'buy']  # Exclude housing and merchant keywords
        })
        
        # Personal: "money sent" / "sent money" (for UPI-only transactions, this is a strong signal)
        # For UPI-only transactions, "money sent" with small amounts is likely Personal/P2P
        personal_money_sent = [
            'money sent', 'sent money', 'money sent to', 'sent to'
        ]
        rules.append({
            'patterns': personal_money_sent,
            'category': 'Personal',
            'confidence': 0.90,  # Increased confidence for UPI-only transactions (from 0.85)
            'description': 'Money sent (Personal - strong signal for UPI-only transactions)',
            'rule_name': 'personal_money_sent',
            'requires_amount': False,  # Don't require amount - pattern is strong enough
            'exclude_patterns': ['canteen', 'restaurant', 'store', 'shop', 'merchant', 'kirana', 'hotel', 'food', 'grocery', 'shopping', 'purchase', 'buy', 'car wash', 'wash', 'service', 'rent', 'kiraya', 'lease', 'emi', 'loan', 'insurance', 'investment', 'dividend', 'credit', 'credited', 'metro', 'mrt', 'subway', 'fastag', 'toll', 'parking', 'uber', 'ola', 'rapido', 'fuel', 'petrol', 'diesel', 'ride', 'taxi', 'cab', 'auto', 'transport', 'vehicle', 'bike', 'scooter']  # Exclude merchant, housing, financial, and transport keywords
        })
        
        # Personal: "for donation" / "for charity" / "donation to" / "charity to" (high priority)
        personal_donation_charity = [
            # Removed "for donation", "for charity" - these expect explicit keyword injection
            'donation to', 'charity to'
        ]
        rules.append({
            'patterns': personal_donation_charity,
            'category': 'Personal',
            'confidence': 0.97,  # Very high confidence - short-circuit
            'description': 'Donation/charity (Personal - high priority)',
            'rule_name': 'personal_donation_charity',
            'requires_amount': False,
            'exclude_patterns': ['store', 'shop', 'merchant', 'kirana', 'hotel', 'food', 'grocery', 'shopping', 'purchase', 'buy', 'car wash', 'wash', 'service', 'rent', 'kiraya', 'lease', 'emi', 'loan', 'insurance', 'investment', 'dividend', 'credit', 'credited']  # Exclude merchant, housing, and financial keywords
        })
        
        # Travel: booking platforms (HIGH PRIORITY - before Entertainment/Shopping)
        # "booking.com" should be Travel, not Entertainment
        travel_booking_priority = [
            'booking.com', 'oyo', 'oyo rooms', 'makemytrip', 'goibibo', 'irctc', 'vistara',
            # Removed "for vistara", "for oyo", "for goibibo", "for flight", "for resort" - these expect explicit keyword injection
            'flight to', 'train ticket', 'bus ticket',
            'resort'
        ]
        rules.append({
            'patterns': travel_booking_priority,
            'category': 'Travel',
            'confidence': 0.99,  # Very high confidence - short-circuit (increased from 0.98)
            'description': 'Travel booking platform (high priority)',
            'rule_name': 'travel_booking_priority',
            'exclude_patterns': ['cinema', 'movie', 'movies', 'show', 'theater', 'theatre', 'concert', 'event', 'store', 'shop', 'merchant', 'kirana', 'shopping', 'purchase', 'buy']  # Exclude Entertainment and Shopping keywords
        })
        
        # Financial: EMI/loan patterns (HIGH PRIORITY - check BEFORE Shopping/Personal/Utilities)
        # These must be checked first to prevent misclassification as Shopping/Personal/Utilities
        # Exclude "home loan" - that should be Housing, not Financial
        financial_emi_patterns_priority = [
            # Removed "for loan emi", "for loan emi to", "for emi", "for installment", "for loan" - these expect explicit keyword injection
            'loan emi', 'paid for loan emi', 'loan emi to',
            'emi to', 'paid emi', 'emi payment', 'loan payment',
            'car loan', 'personal loan', 'education loan', 'vehicle loan', 'auto loan',
            'installment', 'loan installment', 'paid installment',
            'nbfc', 'bajaj finance', 'loan to', 'paid loan'
        ]
        rules.append({
            'patterns': financial_emi_patterns_priority,
            'category': 'Financial',
            'confidence': 0.99,  # Very high confidence - short-circuit (increased from 0.98)
            'description': 'EMI/loan payment (Financial - highest priority)',
            'rule_name': 'financial_emi_priority',
            'requires_amount': False,  # Don't require amount - loan keywords are strong enough
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'home loan', 'hdfc home loan', 'sbi home loan', 'icici home loan', 'housing loan', 'property loan']  # Exclude housing keywords only
        })
        
        # Housing: rent patterns (MUST CHECK SECOND - after Financial loan patterns)
        # These are high-confidence and should short-circuit to prevent misclassification
        housing_rent_patterns = [
            'rent', 'kiraya', 'house rent', 'home rent', 'apartment rent', 
            'flat rent', 'room rent', 'pg rent', 'hostel rent', 
            'society maintenance', 'maintenance charge', 'lease', 'landlord',
            'paid rent', 'rent paid', 'rent to', 'paid kiraya', 'kiraya paid',
            'lease payment', 'rental', 'rental payment', 'house rental'
        ]
        rules.append({
            'patterns': housing_rent_patterns,
            'category': 'Housing',
            'confidence': 0.98,  # Very high confidence - short-circuit
            'description': 'Housing rent/maintenance (high priority)',
            'rule_name': 'housing_rent_priority',
            # No amount constraints - trust keyword matching (rent varies by location/type)
            'exclude_patterns': ['swiggy', 'zomato', 'restaurant', 'hotel', 'resort', 'booking.com', 'oyo', 'flight', 'airlines', 'emi', 'loan', 'insurance', 'investment']  # Exclude non-housing keywords
        })
        
        # Emerging: Crypto/exchange platforms (HIGH PRIORITY - before Financial)
        # Crypto transactions should be classified as Emerging, not Financial
        emerging_crypto_patterns = [
            'crypto', 'cryptocurrency', 'bitcoin', 'btc', 'ethereum', 'eth', 
            'binance', 'coinbase', 'wazirx', 'coindcx', 'coinswitch', 
            'blockchain', 'nft', 'web3', 'metaverse', 'zebpay'
        ]
        rules.append({
            'patterns': emerging_crypto_patterns,
            'category': 'Emerging',
            'confidence': 0.98,  # Very high confidence - short-circuit
            'description': 'Cryptocurrency/exchange (Emerging category)',
            'rule_name': 'emerging_crypto',
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house', 'apartment', 'flat', 'room', 'pg', 'hostel', 'emi', 'loan', 'insurance']  # Exclude housing/financial keywords
        })
        
        # Crypto/exchange platforms → Financial (fallback for ambiguous cases)
        # Only match if Emerging rule didn't match (lower priority)
        crypto_exchange_patterns = [
            'crypto', 'bitcoin', 'ethereum', 'binance', 'coinbase', 'wazirx',
            'coindcx', 'coinswitch', 'blockchain', 'nft', 'web3', 
            'metaverse', 'cryptocurrency', 'zebpay'
        ]
        rules.append({
            'patterns': crypto_exchange_patterns,
            'category': 'Financial',
            'confidence': 0.90,  # Lower confidence than Emerging rule
            'description': 'Cryptocurrency/exchange (fallback to Financial)',
            'rule_name': 'crypto_financial',
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house', 'apartment', 'flat', 'room', 'pg', 'hostel']  # Exclude housing keywords
        })
        
        # Personal Care: salon/spa/parlour (check early to avoid Personal rule conflicts)
        # E-commerce beauty (no amount constraint) - check first
        personal_care_ecommerce_patterns = [
            'nykaa', 'purplle', 'lakme salon'
        ]
        rules.append({
            'patterns': personal_care_ecommerce_patterns,
            'category': 'Personal Care',
            'confidence': 0.97,
            'description': 'Beauty e-commerce',
            'rule_name': 'personal_care_ecommerce',
            'requires_amount': False  # Can be any amount
        })
        
        # Personal Care spa/beauty parlour (check before Personal rule)
        personal_care_spa_patterns = [
            'spa', 'beauty parlour', 'parlour', 'grooming', 'facial'
        ]
        rules.append({
            'patterns': personal_care_spa_patterns,
            'category': 'Personal Care',
            'confidence': 0.96,
            'description': 'Spa/beauty parlour',
            'rule_name': 'personal_care_spa',
            'requires_amount': False  # Removed amount constraints per PRD
        })
        
        # Personal Care salon/barber
        personal_care_salon_patterns = [
            'salon', 'saloon', 'barber', 'haircut', 'hair salon', 'unisex salon'
        ]
        rules.append({
            'patterns': personal_care_salon_patterns,
            'category': 'Personal Care',
            'confidence': 0.96,
            'description': 'Salon/barber',
            'rule_name': 'personal_care_salon',
            'requires_amount': False  # Removed amount constraints per PRD
        })
        
        # ============================================================================
        # STANDARD RULES
        # ============================================================================
        
        # Utilities: internet/broadband/topup/recharge/gas/electricity/dth (HIGH PRIORITY - before Food)
        # These should match before Food keywords (e.g., "Internet Cafe" should be Utilities, not Food)
        # BUT exclude food keywords like "canteen", "office canteen", "mess" - these should be Food
        # Special handling: "Internet Cafe" should be Utilities (internet is primary), but "office canteen" should be Food
        utilities_keywords_priority = [
            'internet', 'broadband', 'topup', 'top-up', 'topup', 'recharge', 'gas bill', 
            'electricity', 'bescom', 'mseb', 'tneb', 'dth', 'tata sky', 'dish tv',
            'xerox center', 'std booth', 'prepaid', 'postpaid', 'mobile recharge',
            'phone recharge', 'wifi', 'fiber', 'bharat fiber', 'airtel fiber', 'jio fiber',
            'cylinder', 'lpg', 'indane', 'hp gas', 'water bill', 'power bill', 'utility bill',
            'internet to', 'paid internet', 'internet payment'  # More specific patterns
        ]
        rules.append({
            'patterns': utilities_keywords_priority,
            'category': 'Utilities',
            'confidence': 0.98,  # Very high confidence - short-circuit (increased from 0.97)
            'description': 'Utilities (internet/broadband/topup/recharge/gas/electricity/dth)',
            'rule_name': 'utilities_keywords_priority',
            # Exclude food keywords like "canteen", "office canteen", "mess" - but allow "cafe" if "internet" is present
            # The exclusion logic will check: if "canteen"/"office canteen"/"mess" present, exclude; otherwise allow "cafe" with "internet"
            'exclude_patterns': ['canteen', 'office canteen', 'mess', 'tiffin', 'restaurant', 'food', 'meal', 'dining', 'hotel', 'resort', 'stay', 'booking', 'emi', 'loan', 'insurance', 'investment', 'rent', 'kiraya', 'lease']  # Exclude food/travel/financial/housing keywords - "cafe" is allowed if "internet" is present
        })
        
        # Mobile operators → Utilities
        # Match UPI IDs and keywords for mobile operators
        # BUT exclude food, transport, shopping, AND health keywords - "for max hospital" with @airtelpaymentsbank should be Health, not Utilities
        mobile_operators = ['jio', 'airtel', 'vodafone', 'vi', 'bsnl', 'idea', 'reliance jio']
        # Add UPI provider patterns (but only when jio/airtel appears in text, not just @jio)
        mobile_patterns = mobile_operators + ['@jio', '@airtel', 'airtelpaymentsbank']
        rules.append({
            'patterns': mobile_patterns,
            'category': 'Utilities',
            'confidence': 0.98,
            'description': 'Mobile operator recharge',
            'rule_name': 'mobile_operator',
            'exclude_patterns': ['restaurant', 'cafe', 'food', 'meal', 'dining', 'canteen', 'office canteen', 'mess', 'tiffin', 'bakery', 'sweet shop', 'kirana', 'grocery', 'metro', 'mrt', 'subway', 'fastag', 'toll', 'parking', 'uber', 'ola', 'rapido', 'fuel', 'petrol', 'diesel', 'ride', 'taxi', 'cab', 'auto', 'transport', 'vehicle', 'bike', 'scooter', 'service station', 'petrol pump', 'bike service', 'gift shop', 'giftshop', 'gift store', 'giftstore', 'book store', 'bookstore', 'books', 'stationery', 'stationary', 'footwear', 'clothing', 'apparel', 'fashion', 'garments', 'textiles', 'shoes', 'sneakers', 'sandals', 'boots', 'slippers', 'jewellery', 'jewelry', 'accessories', 'watch', 'watches', 'bag', 'bags', 'luggage', 'suitcase', 'shopping', 'purchase', 'buy', 'retail', 'mall', 'electronics', 'mobile', 'laptop', 'product', 'for scan', 'for mri', 'for blood test', 'for ct scan', 'for medicine', 'for lab', 'for max hospital', 'for hospital', 'for clinic', 'for pharmacy', 'for medical', 'scan', 'ct scan', 'mri', 'blood test', 'medicals', 'diagnostics', 'pharmacy', 'hospital', 'clinic', 'doctor', 'pathology', 'medical', 'max hospital', 'school fee', 'exam fee', 'semester fee', 'tuition fee', 'coaching fee']  # Exclude food, transport, shopping, health, and education keywords
        })
        
        # Food delivery apps → Food (high confidence, specific apps)
        food_delivery = ['swiggy', 'zomato', 'ubereats', 'dunzo food', 'blinkit', 'zepto', 'grofers', 'bigbasket']
        rules.append({
            'patterns': food_delivery,
            'category': 'Food',
            'confidence': 0.98,
            'description': 'Food delivery app',
            'rule_name': 'food_delivery'
        })
        
        # Food-specific keywords (trust keyword matching - no amount constraints)
        # Amount is handled as a soft signal in keyword_classifier, not a hard filter
        # Food keywords should be checked AFTER Utilities to avoid conflicts (e.g., "Internet Cafe" should be Utilities)
        food_keywords = [
            'restaurant', 'cafe', 'food', 'meal', 'dining', 'tiffin', 'mess',
            'canteen', 'office canteen', 'dhaba', 'bakery', 'sweet shop', 'kirana', 'grocery',
            'groceries', 'dmart', 'reliance fresh', 'big bazaar'
        ]
        rules.append({
            'patterns': food_keywords,
            'category': 'Food',
            'confidence': 0.95,  # Increased confidence to match before Shopping/Personal
            'description': 'Food/restaurant/grocery',
            'rule_name': 'food_keywords',
            # No amount constraints - trust keyword matching (premium restaurants can be expensive)
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'emi', 'loan', 'insurance', 'investment', 'hotel', 'resort', 'stay', 'booking', 'shopping', 'purchase', 'buy', 'store', 'retail', 'mall', 'electronics', 'mobile', 'laptop', 'internet', 'broadband', 'topup', 'top-up', 'recharge', 'gas bill', 'electricity', 'bescom', 'dth', 'tata sky', 'xerox', 'std booth', 'prepaid', 'postpaid', 'wifi', 'fiber', 'cylinder', 'lpg', 'water bill', 'power bill', 'utility bill', 'personal', 'gift', 'donation', 'p2p', 'transfer']  # Exclude utilities, housing, financial, personal keywords
        })
        
        # E-commerce → Shopping (high confidence, specific platforms)
        ecommerce = ['amazon', 'flipkart', 'myntra', 'ajio', 'meesho', 'snapdeal', 'tatacliq', 'shoppers stop']
        rules.append({
            'patterns': ecommerce,
            'category': 'Shopping',
            'confidence': 0.98,
            'description': 'E-commerce platform',
            'rule_name': 'ecommerce'
        })
        
        # Electronics/retail stores → Shopping
        electronics_stores = ['croma', 'vijay sales', 'reliance digital', 'lifestyle', 'westside', 'pantaloons', 'decathlon']
        rules.append({
            'patterns': electronics_stores,
            'category': 'Shopping',
            'confidence': 0.95,
            'description': 'Electronics/retail store',
            'rule_name': 'electronics_store'
        })
        
        # Shopping: Clothing/footwear/apparel/gift shop/book store merchants (HIGH PRIORITY - before generic Shopping keywords)
        # These are specific merchant types that should be Shopping, not Personal/Financial
        shopping_merchant_patterns = [
            'footwear', 'clothing', 'apparel', 'fashion', 'garments', 'textiles',
            'shoes', 'sneakers', 'sandals', 'boots', 'slippers', 'jewellery', 'jewelry',
            'accessories', 'watch', 'watches', 'bag', 'bags', 'luggage', 'suitcase',
            'gift shop', 'giftshop', 'gift store', 'giftstore',  # Gift shops are Shopping, not Personal
            'book store', 'bookstore', 'books', 'stationery', 'stationary'  # Book stores are Shopping, not Financial
        ]
        rules.append({
            'patterns': shopping_merchant_patterns,
            'category': 'Shopping',
            'confidence': 0.95,  # High confidence - short-circuit
            'description': 'Clothing/footwear/apparel/gift shop merchant',
            'rule_name': 'shopping_merchant',
            'requires_amount': False,  # Removed amount constraints per PRD
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'emi', 'loan', 'insurance', 'investment', 'food', 'restaurant', 'grocery', 'metro', 'mrt', 'subway', 'fastag', 'toll', 'parking', 'uber', 'ola', 'rapido', 'fuel', 'petrol', 'diesel', 'ride', 'taxi', 'cab', 'auto', 'transport', 'vehicle', 'bike', 'scooter', 'service station', 'petrol pump', 'bike service', 'personal', 'p2p', 'transfer']  # Exclude transport, financial, personal keywords (but NOT "gift" - gift shops are Shopping)
        })
        
        # Shopping: Remove "for shopping" pattern - this expects explicit keyword injection
        # Keep only natural merchant/brand patterns that appear organically in descriptions
        
        # Shopping keywords (require amount 100-10000 to avoid false positives)
        # Lowered min_amount from 200 to 100 to catch small shopping transactions
        shopping_keywords = [
            'shopping', 'purchase', 'buy', 'shop', 'store', 'retail', 'mall',
            'clothes', 'fashion', 'electronics', 'mobile', 'laptop', 'product'
        ]
        rules.append({
            'patterns': shopping_keywords,
            'category': 'Shopping',
            'confidence': 0.85,
            'description': 'Shopping keywords',
            'rule_name': 'shopping_keywords',
            'requires_amount': False,  # Removed amount constraints per PRD
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'emi', 'loan', 'insurance', 'investment', 'food', 'restaurant', 'grocery', 'kirana', 'meal', 'dining', 'cafe', 'metro', 'mrt', 'subway', 'fastag', 'toll', 'parking', 'uber', 'ola', 'rapido', 'fuel', 'petrol', 'diesel', 'ride', 'taxi', 'cab', 'auto', 'transport', 'vehicle', 'bike', 'scooter', 'service station', 'petrol pump', 'bike service', 'personal', 'gift', 'donation', 'p2p', 'transfer', 'bank', 'finance', 'financial', 'payment', 'wallet', 'paytm', 'phonepe', 'gpay']  # Exclude transport, personal, financial keywords
        })
        
        # Ride sharing → Transport
        ride_sharing = ['uber', 'ola', 'rapido', 'bounce', 'vogo', 'zoomcar', 'revv']
        rules.append({
            'patterns': ride_sharing,
            'category': 'Transport',
            'confidence': 0.98,
            'description': 'Ride sharing service',
            'rule_name': 'ride_sharing'
        })
        
        # Metro/transit → Transport (HIGH PRIORITY - before Shopping)
        # Metro, MRT, subway, FASTag should be Transport, not Shopping
        # Make patterns more specific to reduce false positives
        transport_metro_patterns = [
            'namma metro', 'delhi metro', 'mumbai metro', 'metro card', 'metro ticket',
            'fastag', 'toll', 'parking', 'bmtc', 'dtc', 'best'
        ]
        # Single-word patterns need more context - only match if clearly transport-related
        transport_metro_specific = [
            'metro', 'mrt', 'subway'
        ]
        rules.append({
            'patterns': transport_metro_patterns,
            'category': 'Transport',
            'confidence': 0.97,  # High confidence - short-circuit
            'description': 'Metro/transit/FASTag (specific patterns)',
            'rule_name': 'transport_metro',
            'exclude_patterns': ['shopping', 'purchase', 'buy', 'store', 'retail', 'mall', 'electronics', 'mobile', 'laptop', 'product', 'food', 'restaurant', 'grocery', 'kirana', 'cafe', 'coffee', 'tea', 'chai', 'mess', 'canteen', 'bakery', 'swiggy', 'zomato', 'dmart', 'reliance fresh', 'big bazaar']  # Exclude shopping/food keywords
        })
        # Separate rule for single-word metro patterns (lower confidence, more exclusions)
        rules.append({
            'patterns': transport_metro_specific,
            'category': 'Transport',
            'confidence': 0.90,  # Lower confidence for single-word patterns
            'description': 'Metro/transit (single-word patterns)',
            'rule_name': 'transport_metro_single',
            'exclude_patterns': ['shopping', 'purchase', 'buy', 'store', 'retail', 'mall', 'electronics', 'mobile', 'laptop', 'product', 'food', 'restaurant', 'grocery', 'kirana', 'cafe', 'coffee', 'tea', 'chai', 'mess', 'canteen', 'bakery', 'swiggy', 'zomato', 'dmart', 'reliance fresh', 'big bazaar', 'amazon', 'flipkart', 'myntra', 'online', 'clothes', 'fashion']  # Strong exclusions for single-word patterns
        })
        
        # Transport: Amount-based pattern for UPI-only transactions
        # Small amounts (20-500) with UPI IDs are often Transport (rides, metro)
        # This is a fallback rule for UPI-only transactions without explicit transport keywords
        # Note: This rule will be checked in the classifier's amount-based logic, not here
        
        # Streaming services → Entertainment (HIGH PRIORITY)
        streaming = ['netflix', 'amazon prime', 'disney', 'hotstar', 'sony liv', 'zee5', 'alt balaji', 'voot', 'spotify', 'youtube premium', 'prime video', 'disney+', 'disney plus']
        rules.append({
            'patterns': streaming,
            'category': 'Entertainment',
            'confidence': 0.98,  # High confidence - short-circuit
            'description': 'Streaming service (Entertainment)',
            'rule_name': 'streaming'
        })
        
        # Financial: EMI/loan patterns (fallback - lower priority, with amount constraints)
        # This is a fallback for cases where the priority rule didn't match
        financial_emi_patterns = [
            'emi', 'loan', 'hdfc bank loan', 'sbi bank loan', 'icici bank loan', 'axis bank loan'
        ]
        rules.append({
            'patterns': financial_emi_patterns,
            'category': 'Financial',
            'confidence': 0.95,  # Lower confidence than priority rule
            'description': 'EMI/loan payment (Financial - fallback)',
            'rule_name': 'financial_emi',
            'requires_amount': False,  # Removed amount constraints per PRD
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'home loan', 'hdfc home loan', 'sbi home loan', 'icici home loan', 'housing loan', 'property loan']  # Exclude housing keywords only
        })
        
        # Financial: Insurance patterns (high confidence)
        # Require amount >= 300 to reduce false positives (premiums are typically larger)
        financial_insurance_patterns = [
            'insurance', 'premium', 'lic', 'life insurance', 'health insurance',
            'car insurance', 'bike insurance', 'term insurance', 'health premium',
            'lic premium', 'policy premium'
        ]
        rules.append({
            'patterns': financial_insurance_patterns,
            'category': 'Financial',
            'confidence': 0.96,
            'description': 'Insurance premium',
            'rule_name': 'financial_insurance',
            'requires_amount': False,  # Removed amount constraints per PRD
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'food', 'restaurant', 'grocery', 'shopping', 'travel', 'store', 'shop', 'merchant', 'internet', 'broadband', 'topup', 'recharge', 'gas bill', 'electricity', 'bescom', 'dth', 'tata sky', 'xerox', 'std booth', 'prepaid', 'postpaid', 'wifi', 'fiber', 'cylinder', 'lpg', 'water bill', 'power bill', 'utility bill', 'canteen', 'office canteen', 'mess', 'cafe', 'purchase', 'buy', 'retail', 'mall', 'electronics', 'mobile', 'laptop', 'product', 'footwear', 'clothing', 'apparel', 'fashion', 'garments', 'textiles', 'shoes', 'sneakers', 'sandals', 'boots', 'slippers', 'jewellery', 'jewelry', 'accessories', 'watch', 'watches', 'bag', 'bags', 'luggage', 'suitcase', 'metro', 'mrt', 'subway', 'fastag', 'toll', 'parking', 'uber', 'ola', 'rapido', 'fuel', 'petrol', 'diesel', 'ride', 'taxi', 'cab', 'auto', 'transport', 'vehicle', 'bike', 'scooter', 'service station', 'petrol pump', 'bike service']  # Very strong exclusions
        })
        
        # Financial: Investment patterns (high confidence)
        # Require amount >= 500 to reduce false positives (investments/SIPs are typically larger)
        financial_investment_patterns = [
            'investment', 'mutual fund', 'sip', 'stocks', 'equity', 'zerodha',
            'groww', 'upstox', 'angel one', 'sip investment', 'mf investment'
        ]
        rules.append({
            'patterns': financial_investment_patterns,
            'category': 'Financial',
            'confidence': 0.96,
            'description': 'Investment/SIP',
            'rule_name': 'financial_investment',
            'requires_amount': False,  # Removed amount constraints per PRD
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'food', 'restaurant', 'grocery', 'shopping', 'travel', 'store', 'shop', 'merchant', 'internet', 'broadband', 'topup', 'recharge', 'gas bill', 'electricity', 'bescom', 'dth', 'tata sky', 'xerox', 'std booth', 'prepaid', 'postpaid', 'wifi', 'fiber', 'cylinder', 'lpg', 'water bill', 'power bill', 'utility bill', 'canteen', 'office canteen', 'mess', 'cafe', 'purchase', 'buy', 'retail', 'mall', 'electronics', 'mobile', 'laptop', 'product', 'footwear', 'clothing', 'apparel', 'fashion', 'garments', 'textiles', 'shoes', 'sneakers', 'sandals', 'boots', 'slippers', 'jewellery', 'jewelry', 'accessories', 'watch', 'watches', 'bag', 'bags', 'luggage', 'suitcase', 'metro', 'mrt', 'subway', 'fastag', 'toll', 'parking', 'uber', 'ola', 'rapido', 'fuel', 'petrol', 'diesel', 'ride', 'taxi', 'cab', 'auto', 'transport', 'vehicle', 'bike', 'scooter', 'service station', 'petrol pump', 'bike service']  # Very strong exclusions
        })
        
        # Online education → Education (check BEFORE payment_wallet)
        education_platforms = ['unacademy', 'byjus', 'coursera', 'udemy', 'khan academy', 'vedantu']
        rules.append({
            'patterns': education_platforms,
            'category': 'Education',
            'confidence': 0.98,
            'description': 'Online education platform',
            'rule_name': 'education_platform'
        })
        
        # Education: library, coaching, academy, institute patterns (check BEFORE payment_wallet)
        # Move this here so it's checked before payment_wallet
        education_merchant_patterns_early = [
            'library', 'coaching', 'coaching classes', 'academy', 'institute',
            'tuition', 'tuition center', 'learning center', 'study center',
            'education center', 'training center', 'classes', 'school',
            'college', 'university', 'coaching institute'
        ]
        rules.append({
            'patterns': education_merchant_patterns_early,
            'category': 'Education',
            'confidence': 0.95,  # High confidence to short-circuit
            'description': 'Education merchant (library/coaching/academy)',
            'rule_name': 'education_merchant_early',
            'exclude_patterns': ['store', 'shop', 'restaurant', 'hotel', 'grocery']  # Exclude non-education merchants
        })
        
        # Payment wallets → Financial (if not income) - lower priority, lower confidence
        # Check AFTER Education/Emerging merchant rules
        payment_wallets = ['paytm', 'phonepe', 'google pay', 'gpay', 'amazon pay']
        rules.append({
            'patterns': payment_wallets,
            'category': 'Financial',  # Could be income if received, but default to Financial
            'confidence': 0.70,  # Lower confidence - only use as fallback
            'description': 'Payment wallet (fallback)',
            'rule_name': 'payment_wallet',
            'exclude_patterns': ['library', 'coaching', 'academy', 'institute', 'store', 'center', 'services', 'food', 'restaurant', 'grocery', 'shopping', 'travel', 'hotel']  # Exclude if merchant keywords present
        })
        
        # Health platforms → Health
        health_platforms = ['practo', '1mg', 'pharmeasy', 'netmeds', 'apollo pharmacy', 'medplus', 'cultfit', 'healthifyme']
        rules.append({
            'patterns': health_platforms,
            'category': 'Health',
            'confidence': 0.98,
            'description': 'Health/wellness platform',
            'rule_name': 'health_platform'
        })
        
        # Grocery stores → Food
        grocery_stores = ['dmart', 'reliance fresh', 'big bazaar', 'more', 'spencer', 'hypercity', 'star bazaar']
        rules.append({
            'patterns': grocery_stores,
            'category': 'Food',
            'confidence': 0.95,
            'description': 'Grocery store',
            'rule_name': 'grocery_store'
        })
        
        # Fuel stations → Transport
        fuel_stations = ['indian oil', 'ioc', 'bharat petroleum', 'bpcl', 'hp petrol', 'hpcl', 'shell', 'reliance petrol']
        rules.append({
            'patterns': fuel_stations,
            'category': 'Transport',
            'confidence': 0.98,
            'description': 'Fuel station',
            'rule_name': 'fuel_station'
        })
        
        # Utilities: bills and services (high confidence)
        # Trust keyword matching - utility bills can vary widely (commercial vs residential)
        utility_bills = [
            'bescom', 'mseb', 'tneb', 'electricity', 'bijli', 'water bill',
            'gas bill', 'lpg', 'cylinder', 'indane', 'hp gas', 'msedcl',
            'bwssb', 'water', 'electricity bill', 'power bill', 'utility bill'
        ]
        rules.append({
            'patterns': utility_bills,
            'category': 'Utilities',
            'confidence': 0.96,
            'description': 'Utility bills (electricity/water/gas)',
            'rule_name': 'utility_bills',
            # No amount constraints - trust keyword matching (commercial bills can be very high)
            'exclude_patterns': ['food', 'restaurant', 'grocery', 'shopping', 'travel']  # Exclude non-utility keywords
        })
        
        # Telecom services (broader) → Utilities
        # Trust keyword matching - recharges can vary (corporate plans, family plans)
        telecom_keywords = ['recharge', 'prepaid', 'postpaid', 'top-up', 'topup', 'mobile recharge', 'phone recharge']
        rules.append({
            'patterns': telecom_keywords,
            'category': 'Utilities',
            'confidence': 0.93,
            'description': 'Mobile/telecom recharge',
            'rule_name': 'telecom_recharge',
            # No amount constraints - trust keyword matching
        })
        
        # Internet/DTH → Utilities
        # Trust keyword matching - internet/DTH bills can vary (corporate plans, annual plans)
        internet_dth = ['broadband', 'wifi', 'internet', 'fiber', 'dth', 'bharat fiber', 'airtel fiber', 'jio fiber']
        rules.append({
            'patterns': internet_dth,
            'category': 'Utilities',
            'confidence': 0.94,
            'description': 'Internet/DTH service',
            'rule_name': 'internet_dth',
            # No amount constraints - trust keyword matching
        })
        
        # DTH/Cable TV providers → Utilities
        dth_providers = ['tata sky', 'dish tv', 'airtel digital', 'd2h', 'sun direct']
        rules.append({
            'patterns': dth_providers,
            'category': 'Utilities',
            'confidence': 0.95,
            'description': 'DTH/Cable TV',
            'rule_name': 'dth_provider'
        })
        
        # Crypto exchanges → Emerging (already covered by emerging_crypto rule above, but keep for completeness)
        crypto_exchanges = ['wazirx', 'coindcx', 'coinswitch', 'zebpay', 'binance', 'coinbase']
        rules.append({
            'patterns': crypto_exchanges,
            'category': 'Emerging',
            'confidence': 0.97,
            'description': 'Cryptocurrency exchange (Emerging category)',
            'rule_name': 'crypto_exchange_emerging'
        })
        
        # Cinema/movie tickets → Entertainment (HIGH PRIORITY)
        # Entertainment: Cinema/movie/event booking
        # Exclude "booking.com" - that should be Travel, not Entertainment
        # Exclude Health patterns - "for mri", "for scan", etc. should be Health, not Entertainment
        cinema = ['pvr', 'inox', 'bookmyshow', 'cinema', 'movie', 'movies', 'ticket', 'tickets', 'show', 'theater', 'theatre', 'concert', 'event']
        rules.append({
            'patterns': cinema,
            'category': 'Entertainment',
            'confidence': 0.98,  # Very high confidence - short-circuit (increased from 0.97)
            'description': 'Cinema/movie/event booking (Entertainment)',
            'rule_name': 'cinema',
            'exclude_patterns': ['booking.com', 'oyo', 'makemytrip', 'goibibo', 'irctc', 'hotel', 'flight', 'airline', 'travel', 'trip', 'vacation', 'for scan', 'for mri', 'for blood test', 'for ct scan', 'for medicine', 'for lab', 'scan', 'ct scan', 'mri', 'blood test', 'medicals', 'diagnostics', 'pharmacy', 'hospital', 'clinic', 'doctor', 'pathology', 'medical']  # Exclude Travel and Health keywords
        })
        
        # Entertainment: Generic "booking" (fallback - only if Travel keywords not present)
        entertainment_booking = ['booking']
        rules.append({
            'patterns': entertainment_booking,
            'category': 'Entertainment',
            'confidence': 0.75,  # Lower confidence - fallback only
            'description': 'Entertainment booking (fallback)',
            'rule_name': 'entertainment_booking_fallback',
            'exclude_patterns': ['booking.com', 'oyo', 'makemytrip', 'goibibo', 'irctc', 'hotel', 'flight', 'airline', 'travel', 'trip', 'vacation']  # Exclude Travel keywords
        })
        
        # UPI payment providers - these are ambiguous, but can help with pattern matching
        # Note: These should only match when the provider name appears explicitly (not just @provider)
        upi_providers = ['phonepe', 'gpay', 'google pay', 'paytm', 'amazon pay']
        # Don't add UPI providers as a rule - too ambiguous
        
        # ============================================================================
        # HIGH-PRECISION TAIL CATEGORY RULES (confidence ≥ 0.95)
        # These rules short-circuit the pipeline for tail categories
        # Note: Housing rent rule moved to HIGH-PRIORITY section above
        # ============================================================================
        
        # Education: school/college fee patterns
        education_fee_patterns = [
            'school fee', 'school fees', 'college fee', 'college fees',
            'tuition fee', 'tuition fees', 'exam fee', 'semester fee',
            'university fee', 'admission fee', 'coaching fee', 'coaching fees'
        ]
        rules.append({
            'patterns': education_fee_patterns,
            'category': 'Education',
            'confidence': 0.97,
            'description': 'Education fees/tuition',
            'rule_name': 'education_fee'
        })
        
        # Education: library, coaching, academy, institute patterns (merchant name matching)
        # Note: This is a duplicate of education_merchant_early above - kept for consistency
        # The early version is checked first, so this won't be reached, but kept for documentation
        education_merchant_patterns = [
            'library', 'coaching', 'coaching classes', 'academy', 'institute',
            'tuition', 'tuition center', 'learning center', 'study center',
            'education center', 'training center', 'classes', 'school',
            'college', 'university', 'coaching institute'
        ]
        rules.append({
            'patterns': education_merchant_patterns,
            'category': 'Education',
            'confidence': 0.95,  # High confidence to short-circuit
            'description': 'Education merchant (library/coaching/academy) - duplicate',
            'rule_name': 'education_merchant',
            'exclude_patterns': ['store', 'shop', 'restaurant', 'hotel', 'grocery']  # Exclude non-education merchants
        })
        
        # Health: hospital/clinic/pharmacy patterns (HIGHEST PRIORITY - before Utilities/Entertainment/Personal/Shopping)
        # These must be checked FIRST to prevent misclassification as Utilities/Entertainment
        health_patterns_priority = [
            # Removed "for X" patterns - these expect explicit keyword injection
            # Standalone medical test patterns
            'scan', 'ct scan', 'mri', 'blood test', 'xray', 'x-ray',
            # Medical facility patterns
            'pathology', 'medical', 'hospital', 'clinic', 'pharmacy', 'doctor', 'diagnostics', 'diagnostic',
            # Merchant name patterns (medicals, diagnostics, pharmacy, hospital, clinic)
            'medicals', 'diagnostics', 'pharmacy', 'hospital', 'clinic'
        ]
        rules.append({
            'patterns': health_patterns_priority,
            'category': 'Health',
            'confidence': 0.99,  # Very high confidence - short-circuit (increased from 0.98)
            'description': 'Healthcare/hospital/pharmacy (highest priority)',
            'rule_name': 'health_care_priority',
            'exclude_patterns': ['store', 'shop', 'merchant', 'kirana', 'shopping', 'purchase', 'buy', 'friend', 'family', 'relative', 'p2p', 'donation', 'charity', 'cinema', 'movie', 'movies', 'show', 'theater', 'theatre', 'concert', 'event', 'internet', 'broadband', 'gas bill', 'electricity', 'topup', 'recharge']  # Exclude Shopping, Personal, Entertainment, and Utilities keywords
        })
        
        # Health: hospital/clinic/pharmacy patterns (fallback - broader patterns)
        health_patterns = [
            'lab', 'apollo', 'fortis', 'max hospital', 'medicine',
            'nursing home', 'medplus', 'netmeds', '1mg', 'pharmeasy', 'practo'
        ]
        rules.append({
            'patterns': health_patterns,
            'category': 'Health',
            'confidence': 0.95,  # Increased confidence (from 0.94)
            'description': 'Healthcare/hospital/pharmacy (fallback)',
            'rule_name': 'health_care',
            'exclude_patterns': ['store', 'shop', 'merchant', 'kirana', 'shopping', 'purchase', 'buy', 'friend', 'family', 'relative', 'p2p', 'donation', 'charity', 'cinema', 'movie', 'movies', 'show', 'theater', 'theatre', 'concert', 'event', 'internet', 'broadband', 'gas bill', 'electricity', 'topup', 'recharge']  # Exclude Shopping, Personal, Entertainment, and Utilities keywords
        })
        
        # Travel: flight/hotel/booking patterns (HIGH PRIORITY - before Shopping/Entertainment)
        # Trust keyword matching - no amount constraints (discount flights/hotels exist)
        travel_airline_patterns = [
            'flight', 'airlines', 'indigo', 'spicejet', 'vistara', 
            'goair', 'airindia', 'airline', 'flight to', 'flight booking'
            # Removed "for flight" - this expects explicit keyword injection
        ]
        rules.append({
            'patterns': travel_airline_patterns,
            'category': 'Travel',
            'confidence': 0.98,  # Increased confidence - short-circuit
            'description': 'Airline/flight booking (high priority)',
            'rule_name': 'travel_airline',
            'exclude_patterns': ['store', 'shop', 'merchant', 'kirana', 'shopping', 'purchase', 'buy', 'cinema', 'movie', 'movies', 'show', 'theater', 'theatre', 'concert', 'event']  # Exclude Shopping and Entertainment keywords
        })
        
        # Travel: hotel/accommodation patterns (fallback - broader patterns)
        # "booking.com" is already handled by priority rule above
        travel_hotel_patterns = [
            'hotel', 'resort', 'stay', 'booking', 'trip', 'vacation'
        ]
        rules.append({
            'patterns': travel_hotel_patterns,
            'category': 'Travel',
            'confidence': 0.92,  # Increased confidence (from 0.90)
            'description': 'Hotel/accommodation booking (fallback)',
            'rule_name': 'travel_hotel',
            'exclude_patterns': ['cinema', 'movie', 'movies', 'show', 'theater', 'theatre', 'concert', 'event', 'store', 'shop', 'merchant', 'kirana', 'shopping', 'purchase', 'buy']  # Exclude Entertainment and Shopping keywords
        })
        
        # Train/bus travel (can be cheaper) - HIGH PRIORITY
        travel_transit_patterns = [
            'irctc', 'train ticket', 'railway', 'bus ticket', 'redbus'
            # Removed "for train", "for bus" - these expect explicit keyword injection
        ]
        rules.append({
            'patterns': travel_transit_patterns,
            'category': 'Travel',
            'confidence': 0.97,  # Increased confidence (from 0.95)
            'description': 'Train/bus travel (high priority)',
            'rule_name': 'travel_transit',
            'requires_amount': False,  # Train/bus tickets can be very cheap
            'exclude_patterns': ['store', 'shop', 'merchant', 'kirana', 'shopping', 'purchase', 'buy', 'cinema', 'movie', 'movies', 'show', 'theater', 'theatre', 'concert', 'event']  # Exclude Shopping and Entertainment keywords
        })
        
        # Entertainment: cinema/movie patterns (strengthen existing rule)
        # Already exists above, but ensure it's high confidence
        
        # Income: salary, refund, credit patterns (fallback - broader patterns)
        # Check for credit/income keywords OR negative amounts
        income_patterns = [
            'salary', 'credited', 'refund', 'reversal', 'received', 'income',
            'dividend', 'interest', 'pension', 'allowance', 'bonus', 'reimbursement',
            'cashback', 'reward', 'refunded', 'cr', 'cr to', 'credited from', 'cr.', 'credit of',
            'money received', 'received via', 'upi in', 'cr from', 'payment received',
            'money reward', 'money interest', 'cashback credited', 'reward credited'
        ]
        rules.append({
            'patterns': income_patterns,
            'category': 'Income',
            'confidence': 0.95,  # Lower confidence than priority rule
            'description': 'Income/credit/refund (fallback)',
            'rule_name': 'income_credit',
            'exclude_patterns': ['debit', 'debited', 'paid', 'sent', 'dr', 'dr to', 'dr.', 'for', 'to', 'payment of', 'paid for', 'sent for']  # Strong exclusions for debit keywords
        })
        
        # Income: negative amounts (very strong signal for credits/refunds)
        # This rule checks for negative amounts without requiring keywords
        rules.append({
            'patterns': [],  # No pattern required - amount-based only
            'category': 'Income',
            'confidence': 0.95,  # Increased confidence
            'description': 'Negative amount (credit/refund)',
            'rule_name': 'income_negative_amount',
            'requires_amount': True,
            'min_amount': None,  # Will be checked manually
            'max_amount': None,  # Will be checked manually
            'exclude_patterns': ['debit', 'debited', 'dr', 'dr to', 'paid', 'sent', 'for', 'to', 'payment of', 'paid for', 'sent for']  # Strong exclusions for debit keywords
        })
        
        # Personal: P2P, gift, donation patterns
        # Add amount constraints: Personal should be <=2000 (larger amounts are Financial/Housing)
        personal_gift_donation = [
            'gift', 'donation', 'charity', 'contribution', 'sent to friend',
            'gift to', 'donation to', 'gift payment', 'donation payment'
        ]
        rules.append({
            'patterns': personal_gift_donation,
            'category': 'Personal',
            'confidence': 0.96,  # Increased confidence
            'description': 'Gift/donation (Personal)',
            'rule_name': 'personal_gift',
            'requires_amount': True,
            'min_amount': 50,  # Minimum amount for Personal transactions
            'max_amount': 2000,  # Maximum amount - larger amounts are Financial/Housing
            'exclude_patterns': ['merchant', 'store', 'shop', 'restaurant', 'hotel', 'emi', 'loan', 'insurance', 'investment', 'shopping', 'purchase', 'buy', 'retail', 'mall', 'electronics', 'footwear', 'clothing', 'apparel', 'fashion', 'garments', 'textiles', 'shoes', 'sneakers', 'sandals', 'boots', 'slippers', 'jewellery', 'jewelry', 'accessories', 'watch', 'watches', 'bag', 'bags', 'luggage', 'suitcase', 'gift shop', 'giftshop', 'gift store', 'giftstore', 'book store', 'bookstore', 'books', 'stationery', 'stationary']  # Exclude merchant, financial, shopping keywords
        })
        
        # Personal: P2P transfers (friend/family)
        # Add amount constraints: Personal should be <=2000 (larger amounts are Financial/Housing)
        personal_p2p = [
            'p2p', 'friend', 'family', 'relative', 'personal transfer',
            'personal payment', 'sent to friend', 'money sent to friend', 'p2p transfer',
            'peer to peer', 'money transfer', 'remittance', 'send money'
        ]
        rules.append({
            'patterns': personal_p2p,
            'category': 'Personal',
            'confidence': 0.94,  # Increased confidence
            'description': 'P2P transfer (Personal)',
            'rule_name': 'personal_p2p',
            'requires_amount': True,
            'min_amount': 50,  # Minimum amount for Personal transactions
            'max_amount': 2000,  # Maximum amount - larger amounts are Financial/Housing
            'exclude_patterns': ['merchant', 'store', 'shop', 'restaurant', 'hotel', 'parlour', 'salon', 'spa', 'emi', 'loan', 'insurance', 'investment', 'shopping', 'purchase', 'buy', 'retail', 'mall', 'electronics', 'mobile', 'laptop', 'product', 'footwear', 'clothing', 'apparel', 'fashion', 'garments', 'textiles', 'shoes', 'sneakers', 'sandals', 'boots', 'slippers', 'jewellery', 'jewelry', 'accessories', 'watch', 'watches', 'bag', 'bags', 'luggage', 'suitcase', 'gift shop', 'giftshop', 'gift store', 'giftstore', 'book store', 'bookstore', 'books', 'stationery', 'stationary']  # Exclude merchant/personal care/financial/shopping keywords
        })
        
        # Personal: money transfer/P2P keywords (more specific)
        # Add amount constraints: Personal should be <=2000 (larger amounts are Financial/Housing)
        personal_transfer_patterns = [
            'money sent', 'sent money', 'transfer to', 'p2p transfer',
            'peer to peer', 'money transfer', 'remittance', 'send money'
        ]
        rules.append({
            'patterns': personal_transfer_patterns,
            'category': 'Personal',
            'confidence': 0.95,  # Increased confidence
            'description': 'Money transfer/P2P (Personal)',
            'rule_name': 'personal_transfer',
            'requires_amount': True,
            'min_amount': 50,  # Minimum amount for Personal transactions
            'max_amount': 2000,  # Maximum amount - larger amounts are Financial/Housing
            'exclude_patterns': ['merchant', 'store', 'shop', 'restaurant', 'hotel', 'parlour', 'salon', 'spa', 'emi', 'loan', 'insurance', 'investment', 'shopping', 'purchase', 'buy', 'retail', 'mall', 'electronics', 'mobile', 'laptop', 'product', 'footwear', 'clothing', 'apparel', 'fashion', 'garments', 'textiles', 'shoes', 'sneakers', 'sandals', 'boots', 'slippers', 'jewellery', 'jewelry', 'accessories', 'watch', 'watches', 'bag', 'bags', 'luggage', 'suitcase', 'gift shop', 'giftshop', 'gift store', 'giftstore', 'book store', 'bookstore', 'books', 'stationery', 'stationary']  # Exclude merchant/financial/shopping keywords
        })
        
        # Personal: standalone "personal" word (low confidence, requires strong exclusions)
        # Require amount <= 2000 to reduce false positives (large amounts are likely Financial/Housing)
        personal_standalone_patterns = ['personal']
        rules.append({
            'patterns': personal_standalone_patterns,
            'category': 'Personal',
            'confidence': 0.75,  # Lower confidence for standalone "personal" (reduced from 0.80)
            'description': 'Personal (standalone word)',
            'rule_name': 'personal_standalone',
            'requires_amount': True,
            'min_amount': 50,  # Minimum amount for Personal transactions
            'max_amount': 2000,  # Increased from 1500 to allow larger gifts/transfers
            'exclude_patterns': ['parlour', 'salon', 'spa', 'care', 'merchant', 'store', 'shop', 'restaurant', 'hotel', 'gym', 'fitness', 'emi', 'loan', 'insurance', 'investment', 'shopping', 'electronics', 'footwear', 'clothing', 'apparel', 'fashion', 'garments', 'textiles', 'shoes', 'sneakers', 'sandals', 'boots', 'slippers', 'jewellery', 'jewelry', 'accessories', 'watch', 'watches', 'bag', 'bags', 'luggage', 'suitcase', 'purchase', 'buy', 'retail', 'mall', 'bank', 'finance', 'financial', 'payment', 'wallet', 'paytm', 'phonepe', 'gpay']  # Strong exclusions - exclude shopping/merchant/financial keywords
        })
        
        # Payment wallets → Financial (if not income) - ADDED AT END to avoid matching before merchant rules
        # This is a fallback rule for ambiguous transactions
        payment_wallets = ['paytm', 'phonepe', 'google pay', 'gpay', 'amazon pay']
        rules.append({
            'patterns': payment_wallets,
            'category': 'Financial',
            'confidence': 0.70,  # Lower confidence - only use as fallback
            'description': 'Payment wallet (fallback)',
            'rule_name': 'payment_wallet',
            'exclude_patterns': ['library', 'coaching', 'academy', 'institute', 'store', 'center', 'services', 'food', 'restaurant', 'grocery', 'shopping', 'travel', 'hotel']  # Exclude if merchant keywords present
        })
        
        return rules
    
    def _build_dynamic_rules(self) -> 'List[Dict[str, Any]]':
        """
        Dynamically generate rules from taxonomy.json.
        
        Strategy:
        - High-confidence rules (0.95): Known merchant names from examples
        - Medium-confidence rules (0.85-0.90): Keywords and transaction patterns
        - Amount constraints: Infer from category description or use defaults
        - Exclusion patterns: Auto-generate from other categories' keywords
        
        Returns:
            List of dynamically generated rule dicts
        """
        if not self.taxonomy:
            return []
        
        dynamic_rules = []
        categories = self.taxonomy.get('categories', [])
        metadata = self.taxonomy.get('metadata', {})
        rule_config = metadata.get('rule_generation', {})
        
        default_confidence = rule_config.get('default_confidence', 0.85)
        merchant_confidence = rule_config.get('merchant_confidence', 0.95)
        
        # Collect all keywords from all categories for exclusion patterns
        all_category_keywords = {}
        for category in categories:
            cat_name = category.get('name', '')
            keywords = [kw.lower() for kw in category.get('keywords', [])]
            all_category_keywords[cat_name] = keywords
        
        for category in categories:
            cat_name = category.get('name', '')
            keywords = [kw.lower() for kw in category.get('keywords', [])]
            examples = [ex.lower() for ex in category.get('examples', [])]
            transaction_examples = [txn.lower() for txn in category.get('transaction_examples', [])]
            description = category.get('description', '').lower()
            
            # Generate exclusion patterns from other categories
            exclude_patterns = []
            for other_cat, other_keywords in all_category_keywords.items():
                if other_cat != cat_name:
                    # Add top keywords from other categories as exclusions
                    exclude_patterns.extend(other_keywords[:5])  # Top 5 keywords per category
            
            # Rule 1: High-confidence merchant names from examples
            if examples:
                # Filter examples that look like merchant names (not descriptions)
                merchant_names = [
                    ex for ex in examples 
                    if len(ex.split()) <= 3 and not any(word in ex for word in ['payment', 'paid', 'to', 'for', 'via', 'upi'])
                ]
                if merchant_names:
                    dynamic_rules.append({
                        'patterns': merchant_names,
                        'category': cat_name,
                        'confidence': merchant_confidence,
                        'description': f'{cat_name} merchant (from taxonomy examples)',
                        'rule_name': f'dynamic_{cat_name.lower().replace(" ", "_")}_merchant',
                        'exclude_patterns': exclude_patterns[:20]  # Limit exclusion patterns
                    })
            
            # Rule 2: Medium-confidence keyword patterns
            if keywords:
                # Filter out very generic keywords (single letters, common words)
                filtered_keywords = [
                    kw for kw in keywords 
                    if len(kw) > 2 and kw not in ['the', 'and', 'for', 'to', 'of', 'in', 'on', 'at']
                ]
                if filtered_keywords:
                    # Infer amount constraints from category description
                    requires_amount = False
                    min_amount = None
                    max_amount = None
                    
                    # Heuristics for amount constraints based on category type
                    if 'rent' in description or 'loan' in description or 'emi' in description:
                        requires_amount = True
                        min_amount = 500
                        max_amount = 100000
                    elif 'premium' in description or 'insurance' in description:
                        requires_amount = True
                        min_amount = 300
                        max_amount = 50000
                    elif 'shopping' in description or 'purchase' in description:
                        requires_amount = True
                        min_amount = 100
                        max_amount = 10000
                    elif 'food' in description or 'restaurant' in description:
                        requires_amount = False  # Food can vary widely
                    elif 'transport' in description or 'fuel' in description:
                        requires_amount = False  # Transport can vary
                    
                    rule = {
                        'patterns': filtered_keywords[:20],  # Limit to top 20 keywords
                        'category': cat_name,
                        'confidence': default_confidence,
                        'description': f'{cat_name} keywords (from taxonomy)',
                        'rule_name': f'dynamic_{cat_name.lower().replace(" ", "_")}_keywords',
                        'exclude_patterns': exclude_patterns[:20]
                    }
                    
                    if requires_amount:
                        rule['requires_amount'] = True
                        if min_amount:
                            rule['min_amount'] = min_amount
                        if max_amount:
                            rule['max_amount'] = max_amount
                    
                    dynamic_rules.append(rule)
            
            # Rule 3: Transaction example patterns (extract key phrases)
            if transaction_examples:
                # Extract common phrases from transaction examples
                common_phrases = []
                for txn_ex in transaction_examples[:10]:  # Limit to first 10 examples
                    # Extract merchant names or key phrases (2-3 words)
                    words = txn_ex.split()
                    for i in range(len(words) - 1):
                        phrase = ' '.join(words[i:i+2]).lower()
                        if len(phrase) > 5 and phrase not in common_phrases:
                            common_phrases.append(phrase)
                
                if common_phrases:
                    dynamic_rules.append({
                        'patterns': common_phrases[:15],  # Limit to top 15 phrases
                        'category': cat_name,
                        'confidence': default_confidence + 0.05,  # Slightly higher than keywords
                        'description': f'{cat_name} transaction patterns (from taxonomy)',
                        'rule_name': f'dynamic_{cat_name.lower().replace(" ", "_")}_txn_patterns',
                        'exclude_patterns': exclude_patterns[:20]
                    })
        
        return dynamic_rules
    
    def _merge_rules(self) -> 'List[Dict[str, Any]]':
        """
        Merge hardcoded and dynamic rules.
        
        Strategy:
        - Hardcoded rules take precedence (higher confidence, checked first)
        - Dynamic rules are appended after hardcoded rules
        - Apply category mapping to hardcoded rules
        
        Returns:
            Merged list of rules
        """
        merged = []
        
        # Apply category mapping to hardcoded rules
        mapped_hardcoded = []
        for rule in self.hardcoded_rules:
            mapped_rule = rule.copy()
            original_category = rule['category']
            mapped_category = self._map_category(original_category)
            mapped_rule['category'] = mapped_category
            mapped_hardcoded.append(mapped_rule)
        
        # Hardcoded rules first (higher priority)
        merged.extend(mapped_hardcoded)
        
        # Dynamic rules second (lower priority)
        merged.extend(self.dynamic_rules)
        
        return merged
    
    def _map_category(self, category: str) -> str:
        """
        Map category name using category_mapping.
        
        If category is in mapping, return mapped name.
        Otherwise, return original category name.
        
        Args:
            category: Original category name
            
        Returns:
            Mapped category name or original if no mapping exists
        """
        return self.category_mapping.get(category, category)
    
    def match(self, transaction_string: str, amount: float = None) -> Optional[Dict[str, Any]]:
        """
        Match transaction against pattern rules.
        
        Args:
            transaction_string: Transaction description text
            amount: Transaction amount (optional, for amount-based rules)
        
        Returns:
            Classification result dict if match found, None otherwise
        """
        if not transaction_string:
            return None
        
        text_lower = transaction_string.lower()
        
        # Extract amount from text if not provided
        if amount is None:
            amount_match = re.search(r'(?:rs\.?|inr|₹)\s*([\d,]+\.?\d*)', transaction_string, re.IGNORECASE)
            if amount_match:
                try:
                    amount_str = amount_match.group(1).replace(',', '')
                    amount = float(amount_str)
                except (ValueError, AttributeError):
                    amount = None
        
        # Check each rule (rules are already ordered by specificity)
        for rule in self.rules:
            patterns = rule['patterns']
            requires_amount = rule.get('requires_amount', False)
            min_amount = rule.get('min_amount', None)
            max_amount = rule.get('max_amount', None)
            exclude_patterns = rule.get('exclude_patterns', [])
            
            # Special handling for Income: check for negative amounts or credit keywords
            if rule.get('rule_name') == 'income_credit':
                # Income can be negative amount OR positive with credit keywords
                if amount is not None and amount < 0:
                    # Negative amount is a strong signal for Income
                    pass  # Continue to pattern matching
                elif amount is not None and amount > 0:
                    # Positive amount - require credit keywords to be present
                    has_credit_keyword = any(
                        kw in text_lower for kw in ['credited', 'credit', 'refund', 'salary', 'cr', 'received', 'reward', 'cashback', 'interest', 'dividend', 'pension', 'allowance', 'bonus', 'reimbursement']
                    )
                    if not has_credit_keyword:
                        continue  # Skip if no credit keywords for positive amount
            
            # Amount constraints removed per PRD - no longer checking requires_amount
            
            # Special case: income_negative_amount rule (amount-based only, no pattern)
            # Check this BEFORE amount constraints to handle negative amounts
            if rule.get('rule_name') == 'income_negative_amount':
                if amount is not None and amount < 0:
                    # Negative amount is a strong signal for Income
                    # Check exclusion patterns
                    if exclude_patterns:
                        has_exclusion = any(excl.lower() in text_lower for excl in exclude_patterns)
                        if has_exclusion:
                            continue  # Skip if exclusion patterns present
                    
                    result = {
                        'category': rule['category'],
                        'confidence': rule['confidence'],
                        'decision': 'AUTO' if rule['confidence'] >= 0.95 else 'SUGGEST',
                        'reasons': [
                            f"High-confidence rule: {rule['description']}",
                            f"Negative amount: Rs {amount:.2f}",
                            f"Rule: {rule['rule_name']}"
                        ],
                        'evidence': [{
                            'source': 'pattern_rule',
                            'type': rule['rule_name'],
                            'detail': f"Negative amount → {rule['category']}",
                            'score': rule['confidence']
                        }],
                        'rule_matched': rule['rule_name'],
                        'pattern_matched': 'negative_amount'
                    }
                    # Apply category mapping to result
                    result['category'] = self._map_category(result['category'])
                    return result
                else:
                    continue  # Skip if amount is not negative
            
            # Check if any pattern matches
            for pattern in patterns:
                pattern_lower = pattern.lower()
                # Use word boundary matching for better precision (for single words)
                # For multi-word patterns, use substring matching
                if ' ' in pattern:
                    # Multi-word pattern: use substring matching
                    pattern_matches = pattern_lower in text_lower
                else:
                    # Single word: use word boundary matching for better precision
                    pattern_matches = bool(re.search(r'\b' + re.escape(pattern_lower) + r'\b', text_lower))
                
                # Phase 3.3: Special handling for P2P patterns that need to match UPI IDs
                # Patterns like "money sent to", "paid rs", "payment rs", "txn to", "debited rs"
                # should match if followed by a UPI ID pattern (digits@domain)
                # BUT: Exclude if merchant keywords are present in context
                if not pattern_matches and rule.get('rule_name') == 'personal_p2p_priority':
                    p2p_patterns = ['money sent to', 'paid rs', 'payment rs', 'txn to', 'debited rs']
                    if pattern_lower in p2p_patterns:
                        # Check if pattern is followed by a UPI ID (digits@domain)
                        upi_id_pattern = r'\d+@[\w\.-]+'
                        pattern_pos = text_lower.find(pattern_lower)
                        if pattern_pos >= 0:
                            # Check if UPI ID appears after the pattern (within 50 chars)
                            remaining_text = text_lower[pattern_pos + len(pattern_lower):pattern_pos + len(pattern_lower) + 50]
                            if re.search(upi_id_pattern, remaining_text):
                                # Phase 3.3: Exclude if merchant keywords are in context
                                merchant_keywords = ['restaurant', 'store', 'shop', 'merchant', 'kirana', 'hotel', 'food', 'grocery', 'shopping', 'canteen']
                                context_text = text_lower[max(0, pattern_pos - 30):pattern_pos + len(pattern_lower) + 50]
                                has_merchant_keyword = any(kw in context_text for kw in merchant_keywords)
                                if not has_merchant_keyword:
                                    pattern_matches = True
                
                if pattern_matches:
                    # Check exclusion patterns (e.g., don't match Housing if Travel keywords present)
                    if exclude_patterns:
                        has_exclusion = any(excl.lower() in text_lower for excl in exclude_patterns)
                        if has_exclusion:
                            # Special handling for Utilities: allow "cafe" if "internet" or "broadband" is present
                            # "Internet Cafe" should be Utilities, not Food
                            if rule.get('rule_name') == 'utilities_keywords_priority':
                                # Check if "internet" or "broadband" is in the matched patterns
                                utilities_keywords = {'internet', 'broadband', 'internet to', 'paid internet', 'internet payment'}  # Removed "for internet"
                                matched_utilities_keyword = any(util_kw in text_lower for util_kw in utilities_keywords)
                                # If utilities keyword is present, only exclude if specific food keywords (not "cafe") are present
                                if matched_utilities_keyword:
                                    # Only exclude if specific food keywords (canteen, office canteen, mess, tiffin, restaurant, food, meal, dining) are present
                                    specific_food_exclusions = {'canteen', 'office canteen', 'mess', 'tiffin', 'restaurant', 'food', 'meal', 'dining'}
                                    has_specific_food_exclusion = any(excl.lower() in text_lower for excl in exclude_patterns if excl.lower() in specific_food_exclusions)
                                    if not has_specific_food_exclusion:
                                        # No specific food exclusion - allow Utilities match even if "cafe" is present
                                        has_exclusion = False
                            # Special handling for Financial: don't exclude if loan/EMI keywords are present
                            elif rule.get('rule_name') == 'financial_emi_priority':
                                # Financial loan/EMI patterns should win over Shopping/Personal/Utilities
                                # Only exclude if housing keywords are present
                                housing_exclusions = {'rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'home loan', 'hdfc home loan', 'sbi home loan', 'icici home loan', 'housing loan', 'property loan'}
                                has_housing_exclusion = any(excl.lower() in text_lower for excl in exclude_patterns if excl.lower() in housing_exclusions)
                                if not has_housing_exclusion:
                                    # No housing exclusion - allow Financial match even if Shopping/Personal/Utilities keywords present
                                    has_exclusion = False
                            # Special handling for Personal: "for p2p" and "for donation" should win even if Financial keywords present
                            elif rule.get('rule_name') == 'personal_p2p_priority':
                                # Check if priority patterns are present - these should win
                                priority_patterns = {'donation to', 'charity to', 'sent to friend', 'money sent to friend'}  # Removed "for X" patterns
                                has_priority_pattern = any(pp in text_lower for pp in priority_patterns)
                                if has_priority_pattern:
                                    # Priority pattern present - only exclude merchant keywords if they're in the same phrase
                                    # Check if merchant keyword appears near the priority pattern (within 30 chars)
                                    merchant_exclusions = {'canteen', 'restaurant', 'store', 'shop', 'merchant', 'kirana', 'hotel', 'food', 'grocery', 'shopping', 'purchase', 'buy'}
                                    has_merchant_exclusion = False
                                    for pp in priority_patterns:
                                        if pp in text_lower:
                                            pp_pos = text_lower.find(pp)
                                            if pp_pos >= 0:
                                                context_start = max(0, pp_pos - 15)
                                                context_end = min(len(text_lower), pp_pos + len(pp) + 15)
                                                context = text_lower[context_start:context_end]
                                                if any(me in context for me in merchant_exclusions):
                                                    has_merchant_exclusion = True
                                                    break
                                    if not has_merchant_exclusion:
                                        # No merchant exclusion in context - allow Personal match even if financial keywords present
                                        has_exclusion = False
                            # Special handling for Travel: "for vistara", "for flight", "booking.com" should win even if "store" in merchant name
                            elif rule.get('rule_name') in ['travel_booking_priority', 'travel_airline']:
                                # Check if priority patterns are present - these should win
                                priority_patterns = {'flight to', 'booking.com', 'vistara', 'train ticket', 'bus ticket'}  # Removed "for X" patterns
                                has_priority_pattern = any(pp in text_lower for pp in priority_patterns)
                                if has_priority_pattern:
                                    # Priority pattern present - only exclude if Shopping/Entertainment keywords are in the same phrase
                                    shopping_ent_exclusions = {'cinema', 'movie', 'movies', 'show', 'theater', 'theatre', 'concert', 'event', 'shopping', 'purchase', 'buy'}
                                    has_exclusion_in_context = False
                                    for pp in priority_patterns:
                                        if pp in text_lower:
                                            pp_pos = text_lower.find(pp)
                                            if pp_pos >= 0:
                                                context_start = max(0, pp_pos - 20)
                                                context_end = min(len(text_lower), pp_pos + len(pp) + 20)
                                                context = text_lower[context_start:context_end]
                                                if any(se in context for se in shopping_ent_exclusions):
                                                    has_exclusion_in_context = True
                                                    break
                                    if not has_exclusion_in_context:
                                        # No exclusion in context - allow Travel match even if "store" in merchant name
                                        has_exclusion = False
                            if has_exclusion:
                                continue  # Skip this rule due to exclusion pattern
                    
                    matched_pattern = pattern  # Capture the matched pattern
                    
                    # Build reason with amount info if applicable
                    reasons = [
                        f"High-confidence rule: {rule['description']}",
                        f"Matched pattern: {matched_pattern}",
                        f"Rule: {rule['rule_name']}"
                    ]
                    # Amount constraints removed per PRD
                    
                    result = {
                        'category': rule['category'],
                        'confidence': rule['confidence'],
                        'decision': 'AUTO' if rule['confidence'] >= 0.95 else 'SUGGEST',
                        'reasons': reasons,
                        'evidence': [{
                            'source': 'pattern_rule',
                            'type': rule['rule_name'],
                            'detail': f"Matched '{matched_pattern}' → {rule['category']}",
                            'score': rule['confidence']
                        }],
                        'rule_matched': rule['rule_name'],
                        'pattern_matched': matched_pattern
                    }
                    # Apply category mapping to result
                    result['category'] = self._map_category(result['category'])
                    return result
        
        return None  # No rule matched

