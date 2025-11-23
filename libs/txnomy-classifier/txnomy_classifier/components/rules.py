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
        category_mapping: Optional[Dict[str, str]] = None,
        use_optimized_matcher: bool = True
    ):
        """
        Initialize pattern rules.
        
        Args:
            taxonomy_path: Path to taxonomy.json file (optional, for custom taxonomies)
            category_mapping: Dict mapping standard category names to custom category names
                             (e.g., {"Utilities": "Bills", "Entertainment": "Subscriptions"})
            use_optimized_matcher: Use optimized pattern matcher with pre-compiled regex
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
        
        # Initialize optimized matcher if requested (after rules are merged)
        self.use_optimized_matcher = use_optimized_matcher
        if self.use_optimized_matcher:
            try:
                from .keyword_matcher import FastPatternMatcher
                from .advanced_matchers import MatchCache
                
                self.fast_matcher = FastPatternMatcher(self.rules)
                # Add caching for pattern matches
                self.pattern_cache = MatchCache(max_size=500)
            except ImportError:
                # Fallback to standard matching
                self.use_optimized_matcher = False
                self.fast_matcher = None
                self.pattern_cache = None
        else:
            self.fast_matcher = None
            self.pattern_cache = None
    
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
        
        # Housing: rent patterns (MUST CHECK FIRST - before Financial/Shopping rules)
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
        
        # Crypto/exchange platforms → Financial (crypto trading/investments are financial instruments)
        crypto_exchange_patterns = [
            'crypto', 'bitcoin', 'ethereum', 'binance', 'coinbase', 'wazirx',
            'coindcx', 'coinswitch', 'blockchain', 'nft', 'web3', 
            'metaverse', 'cryptocurrency', 'zebpay'
        ]
        rules.append({
            'patterns': crypto_exchange_patterns,
            'category': 'Financial',
            'confidence': 0.97,
            'description': 'Cryptocurrency/exchange (treated as Financial investment)',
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
            'requires_amount': True,
            'min_amount': 300,
            'max_amount': 5000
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
            'requires_amount': True,
            'min_amount': 100,
            'max_amount': 2000
        })
        
        # ============================================================================
        # STANDARD RULES
        # ============================================================================
        
        # Mobile operators → Utilities
        # Match UPI IDs and keywords for mobile operators
        mobile_operators = ['jio', 'airtel', 'vodafone', 'vi', 'bsnl', 'idea', 'reliance jio']
        # Add UPI provider patterns (but only when jio/airtel appears in text, not just @jio)
        mobile_patterns = mobile_operators + ['@jio', '@airtel', 'airtelpaymentsbank']
        rules.append({
            'patterns': mobile_patterns,
            'category': 'Utilities',
            'confidence': 0.98,
            'description': 'Mobile operator recharge',
            'rule_name': 'mobile_operator'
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
        food_keywords = [
            'restaurant', 'cafe', 'food', 'meal', 'dining', 'tiffin', 'mess',
            'canteen', 'dhaba', 'bakery', 'sweet shop', 'kirana', 'grocery',
            'groceries', 'dmart', 'reliance fresh', 'big bazaar'
        ]
        rules.append({
            'patterns': food_keywords,
            'category': 'Food',
            'confidence': 0.92,
            'description': 'Food/restaurant/grocery',
            'rule_name': 'food_keywords',
            # No amount constraints - trust keyword matching (premium restaurants can be expensive)
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'emi', 'loan', 'insurance', 'investment', 'hotel', 'resort', 'stay', 'booking', 'shopping', 'purchase', 'buy', 'store', 'retail', 'mall', 'electronics', 'mobile', 'laptop']  # Strong exclusions to prevent false positives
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
        
        # Shopping keywords (require amount 200-10000 to avoid false positives)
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
            'requires_amount': True,
            'min_amount': 200,
            'max_amount': 10000,
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'emi', 'loan', 'insurance', 'investment', 'food', 'restaurant', 'grocery', 'kirana', 'meal', 'dining', 'cafe']  # Strong exclusions to prevent false positives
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
        
        # Streaming services → Entertainment
        streaming = ['netflix', 'amazon prime', 'disney', 'hotstar', 'sony liv', 'zee5', 'alt balaji', 'voot', 'spotify', 'youtube premium']
        rules.append({
            'patterns': streaming,
            'category': 'Entertainment',
            'confidence': 0.98,
            'description': 'Streaming service',
            'rule_name': 'streaming'
        })
        
        # Financial: EMI/loan patterns (high confidence, specific keywords)
        # But exclude if it's clearly housing-related (home loan EMI should be Housing, not Financial)
        financial_emi_patterns = [
            'emi', 'loan', 'car loan', 'personal loan', 'education loan',
            'installment', 'loan emi', 'nbfc', 'bajaj finance'
        ]
        rules.append({
            'patterns': financial_emi_patterns,
            'category': 'Financial',
            'confidence': 0.97,
            'description': 'EMI/loan payment',
            'rule_name': 'financial_emi',
            # No amount constraints - trust keyword matching
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'home loan', 'hdfc home loan', 'sbi home loan', 'icici home loan', 'hdfc bank loan', 'food', 'restaurant', 'grocery', 'shopping', 'travel', 'hotel', 'store', 'shop', 'merchant']  # Strong exclusions including home loan
        })
        
        # Financial: Insurance patterns (high confidence)
        # Trust keyword matching - no amount constraints (small premiums exist)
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
            # No amount constraints - trust keyword matching
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'food', 'restaurant', 'grocery', 'shopping', 'travel', 'store', 'shop', 'merchant']  # Strong exclusions
        })
        
        # Financial: Investment patterns (high confidence)
        # Trust keyword matching - no amount constraints (small SIPs/investments exist)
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
            # No amount constraints - trust keyword matching
            'exclude_patterns': ['rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'food', 'restaurant', 'grocery', 'shopping', 'travel', 'store', 'shop', 'merchant']  # Strong exclusions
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
        
        # Crypto exchanges → Financial (already covered by crypto_financial rule above, but keep for completeness)
        crypto_exchanges = ['wazirx', 'coindcx', 'coinswitch', 'zebpay', 'binance', 'coinbase']
        rules.append({
            'patterns': crypto_exchanges,
            'category': 'Financial',
            'confidence': 0.97,
            'description': 'Cryptocurrency exchange (treated as Financial investment)',
            'rule_name': 'crypto_exchange_financial'
        })
        
        # Cinema/movie tickets → Entertainment (high priority, check before Retail)
        # bookmyshow should be Entertainment, not Retail
        cinema_high_priority = ['bookmyshow', 'book my show', 'bms']
        rules.append({
            'patterns': cinema_high_priority,
            'category': 'Entertainment',
            'confidence': 0.98,  # Very high confidence
            'description': 'BookMyShow/movie booking (high priority)',
            'rule_name': 'cinema_bookmyshow_priority',
            'exclude_patterns': ['store', 'shop', 'retail', 'mall']  # Exclude retail keywords
        })
        
        # Other cinema patterns
        cinema = ['pvr', 'inox', 'cinema', 'movie']
        rules.append({
            'patterns': cinema,
            'category': 'Entertainment',
            'confidence': 0.95,
            'description': 'Cinema/movie booking',
            'rule_name': 'cinema'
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
        
        # Health: hospital/clinic/pharmacy patterns (with amount ranges)
        health_patterns = [
            'hospital', 'clinic', 'doctor', 'diagnostics', 'lab', 'pathology',
            'apollo', 'fortis', 'max hospital', 'medicine', 'pharmacy',
            'medical', 'blood test', 'scan', 'ct scan', 'mri', 'xray',
            'nursing home', 'medplus', 'netmeds', '1mg', 'pharmeasy', 'practo'
        ]
        rules.append({
            'patterns': health_patterns,
            'category': 'Health',
            'confidence': 0.96,
            'description': 'Healthcare/hospital/pharmacy',
            'rule_name': 'health_care'
        })
        
        # Travel: flight/hotel/booking patterns
        # Trust keyword matching - no amount constraints (discount flights/hotels exist)
        travel_airline_patterns = [
            'flight', 'airlines', 'indigo', 'spicejet', 'vistara', 
            'goair', 'airindia', 'airline'
        ]
        rules.append({
            'patterns': travel_airline_patterns,
            'category': 'Travel',
            'confidence': 0.97,
            'description': 'Airline/flight booking',
            'rule_name': 'travel_airline',
            # No amount constraints - trust keyword matching
        })
        
        # booking.com should be Travel, not Retail (high priority)
        booking_com_high_priority = ['booking.com', 'booking dot com']
        rules.append({
            'patterns': booking_com_high_priority,
            'category': 'Travel',
            'confidence': 0.98,  # Very high confidence
            'description': 'Booking.com travel (high priority)',
            'rule_name': 'travel_booking_com_priority',
            'exclude_patterns': ['store', 'shop', 'retail', 'mall', 'purchase', 'buy']  # Exclude retail keywords
        })
        
        travel_hotel_patterns = [
            'hotel', 'resort', 'stay', 'oyo', 'oyo rooms',
            'makemytrip', 'goibibo', 'booking', 'trip', 'vacation'
        ]
        rules.append({
            'patterns': travel_hotel_patterns,
            'category': 'Travel',
            'confidence': 0.96,
            'description': 'Hotel/accommodation booking',
            'rule_name': 'travel_hotel',
            # No amount constraints - trust keyword matching
        })
        
        # Train/bus travel (can be cheaper)
        travel_transit_patterns = [
            'irctc', 'train ticket', 'railway', 'bus ticket', 'redbus'
        ]
        rules.append({
            'patterns': travel_transit_patterns,
            'category': 'Travel',
            'confidence': 0.95,
            'description': 'Train/bus travel',
            'rule_name': 'travel_transit',
            'requires_amount': False  # Train/bus tickets can be very cheap
        })
        
        # Entertainment: cinema/movie patterns (strengthen existing rule)
        # Already exists above, but ensure it's high confidence
        
        # Income: salary, refund, credit patterns (high priority, check before Utilities)
        # "received", "dividend", "credited" should be Income, not Utilities
        income_high_priority = [
            'received', 'dividend', 'interest', 'salary', 'credited', 'refund',
            'you received', 'received as', 'dividend credit', 'interest earned'
        ]
        rules.append({
            'patterns': income_high_priority,
            'category': 'Income',
            'confidence': 0.98,  # Very high confidence
            'description': 'Income/credit (high priority)',
            'rule_name': 'income_credit_priority',
            'exclude_patterns': ['debit', 'debited', 'paid', 'sent', 'dr', 'dr to', 'dr.', 'bill', 'recharge', 'topup']  # Exclude debit and utility keywords
        })
        
        # Other income patterns
        income_patterns = [
            'reversal', 'income', 'pension', 'allowance', 'bonus', 'reimbursement',
            'cashback', 'reward', 'refunded', 'credited to', 'salary credit',
            'credit', 'cr', 'cr to', 'credited from', 'cr.', 'credit of'
        ]
        rules.append({
            'patterns': income_patterns,
            'category': 'Income',
            'confidence': 0.96,
            'description': 'Income/credit/refund',
            'rule_name': 'income_credit',
            'exclude_patterns': ['debit', 'debited', 'paid', 'sent', 'dr', 'dr to', 'dr.']  # Exclude if debit keywords present
        })
        
        # Income: negative amounts (strong signal for credits/refunds)
        # This rule checks for negative amounts without requiring keywords
        rules.append({
            'patterns': [],  # No pattern required - amount-based only
            'category': 'Income',
            'confidence': 0.90,
            'description': 'Negative amount (credit/refund)',
            'rule_name': 'income_negative_amount',
            'requires_amount': True,
            'min_amount': None,  # Will be checked manually
            'max_amount': None,  # Will be checked manually
            'exclude_patterns': ['debit', 'debited', 'dr', 'dr to']  # Exclude if debit keywords present
        })
        
        # Personal: P2P, gift, donation patterns
        # Trust keyword matching - gifts/donations can vary widely
        personal_gift_donation = [
            'gift', 'donation', 'charity', 'contribution', 'sent to friend',
            'gift to', 'donation to'
        ]
        rules.append({
            'patterns': personal_gift_donation,
            'category': 'Personal',
            'confidence': 0.95,
            'description': 'Gift/donation',
            'rule_name': 'personal_gift',
            # No amount constraints - trust keyword matching (large gifts/donations exist)
            'exclude_patterns': ['merchant', 'store', 'shop', 'restaurant', 'hotel']  # Exclude merchant keywords
        })
        
        # Personal: P2P transfers (friend/family)
        # Trust keyword matching - P2P transfers can be large (family support, remittances)
        personal_p2p = [
            'p2p', 'friend', 'family', 'relative', 'personal transfer',
            'personal payment', 'sent to friend', 'money sent to friend'
        ]
        rules.append({
            'patterns': personal_p2p,
            'category': 'Personal',
            'confidence': 0.92,
            'description': 'P2P transfer',
            'rule_name': 'personal_p2p',
            # No amount constraints - trust keyword matching (large family transfers exist)
            'exclude_patterns': ['merchant', 'store', 'shop', 'restaurant', 'hotel', 'parlour', 'salon', 'spa']  # Exclude merchant/personal care keywords
        })
        
        # Personal: money transfer/P2P keywords (more specific)
        # Trust keyword matching - remittances and family transfers can be large
        personal_transfer_patterns = [
            'money sent', 'sent money', 'transfer to', 'p2p transfer',
            'peer to peer', 'money transfer', 'remittance', 'send money'
        ]
        rules.append({
            'patterns': personal_transfer_patterns,
            'category': 'Personal',
            'confidence': 0.94,
            'description': 'Money transfer/P2P',
            'rule_name': 'personal_transfer',
            # No amount constraints - trust keyword matching (remittances can be very large)
            'exclude_patterns': ['merchant', 'store', 'shop', 'restaurant', 'hotel', 'parlour', 'salon', 'spa', 'emi', 'loan', 'insurance']  # Exclude merchant/financial keywords
        })
        
        # Personal: standalone "personal" word (low confidence, requires strong exclusions)
        personal_standalone_patterns = ['personal']
        rules.append({
            'patterns': personal_standalone_patterns,
            'category': 'Personal',
            'confidence': 0.80,  # Lower confidence for standalone "personal" (reduced from 0.85)
            'description': 'Personal (standalone word)',
            'rule_name': 'personal_standalone',
            'requires_amount': True,
            'max_amount': 1500,  # Reduced from 2000
            'exclude_patterns': ['parlour', 'salon', 'spa', 'care', 'merchant', 'store', 'shop', 'restaurant', 'hotel', 'gym', 'fitness', 'emi', 'loan', 'insurance', 'investment', 'shopping', 'electronics']  # Strong exclusions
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
        
        # Use optimized matcher if available
        if self.use_optimized_matcher and self.fast_matcher:
            # Check cache first
            if self.pattern_cache:
                cached = self.pattern_cache.get_pattern_match(transaction_string)
                if cached is not None:
                    # Verify amount constraints still match
                    if amount is None or (cached and (
                        not cached.get('requires_amount', False) or
                        (cached.get('min_amount') is None or amount >= cached.get('min_amount', 0)) and
                        (cached.get('max_amount') is None or amount <= cached.get('max_amount', float('inf')))
                    )):
                        return cached
            
            # Match using fast matcher
            result = self.fast_matcher.match(transaction_string, amount)
            
            # Cache result
            if self.pattern_cache:
                self.pattern_cache.set_pattern_match(transaction_string, result)
            
            return result
        
        # Standard path: linear search with regex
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
                        kw in text_lower for kw in ['credited', 'credit', 'refund', 'salary', 'cr']
                    )
                    if not has_credit_keyword:
                        continue  # Skip if no credit keywords for positive amount
            
            # Skip if amount is required but not available
            if requires_amount and amount is None:
                continue
            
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
                
                if pattern_matches:
                    # Check exclusion patterns (e.g., don't match Housing if Travel keywords present)
                    if exclude_patterns:
                        has_exclusion = any(excl.lower() in text_lower for excl in exclude_patterns)
                        if has_exclusion:
                            continue  # Skip this rule due to exclusion pattern
                    
                    matched_pattern = pattern  # Capture the matched pattern
                    
                    # Build reason with amount info if applicable
                    reasons = [
                        f"High-confidence rule: {rule['description']}",
                        f"Matched pattern: {matched_pattern}",
                        f"Rule: {rule['rule_name']}"
                    ]
                    if amount is not None and requires_amount:
                        reasons.append(f"Amount: Rs {amount:.2f} (rule constraint satisfied)")
                    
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

