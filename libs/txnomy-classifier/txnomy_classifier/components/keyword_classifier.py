"""
Keyword-based classifier using taxonomy.json keywords.
Direct keyword-to-category matching for cold-start classification.
"""
import json
import os
import sys
import re
from typing import Dict, List, Any, Tuple
from collections import defaultdict

# Add ml-common to path (package root → project root → libs/ml-common)
_package_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_project_root = os.path.dirname(os.path.dirname(_package_root))
_ml_common_path = os.path.join(_project_root, 'libs', 'ml-common')
if _ml_common_path not in sys.path:
    sys.path.insert(0, _ml_common_path)


class KeywordClassifier:
    """
    Keyword-based classifier that matches transaction text to categories
    using keywords from taxonomy.json.
    
    This is the primary signal for cold-start classification when V_MER and V_DESC
    are empty (merchants learned through crowdsourced labeling).
    """
    
    def __init__(self, taxonomy_path: str = None, use_optimized_matcher: bool = True):
        """
        Initialize keyword classifier.
        
        Args:
            taxonomy_path: Path to taxonomy.json file (auto-detected if None)
            use_optimized_matcher: Use optimized Aho-Corasick matcher if available
        """
        self.taxonomy_path = taxonomy_path or self._find_taxonomy_path()
        self.taxonomy = self._load_taxonomy()
        self.category_keywords = self._build_keyword_map()
        
        # Initialize optimized matcher if requested
        self.use_optimized_matcher = use_optimized_matcher
        if self.use_optimized_matcher:
            try:
                # Try enhanced matcher first (with bloom filter, trie, cache)
                from .advanced_matchers import EnhancedKeywordMatcher
                self.matcher = EnhancedKeywordMatcher(
                    self.category_keywords,
                    use_bloom_filter=True,
                    use_trie=True,
                    use_cache=True
                )
                self.use_enhanced_matcher = True
            except ImportError:
                try:
                    # Fallback to basic optimized matcher
                    from .keyword_matcher import OptimizedKeywordMatcher
                    self.matcher = OptimizedKeywordMatcher(self.category_keywords)
                    self.use_enhanced_matcher = False
                except ImportError:
                    # Fallback to standard matching
                    self.use_optimized_matcher = False
                    self.matcher = None
                    self.use_enhanced_matcher = False
        else:
            self.matcher = None
            self.use_enhanced_matcher = False
    
    def _find_taxonomy_path(self) -> str:
        """Find taxonomy.json file path."""
        possible_paths = [
            # Relative to current file
            os.path.join(os.path.dirname(__file__), '../../../libs/ml-common/ml_common/taxonomy.json'),
            # From workspace root
            os.path.join(os.path.dirname(__file__), '../../../../libs/ml-common/ml_common/taxonomy.json'),
            # Absolute path
            '/Users/nivaassudhan/.cursor/worktrees/txnomy/jMSSP/libs/ml-common/ml_common/taxonomy.json',
            # Docker path
            '/app/libs/ml-common/ml_common/taxonomy.json',
        ]
        
        for path in possible_paths:
            abs_path = os.path.abspath(path)
            if os.path.exists(abs_path):
                return abs_path
        
        raise FileNotFoundError(f"Could not find taxonomy.json. Tried: {possible_paths}")
    
    def _load_taxonomy(self) -> Dict[str, Any]:
        """Load taxonomy from JSON file."""
        with open(self.taxonomy_path, 'r') as f:
            return json.load(f)
    
    def _build_keyword_map(self) -> Dict[str, Dict[str, Any]]:
        """
        Build keyword map for each category.
        
        Returns:
            Dict mapping category_name -> {keywords: list, examples: list, ...}
        """
        category_keywords = {}
        
        for category in self.taxonomy.get('categories', []):
            category_name = category['name']
            keywords = [kw.lower() for kw in category.get('keywords', [])]
            examples = [ex.lower() for ex in category.get('examples', [])]
            transaction_examples = [txn.lower() for txn in category.get('transaction_examples', [])]
            
            # Combine keywords and examples (examples are also valid keywords)
            all_keywords = list(set(keywords + examples))
            
            category_keywords[category_name] = {
                'keywords': all_keywords,
                'description': category.get('description', ''),
                'examples': category.get('examples', []),
                'transaction_examples': transaction_examples,  # Store transaction examples for matching
            }
        
        return category_keywords
    
    def classify(self, transaction_string: str, amount: float = None) -> Dict[str, Any]:
        """
        Classify transaction using keyword matching.
        
        Args:
            transaction_string: Transaction description text
            amount: Transaction amount (optional, for amount-based matching)
        
        Returns:
            Dict with:
                - category: Predicted category
                - confidence: Confidence score (0-1)
                - scores: Dict of category -> score
                - matched_keywords: List of matched keywords per category
        """
        if not transaction_string:
            return {
                'category': 'Other',
                'confidence': 0.0,
                'scores': {},
                'matched_keywords': {}
            }
        
        # Normalize text
        text_lower = transaction_string.lower()
        
        # Use optimized matcher if available
        if self.use_optimized_matcher and self.matcher:
            # Fast path: use enhanced matcher (Aho-Corasick + Bloom Filter + Trie + Cache)
            keyword_matches = self.matcher.find_matches(transaction_string)
            transaction_example_matches = self.matcher.find_transaction_example_matches(transaction_string)
            
            # Combine matches
            all_matches = defaultdict(list)
            for category, keywords in keyword_matches.items():
                all_matches[category].extend(keywords)
            for category, examples in transaction_example_matches.items():
                all_matches[category].extend(examples)
            
            # Use optimized matching results
            text_words = set(re.findall(r'\b\w+\b', text_lower))  # Still needed for other logic
            all_words = re.findall(r'\b[a-z]+\b', text_lower)  # Still needed for partial matching
        else:
            # Standard path: linear search
            text_words = set(re.findall(r'\b\w+\b', text_lower))
            all_words = re.findall(r'\b[a-z]+\b', text_lower)
            all_matches = {}
        
        # Extract amount from transaction string if not provided
        if amount is None:
            amount_patterns = re.findall(r'rs\.?\s*([\d,]+\.?\d*)', text_lower, re.IGNORECASE)
            if amount_patterns:
                try:
                    amount = float(amount_patterns[0].replace(',', ''))
                except (ValueError, AttributeError):
                    amount = None
        
        # Extract merchant names from descriptions (capitalized words/phrases)
        # Pattern: Look for capitalized words/phrases that appear before UPI IDs or amounts
        merchant_name_patterns = re.findall(r'\b([A-Z][A-Z\'\s]+(?:STORE|CENTER|SERVICES|LIBRARY|COACHING|CLASSES|ACADEMY|INSTITUTE|SCHOOL|COLLEGE))\b', transaction_string)
        merchant_names = []
        for m in merchant_name_patterns:
            merchant_names.append(m.lower().strip())
        
        # Also extract standalone capitalized merchant names (2+ words, not UPI IDs)
        standalone_merchants = re.findall(r'\b([A-Z][A-Za-z\']+(?:\s+[A-Z][A-Za-z\']+)+)\b', transaction_string)
        for m in standalone_merchants:
            # Exclude common transaction words and UPI patterns
            if not re.search(r'@|upi|ref|rs|inr|₹|debited|credited|sent|paid', m.lower()):
                merchant_names.append(m.lower().strip())
        
        # Extract all words (including from UPI IDs, amounts, merchant names, etc.)
        # This helps catch partial matches in UPI IDs and merchant names
        all_words = re.findall(r'\b[a-z]+\b', text_lower)
        # Add merchant name words to all_words for better matching
        for merchant in merchant_names:
            merchant_words = re.findall(r'\b[a-z]+\b', merchant)
            all_words.extend(merchant_words)
        
        # Extract UPI provider patterns for category hints (reduced weights - UPI providers are ambiguous)
        # UPI providers like @ybl, @gpay, @phonepe are used for many categories, so use low weights
        upi_patterns = {
            # Utilities (strong signals - only these are reliable)
            '@jio': ('Utilities', 4.0),  # Strong signal (Jio is primarily for mobile recharge)
            '@airtelpaymentsbank': ('Utilities', 4.0),  # Strong signal (Airtel is primarily for mobile recharge)
            '@airtel': ('Utilities', 3.0),  # Moderate signal
            # Shopping (weak signals - UPI providers are used for many categories, not just shopping)
            # Reduced weights significantly since these are ambiguous
            '@phonepe': ('Shopping', 0.5),  # Very weak signal (mixed usage)
            '@gpay': ('Shopping', 0.5),  # Very weak signal (mixed usage)
            '@paytm': ('Shopping', 0.5),  # Very weak signal (mixed usage)
            '@okicici': ('Shopping', 0.3),  # Very weak signal (mixed usage)
            '@okhdfcbank': ('Shopping', 0.3),  # Very weak signal (mixed usage)
            '@oksbi': ('Shopping', 0.3),  # Very weak signal (mixed usage)
            '@okaxis': ('Shopping', 0.3),  # Very weak signal (mixed usage)
            '@ybl': ('Shopping', 0.3),  # Very weak signal (mixed usage)
            '@axl': ('Shopping', 0.3),  # Very weak signal (mixed usage)
            '@ibl': ('Shopping', 0.3),  # Very weak signal (mixed usage)
        }
        
        # Pre-score categories based on UPI patterns (but don't let them dominate)
        upi_category_scores = {}
        for pattern, (category, weight) in upi_patterns.items():
            if pattern in text_lower:
                upi_category_scores[category] = upi_category_scores.get(category, 0.0) + weight
        
        # Score each category
        category_scores = {}
        matched_keywords = {}
        
        for category_name, category_data in self.category_keywords.items():
            score = 0.0
            matched = []
            
            # Start with UPI pattern score if available
            if category_name in upi_category_scores:
                score += upi_category_scores[category_name]
                matched.append(f"upi_pattern_{category_name.lower()}")
            
            keywords = category_data['keywords']
            description = category_data.get('description', '').lower()
            
            # Extract meaningful words from description for matching
            desc_words = set(re.findall(r'\b[a-z]+\b', description))
            
            # Match merchant names for Education category
            if category_name == 'Education':
                education_merchant_keywords = {'library', 'coaching', 'academy', 'institute', 'tuition', 'classes', 'learning', 'study', 'training'}
                for merchant in merchant_names:
                    merchant_lower = merchant.lower()
                    if any(edu_kw in merchant_lower for edu_kw in education_merchant_keywords):
                        score += 5.0  # Very strong signal for Education merchant names
                        matched.append(f"merchant_education_{merchant}")
            
            # Match Housing keywords (rent, kiraya, lease) with very high weight
            if category_name == 'Housing':
                housing_keywords_strong = {'rent', 'kiraya', 'lease', 'house rent', 'flat rent', 'room rent', 'pg rent', 'hostel rent', 'society maintenance', 'maintenance charge', 'landlord', 'rental', 'rental payment'}
                for keyword in keywords:
                    keyword_lower = keyword.lower()
                    if keyword_lower in housing_keywords_strong:
                        # Very strong signal for Housing keywords
                        if keyword_lower in text_words:
                            score += 8.0  # Very high weight for exact word match
                            matched.append(f"housing_strong_{keyword}")
                        elif keyword_lower in text_lower:
                            score += 6.0  # High weight for substring match
                            matched.append(f"housing_strong_{keyword}")
                
                # Also check merchant names for housing-related terms
                housing_merchant_keywords = {'store', 'shop', 'merchant'}  # Common in UPI IDs but should not override rent/lease
                # Don't boost Housing for generic "store" merchant names - only if rent/lease keywords are present
                if any(kw in text_lower for kw in ['rent', 'kiraya', 'lease']):
                    # If rent/lease keywords are present, boost Housing even if merchant name is generic
                    score += 4.0  # Moderate boost when rent/lease keywords present
                    matched.append("housing_rent_keyword_present")
            
            # Use optimized matches if available
            if self.use_optimized_matcher and self.matcher and category_name in all_matches:
                # Fast path: use pre-computed matches
                optimized_matches = all_matches[category_name]  # This is a list, not a dict
                for keyword in optimized_matches:
                    keyword_lower = keyword.lower()
                    # Check match type for scoring
                    if keyword_lower in text_words:
                        score += 3.0  # Exact word match
                        matched.append(keyword)
                    elif keyword_lower in text_lower:
                        score += 1.5  # Substring match
                        matched.append(keyword)
            else:
                # Standard path: linear search
                for keyword in keywords:
                    keyword_lower = keyword.lower()
                    keyword_words = keyword_lower.split()
                    # Check for exact word match (case-insensitive)
                    if keyword_lower in text_words:
                        score += 3.0  # Increased weight
                        matched.append(keyword)
                    # Check if keyword appears as substring in any word
                    elif any(keyword_lower in word for word in all_words):
                        score += 2.0  # Partial match in word
                        matched.append(keyword)
                    # Check for substring match in full text
                    elif keyword_lower in text_lower:
                        score += 1.5  # Substring match
                        matched.append(keyword)
            
            # Multi-word phrase matching (bonus) - case-insensitive
            keyword_phrases = [kw for kw in keywords if ' ' in kw]
            for phrase in keyword_phrases:
                phrase_lower = phrase.lower()
                if phrase_lower in text_lower:
                    score += 4.0  # Higher weight for phrases
                    matched.append(phrase)
            
            # Match description words (secondary signal)
            for desc_word in desc_words:
                if desc_word in text_words and desc_word not in matched:
                    score += 1.0  # Description word match
                    matched.append(desc_word)
            
            # Match transaction examples from taxonomy (strong signal)
            examples = category_data.get('examples', [])
            for example in examples:
                example_lower = example.lower()
                # Check if example keywords appear in transaction
                example_words = set(re.findall(r'\b[a-z]+\b', example_lower))
                matched_example_words = example_words.intersection(text_words)
                if matched_example_words:
                    score += 3.0  # Very strong signal for example matches (boosted)
                    matched.extend([f"example_{word}" for word in matched_example_words])
            
            # Match transaction_examples from taxonomy (very strong signal for UPI-only transactions)
            # Require multiple matching signals (UPI pattern + amount + transaction pattern) to avoid false positives
            transaction_examples = category_data.get('transaction_examples', [])
            for txn_example in transaction_examples:
                txn_example_lower = txn_example.lower()
                match_signals = []  # Track matching signals
                
                # Extract UPI patterns from transaction examples
                upi_patterns_in_example = set(re.findall(r'@\w+', txn_example_lower))
                upi_patterns_in_text = set(re.findall(r'@\w+', text_lower))
                
                # If same UPI provider pattern, boost score (but require other signals too)
                # UPI pattern alone is not sufficient - require amount or keyword match
                if upi_patterns_in_example and upi_patterns_in_text:
                    common_upi_patterns = upi_patterns_in_example.intersection(upi_patterns_in_text)
                    if common_upi_patterns:
                        match_signals.append('upi')
                        # UPI pattern match is weak signal - only boost if category-specific (Financial/Health need stronger signals)
                        if category_name in ['Financial', 'Health', 'Travel']:
                            score += 1.5  # Weak signal for Financial/Health/Travel (require strong amount/keyword match)
                        else:
                            score += 2.0  # Moderate signal for other categories
                        matched.extend([f"txn_example_upi_{pattern}" for pattern in common_upi_patterns])
                
                # Extract amount patterns and check if similar range
                amount_patterns_in_example = re.findall(r'rs\.?\s*([\d,]+\.?\d*)', txn_example_lower, re.IGNORECASE)
                amount_patterns_in_text = re.findall(r'rs\.?\s*([\d,]+\.?\d*)', text_lower, re.IGNORECASE)
                
                if amount_patterns_in_example and amount_patterns_in_text:
                    try:
                        # Extract amounts
                        example_amounts = [float(amt.replace(',', '')) for amt in amount_patterns_in_example]
                        text_amounts = [float(amt.replace(',', '')) for amt in amount_patterns_in_text]
                        
                        # Pre-filter: Personal should NOT match large amounts (>=2000)
                        # Large amounts are Financial/Housing, not Personal
                        if category_name == 'Personal':
                            if any(txt_amt >= 2000 for txt_amt in text_amounts):
                                # Skip Personal transaction example matching for large amounts
                                # Personal is for small gifts/P2P, not large transfers
                                continue
                        
                        # Check if amounts are in similar range (tighter ranges for better category distinction)
                        # Use category-specific ranges to avoid confusion
                        if category_name == 'Food':
                            # Food amounts: 30-800 (meals), 800-2000 (groceries)
                            amount_range_multiplier = 1.5  # Tighter range for Food
                        elif category_name == 'Transport':
                            # Transport amounts: 20-500 (rides), 500-2000 (fuel)
                            amount_range_multiplier = 1.5  # Tighter range for Transport
                        elif category_name == 'Financial':
                            # Financial amounts: 1000-10000 (EMI, insurance, loans)
                            # Use wider range but prioritize exact matches
                            amount_range_multiplier = 2.5  # Wider range for Financial (EMI amounts can vary)
                        elif category_name == 'Health':
                            # Health amounts: 200-1000 (pharmacy), 1000-5000 (hospital)
                            amount_range_multiplier = 2.0  # Moderate range for Health
                        elif category_name == 'Personal Care':
                            # Personal Care amounts: 100-500 (salon), 500-2000 (spa)
                            amount_range_multiplier = 2.0  # Moderate range for Personal Care
                        elif category_name == 'Personal':
                            # Personal amounts: 50-500 (gifts), 500-1000 (larger gifts)
                            # Already filtered out amounts >= 2000 above
                            amount_range_multiplier = 1.5  # Tighter range for Personal
                        elif category_name == 'Travel':
                            # Travel amounts: 500-2000 (hotels), 2000-10000 (flights)
                            amount_range_multiplier = 2.0  # Wider range for Travel
                        else:
                            amount_range_multiplier = 2.0  # Wider range for other categories
                        
                        for ex_amt in example_amounts:
                            for txt_amt in text_amounts:
                                min_amt = ex_amt / amount_range_multiplier
                                max_amt = ex_amt * amount_range_multiplier
                                if min_amt <= txt_amt <= max_amt:
                                    match_signals.append('amount')
                                    # Boost score for Financial/Health/Travel/Personal Care (amount is strong signal)
                                    if category_name in ['Financial', 'Health', 'Travel', 'Personal Care']:
                                        # For Financial, exact or very close amount match is very strong signal
                                        amount_diff_pct = abs(ex_amt - txt_amt) / ex_amt if ex_amt > 0 else 1.0
                                        if category_name == 'Financial':
                                            if amount_diff_pct < 0.05:  # Within 5% - exact match
                                                score += 6.0  # Very strong signal for exact Financial amount match
                                            elif amount_diff_pct < 0.15:  # Within 15% - close match
                                                score += 4.0  # Strong signal for close Financial amount match
                                            else:
                                                score += 3.0  # Moderate signal for Financial amount match
                                        else:
                                            score += 3.0  # Strong signal for Health/Travel/Personal Care amount match
                                    else:
                                        score += 2.0  # Moderate signal for other categories
                                    matched.append(f"txn_example_amount_{ex_amt:.2f}")
                                    break
                    except (ValueError, AttributeError):
                        pass
                
                # Match transaction pattern keywords (require category-specific keywords)
                # Extract transaction pattern words (excluding UPI patterns and amounts)
                txn_example_pattern_words = set(re.findall(r'\b[a-z]{3,}\b', txn_example_lower))
                # Remove common words that don't help distinguish categories
                common_words = {'upi', 'dr', 'to', 'rs', 'ref', 'txn', 'payment', 'paid', 'sent', 'money', 'debited', 'credited'}
                txn_example_pattern_words = txn_example_pattern_words - common_words
                text_pattern_words = set(re.findall(r'\b[a-z]{3,}\b', text_lower)) - common_words
                
                # Match category-specific keywords from transaction example
                matched_pattern_words = txn_example_pattern_words.intersection(text_pattern_words)
                if matched_pattern_words:
                    match_signals.append('pattern')
                    # Check if category-specific keywords match
                    if category_name == 'Food':
                        food_keywords = {'grocery', 'groceries', 'food', 'meal', 'restaurant', 'kirana'}
                        if matched_pattern_words.intersection(food_keywords):
                            score += 3.0  # Strong signal for Food-specific keywords
                            matched.extend([f"txn_example_food_{word}" for word in matched_pattern_words.intersection(food_keywords)])
                        else:
                            score += 1.0  # Weak signal for non-specific pattern match
                    elif category_name == 'Transport':
                        transport_keywords = {'ride', 'fuel', 'petrol', 'diesel', 'uber', 'ola', 'taxi', 'metro', 'bus'}
                        if matched_pattern_words.intersection(transport_keywords):
                            score += 3.0  # Strong signal for Transport-specific keywords
                            matched.extend([f"txn_example_transport_{word}" for word in matched_pattern_words.intersection(transport_keywords)])
                        else:
                            score += 1.0  # Weak signal for non-specific pattern match
                    elif category_name == 'Financial':
                        financial_keywords = {'emi', 'loan', 'insurance', 'premium', 'lic', 'investment', 'sip', 'installment'}
                        if matched_pattern_words.intersection(financial_keywords):
                            score += 3.0  # Strong signal for Financial-specific keywords
                            matched.extend([f"txn_example_financial_{word}" for word in matched_pattern_words.intersection(financial_keywords)])
                        else:
                            score += 1.0  # Weak signal for non-specific pattern match
                    elif category_name == 'Health':
                        health_keywords = {'pharmacy', 'medical', 'medicine', 'hospital', 'doctor', 'fitness', 'gym', 'clinic', 'lab', 'test'}
                        if matched_pattern_words.intersection(health_keywords):
                            score += 3.0  # Strong signal for Health-specific keywords
                            matched.extend([f"txn_example_health_{word}" for word in matched_pattern_words.intersection(health_keywords)])
                        else:
                            score += 1.0  # Weak signal for non-specific pattern match
                    elif category_name == 'Personal Care':
                        personal_care_keywords = {'salon', 'spa', 'beauty', 'grooming', 'haircut', 'parlour', 'nykaa', 'purplle', 'cosmetics'}
                        if matched_pattern_words.intersection(personal_care_keywords):
                            score += 3.0  # Strong signal for Personal Care-specific keywords
                            matched.extend([f"txn_example_personal_care_{word}" for word in matched_pattern_words.intersection(personal_care_keywords)])
                        else:
                            score += 1.0  # Weak signal for non-specific pattern match
                    elif category_name == 'Personal':
                        personal_keywords = {'gift', 'donation', 'personal', 'transfer', 'p2p', 'friend', 'family', 'charity', 'contribution', 'relative'}
                        if matched_pattern_words.intersection(personal_keywords):
                            score += 3.0  # Strong signal for Personal-specific keywords
                            matched.extend([f"txn_example_personal_{word}" for word in matched_pattern_words.intersection(personal_keywords)])
                        else:
                            score += 1.0  # Weak signal for non-specific pattern match
                    elif category_name == 'Education':
                        education_keywords = {'library', 'coaching', 'academy', 'institute', 'tuition', 'school', 'college', 'university', 'classes', 'learning', 'study', 'training', 'education'}
                        if matched_pattern_words.intersection(education_keywords):
                            score += 3.0  # Strong signal for Education-specific keywords
                            matched.extend([f"txn_example_education_{word}" for word in matched_pattern_words.intersection(education_keywords)])
                        else:
                            score += 1.0  # Weak signal for non-specific pattern match
                    elif category_name == 'Financial':
                        # Crypto/exchange keywords should boost Financial (crypto is a financial instrument)
                        financial_crypto_keywords = {'crypto', 'bitcoin', 'ethereum', 'blockchain', 'nft', 'web3', 'metaverse', 'cryptocurrency', 'exchange', 'wazirx', 'coindcx', 'coinswitch', 'binance', 'coinbase'}
                        if matched_pattern_words.intersection(financial_crypto_keywords):
                            score += 3.0  # Strong signal for Financial crypto keywords
                            matched.extend([f"txn_example_financial_crypto_{word}" for word in matched_pattern_words.intersection(financial_crypto_keywords)])
                        else:
                            score += 1.0  # Weak signal for non-specific pattern match
                    elif category_name == 'Travel':
                        travel_keywords = {'travel', 'hotel', 'flight', 'vacation', 'booking', 'trip', 'oyo', 'makemytrip', 'goibibo', 'irctc', 'airline', 'ticket', 'journey', 'tour', 'accommodation'}
                        if matched_pattern_words.intersection(travel_keywords):
                            score += 3.0  # Strong signal for Travel-specific keywords
                            matched.extend([f"txn_example_travel_{word}" for word in matched_pattern_words.intersection(travel_keywords)])
                        else:
                            score += 1.0  # Weak signal for non-specific pattern match
                    else:
                        score += 2.0  # Moderate signal for other categories
                    matched.extend([f"txn_example_{word}" for word in matched_pattern_words])
                
                # Require at least 2 matching signals (UPI + amount, or UPI + pattern, or amount + pattern)
                # This reduces false positives between categories
                # Exception: Financial amount match alone is acceptable for large amounts (>=2000)
                if len(match_signals) >= 2:
                    # Boost score if multiple signals match (very strong signal)
                    # For Financial/Health/Travel/Personal Care, require stronger multi-signal match
                    if category_name in ['Financial', 'Health', 'Travel', 'Personal Care']:
                        # Special boost for Financial if amount match is present (amount is primary signal for Financial)
                        if 'amount' in match_signals and category_name == 'Financial':
                            score += 7.0  # Very strong boost for Financial amount + other signal match
                        else:
                            score += 4.0  # Strong boost for Financial/Health/Travel/Personal Care multi-signal match
                    else:
                        score += 3.0  # Standard boost for other categories
                    matched.append(f"txn_example_multi_match_{'_'.join(match_signals)}")
                elif len(match_signals) == 1:
                    # Single signal match is weaker - reduce score, especially for Financial/Health/Travel
                    # Exception: Financial amount match alone is acceptable if amount is large (>=2000)
                    if category_name == 'Financial' and 'amount' in match_signals:
                        # Check if amount is large (>=2000) - Financial transactions are typically large
                        # Extract text amounts to check
                        text_amounts_check = [float(amt.replace(',', '')) for amt in amount_patterns_in_text] if amount_patterns_in_text else []
                        if text_amounts_check and any(txt_amt >= 2000 for txt_amt in text_amounts_check):
                            # Large amount match is acceptable for Financial even without other signals
                            score = score * 1.2  # Boost for large Financial amount match (amount is primary signal)
                        else:
                            score = score * 0.8  # Reduce score for smaller Financial amounts
                    elif category_name in ['Financial', 'Health', 'Travel']:
                        score = score * 0.6  # Reduce score significantly for Financial/Health/Travel (require stronger match)
                    else:
                        score = score * 0.8  # Reduce score for single signal match
            
            if score > 0:
                category_scores[category_name] = score
                matched_keywords[category_name] = matched
        
        # Categories that exist in the realistic dataset
        from .category_constants import DATASET_CATEGORIES, FILTERED_CATEGORIES
        
        # Normalize scores and find top category
        if category_scores:
            # Apply amount-based penalties/boosts before filtering
            # Use amount if provided, otherwise extract from transaction text
            if amount is None:
                amount_patterns = re.findall(r'rs\.?\s*([\d,]+\.?\d*)', text_lower, re.IGNORECASE)
                if amount_patterns:
                    try:
                        amount = float(amount_patterns[0].replace(',', ''))
                    except (ValueError, AttributeError):
                        amount = None
            
            if amount is not None:
                # Strong amount-based category priors (critical for UPI-only transactions)
                # Food: Small-medium amounts (30-800 meals, 800-2000 groceries)
                # FURTHER REDUCED: Food amount boost is too aggressive, causing false positives
                # Only boost if Food keywords are already present AND amount is reasonable
                if 'Food' in category_scores:
                    # Food keywords already matched, boost based on amount (reduced further)
                    if 30 <= amount <= 800:
                        category_scores['Food'] = category_scores.get('Food', 0) + 2.0  # Weak signal (reduced from 4.0)
                    elif 800 < amount <= 2000:
                        category_scores['Food'] = category_scores.get('Food', 0) + 1.5  # Very weak signal (reduced from 3.0)
                else:
                    # No Food keywords - only very weak amount-based hint for very small amounts
                    if 30 <= amount <= 150:
                        category_scores['Food'] = category_scores.get('Food', 0) + 1.0  # Very weak signal only for very small amounts (reduced from 2.0)
                
                # Transport: Small-medium amounts (30-300 rides, 500-2000 fuel) - more restrictive
                # Lower amounts (20-30) are often Food, not Transport
                if 30 <= amount <= 300:
                    category_scores['Transport'] = category_scores.get('Transport', 0) + 7.0  # Strong signal (reduced)
                elif 500 < amount <= 2000:
                    category_scores['Transport'] = category_scores.get('Transport', 0) + 4.0  # Moderate signal (reduced)
                elif 300 < amount <= 500:
                    category_scores['Transport'] = category_scores.get('Transport', 0) + 3.0  # Weak signal - ambiguous
                
                # Utilities: Small-medium amounts (50-1000 bills/recharge)
                # Boost Utilities if keywords are present OR amount is in typical utility range
                if 'Utilities' in category_scores:
                    # Utilities keywords already matched, boost based on amount
                    if 50 <= amount <= 1000:
                        category_scores['Utilities'] = category_scores.get('Utilities', 0) + 8.0  # Very strong signal (increased from 7.0)
                    elif 1000 < amount <= 2000:
                        category_scores['Utilities'] = category_scores.get('Utilities', 0) + 5.0  # Strong signal (increased from 4.0)
                else:
                    # No Utilities keywords - only boost for typical utility amounts
                    if 50 <= amount <= 500:
                        category_scores['Utilities'] = category_scores.get('Utilities', 0) + 4.0  # Moderate signal for typical recharge amounts
                    elif 500 < amount <= 1000:
                        category_scores['Utilities'] = category_scores.get('Utilities', 0) + 3.0  # Weak signal for larger utility bills
                
                # Shopping: Medium amounts (200-5000 online/retail)
                if 200 <= amount <= 5000:
                    category_scores['Shopping'] = category_scores.get('Shopping', 0) + 6.0  # Strong signal
                elif 5000 < amount <= 10000:
                    category_scores['Shopping'] = category_scores.get('Shopping', 0) + 4.0  # Moderate signal
                
                # Financial: Large amounts (>=1000 EMI, insurance, investments)
                # REDUCED: Financial amount boost is too aggressive, causing false positives
                # Only boost if Financial keywords are already present OR amount is very large
                if 'Financial' in category_scores:
                    # Financial keywords already matched, boost based on amount
                    if amount >= 5000:
                        category_scores['Financial'] = category_scores.get('Financial', 0) + 8.0  # Strong signal (reduced from 10.0)
                    elif amount >= 2000:
                        category_scores['Financial'] = category_scores.get('Financial', 0) + 6.0  # Moderate signal (reduced from 8.0)
                    elif amount >= 1000:
                        category_scores['Financial'] = category_scores.get('Financial', 0) + 4.0  # Weak signal (reduced from 6.0)
                else:
                    # No Financial keywords - only boost for very large amounts
                    if amount >= 5000:
                        category_scores['Financial'] = category_scores.get('Financial', 0) + 5.0  # Moderate signal for very large amounts
                    elif amount >= 8000:
                        category_scores['Financial'] = category_scores.get('Financial', 0) + 7.0  # Strong signal for very large amounts
                
                # Housing: Very large amounts (>=5000 rent, EMI)
                if amount >= 8000:
                    category_scores['Housing'] = category_scores.get('Housing', 0) + 9.0  # Very strong signal
                elif amount >= 5000:
                    category_scores['Housing'] = category_scores.get('Housing', 0) + 7.0  # Strong signal
                
                # Health: Medium amounts (200-1000 pharmacy, 1000-5000 hospital)
                if 200 <= amount <= 1000:
                    category_scores['Health'] = category_scores.get('Health', 0) + 6.0  # Strong signal
                elif 1000 < amount <= 5000:
                    category_scores['Health'] = category_scores.get('Health', 0) + 5.0  # Moderate signal
                
                # Personal Care: Medium amounts (100-500 salon, 500-2000 spa)
                if 100 <= amount <= 500:
                    category_scores['Personal Care'] = category_scores.get('Personal Care', 0) + 6.0  # Strong signal
                elif 500 < amount <= 2000:
                    category_scores['Personal Care'] = category_scores.get('Personal Care', 0) + 4.0  # Moderate signal
                
                # Personal: Small amounts (50-500 gifts, P2P)
                # Boost Personal if keywords are present AND amount is small
                if 'Personal' in category_scores:
                    # Personal keywords already matched, boost based on amount
                    if 50 <= amount <= 500:
                        category_scores['Personal'] = category_scores.get('Personal', 0) + 7.0  # Strong signal (increased from 6.0)
                    elif 500 < amount <= 1000:
                        category_scores['Personal'] = category_scores.get('Personal', 0) + 4.0  # Moderate signal (increased from 3.0)
                else:
                    # No Personal keywords - only very weak boost for very small amounts
                    if 50 <= amount <= 200:
                        category_scores['Personal'] = category_scores.get('Personal', 0) + 2.0  # Weak signal for very small amounts
                
                # Travel: Medium-large amounts (500-2000 hotels, 2000-10000 flights)
                if 500 <= amount <= 2000:
                    category_scores['Travel'] = category_scores.get('Travel', 0) + 6.0  # Strong signal
                elif 2000 < amount <= 10000:
                    category_scores['Travel'] = category_scores.get('Travel', 0) + 5.0  # Moderate signal
                
                # Entertainment: Medium amounts (100-1000 movies, streaming, events)
                if 100 <= amount <= 1000:
                    category_scores['Entertainment'] = category_scores.get('Entertainment', 0) + 6.0  # Strong signal
                elif 1000 < amount <= 2000:
                    category_scores['Entertainment'] = category_scores.get('Entertainment', 0) + 4.0  # Moderate signal
                
                # Penalize Personal for large amounts (>=2000) - these are Financial/Housing
                if 'Personal' in category_scores and amount >= 2000:
                    category_scores['Personal'] = category_scores['Personal'] * 0.2  # Heavy penalty
                
                # Penalize filtered categories for all amounts (unless very strong match)
                if 'Income' in category_scores:
                    # Income should have "received", "credited", "refund" keywords - penalize if missing
                    income_keywords = {'received', 'credited', 'refund', 'reversal', 'salary', 'dividend'}
                    has_income_keyword = any(kw in text_lower for kw in income_keywords)
                    if not has_income_keyword:
                        category_scores['Income'] = category_scores['Income'] * 0.2  # Heavy penalty
            
            # Filter out categories not in dataset (Income, Education) if score is weak
            filtered_scores = {}
            for cat, score in category_scores.items():
                if cat in FILTERED_CATEGORIES:
                    # Require very strong keyword match for filtered categories (score > 5.0)
                    if score < 5.0:
                        continue  # Skip weak filtered category matches
                filtered_scores[cat] = score
            
            # If all filtered out, use original scores but prefer dataset categories
            if not filtered_scores:
                dataset_scores = {cat: score for cat, score in category_scores.items() if cat in DATASET_CATEGORIES}
                if dataset_scores:
                    filtered_scores = dataset_scores
                else:
                    # If no dataset categories, use non-filtered categories
                    non_filtered = {cat: score for cat, score in category_scores.items() if cat not in FILTERED_CATEGORIES}
                    if non_filtered:
                        filtered_scores = non_filtered
                    else:
                        filtered_scores = category_scores
            
            # Find top category from filtered scores
            top_category = max(filtered_scores.items(), key=lambda x: x[1])
            predicted_category = top_category[0]
            top_score = top_category[1]
            
            # Final safety check: prefer dataset categories over filtered categories
            if predicted_category in FILTERED_CATEGORIES:
                dataset_candidates = {cat: score for cat, score in filtered_scores.items() if cat in DATASET_CATEGORIES}
                if dataset_candidates:
                    # Use best dataset category instead
                    predicted_category = max(dataset_candidates.items(), key=lambda x: x[1])[0]
                    top_score = dataset_candidates[predicted_category]
            
            # Additional check: if amount is available, use it for final category selection
            if amount is not None:
                # For large amounts (>=2000), prefer Financial/Housing over Personal/Travel
                if amount >= 2000:
                    # Large amounts (>=2000) are typically Financial/Housing, not Personal/Travel
                    financial_score = filtered_scores.get('Financial', 0)
                    housing_score = filtered_scores.get('Housing', 0)
                    
                    # If Financial has a reasonable score (>=30% of top score), prefer it
                    if financial_score > 0 and financial_score >= top_score * 0.3:
                        predicted_category = 'Financial'
                        top_score = financial_score
                    # Otherwise, if Housing has a reasonable score, prefer it
                    elif housing_score > 0 and housing_score >= top_score * 0.3:
                        predicted_category = 'Housing'
                        top_score = housing_score
                    # If predicted category is Personal or Travel, and Financial/Housing have scores, prefer them
                    elif predicted_category in ['Personal', 'Travel']:
                        if financial_score > 0:
                            predicted_category = 'Financial'
                            top_score = financial_score
                        elif housing_score > 0:
                            predicted_category = 'Housing'
                            top_score = housing_score
                
                # For small-medium amounts, prefer Food/Transport/Utilities/Shopping based on amount ranges
                elif amount < 2000:
                    # Food: 30-800 (very strong), 800-2000 (strong)
                    if 30 <= amount <= 800:
                        food_score = filtered_scores.get('Food', 0)
                        if food_score > 0 and food_score >= top_score * 0.3:
                            predicted_category = 'Food'
                            top_score = food_score
                    # Transport: 20-500 (very strong), 500-2000 (strong)
                    elif 20 <= amount <= 500:
                        transport_score = filtered_scores.get('Transport', 0)
                        if transport_score > 0 and transport_score >= top_score * 0.3:
                            predicted_category = 'Transport'
                            top_score = transport_score
                    # Utilities: 50-1000 (very strong)
                    elif 50 <= amount <= 1000:
                        utilities_score = filtered_scores.get('Utilities', 0)
                        if utilities_score > 0 and utilities_score >= top_score * 0.3:
                            predicted_category = 'Utilities'
                            top_score = utilities_score
                    # Shopping: 200-5000 (strong)
                    elif 200 <= amount <= 5000:
                        shopping_score = filtered_scores.get('Shopping', 0)
                        if shopping_score > 0 and shopping_score >= top_score * 0.3:
                            predicted_category = 'Shopping'
                            top_score = shopping_score
            else:
                # No amount available - try to extract from text for final check
                amount_patterns = re.findall(r'rs\.?\s*([\d,]+\.?\d*)', text_lower, re.IGNORECASE)
                if amount_patterns:
                    try:
                        amount = float(amount_patterns[0].replace(',', ''))
                        if amount >= 2000:
                            # Large amounts - prefer Financial/Housing
                            financial_score = filtered_scores.get('Financial', 0)
                            housing_score = filtered_scores.get('Housing', 0)
                            if financial_score > 0 and financial_score >= top_score * 0.3:
                                predicted_category = 'Financial'
                                top_score = financial_score
                            elif housing_score > 0 and housing_score >= top_score * 0.3:
                                predicted_category = 'Housing'
                                top_score = housing_score
                    except (ValueError, AttributeError):
                        pass
            
            
            # Calculate confidence based on score strength and match count
            match_count = len(matched_keywords.get(predicted_category, []))
            
            # Base confidence from normalized score
            max_score_filtered = max(filtered_scores.values()) if filtered_scores else 1.0
            normalized_score = top_score / max_score_filtered if max_score_filtered > 0 else 0
            
            # Boost confidence for multiple matches
            if match_count >= 3:
                confidence = min(0.95, normalized_score * 1.2)
            elif match_count >= 2:
                confidence = min(0.90, normalized_score * 1.1)
            else:
                confidence = normalized_score
            
            # Boost confidence for strong matches (score > 3.0)
            if top_score >= 4.0:
                confidence = min(0.95, confidence * 1.1)
            elif top_score >= 3.0:
                confidence = min(0.90, confidence * 1.05)
            
            # Penalize weak matches (score < 2.0)
            if top_score < 2.0:
                confidence = confidence * 0.8
            
            # Normalize scores for return (use all scores, not just filtered)
            max_score_all = max(category_scores.values()) if category_scores else 1.0
            normalized_scores = {
                cat: score / max_score_all if max_score_all > 0 else 0
                for cat, score in category_scores.items()
            }
            
            # Ensure confidence is in valid range
            confidence = max(0.0, min(1.0, confidence))
            
        else:
            # No matches found - return "Other" with very low confidence
            predicted_category = 'Other'
            confidence = 0.05  # Very low but non-zero
            normalized_scores = {}
        
        return {
            'category': predicted_category,
            'confidence': float(min(1.0, max(0.0, confidence))),
            'scores': normalized_scores,
            'matched_keywords': matched_keywords
        }
    
    def get_category_keywords(self, category_name: str) -> List[str]:
        """Get keywords for a specific category."""
        return self.category_keywords.get(category_name, {}).get('keywords', [])
    
    def get_all_categories(self) -> List[str]:
        """Get list of all category names."""
        return list(self.category_keywords.keys())

