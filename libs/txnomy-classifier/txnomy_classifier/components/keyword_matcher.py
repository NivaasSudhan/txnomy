"""
Optimized keyword matching using Aho-Corasick algorithm.
Provides fast multi-pattern string matching for keyword classification.
"""
from typing import Dict, List, Set, Tuple, Optional
import re
from collections import defaultdict

try:
    import pyahocorasick
    AHO_CORASICK_AVAILABLE = True
except ImportError:
    AHO_CORASICK_AVAILABLE = False
    pyahocorasick = None


class OptimizedKeywordMatcher:
    """
    Optimized keyword matcher using Aho-Corasick algorithm for fast multi-pattern matching.
    
    Falls back to optimized linear search if pyahocorasick is not available.
    """
    
    def __init__(self, category_keywords: Dict[str, List[str]]):
        """
        Initialize keyword matcher.
        
        Args:
            category_keywords: Dict mapping category -> list of keywords
        """
        self.category_keywords = category_keywords
        self.use_aho_corasick = AHO_CORASICK_AVAILABLE
        
        if self.use_aho_corasick:
            self._build_automaton()
        else:
            self._build_compiled_patterns()
    
    def _build_automaton(self):
        """Build Aho-Corasick automaton for all keywords."""
        self.automaton = pyahocorasick.Automaton()
        self.keyword_to_category = {}  # Map keyword -> list of categories
        
        for category, keywords_data in self.category_keywords.items():
            keywords = keywords_data.get('keywords', [])
            for keyword in keywords:
                keyword_lower = keyword.lower()
                if keyword_lower not in self.keyword_to_category:
                    self.keyword_to_category[keyword_lower] = []
                    self.automaton.add_word(keyword_lower, keyword_lower)
                self.keyword_to_category[keyword_lower].append(category)
        
        self.automaton.make_automaton()
    
    def _build_compiled_patterns(self):
        """Build compiled regex patterns for fallback matching."""
        self.compiled_patterns = {}
        self.keyword_to_category = {}
        
        for category, keywords_data in self.category_keywords.items():
            keywords = keywords_data.get('keywords', [])
            for keyword in keywords:
                keyword_lower = keyword.lower()
                if keyword_lower not in self.keyword_to_category:
                    self.keyword_to_category[keyword_lower] = []
                    # Compile regex with word boundaries for exact matching
                    pattern = r'\b' + re.escape(keyword_lower) + r'\b'
                    self.compiled_patterns[keyword_lower] = re.compile(pattern, re.IGNORECASE)
                self.keyword_to_category[keyword_lower].append(category)
    
    def find_matches(self, text: str) -> Dict[str, List[str]]:
        """
        Find all keyword matches in text.
        
        Args:
            text: Text to search in
        
        Returns:
            Dict mapping category -> list of matched keywords
        """
        text_lower = text.lower()
        matches = defaultdict(list)
        
        if self.use_aho_corasick:
            # Use Aho-Corasick for fast matching
            for end_index, keyword in self.automaton.iter(text_lower):
                categories = self.keyword_to_category.get(keyword, [])
                for category in categories:
                    if keyword not in matches[category]:
                        matches[category].append(keyword)
        else:
            # Fallback to compiled regex patterns
            for keyword, pattern in self.compiled_patterns.items():
                if pattern.search(text_lower):
                    categories = self.keyword_to_category.get(keyword, [])
                    for category in categories:
                        if keyword not in matches[category]:
                            matches[category].append(keyword)
        
        return dict(matches)
    
    def find_transaction_example_matches(self, text: str) -> Dict[str, List[str]]:
        """
        Find matches for transaction examples (substring matching, not word boundaries).
        
        Args:
            text: Text to search in
        
        Returns:
            Dict mapping category -> list of matched transaction examples
        """
        text_lower = text.lower()
        matches = defaultdict(list)
        
        for category, keywords_data in self.category_keywords.items():
            transaction_examples = keywords_data.get('transaction_examples', [])
            for example in transaction_examples:
                example_lower = example.lower()
                if example_lower in text_lower:
                    matches[category].append(example)
        
        return dict(matches)


class FastPatternMatcher:
    """
    Optimized pattern matcher with pre-compiled regex patterns.
    Enhanced with caching and early exit optimizations.
    """
    
    def __init__(self, rules: List[Dict[str, any]], use_cache: bool = True):
        """
        Initialize pattern matcher.
        
        Args:
            rules: List of pattern rules
            use_cache: Enable result caching
        """
        self.rules = rules
        self.use_cache = use_cache
        self._compile_patterns()
        
        # Initialize cache if requested
        if self.use_cache:
            try:
                from .advanced_matchers import MatchCache
                self.cache = MatchCache(max_size=500)
            except ImportError:
                self.use_cache = False
                self.cache = None
        else:
            self.cache = None
    
    def _compile_patterns(self):
        """Pre-compile all regex patterns for fast matching."""
        for rule in self.rules:
            patterns = rule.get('patterns', [])
            compiled_patterns = []
            
            for pattern in patterns:
                pattern_lower = pattern.lower()
                if ' ' in pattern:
                    # Multi-word pattern: compile as substring search
                    compiled_patterns.append({
                        'pattern': pattern_lower,
                        'type': 'substring',
                        'compiled': None  # Use 'in' operator for substring
                    })
                else:
                    # Single word: compile with word boundaries
                    regex_pattern = r'\b' + re.escape(pattern_lower) + r'\b'
                    compiled_patterns.append({
                        'pattern': pattern_lower,
                        'type': 'word_boundary',
                        'compiled': re.compile(regex_pattern, re.IGNORECASE)
                    })
            
            rule['_compiled_patterns'] = compiled_patterns
    
    def match(self, text: str, amount: Optional[float] = None) -> Optional[Dict[str, any]]:
        """
        Match text against patterns with early exit and caching.
        
        Args:
            text: Text to match
            amount: Optional transaction amount
        
        Returns:
            First matching rule result or None
        """
        # Check cache first
        if self.use_cache and self.cache:
            cache_key = f"{text.lower()}:{amount}" if amount else text.lower()
            cached = self.cache.get_pattern_match(cache_key)
            if cached is not None:
                return cached
        
        text_lower = text.lower()
        result = None
        
        for rule in self.rules:
            # Check amount constraints first (fastest check)
            requires_amount = rule.get('requires_amount', False)
            if requires_amount and amount is None:
                continue
            
            min_amount = rule.get('min_amount', None)
            max_amount = rule.get('max_amount', None)
            if amount is not None:
                if min_amount is not None and amount < min_amount:
                    continue
                if max_amount is not None and amount > max_amount:
                    continue
            
            # Check exclusion patterns early (before pattern matching)
            exclude_patterns = rule.get('exclude_patterns', [])
            if exclude_patterns:
                has_exclusion = any(excl.lower() in text_lower for excl in exclude_patterns)
                if has_exclusion:
                    continue
            
            # Check patterns using pre-compiled regex
            compiled_patterns = rule.get('_compiled_patterns', [])
            for pattern_info in compiled_patterns:
                if pattern_info['type'] == 'substring':
                    if pattern_info['pattern'] in text_lower:
                        result = self._build_result(rule, pattern_info['pattern'], amount)
                        # Cache result
                        if self.use_cache and self.cache:
                            cache_key = f"{text_lower}:{amount}" if amount else text_lower
                            self.cache.set_pattern_match(cache_key, result)
                        return result
                else:
                    if pattern_info['compiled'].search(text_lower):
                        result = self._build_result(rule, pattern_info['pattern'], amount)
                        # Cache result
                        if self.use_cache and self.cache:
                            cache_key = f"{text_lower}:{amount}" if amount else text_lower
                            self.cache.set_pattern_match(cache_key, result)
                        return result
        
        # Cache None result (no match)
        if self.use_cache and self.cache:
            cache_key = f"{text_lower}:{amount}" if amount else text_lower
            self.cache.set_pattern_match(cache_key, None)
        
        return None
    
    def _build_result(self, rule: Dict, matched_pattern: str, amount: Optional[float]) -> Dict[str, any]:
        """Build result dictionary from matched rule."""
        reasons = [
            f"High-confidence rule: {rule['description']}",
            f"Matched pattern: {matched_pattern}",
            f"Rule: {rule['rule_name']}"
        ]
        if amount is not None and rule.get('requires_amount', False):
            reasons.append(f"Amount: Rs {amount:.2f} (rule constraint satisfied)")
        
        return {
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

