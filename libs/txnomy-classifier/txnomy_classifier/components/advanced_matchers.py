"""
Advanced matching algorithms: Bloom Filter, Trie, and Caching.
Provides additional optimizations for keyword and pattern matching.
"""
from typing import Dict, List, Set, Optional, Tuple
import re
import hashlib
from collections import defaultdict
from functools import lru_cache

try:
    from pybloom_live import BloomFilter
    BLOOM_FILTER_AVAILABLE = True
except ImportError:
    BLOOM_FILTER_AVAILABLE = False
    BloomFilter = None


class TrieNode:
    """Trie node for prefix matching."""
    
    def __init__(self):
        self.children: Dict[str, 'TrieNode'] = {}
        self.is_end: bool = False
        self.keywords: List[str] = []  # Keywords ending at this node


class PrefixTrie:
    """
    Trie data structure for fast prefix matching of keywords.
    
    Useful for:
    - Partial keyword matching
    - Autocomplete-like functionality
    - Finding all keywords with a given prefix
    """
    
    def __init__(self):
        self.root = TrieNode()
        self.size = 0
    
    def insert(self, keyword: str):
        """Insert a keyword into the trie."""
        node = self.root
        keyword_lower = keyword.lower()
        
        for char in keyword_lower:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
        
        if not node.is_end:
            node.is_end = True
            self.size += 1
        node.keywords.append(keyword)
    
    def search(self, prefix: str) -> List[str]:
        """
        Find all keywords with the given prefix.
        
        Args:
            prefix: Prefix to search for
        
        Returns:
            List of matching keywords
        """
        node = self.root
        prefix_lower = prefix.lower()
        
        # Navigate to prefix node
        for char in prefix_lower:
            if char not in node.children:
                return []
            node = node.children[char]
        
        # Collect all keywords from this node and descendants
        keywords = []
        self._collect_keywords(node, prefix_lower, keywords)
        return keywords
    
    def _collect_keywords(self, node: TrieNode, prefix: str, keywords: List[str]):
        """Recursively collect all keywords from node."""
        if node.is_end:
            keywords.extend(node.keywords)
        
        for char, child in node.children.items():
            self._collect_keywords(child, prefix + char, keywords)
    
    def has_prefix(self, prefix: str) -> bool:
        """Check if any keyword has the given prefix."""
        node = self.root
        prefix_lower = prefix.lower()
        
        for char in prefix_lower:
            if char not in node.children:
                return False
            node = node.children[char]
        
        return True


class BloomFilterMatcher:
    """
    Bloom filter for fast negative lookups.
    
    Use case: Quickly reject transactions that definitely don't match any keywords,
    avoiding expensive matching operations.
    """
    
    def __init__(self, keywords: List[str], false_positive_rate: float = 0.01):
        """
        Initialize bloom filter.
        
        Args:
            keywords: List of all keywords to add to filter
            false_positive_rate: Desired false positive rate (0.01 = 1%)
        """
        if not BLOOM_FILTER_AVAILABLE:
            self.available = False
            self.filter = None
            return
        
        self.available = True
        self.keywords = set(kw.lower() for kw in keywords)
        
        # Create bloom filter with appropriate capacity
        capacity = len(keywords) * 2  # Allow for growth
        self.filter = BloomFilter(capacity=capacity, error_rate=false_positive_rate)
        
        # Add all keywords to filter
        for keyword in keywords:
            self.filter.add(keyword.lower())
    
    def might_contain(self, text: str) -> bool:
        """
        Check if text might contain any keywords (fast negative lookup).
        
        Args:
            text: Text to check
        
        Returns:
            True if text might contain keywords, False if definitely doesn't
        """
        if not self.available or not self.filter:
            return True  # If unavailable, assume might contain (safe default)
        
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        
        # Check if any word might be in filter
        for word in words:
            if word in self.filter:
                return True
        
        return False
    
    def definitely_not_contains(self, text: str) -> bool:
        """
        Check if text definitely doesn't contain any keywords.
        
        Args:
            text: Text to check
        
        Returns:
            True if text definitely doesn't contain keywords
        """
        return not self.might_contain(text)


class MatchCache:
    """
    LRU cache for transaction matching results.
    
    Caches:
    - Keyword matches
    - Pattern rule matches
    - Classification results (optional)
    """
    
    def __init__(self, max_size: int = 1000):
        """
        Initialize match cache.
        
        Args:
            max_size: Maximum number of cached entries
        """
        self.max_size = max_size
        self._keyword_cache: Dict[str, Dict[str, List[str]]] = {}
        self._pattern_cache: Dict[str, Optional[Dict[str, any]]] = {}
        self._access_order: List[str] = []  # For LRU eviction
    
    def _normalize_key(self, text: str) -> str:
        """Normalize text for cache key."""
        return text.lower().strip()
    
    def get_keyword_matches(self, text: str) -> Optional[Dict[str, List[str]]]:
        """Get cached keyword matches."""
        key = self._normalize_key(text)
        if key in self._keyword_cache:
            # Move to end (most recently used)
            self._access_order.remove(key)
            self._access_order.append(key)
            return self._keyword_cache[key]
        return None
    
    def set_keyword_matches(self, text: str, matches: Dict[str, List[str]]):
        """Cache keyword matches."""
        key = self._normalize_key(text)
        
        # Evict if cache is full
        if len(self._keyword_cache) >= self.max_size and key not in self._keyword_cache:
            lru_key = self._access_order.pop(0)
            del self._keyword_cache[lru_key]
            if lru_key in self._pattern_cache:
                del self._pattern_cache[lru_key]
        
        self._keyword_cache[key] = matches
        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)
    
    def get_pattern_match(self, text: str) -> Optional[Dict[str, any]]:
        """Get cached pattern match."""
        key = self._normalize_key(text)
        if key in self._pattern_cache:
            # Move to end (most recently used)
            if key in self._access_order:
                self._access_order.remove(key)
            self._access_order.append(key)
            return self._pattern_cache[key]
        return None
    
    def set_pattern_match(self, text: str, match: Optional[Dict[str, any]]):
        """Cache pattern match."""
        key = self._normalize_key(text)
        
        # Evict if cache is full
        if len(self._pattern_cache) >= self.max_size and key not in self._pattern_cache:
            lru_key = self._access_order.pop(0)
            if lru_key in self._keyword_cache:
                del self._keyword_cache[lru_key]
            if lru_key in self._pattern_cache:
                del self._pattern_cache[lru_key]
        
        self._pattern_cache[key] = match
        if key not in self._access_order:
            self._access_order.append(key)
    
    def clear(self):
        """Clear all caches."""
        self._keyword_cache.clear()
        self._pattern_cache.clear()
        self._access_order.clear()
    
    def get_stats(self) -> Dict[str, any]:
        """Get cache statistics."""
        return {
            'keyword_cache_size': len(self._keyword_cache),
            'pattern_cache_size': len(self._pattern_cache),
            'max_size': self.max_size,
            'hit_rate': None  # Would need to track hits/misses
        }


class EnhancedKeywordMatcher:
    """
    Enhanced keyword matcher combining:
    - Aho-Corasick for exact matching
    - Trie for prefix matching
    - Bloom filter for fast negative lookups
    - Caching for repeated queries
    """
    
    def __init__(
        self,
        category_keywords: Dict[str, List[str]],
        use_bloom_filter: bool = True,
        use_trie: bool = True,
        use_cache: bool = True,
        cache_size: int = 1000
    ):
        """
        Initialize enhanced matcher.
        
        Args:
            category_keywords: Dict mapping category -> list of keywords
            use_bloom_filter: Use bloom filter for fast negative lookups
            use_trie: Use trie for prefix matching
            use_cache: Use LRU cache for results
            cache_size: Maximum cache size
        """
        self.category_keywords = category_keywords
        self.use_bloom_filter = use_bloom_filter
        self.use_trie = use_trie
        self.use_cache = use_cache
        
        # Initialize base matcher (Aho-Corasick or compiled regex)
        try:
            from .keyword_matcher import OptimizedKeywordMatcher
            self.base_matcher = OptimizedKeywordMatcher(category_keywords)
        except ImportError:
            self.base_matcher = None
        
        # Initialize bloom filter
        if self.use_bloom_filter:
            all_keywords = []
            for keywords_data in category_keywords.values():
                all_keywords.extend(keywords_data.get('keywords', []))
            self.bloom_filter = BloomFilterMatcher(all_keywords)
        else:
            self.bloom_filter = None
        
        # Initialize trie
        if self.use_trie:
            self.trie = PrefixTrie()
            for keywords_data in category_keywords.values():
                for keyword in keywords_data.get('keywords', []):
                    self.trie.insert(keyword)
        else:
            self.trie = None
        
        # Initialize cache
        if self.use_cache:
            self.cache = MatchCache(max_size=cache_size)
        else:
            self.cache = None
    
    def find_matches(self, text: str) -> Dict[str, List[str]]:
        """
        Find all keyword matches with optimizations.
        
        Args:
            text: Text to search in
        
        Returns:
            Dict mapping category -> list of matched keywords
        """
        # Check cache first
        if self.cache:
            cached = self.cache.get_keyword_matches(text)
            if cached is not None:
                return cached
        
        # Fast negative lookup with bloom filter
        if self.bloom_filter and self.bloom_filter.definitely_not_contains(text):
            result = {}
            if self.cache:
                self.cache.set_keyword_matches(text, result)
            return result
        
        # Use base matcher (Aho-Corasick or compiled regex)
        if self.base_matcher:
            result = self.base_matcher.find_matches(text)
        else:
            # Fallback to simple matching
            result = self._simple_match(text)
        
        # Enhance with prefix matching if trie available
        if self.trie:
            prefix_matches = self._find_prefix_matches(text)
            # Merge prefix matches into result
            for category, keywords in prefix_matches.items():
                if category not in result:
                    result[category] = []
                result[category].extend(kw for kw in keywords if kw not in result[category])
        
        # Cache result
        if self.cache:
            self.cache.set_keyword_matches(text, result)
        
        return result
    
    def _simple_match(self, text: str) -> Dict[str, List[str]]:
        """Simple fallback matching."""
        text_lower = text.lower()
        matches = defaultdict(list)
        
        for category, keywords_data in self.category_keywords.items():
            keywords = keywords_data.get('keywords', [])
            for keyword in keywords:
                keyword_lower = keyword.lower()
                if keyword_lower in text_lower:
                    matches[category].append(keyword)
        
        return dict(matches)
    
    def _find_prefix_matches(self, text: str) -> Dict[str, List[str]]:
        """Find matches using prefix trie."""
        if not self.trie:
            return {}
        
        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)
        matches = defaultdict(list)
        
        # For each word, find keywords with matching prefix
        for word in words:
            # Try progressively shorter prefixes
            for i in range(len(word), 0, -1):
                prefix = word[:i]
                if not self.trie.has_prefix(prefix):
                    break
                
                # Find all keywords with this prefix
                prefix_keywords = self.trie.search(prefix)
                for keyword in prefix_keywords:
                    # Find which category this keyword belongs to
                    for category, keywords_data in self.category_keywords.items():
                        if keyword in keywords_data.get('keywords', []):
                            if keyword not in matches[category]:
                                matches[category].append(keyword)
        
        return dict(matches)
    
    def find_transaction_example_matches(self, text: str) -> Dict[str, List[str]]:
        """Find transaction example matches (delegate to base matcher)."""
        if self.base_matcher:
            return self.base_matcher.find_transaction_example_matches(text)
        return {}

