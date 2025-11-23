"""
Unit tests for StaticMerchantMap.
"""
import unittest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from txnomy_classifier.classifiers.keyword.knowledge_base import StaticMerchantMap, get_static_merchant_map
except ImportError:
    StaticMerchantMap = None
    get_static_merchant_map = None


class TestStaticMerchantMap(unittest.TestCase):
    """Test suite for StaticMerchantMap class."""
    
    def setUp(self):
        """Set up test fixtures."""
        if StaticMerchantMap is None:
            self.skipTest("StaticMerchantMap not yet implemented")
        self.map = StaticMerchantMap()
    
    def test_exact_match(self):
        """Test exact match lookup."""
        test_cases = [
            ("SWIGGY", "Food"),
            ("ZOMATO", "Food"),
            ("UBER", "Transport"),
            ("ZERODHA", "Financial"),
            ("NETFLIX", "Entertainment"),
        ]
        
        for merchant, expected_category in test_cases:
            with self.subTest(merchant=merchant, expected=expected_category):
                result = self.map.lookup(merchant)
                self.assertIsNotNone(result, f"Should find {merchant}")
                category, confidence = result
                self.assertEqual(category, expected_category, f"Category mismatch for {merchant}")
                self.assertEqual(confidence, 1.0, f"Confidence should be 1.0 for {merchant}")
    
    def test_case_insensitive(self):
        """Test case-insensitive matching."""
        test_cases = [
            ("swiggy", "Food"),
            ("Swiggy", "Food"),
            ("SWIGGY", "Food"),
            ("SwIgGy", "Food"),
        ]
        
        for merchant, expected_category in test_cases:
            with self.subTest(merchant=merchant):
                result = self.map.lookup(merchant)
                self.assertIsNotNone(result, f"Should find {merchant} (case-insensitive)")
                category, _ = result
                self.assertEqual(category, expected_category)
    
    def test_substring_match(self):
        """Test substring matching."""
        test_cases = [
            ("SWIGGY INSTAMART", "Food"),  # Contains "SWIGGY"
            ("Payment to ZERODHA", "Financial"),  # Contains "ZERODHA"
            ("UBER TRIP", "Transport"),  # Contains "UBER"
            ("NETFLIX.COM", "Entertainment"),  # Contains "NETFLIX"
        ]
        
        for merchant, expected_category in test_cases:
            with self.subTest(merchant=merchant):
                result = self.map.lookup(merchant)
                self.assertIsNotNone(result, f"Should find {merchant} via substring match")
                category, _ = result
                self.assertEqual(category, expected_category)
    
    def test_not_found(self):
        """Test when merchant is not in map."""
        test_cases = [
            "UNKNOWN MERCHANT",
            "LOCAL SHOP",
            "RANDOM TEXT",
            "",
        ]
        
        for merchant in test_cases:
            with self.subTest(merchant=merchant):
                result = self.map.lookup(merchant)
                self.assertIsNone(result, f"Should not find {merchant}")
    
    def test_singleton(self):
        """Test singleton pattern."""
        map1 = get_static_merchant_map()
        map2 = get_static_merchant_map()
        self.assertIs(map1, map2, "Should return same instance")


if __name__ == '__main__':
    unittest.main()


