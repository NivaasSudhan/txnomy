"""
Unit tests for merchant identifier extraction utility.
"""
import unittest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from ml_common.utils.extractors import extract_merchant_identifier
except ImportError:
    extract_merchant_identifier = None


class TestMerchantIdentifierExtractor(unittest.TestCase):
    """Test suite for extract_merchant_identifier function."""
    
    def setUp(self):
        """Set up test fixtures."""
        if extract_merchant_identifier is None:
            self.skipTest("extract_merchant_identifier not yet implemented")
    
    def test_extract_upi_id(self):
        """Test UPI ID extraction (highest priority)."""
        test_cases = [
            ("Txn to 98765@ybl", "98765@ybl"),
            ("UPI Dr to 762176@okicici, Rs 170.47", "762176@okicici"),
            ("Payment to rahul@okhdfc", "rahul@okhdfc"),
            ("Txn to 934751@gpay of Rs 109.12", "934751@gpay"),
        ]
        
        for input_str, expected in test_cases:
            with self.subTest(input=input_str, expected=expected):
                result = extract_merchant_identifier(input_str)
                self.assertEqual(
                    result,
                    expected.lower(),  # Should be normalized to lowercase
                    f"Failed for input '{input_str}': expected '{expected.lower()}', got '{result}'"
                )
    
    def test_extract_mobile_number(self):
        """Test mobile number extraction (fallback when no UPI ID)."""
        test_cases = [
            ("Payment to 9876543210", "9876543210"),
            ("Txn to 8765432109", "8765432109"),
            ("UPI to 7654321098", "7654321098"),
        ]
        
        for input_str, expected in test_cases:
            with self.subTest(input=input_str, expected=expected):
                result = extract_merchant_identifier(input_str)
                self.assertEqual(
                    result,
                    expected,
                    f"Failed for input '{input_str}': expected '{expected}', got '{result}'"
                )
    
    def test_extraction_priority(self):
        """Test that UPI ID takes priority over mobile number."""
        # Input with both UPI ID and mobile number
        input_str = "Txn to 9876543210@ybl and also 9876543210"
        result = extract_merchant_identifier(input_str)
        # Should return UPI ID, not mobile number
        self.assertEqual(result, "9876543210@ybl", "UPI ID should take priority")
        self.assertNotEqual(result, "9876543210", "Should not return mobile number when UPI ID exists")
    
    def test_no_identifier(self):
        """Test when no identifier is found."""
        test_cases = [
            "SWIGGY INSTAMART",
            "Payment to merchant",
            "No identifiers here",
        ]
        
        for input_str in test_cases:
            with self.subTest(input=input_str):
                result = extract_merchant_identifier(input_str)
                self.assertIsNone(
                    result,
                    f"Failed for input '{input_str}': expected None, got '{result}'"
                )


if __name__ == '__main__':
    unittest.main()


