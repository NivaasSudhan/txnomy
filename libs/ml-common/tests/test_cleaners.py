"""
Unit tests for UPI transaction cleaning utility.
Test-Driven Development: Tests define expected behavior before implementation.
"""
import unittest
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Import will fail initially - this is expected in TDD
try:
    from ml_common.utils.cleaners import clean_upi_transaction
except ImportError:
    # Function doesn't exist yet - expected in TDD
    clean_upi_transaction = None


class TestUPICleaner(unittest.TestCase):
    """Test suite for clean_upi_transaction function."""
    
    def setUp(self):
        """Set up test fixtures."""
        if clean_upi_transaction is None:
            self.skipTest("clean_upi_transaction not yet implemented")
    
    def test_clean_upi_transaction_cases(self):
        """
        Comprehensive test cases for clean_upi_transaction.
        Tests all scenarios: happy paths, UPI handles, separators, ref numbers.
        """
        test_cases = [
            # Scenario A: The "Easy" Happy Paths
            ("SWIGGY INSTAMART", "SWIGGY INSTAMART", "Clean strings should be untouched"),
            ("NETFLIX.COM", "NETFLIX COM", "Dots replaced with space"),
            ("ZOMATO LIMITED", "ZOMATO LIMITED", "Standard merchant names"),
            
            # Scenario B: UPI Handle & Junk Removal
            ("UPI-PAYTM-Q34958-STARBKS-HYD", "STARBKS HYD", "Remove UPI-, PAYTM-, ID"),
            ("Txn to 934751@gpay of Rs 109.12", "Rs 109.12", "Remove 'Txn to', handle, 'of'"),
            ("UPI Dr to 520396@okhdfcbank", "UPI Dr to 520396@okhdfcbank", "Fallback: return original if no alpha text remains"),
            ("Payment to OLA CABS via UPI", "OLA CABS", "Remove 'Payment to', 'via UPI'"),
            
            # Scenario C: Separator & Noise Normalization
            ("UBER-TRIP-HELP-DOM", "UBER TRIP HELP DOM", "Dash to space"),
            ("AMAZON_PAY_INDIA", "AMAZON PAY INDIA", "Underscore to space"),
            ("MBK/POS/STORE 123", "STORE 123", "Remove MBK/POS/ prefixes"),
            ("VINAY KUMAR/9876543210", "VINAY KUMAR", "Remove trailing phone numbers/IDs with slash"),
            
            # Scenario D: The "Ref No" Nightmare
            ("Ref 379895786061", "Ref 379895786061", "Fallback: no merchant name, return original"),
            ("KUMAR STORES Ref 123456", "KUMAR STORES", "Strip the Ref ID"),
            ("TXN ID 883745 ZERODHA BROKING", "ZERODHA BROKING", "Strip TXN ID prefix"),
            
            # Additional Edge Cases
            ("UPI Dr to 762176@okicici, Rs 170.47", "Rs 170.47", "Clean merchant name or amount"),
            ("", "", "Empty string"),
            ("1234567890", "1234567890", "Only numbers - fallback to original"),
        ]
        
        for input_str, expected_output, note in test_cases:
            with self.subTest(input=input_str, expected=expected_output, note=note):
                result = clean_upi_transaction(input_str)
                self.assertEqual(
                    result,
                    expected_output,
                    f"Failed for input '{input_str}': expected '{expected_output}', got '{result}'. Note: {note}"
                )
    
    def test_clean_upi_transaction_with_remove_ids(self):
        """
        Test clean_upi_transaction with remove_ids=True parameter.
        When remove_ids=True, UPI handles and mobile numbers should be stripped.
        """
        if clean_upi_transaction is None:
            self.skipTest("clean_upi_transaction not yet implemented")
        
        # Test with remove_ids=True (default behavior)
        test_cases = [
            # Note: "123" is a short ID that may not be removed (only >6 digits are removed)
            ("UPI-SWIGGY-123 9876543210@ybl", "SWIGGY 123", "Remove UPI handle and mobile when remove_ids=True"),
            # Note: "Payment to 9876543210" will fallback to original after removing both mobile and prefix
            # This test verifies the mobile removal logic is executed
            ("MERCHANT 9876543210", "MERCHANT", "Remove mobile number when remove_ids=True"),
        ]
        
        for input_str, expected_output, note in test_cases:
            with self.subTest(input=input_str, expected=expected_output, note=note):
                result = clean_upi_transaction(input_str, remove_ids=True)
                # Note: exact output may vary based on implementation
                # This test verifies IDs are removed (if result is not original fallback)
                # Check that UPI handles are removed
                if '@' in input_str:
                    self.assertNotIn('@', result, f"UPI handle should be removed: {result}")
                # Check that mobile numbers are removed (if not falling back to original)
                if '9876543210' in input_str and result != input_str:
                    self.assertNotIn('9876543210', result, f"Mobile number should be removed: {result}")
                # If expected output is provided, check it
                if expected_output is not None:
                    self.assertEqual(result, expected_output, f"Expected {expected_output}, got {result}")


if __name__ == '__main__':
    unittest.main()

