#!/usr/bin/env python3
"""
Demo Smoke Test Script

Tests critical edge cases to verify Operation Lobotomy fixes:
- Zero false positive P2Ps
- Hard items marked "REVIEW_NEEDED"
- Known merchants use RULE method
- Low confidence predictions handled gracefully
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'apps' / 'svc-classifier'))

# Import classifier
from apps.svc_classifier.core.services import HybridClassifier


def run_test(transaction: str, expected_category, expected_not=None, expected_method=None, 
             min_confidence=None, description=""):
    """
    Run a single test case.
    
    Returns:
        (passed: bool, message: str)
    """
    try:
        classifier = HybridClassifier()
        result = classifier.classify(transaction)
        
        predicted_category = result.get('category', 'Unknown')
        confidence = result.get('confidence', 0.0)
        method = result.get('method', 'UNKNOWN')
        is_ambiguous = result.get('is_ambiguous', False)
        
        # Check expected category
        if isinstance(expected_category, list):
            category_match = predicted_category in expected_category
            expected_str = f"one of {expected_category}"
        else:
            category_match = predicted_category == expected_category
            expected_str = expected_category
        
        # Check should NOT be category
        not_match = True
        if expected_not:
            not_match = predicted_category != expected_not
        
        # Check method
        method_match = True
        if expected_method:
            method_match = method == expected_method
        
        # Check confidence threshold
        confidence_match = True
        if min_confidence is not None:
            confidence_match = confidence >= min_confidence
        
        # Determine if test passed
        passed = category_match and not_match and method_match and confidence_match
        
        # Build message
        status = "✅ PASS" if passed else "❌ FAIL"
        message = f"{status} | {description}\n"
        message += f"  Input: {transaction}\n"
        message += f"  Predicted: {predicted_category} (expected: {expected_str})\n"
        message += f"  Confidence: {confidence:.3f}"
        if min_confidence:
            message += f" (min: {min_confidence:.3f})"
        message += f"\n  Method: {method}"
        if expected_method:
            message += f" (expected: {expected_method})"
        message += f"\n  Is Ambiguous: {is_ambiguous}\n"
        
        if not passed:
            reasons = []
            if not category_match:
                reasons.append(f"Category mismatch: got {predicted_category}, expected {expected_str}")
            if not not_match:
                reasons.append(f"Should NOT be {expected_not}, but got {predicted_category}")
            if not method_match:
                reasons.append(f"Method mismatch: got {method}, expected {expected_method}")
            if not confidence_match:
                reasons.append(f"Confidence too low: {confidence:.3f} < {min_confidence:.3f}")
            message += f"  Reasons: {'; '.join(reasons)}\n"
        
        return passed, message
        
    except Exception as e:
        return False, f"❌ ERROR | {description}\n  Input: {transaction}\n  Error: {str(e)}\n"


def main():
    """Run all demo smoke tests."""
    print("=" * 80)
    print("Operation Lobotomy: Demo Smoke Tests")
    print("=" * 80)
    print()
    
    # Test cases
    test_cases = [
        {
            'input': 'PAYTM-QrCode-123',
            'expected_category': ['UNCATEGORIZED', 'REVIEW_NEEDED'],
            'expected_not': 'P2P',
            'min_confidence': None,
            'description': 'QR code pattern - should NOT be P2P'
        },
        {
            'input': 'Uber Ride',
            'expected_category': 'Transport',
            'expected_method': 'RULE',  # Should be in StaticMap
            'min_confidence': 0.95,
            'description': 'Known merchant - rule match'
        },
        {
            'input': 'Coinbase Crypto',
            'expected_category': 'REVIEW_NEEDED',
            'min_confidence': None,
            'description': 'Emerging category - low confidence ML'
        },
        {
            'input': 'Momos Stall',
            'expected_category': 'Food',
            'expected_method': 'ML',
            'min_confidence': 0.65,
            'description': 'Local merchant - ML prediction'
        },
        {
            'input': 'UPI Dr to 762176@okicici, Rs 170.47',
            'expected_category': ['UNCATEGORIZED', 'REVIEW_NEEDED'],
            'expected_not': 'P2P',
            'min_confidence': None,
            'description': 'UPI ID pattern - should NOT be P2P (masked in training)'
        },
        {
            'input': 'STARBUCKS COFFEE',
            'expected_category': 'Food',
            'expected_method': 'RULE',
            'min_confidence': 0.95,
            'description': 'Known brand - should use rule'
        },
        {
            'input': 'Zomato payment Rs 450',
            'expected_category': 'Food',
            'expected_method': 'RULE',
            'min_confidence': 0.95,
            'description': 'Known delivery app - should use rule'
        },
        {
            'input': 'Payment to unknown vendor [NUM]',
            'expected_category': ['REVIEW_NEEDED', 'UNCATEGORIZED'],
            'min_confidence': None,
            'description': 'Ambiguous transaction - should flag for review'
        }
    ]
    
    # Run tests
    results = []
    for i, test_case in enumerate(test_cases, 1):
        print(f"Test {i}/{len(test_cases)}: {test_case['description']}")
        passed, message = run_test(**test_case)
        results.append((passed, message))
        print(message)
        print()
    
    # Summary
    print("=" * 80)
    print("Test Summary")
    print("=" * 80)
    
    passed_count = sum(1 for passed, _ in results if passed)
    total_count = len(results)
    
    print(f"Passed: {passed_count}/{total_count}")
    print()
    
    if passed_count == total_count:
        print("✅ ALL TESTS PASSED!")
        print("\nSuccess Criteria Met:")
        print("  ✓ Zero False Positive P2Ps")
        print("  ✓ Hard items marked REVIEW_NEEDED")
        print("  ✓ Known merchants use RULE method")
        print("  ✓ Low confidence predictions handled gracefully")
        return 0
    else:
        print(f"❌ {total_count - passed_count} TEST(S) FAILED")
        print("\nFailed tests:")
        for i, (passed, message) in enumerate(results, 1):
            if not passed:
                print(f"  Test {i}: {test_cases[i-1]['description']}")
        return 1


if __name__ == '__main__':
    try:
        exit_code = main()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n⚠️  Tests interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Fatal error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

