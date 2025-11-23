#!/usr/bin/env python3
"""
Test script to validate StaticMerchantMap and "The Moat" lookup.
Verifies that all pipeline paths are working correctly.
"""
import sys
import os
import django

# Setup Django
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'apps', 'svc-classifier'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'libs'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'libs', 'txnomy-classifier'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier
from api.models import categoryMerchantCategory, TransactionCategory
from ml_common.utils.cleaners import clean_upi_transaction
from ml_common.utils.extractors import extract_merchant_identifier
from txnomy_classifier.classifiers.keyword.knowledge_base import get_static_merchant_map
from django.utils import timezone


def test_static_merchant_map():
    """Test 1: Validate StaticMerchantMap lookup."""
    print("\n" + "="*80)
    print("TEST 1: StaticMerchantMap (L1 Cache)")
    print("="*80)
    
    classifier = HybridClassifier()
    static_map = get_static_merchant_map()
    
    # Test known merchants from StaticMerchantMap
    test_cases = [
        ("SWIGGY INSTAMART", "Food", "STATIC_MAP"),
        ("ZOMATO LIMITED", "Food", "STATIC_MAP"),
        ("UBER TRIP", "Transport", "STATIC_MAP"),
        ("OLA CABS", "Transport", "STATIC_MAP"),
        ("ZERODHA BROKING", "Financial", "STATIC_MAP"),
        ("NETFLIX.COM", "Entertainment", "STATIC_MAP"),
        ("DMART", "Shopping", "STATIC_MAP"),
        ("AIRTEL", "Utilities", "STATIC_MAP"),
    ]
    
    print("\nTesting StaticMerchantMap lookup:")
    all_passed = True
    
    for transaction, expected_category, expected_source in test_cases:
        result = classifier.classify(transaction)
        category = result.get('category', 'Unknown')
        source = result.get('source', 'UNKNOWN')
        confidence = result.get('confidence', 0.0)
        
        # Check StaticMerchantMap directly
        static_result = static_map.lookup(transaction)
        static_category = static_result[0] if static_result else None
        
        status = "✓" if (category == expected_category and source == expected_source) else "✗"
        if status == "✗":
            all_passed = False
        
        print(f"  {status} {transaction:25s} → {category:15s} (source: {source:20s}, conf: {confidence:.2f})")
        if static_result:
            print(f"      StaticMap lookup: {static_category} (conf: {static_result[1]:.2f})")
        else:
            print(f"      StaticMap lookup: None (should have matched!)")
    
    if all_passed:
        print("\n✓ All StaticMerchantMap tests passed!")
    else:
        print("\n✗ Some StaticMerchantMap tests failed!")
    
    return all_passed


def test_moat_lookup():
    """Test 2: Validate "The Moat" (Known UPI ID) lookup."""
    print("\n" + "="*80)
    print("TEST 2: The Moat (Known UPI ID Lookup)")
    print("="*80)
    
    classifier = HybridClassifier()
    
    # Create test MerchantCategory with known UPI ID
    test_upi_id = "test_merchant@ybl"
    test_category = "Housing"
    
    # Clean up any existing test data
    MerchantCategory.objects.filter(merchant_identifier=test_upi_id).delete()
    
    # Create MerchantCategory with verified status
    # Note: merchant_identifier stores the UPI ID for "The Moat"
    mc = MerchantCategory.objects.create(
        merchant_identifier=test_upi_id,
        category=test_category,
        displayed_confidence=0.95,
        status="verified",
        is_primary=True,
        aggregate_score=5.0,
    )
    
    print(f"\nCreated MerchantCategory:")
    print(f"  UPI ID: {test_upi_id}")
    print(f"  Category: {test_category}")
    print(f"  Status: {mc.status}")
    print(f"  Confidence: {mc.displayed_confidence}")
    
    # Test transactions with this UPI ID
    test_transactions = [
        f"Txn to {test_upi_id} garbage text 12345",
        f"UPI-PAYTM-Q34958-{test_upi_id}-HYD",
        f"Payment to {test_upi_id} of Rs 500",
    ]
    
    print(f"\nTesting Moat lookup with noisy transactions:")
    all_passed = True
    
    for transaction in test_transactions:
        # Extract identifier
        identifier = extract_merchant_identifier(transaction)
        print(f"\n  Transaction: {transaction[:50]}...")
        print(f"    Extracted identifier: {identifier}")
        
        # Classify
        result = classifier.classify(transaction)
        category = result.get('category', 'Unknown')
        source = result.get('source', 'UNKNOWN')
        confidence = result.get('confidence', 0.0)
        merchant_id = result.get('merchant_identifier', None)
        
        # Verify
        status = "✓" if (category == test_category and source == "KNOWN_ID") else "✗"
        if status == "✗":
            all_passed = False
        
        print(f"    {status} Category: {category} (expected: {test_category})")
        print(f"       Source: {source} (expected: KNOWN_ID)")
        print(f"       Confidence: {confidence:.2f}")
        print(f"       Merchant ID: {merchant_id}")
        
        if source != "KNOWN_ID":
            print(f"       ⚠️  Should have used Moat lookup!")
    
    # Cleanup
    MerchantCategory.objects.filter(merchant_identifier=test_upi_id).delete()
    
    if all_passed:
        print("\n✓ All Moat lookup tests passed!")
    else:
        print("\n✗ Some Moat lookup tests failed!")
    
    return all_passed


def test_crowd_text_lookup():
    """Test 3: Validate crowd-verified text lookup."""
    print("\n" + "="*80)
    print("TEST 3: Crowd-Verified Text Lookup (CROWD_TEXT)")
    print("="*80)
    
    classifier = HybridClassifier()
    
    # Create test MerchantCategory with clean name (no UPI ID)
    test_clean_name = "LOCAL KIRANA STORE"
    test_category = "Shopping"
    
    # Clean up any existing test data
    MerchantCategory.objects.filter(merchant_identifier=test_clean_name).delete()
    
    # Create MerchantCategory with verified status
    # Note: merchant_identifier stores the clean name for text-based lookup
    mc = MerchantCategory.objects.create(
        merchant_identifier=test_clean_name,  # Use clean name as identifier
        category=test_category,
        displayed_confidence=0.90,
        status="verified",
        is_primary=True,
        aggregate_score=4.0,
    )
    
    print(f"\nCreated MerchantCategory:")
    print(f"  Clean Name: {test_clean_name}")
    print(f"  Category: {test_category}")
    print(f"  Status: {mc.status}")
    
    # Test transactions that should clean to this name
    test_transactions = [
        f"UPI-PAYTM-Q34958-{test_clean_name.replace(' ', '-')}-HYD",
        f"Payment to {test_clean_name}",
        f"Txn to {test_clean_name.lower()} of Rs 200",
    ]
    
    print(f"\nTesting crowd-verified text lookup:")
    all_passed = True
    
    for transaction in test_transactions:
        # Clean the transaction
        cleaned = clean_upi_transaction(transaction, remove_ids=False)
        print(f"\n  Transaction: {transaction[:50]}...")
        print(f"    Cleaned: {cleaned}")
        
        # Classify
        result = classifier.classify(transaction)
        category = result.get('category', 'Unknown')
        source = result.get('source', 'UNKNOWN')
        confidence = result.get('confidence', 0.0)
        clean_name = result.get('merchant_clean_name', None)
        
        # Verify
        status = "✓" if (category == test_category and source == "CROWD_TEXT") else "✗"
        if status == "✗":
            all_passed = False
        
        print(f"    {status} Category: {category} (expected: {test_category})")
        print(f"       Source: {source} (expected: CROWD_TEXT)")
        print(f"       Confidence: {confidence:.2f}")
        print(f"       Clean Name: {clean_name}")
        
        if source != "CROWD_TEXT":
            print(f"       ⚠️  Should have used crowd-verified text lookup!")
    
    # Cleanup
    MerchantCategory.objects.filter(merchant_identifier=test_clean_name).delete()
    
    if all_passed:
        print("\n✓ All crowd-verified text lookup tests passed!")
    else:
        print("\n✗ Some crowd-verified text lookup tests failed!")
    
    return all_passed


def test_pipeline_flow():
    """Test 4: Verify complete pipeline flow and source tracking."""
    print("\n" + "="*80)
    print("TEST 4: Complete Pipeline Flow Verification")
    print("="*80)
    
    classifier = HybridClassifier()
    
    # Test cases covering all pipeline paths
    test_cases = [
        # (transaction, expected_source, description)
        ("SWIGGY ORDER", "STATIC_MAP", "StaticMerchantMap match"),
        ("UNKNOWN MERCHANT XYZ", "MODEL_PREDICTION", "ML pipeline fallback"),
        ("UPI-SWIGGY-123", "STATIC_MAP", "Cleaned then StaticMap match"),
        ("Txn to test@ybl", "MODEL_PREDICTION", "Unknown UPI ID → ML"),
    ]
    
    print("\nTesting pipeline flow:")
    all_passed = True
    
    for transaction, expected_source, description in test_cases:
        result = classifier.classify(transaction)
        source = result.get('source', 'UNKNOWN')
        category = result.get('category', 'Unknown')
        confidence = result.get('confidence', 0.0)
        
        status = "✓" if source == expected_source else "✗"
        if status == "✗":
            all_passed = False
        
        print(f"\n  {status} {description}")
        print(f"     Transaction: {transaction}")
        print(f"     Source: {source} (expected: {expected_source})")
        print(f"     Category: {category}, Confidence: {confidence:.2f}")
        
        if source != expected_source:
            print(f"     ⚠️  Pipeline path mismatch!")
    
    if all_passed:
        print("\n✓ All pipeline flow tests passed!")
    else:
        print("\n✗ Some pipeline flow tests failed!")
    
    return all_passed


def test_cleaning_integration():
    """Test 5: Verify UPI cleaning is integrated correctly."""
    print("\n" + "="*80)
    print("TEST 5: UPI Cleaning Integration")
    print("="*80)
    
    classifier = HybridClassifier()
    static_map = get_static_merchant_map()
    
    # Test that cleaning happens before StaticMap lookup
    test_cases = [
        ("UPI-PAYTM-Q34958-SWIGGY-HYD", "SWIGGY", "Food", "STATIC_MAP"),
        ("UPI-SWIGGY-123", "SWIGGY", "Food", "STATIC_MAP"),
        ("Txn to 934751@gpay ZOMATO", "ZOMATO", "Food", "STATIC_MAP"),
    ]
    
    print("\nTesting cleaning integration:")
    all_passed = True
    
    for transaction, expected_merchant, expected_category, expected_source in test_cases:
        # Clean manually to see what it should be
        cleaned = clean_upi_transaction(transaction, remove_ids=False)
        print(f"\n  Transaction: {transaction}")
        print(f"    Cleaned: {cleaned}")
        
        # Check if cleaned text matches StaticMap
        static_result = static_map.lookup(cleaned)
        static_match = static_result is not None
        
        # Classify
        result = classifier.classify(transaction)
        category = result.get('category', 'Unknown')
        source = result.get('source', 'UNKNOWN')
        
        status = "✓" if (category == expected_category and source == expected_source) else "✗"
        if status == "✗":
            all_passed = False
        
        print(f"    {status} Category: {category} (expected: {expected_category})")
        print(f"       Source: {source} (expected: {expected_source})")
        print(f"       StaticMap match: {static_match}")
        
        if not static_match and source == "STATIC_MAP":
            print(f"       ⚠️  Should not match StaticMap!")
    
    if all_passed:
        print("\n✓ All cleaning integration tests passed!")
    else:
        print("\n✗ Some cleaning integration tests failed!")
    
    return all_passed


def main():
    """Run all pipeline validation tests."""
    print("="*80)
    print("TXNomy Pipeline Validation Tests")
    print("Testing StaticMerchantMap, The Moat, and Pipeline Flow")
    print("="*80)
    
    results = {}
    
    try:
        results['static_map'] = test_static_merchant_map()
        results['moat'] = test_moat_lookup()
        results['crowd_text'] = test_crowd_text_lookup()
        results['pipeline_flow'] = test_pipeline_flow()
        results['cleaning'] = test_cleaning_integration()
        
        print("\n" + "="*80)
        print("TEST SUMMARY")
        print("="*80)
        
        for test_name, passed in results.items():
            status = "✓ PASS" if passed else "✗ FAIL"
            print(f"  {test_name:20s}: {status}")
        
        all_passed = all(results.values())
        
        if all_passed:
            print("\n🎉 All pipeline validation tests passed!")
        else:
            print("\n⚠️  Some tests failed. Review output above.")
        
        return 0 if all_passed else 1
        
    except Exception as e:
        print(f"\n❌ Test suite failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())

