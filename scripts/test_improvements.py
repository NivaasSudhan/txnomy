#!/usr/bin/env python3
"""
Test script to verify production-grade improvements.
Tests P2P classifier, query representation, taxonomy embeddings, and signal fusion.
"""
import os
import sys
import django

# Setup Django
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../apps/svc-classifier'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier

def test_classification():
    """Test classification on sample transactions."""
    print("=" * 60)
    print("Testing Production-Grade Improvements")
    print("=" * 60)
    
    classifier = HybridClassifier()
    
    # Test cases covering different scenarios
    test_cases = [
        # P2P transactions (should be filtered by P2P classifier)
        ("UPI Dr to 762176@okicici, Rs 170.47", "Personal", "P2P_DEFAULT"),
        ("Money sent to 9876543210", "Personal", "P2P_DEFAULT"),
        ("Paid Rs 500 to Rahul", "Personal", "P2P_DEFAULT"),
        
        # StaticMap merchants (should hit fast path)
        ("SWIGGY ORDER", "Food", "STATIC_MAP"),
        ("Payment to UBER", "Transport", "STATIC_MAP"),
        ("NETFLIX subscription", "Entertainment", "STATIC_MAP"),
        ("DMART groceries", "Shopping", "STATIC_MAP"),
        
        # Transactions that should use improved ML pipeline
        ("UPI Dr to 180325@ybl, Rs 124.46 for restaurant", "Food", "MODEL_PREDICTION"),
        ("Payment Rs 5000 to HDFC HOME LOAN", "Housing", "STATIC_MAP"),
        ("Paid Rs 2000 to IRCTC for train ticket", "Travel", "STATIC_MAP"),
        
        # Edge cases
        ("Payment to STARBUCKS", "Food", "STATIC_MAP"),
        ("BOOKMYSHOW ticket booking", "Entertainment", "STATIC_MAP"),
    ]
    
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for transaction, expected_category, expected_source in test_cases:
        try:
            result = classifier.classify(transaction)
            predicted_category = result.get('category')
            source = result.get('source')
            confidence = result.get('confidence', 0.0)
            
            # Check if prediction matches expected
            category_match = predicted_category == expected_category
            source_match = source == expected_source or (expected_source == "MODEL_PREDICTION" and source in ["MODEL_PREDICTION", "CROWD_TEXT", "KNOWN_ID"])
            
            if category_match and source_match:
                status = "✓ PASS"
                passed += 1
            else:
                status = "✗ FAIL"
                failed += 1
            
            print(f"\n{status} | {transaction[:50]:<50}")
            print(f"        Expected: {expected_category} ({expected_source})")
            print(f"        Got:      {predicted_category} ({source}) [conf: {confidence:.2f}]")
            
            if not category_match:
                print(f"        ⚠️  Category mismatch!")
            if not source_match:
                print(f"        ⚠️  Source mismatch!")
                
        except Exception as e:
            print(f"\n✗ ERROR | {transaction[:50]:<50}")
            print(f"        Exception: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Summary: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return passed, failed

if __name__ == '__main__':
    test_classification()


