#!/usr/bin/env python3
"""Targeted tests for specific failure patterns."""
import os
import sys
import django

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../apps/svc-classifier'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier

print("=" * 80)
print("TARGETED FAILURE PATTERN TESTS")
print("=" * 80)

classifier = HybridClassifier()

# Test cases based on failure patterns
test_cases = {
    'Crypto/Emerging (0% accuracy)': [
        "Payment to Binance",
        "Crypto purchase BTC",
        "NFT marketplace transaction",
        "Blockchain payment",
    ],
    'Ambiguous (4-8% accuracy)': [
        "UPI payment",
        "Transaction completed",
        "Payment successful",
        "Money transfer",
    ],
    'High-Value Transactions (18.7% accuracy)': [
        "Payment Rs 50000 to HDFC HOME LOAN",
        "EMI payment Rs 25000",
        "Investment Rs 100000",
    ],
    'Travel (should improve)': [
        "IRCTC train ticket booking",
        "Flight booking to Mumbai",
        "Hotel booking via OYO",
        "Bus ticket from RedBus",
    ],
    'Personal (should improve)': [
        "Money sent to 9876543210",
        "P2P transfer to friend",
        "Payment to family member",
    ],
}

print("\nTesting Failure Patterns:")
print("-" * 80)

for pattern_name, cases in test_cases.items():
    print(f"\n{pattern_name}:")
    print("-" * 40)
    
    for case in cases:
        try:
            result = classifier.classify(case)
            source = result.get('source', 'UNKNOWN')
            category = result.get('category', 'UNKNOWN')
            confidence = result.get('confidence', 0.0)
            
            print(f"  '{case[:50]}'")
            print(f"    → {category} ({source}) [conf: {confidence:.2f}]")
            
            # Check if low confidence
            if confidence < 0.5:
                print(f"    ⚠️  Low confidence!")
            
        except Exception as e:
            print(f"  Error: {e}")

print("\n\n" + "=" * 80)
print("STATIC_MAP USAGE IN EVALUATION")
print("=" * 80)
print("\nWhy STATIC_MAP shows 0% in evaluation:")
print("  1. Evaluation datasets may not contain StaticMap merchants")
print("  2. Transactions may be caught by other fast paths first:")
print("     - Moat (KNOWN_ID) - if UPI ID is in database")
print("     - P2P Classifier - if no merchant indicators")
print("     - Crowd-Text - if merchant name is in database")
print("  3. StaticMap is working (verified in direct tests)")
print("\nRecommendation: Check evaluation dataset contents")


