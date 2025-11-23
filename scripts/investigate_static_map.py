#!/usr/bin/env python3
"""Investigate why STATIC_MAP isn't being used."""
import os
import sys
import django

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../apps/svc-classifier'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from ml_common.utils.cleaners import clean_upi_transaction
from core.p2p_classifier import P2PClassifier

# Import StaticMap
try:
    from txnomy_classifier.classifiers.keyword.knowledge_base import get_static_merchant_map
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../libs/txnomy-classifier'))
    from txnomy_classifier.classifiers.keyword.knowledge_base import get_static_merchant_map

from core.services import HybridClassifier

# Test cases that should hit StaticMap
test_cases = [
    'SWIGGY ORDER',
    'Payment to UBER',
    'NETFLIX subscription',
    'DMART groceries',
    'Payment to STARBUCKS',
    'BOOKMYSHOW ticket booking',
    'AMAZON purchase',
    'FLIPKART order',
    'ZOMATO food delivery',
    'OLA ride',
]

print("=" * 80)
print("STATIC_MAP INVESTIGATION")
print("=" * 80)

static_map = get_static_merchant_map()
p2p_classifier = P2PClassifier()
classifier = HybridClassifier()

print("\n1. Testing StaticMap Lookup Directly")
print("-" * 80)
for test in test_cases:
    cleaned = clean_upi_transaction(test, remove_ids=False)
    cleaned_upper = cleaned.upper().strip()
    static_result = static_map.lookup(cleaned_upper)
    p2p_result = p2p_classifier.is_merchant(cleaned_upper)
    
    print(f"\nInput: {test}")
    print(f"  Cleaned: '{cleaned_upper}'")
    print(f"  StaticMap: {static_result}")
    print(f"  P2P is_merchant: {p2p_result}")

print("\n\n2. Testing Full Pipeline Classification")
print("-" * 80)
for test in test_cases[:5]:  # Test first 5
    result = classifier.classify(test)
    source = result.get('source', 'UNKNOWN')
    category = result.get('category', 'UNKNOWN')
    confidence = result.get('confidence', 0.0)
    
    print(f"\nInput: {test}")
    print(f"  Source: {source}")
    print(f"  Category: {category}")
    print(f"  Confidence: {confidence:.2f}")
    
    if source != 'STATIC_MAP':
        print(f"  ⚠️  Expected STATIC_MAP but got {source}")

print("\n\n3. Checking Pipeline Order")
print("-" * 80)
print("Expected order:")
print("  1. Moat Lookup (KNOWN_ID)")
print("  2. Clean Transaction")
print("  3. StaticMap Lookup (STATIC_MAP)")
print("  4. P2P Classifier (P2P_DEFAULT)")
print("  5. Crowd-Text Lookup (CROWD_TEXT)")
print("  6. ML Pipeline (MODEL_PREDICTION)")

print("\n\n4. Checking StaticMap Contents")
print("-" * 80)
all_merchants = static_map.get_all_merchants()
print(f"Total merchants in StaticMap: {len(all_merchants)}")
print(f"\nSample merchants:")
for i, (merchant, category) in enumerate(list(all_merchants.items())[:10]):
    print(f"  {merchant}: {category}")


