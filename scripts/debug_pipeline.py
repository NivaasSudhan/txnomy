#!/usr/bin/env python3
"""Debug script to test pipeline steps."""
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

test_cases = [
    'Payment to UBER',
    'NETFLIX subscription',
    'Payment to STARBUCKS',
    'SWIGGY ORDER',
    'DMART groceries',
    'Money sent to 9876543210',
]

static_map = get_static_merchant_map()
p2p_classifier = P2PClassifier()

print("=" * 60)
print("Pipeline Debug")
print("=" * 60)

for test in test_cases:
    print(f"\nInput: {test}")
    
    # Step 1: Clean
    cleaned = clean_upi_transaction(test, remove_ids=False)
    cleaned_upper = cleaned.upper().strip()
    print(f"  Cleaned: '{cleaned_upper}'")
    
    # Step 2: StaticMap
    static_result = static_map.lookup(cleaned_upper)
    print(f"  StaticMap: {static_result}")
    
    # Step 3: P2P Classifier
    is_merchant = p2p_classifier.is_merchant(cleaned_upper)
    print(f"  P2P is_merchant: {is_merchant}")
    
    if static_result:
        print(f"  → Would return: {static_result[0]} (STATIC_MAP)")
    elif not is_merchant:
        print(f"  → Would return: Personal (P2P_DEFAULT)")
    else:
        print(f"  → Would proceed to ML pipeline")


