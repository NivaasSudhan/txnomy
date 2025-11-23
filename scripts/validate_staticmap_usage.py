#!/usr/bin/env python3
"""
Validate StaticMap usage by testing specific StaticMap merchants.
"""
import os
import sys
import django

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../apps/svc-classifier'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier
from collections import defaultdict

# Import StaticMap
try:
    from txnomy_classifier.classifiers.keyword.knowledge_base import get_static_merchant_map
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../libs/txnomy-classifier'))
    from txnomy_classifier.classifiers.keyword.knowledge_base import get_static_merchant_map

print("=" * 80)
print("STATICMAP USAGE VALIDATION")
print("=" * 80)

classifier = HybridClassifier()
static_map = get_static_merchant_map()

# Get sample merchants from StaticMap
all_merchants = static_map.get_all_merchants()
sample_merchants = list(all_merchants.items())[:20]  # Test first 20

print(f"\nTesting {len(sample_merchants)} StaticMap merchants:")
print("-" * 80)

staticmap_hits = 0
other_sources = defaultdict(int)
correct_classifications = 0

for merchant, expected_category in sample_merchants:
    # Create test transaction
    test_transaction = f"{merchant} ORDER"
    
    result = classifier.classify(test_transaction)
    source = result.get('source', 'UNKNOWN')
    category = result.get('category', 'Unknown')
    confidence = result.get('confidence', 0.0)
    
    is_correct = category == expected_category
    if is_correct:
        correct_classifications += 1
    
    if source == 'STATIC_MAP':
        staticmap_hits += 1
        status = "✓" if is_correct else "✗"
    else:
        other_sources[source] += 1
        status = "⚠️" if is_correct else "✗"
    
    print(f"{status} {merchant:<25} -> {category:<15} ({source}) [conf: {confidence:.2f}]")
    if not is_correct:
        print(f"    Expected: {expected_category}")

print("\n" + "=" * 80)
print("VALIDATION SUMMARY")
print("=" * 80)
print(f"StaticMap Hits: {staticmap_hits}/{len(sample_merchants)} ({staticmap_hits/len(sample_merchants)*100:.1f}%)")
print(f"Correct Classifications: {correct_classifications}/{len(sample_merchants)} ({correct_classifications/len(sample_merchants)*100:.1f}%)")

if other_sources:
    print(f"\nOther Sources (not StaticMap):")
    for source, count in other_sources.items():
        print(f"  {source}: {count}")

if staticmap_hits < len(sample_merchants) * 0.8:
    print("\n⚠️  StaticMap usage is lower than expected")
    print("   Possible reasons:")
    print("   - Transactions caught by other fast paths (Moat, P2P, Crowd-Text)")
    print("   - Merchant names not matching exactly")
    print("   - Pipeline order issues")
else:
    print("\n✓ StaticMap is being used correctly")

print("=" * 80)

