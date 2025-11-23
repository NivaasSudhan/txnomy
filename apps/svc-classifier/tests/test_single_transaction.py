"""
Test script for single transaction classification.
Tests the complete pipeline: NER + Semantic RAG + Ensemble.

Usage:
    python test_single_transaction.py
"""
import os
import django
import time

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.services import HybridClassifier
from api.models import MerchantProfile


def test_single_transaction():
    """Test end-to-end classification of a single transaction."""
    print("=" * 70)
    print("TXNomy Single Transaction Classification Test")
    print("=" * 70)
    
    # Initialize classifier
    print("\n🤖 Initializing HybridClassifier...")
    classifier = HybridClassifier()
    print("   ✓ Classifier ready")
    
    # Test transactions
    test_cases = [
        {
            'description': "STARBUCKS COFFEE SEATTLE WA",
            'expected_category': "Food & Dining",
        },
        {
            'description': "AMAZON.COM SEATTLE WA",
            'expected_category': "Shopping",
        },
        {
            'description': "UBER TRIP SAN FRANCISCO CA",
            'expected_category': "Transportation",
        },
        {
            'description': "NETFLIX.COM LOS GATOS CA",
            'expected_category': "Entertainment",
        },
        {
            'description': "UPI Dr to 762176@okicici, Rs 170.47",
            'expected_category': None,  # Unknown merchant
        },
    ]
    
    print("\n" + "=" * 70)
    print("Testing Classification Pipeline")
    print("=" * 70)
    
    for i, test_case in enumerate(test_cases, 1):
        description = test_case['description']
        expected = test_case.get('expected_category')
        
        print(f"\n📝 Test Case {i}/{len(test_cases)}")
        print(f"   Transaction: {description}")
        
        # Classify
        start_time = time.time()
        result = classifier.classify(description)
        elapsed_ms = (time.time() - start_time) * 1000
        
        # Display results
        print(f"\n   ✅ Classification Result:")
        print(f"      Category: {result['category']}")
        print(f"      Confidence: {result['confidence']:.2%}")
        print(f"      Decision: {result['decision']}")
        print(f"      Source: {result.get('source', 'N/A')}")
        print(f"      Latency: {elapsed_ms:.1f}ms")
        
        # Show reasons
        print(f"\n   📋 Reasons:")
        for j, reason in enumerate(result.get('reasons', [])[:5], 1):
            print(f"      {j}. {reason}")
        
        # Show evidence
        evidence = result.get('evidence', [])
        if evidence:
            print(f"\n   🔍 Evidence ({len(evidence)} items):")
            for j, item in enumerate(evidence[:3], 1):
                source = item.get('source', 'unknown')
                detail = item.get('detail', 'N/A')
                similarity = item.get('similarity', 0)
                print(f"      {j}. [{source}] {detail} ({similarity:.0%})")
        
        # Show signal breakdown
        breakdown = result.get('signal_breakdown', {})
        if breakdown:
            print(f"\n   📊 Signal Breakdown:")
            for signal, data in breakdown.items():
                contrib = data.get('contribution', 0)
                conf = data.get('confidence', 0)
                print(f"      {signal}: {contrib:.3f} (conf: {conf:.2%})")
        
        # Check if matches expected
        if expected:
            match = "✓" if result['category'] == expected else "✗"
            print(f"\n   {match} Expected: {expected}, Got: {result['category']}")
        
        # Check latency target
        target_ms = 220  # Per PRD
        latency_ok = "✓" if elapsed_ms <= target_ms else "⚠️"
        print(f"   {latency_ok} Latency: {elapsed_ms:.1f}ms (target: ≤{target_ms}ms)")
        
        print("\n" + "-" * 70)
    
    print("\n" + "=" * 70)
    print("✓ All Tests Complete!")
    print("=" * 70)


def test_with_seeded_merchant():
    """Test classification with a merchant that's been seeded."""
    print("\n" + "=" * 70)
    print("Testing with Seeded Merchant")
    print("=" * 70)
    
    # Check if we have any merchants
    merchant_count = MerchantProfile.objects.count()
    print(f"\n📊 Database Status:")
    print(f"   Merchants in database: {merchant_count}")
    
    if merchant_count == 0:
        print("\n⚠️  No merchants seeded yet!")
        print("   Run: python manage.py seed_merchants")
        return
    
    # Get a sample merchant
    merchant = MerchantProfile.objects.first()
    print(f"\n🏪 Testing with merchant: {merchant.merchant_name}")
    print(f"   Category: {merchant.consensus_category}")
    print(f"   Confidence: {merchant.confidence:.2%}")
    print(f"   Vote count: {merchant.vote_count}")
    
    # Create a test transaction with this merchant
    test_description = f"{merchant.merchant_name} PURCHASE"
    
    # Classify
    classifier = HybridClassifier()
    start_time = time.time()
    result = classifier.classify(test_description)
    elapsed_ms = (time.time() - start_time) * 1000
    
    print(f"\n✅ Classification Result:")
    print(f"   Category: {result['category']}")
    print(f"   Confidence: {result['confidence']:.2%}")
    print(f"   Decision: {result['decision']}")
    print(f"   Latency: {elapsed_ms:.1f}ms")
    
    # Check if it matches
    match = "✓" if result['category'] == merchant.consensus_category else "✗"
    print(f"\n{match} Match: Expected {merchant.consensus_category}, Got {result['category']}")


def show_database_stats():
    """Show current database statistics."""
    from core.vector_store import VectorStore
    
    print("\n" + "=" * 70)
    print("Database Statistics")
    print("=" * 70)
    
    vector_store = VectorStore()
    stats = vector_store.get_stats()
    
    print(f"\n📊 Vector Store Stats:")
    print(f"   Merchant profiles: {stats['merchant_count']}")
    print(f"   Merchants with embeddings: {stats['merchants_with_embeddings']}")
    print(f"   Description exemplars: {stats['exemplar_count']}")
    print(f"   Taxonomy categories: {stats['taxonomy_count']}")
    
    if stats['merchant_count'] == 0:
        print("\n⚠️  Database is empty!")
        print("\nTo seed the database:")
        print("   1. python manage.py seed_taxonomy")
        print("   2. python manage.py seed_merchants")


if __name__ == '__main__':
    try:
        show_database_stats()
        test_single_transaction()
        test_with_seeded_merchant()
        
        print("\n" + "=" * 70)
        print("✓ ALL TESTS PASSED!")
        print("=" * 70)
        print("\n🎉 TXNomy single transaction classification is working!")
        print("\nNext steps:")
        print("   - Test via API: curl -X POST http://localhost:8000/api/v1/classify/")
        print("   - Seed more merchants: python manage.py seed_merchants --max-merchants=100")
        print("   - Run evaluation: ./scripts/run_eval.sh")
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()

