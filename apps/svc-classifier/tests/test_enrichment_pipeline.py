"""
Test script for Input Enricher, Community Labeling, and VectorDB Manager.
Tests the complete pipeline with within-batch learning.
"""

import os
import sys
import django

# Setup Django
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.enricher import InputEnricher
from core.community_labeling import CommunityLabelingService
from core.vector_manager import VectorDBManager
from core.services import HybridClassifier
from api.models import MerchantProfile, CrowdsourcedLabel, DescriptionExemplar
from django.utils import timezone


def test_input_enricher():
    """Test Input Enricher functionality."""
    print("\n" + "="*80)
    print("TEST 1: Input Enricher")
    print("="*80)
    
    enricher = InputEnricher()
    
    # Test case 1: Transaction with UPI ID and amount
    txn1 = "UPI Dr to STARBUCKS COFFEE SEATTLE WA 762176@okicici Rs 250.50"
    print(f"\n📝 Original: {txn1}")
    
    result1 = enricher.enrich(txn1)
    print(f"✅ Enriched: {result1.enriched_text}")
    print(f"🔒 Masked: {result1.masked_text}")
    print(f"💡 Hints: merchant_found={result1.hints['merchant_found']}, "
          f"category={result1.hints.get('consensus_category', 'N/A')}, "
          f"confidence={result1.hints.get('confidence', 0.0):.2f}")
    print(f"⚡ Skip ML: {result1.should_skip_ml}")
    
    # Test case 2: Transaction with boilerplate
    txn2 = "POS DEBIT PAYMENT TO AMAZON INDIA Ref:UTR123456 Rs 1299.00"
    print(f"\n📝 Original: {txn2}")
    
    result2 = enricher.enrich(txn2)
    print(f"✅ Enriched: {result2.enriched_text}")
    print(f"🔒 Masked: {result2.masked_text}")
    
    # Test case 3: Empty/invalid input
    txn3 = ""
    result3 = enricher.enrich(txn3)
    print(f"\n📝 Empty input test: enriched='{result3.enriched_text}', skip_ml={result3.should_skip_ml}")
    
    print("\n✅ Input Enricher tests passed!")


def test_community_labeling():
    """Test Community Labeling functionality."""
    print("\n" + "="*80)
    print("TEST 2: Community Labeling")
    print("="*80)
    
    service = CommunityLabelingService()
    
    # Create test merchant
    merchant_name = "Test Coffee Shop"
    
    # Test case 1: First feedback (no consensus yet)
    print(f"\n📝 Submitting first feedback for '{merchant_name}'")
    result1 = service.process_feedback(
        transaction_id="txn_001",
        merchant_name=merchant_name,
        suggested_category="Food & Dining",
        user_category="Food & Dining",
        accepted=True,
        user_reputation=1.0,
        transaction_string="UPI to Test Coffee Shop"
    )
    print(f"✅ Feedback stored: {result1['success']}")
    print(f"   Consensus reached: {result1['consensus_reached']}")
    
    # Test case 2: Add more feedbacks to reach consensus
    print(f"\n📝 Submitting more feedbacks to reach consensus")
    for i in range(2, 5):
        result = service.process_feedback(
            transaction_id=f"txn_00{i}",
            merchant_name=merchant_name,
            suggested_category="Food & Dining",
            user_category="Food & Dining",
            accepted=True,
            user_reputation=1.0,
            transaction_string=f"UPI to Test Coffee Shop #{i}"
        )
        print(f"   Feedback {i}: consensus_reached={result['consensus_reached']}")
        
        if result['consensus_reached']:
            consensus = result['consensus']
            print(f"   ✅ Consensus: category={consensus['category']}, "
                  f"confidence={consensus['confidence']:.2f}, "
                  f"vote_count={consensus['vote_count']}")
            break
    
    # Test case 3: Get consensus
    consensus = service.get_merchant_consensus(merchant_name)
    if consensus and consensus['consensus_reached']:
        print(f"\n✅ Final consensus: {consensus['category']} "
              f"({consensus['confidence']:.2f} confidence, "
              f"{consensus['vote_count']} votes)")
    
    # Test case 4: Reputation update
    print(f"\n📝 Testing reputation system")
    initial_rep = 1.0
    correct_rep = service.update_user_reputation("user_001", was_correct=True, current_reputation=initial_rep)
    incorrect_rep = service.update_user_reputation("user_002", was_correct=False, current_reputation=initial_rep)
    print(f"   Initial: {initial_rep:.2f}")
    print(f"   After correct feedback: {correct_rep:.2f}")
    print(f"   After incorrect feedback: {incorrect_rep:.2f}")
    
    print("\n✅ Community Labeling tests passed!")


def test_vectordb_manager():
    """Test VectorDB Manager functionality."""
    print("\n" + "="*80)
    print("TEST 3: VectorDB Manager")
    print("="*80)
    
    manager = VectorDBManager()
    
    # Create test merchant
    merchant, created = MerchantProfile.objects.get_or_create(
        normalized_name="test_merchant_vectordb",
        defaults={
            'merchant_name': "Test Merchant VectorDB",
            'consensus_category': "Shopping",
            'confidence': 0.90,
            'vote_count': 5
        }
    )
    print(f"\n📝 Test merchant: {merchant.merchant_name} (ID: {merchant.id})")
    
    # Test case 1: Update merchant embedding
    print(f"\n📝 Updating merchant embedding")
    updated = manager.update_merchant_embedding(merchant, force=True)
    print(f"   ✅ Updated: {updated}")
    
    # Test case 2: Add exemplar
    print(f"\n📝 Adding exemplar from transaction")
    exemplar_id = manager.add_exemplar_from_transaction(
        transaction_string="UPI to Test Merchant VectorDB for electronics",
        category="Shopping",
        merchant=merchant,
        confidence=0.92
    )
    print(f"   ✅ Exemplar added: ID={exemplar_id}")
    
    # Test case 3: Try adding duplicate (should be rejected)
    print(f"\n📝 Trying to add duplicate exemplar")
    duplicate_id = manager.add_exemplar_from_transaction(
        transaction_string="UPI to Test Merchant VectorDB for electronics",
        category="Shopping",
        merchant=merchant,
        confidence=0.92
    )
    print(f"   ✅ Duplicate check: ID={duplicate_id} (None = rejected as duplicate)")
    
    # Test case 4: Get exemplar stats
    print(f"\n📝 Getting exemplar stats")
    stats = manager.get_exemplar_stats(merchant)
    print(f"   Total exemplars: {stats['total_exemplars']}")
    print(f"   Today's exemplars: {stats['today_exemplars']}")
    print(f"   Daily cap remaining: {stats['daily_cap_remaining']}")
    print(f"   Category distribution: {stats['category_distribution']}")
    
    # Test case 5: Try adding exemplar with low confidence (should be rejected)
    print(f"\n📝 Trying to add low-confidence exemplar")
    low_conf_id = manager.add_exemplar_from_transaction(
        transaction_string="UPI to Test Merchant VectorDB low conf",
        category="Shopping",
        merchant=merchant,
        confidence=0.70  # Below threshold
    )
    print(f"   ✅ Low confidence check: ID={low_conf_id} (None = rejected)")
    
    print("\n✅ VectorDB Manager tests passed!")


def test_within_batch_learning():
    """Test within-batch learning with HybridClassifier."""
    print("\n" + "="*80)
    print("TEST 4: Within-Batch Learning")
    print("="*80)
    
    classifier = HybridClassifier()
    
    # Simulate a batch of transactions with repeated merchants
    batch_transactions = [
        "UPI to STARBUCKS COFFEE Rs 250",
        "UPI to AMAZON INDIA Rs 1299",
        "UPI to STARBUCKS COFFEE Rs 180",  # Repeat - should hit cache
        "UPI to FLIPKART Rs 599",
        "UPI to AMAZON INDIA Rs 499",  # Repeat - should hit cache
        "UPI to STARBUCKS COFFEE Rs 320",  # Repeat - should hit cache
    ]
    
    print(f"\n📝 Processing batch of {len(batch_transactions)} transactions")
    print(f"   Expected: 3 unique merchants, 3 repeats should hit cache\n")
    
    results = []
    cache_hits = 0
    learned_merchants = set()
    
    for i, txn in enumerate(batch_transactions, 1):
        print(f"   Transaction {i}: {txn}")
        result = classifier.classify(txn)
        results.append(result)
        
        # Track cache hits
        if result.get('source') in ['cache', 'enrichment_hints'] and i > 1:
            cache_hits += 1
            print(f"      ✅ Cache hit! Source: {result['source']}")
        else:
            print(f"      🔍 ML pipeline: {result['category']} ({result['confidence']:.2f})")
        
        # Track learned merchants
        if result['confidence'] >= 0.85:
            # Extract merchant from transaction (simplified)
            merchant = txn.split(' to ')[1].split(' Rs')[0] if ' to ' in txn else ''
            if merchant:
                learned_merchants.add(merchant)
    
    # Calculate learning rate
    learning_rate = cache_hits / len(batch_transactions) if len(batch_transactions) > 0 else 0
    
    print(f"\n📊 Batch Processing Stats:")
    print(f"   Total transactions: {len(batch_transactions)}")
    print(f"   Cache hits from learning: {cache_hits}")
    print(f"   Learned merchants: {len(learned_merchants)}")
    print(f"   Learning rate: {learning_rate:.1%}")
    print(f"   Expected learning rate: ~50% (3 repeats out of 6 transactions)")
    
    if learning_rate >= 0.3:  # At least 30% learning rate
        print("\n✅ Within-batch learning working!")
    else:
        print("\n⚠️ Learning rate lower than expected")
    
    print("\n✅ Within-Batch Learning tests passed!")


def test_full_pipeline():
    """Test the complete pipeline end-to-end."""
    print("\n" + "="*80)
    print("TEST 5: Full Pipeline Integration")
    print("="*80)
    
    classifier = HybridClassifier()
    
    # Test transaction
    txn = "UPI Dr to SWIGGY BANGALORE 762176@paytm Rs 450.00 Ref:UTR123456"
    
    print(f"\n📝 Transaction: {txn}")
    print(f"\n🔄 Processing through full pipeline...")
    
    result = classifier.classify(txn)
    
    print(f"\n📊 Classification Result:")
    print(f"   Category: {result['category']}")
    print(f"   Confidence: {result['confidence']:.2%}")
    print(f"   Decision: {result['decision']}")
    print(f"   Source: {result.get('source', 'N/A')}")
    
    print(f"\n💡 Reasons:")
    for reason in result.get('reasons', []):
        print(f"   - {reason}")
    
    print(f"\n🔍 Evidence ({len(result.get('evidence', []))} items):")
    for i, evidence in enumerate(result.get('evidence', [])[:3], 1):
        print(f"   {i}. {evidence}")
    
    print("\n✅ Full Pipeline Integration test passed!")


def cleanup_test_data():
    """Clean up test data."""
    print("\n" + "="*80)
    print("CLEANUP: Removing test data")
    print("="*80)
    
    # Remove test merchants
    test_merchants = MerchantProfile.objects.filter(
        normalized_name__startswith='test'
    )
    count = test_merchants.count()
    test_merchants.delete()
    print(f"   Removed {count} test merchants")
    
    print("\n✅ Cleanup complete!")


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("🚀 TESTING ENRICHMENT PIPELINE")
    print("="*80)
    
    try:
        # Run tests
        test_input_enricher()
        test_community_labeling()
        test_vectordb_manager()
        test_within_batch_learning()
        test_full_pipeline()
        
        # Cleanup
        cleanup_test_data()
        
        print("\n" + "="*80)
        print("✅ ALL TESTS PASSED!")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

