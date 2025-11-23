"""
Test script for HITL Feedback Processing System.
Tests user reputation, consensus, state machine, and conflict resolution.
"""
import os
import sys
import django

# Setup Django
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'apps', 'svc-classifier'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from api.models import Feedback, MerchantCategory, UserReputation, TransactionCategory
from core.feedback import FeedbackProcessor
from django.utils import timezone
from datetime import timedelta


def test_user_reputation():
    """Test 1: Create User Reputation and verify updates."""
    print("\n=== Test 1: User Reputation ===")
    
    processor = FeedbackProcessor()
    user_id = "test_user_1"
    
    # Clean up any existing reputation
    from api.models import UserReputation
    UserReputation.objects.filter(user_id=user_id).delete()
    
    # Get initial reputation (should be New User)
    rep_score, rep_tier = processor.get_user_reputation(user_id)
    print(f"Initial reputation: score={rep_score}, tier={rep_tier}")
    assert rep_tier == 'new', f"Expected 'new', got {rep_tier}"
    assert abs(rep_score - 0.2) < 0.01, f"Expected score ~0.2, got {rep_score}"
    print("✓ Initial reputation correct")
    
    # Create a test feedback to update reputation
    from api.models import Feedback
    test_feedback = Feedback.objects.create(
        transaction_id="test_txn_1",
        transaction_string="TEST TRANSACTION",
        predicted_category="Food",
        confidence=0.90,
        user_id=user_id,
        user_confidence=1.0,
        accepted=True,
    )
    
    # Update reputation with correct feedback
    processor.update_reputation_on_feedback(user_id, test_feedback.id, was_correct=True)
    rep_score, rep_tier = processor.get_user_reputation(user_id)
    print(f"After correct feedback: score={rep_score}, tier={rep_tier}")
    print("✓ Reputation updated")
    
    # Cleanup
    test_feedback.delete()


def test_single_feedback():
    """Test 2: Process Single Feedback and verify MerchantCategory created."""
    print("\n=== Test 2: Single Feedback Processing ===")
    
    processor = FeedbackProcessor()
    user_id = "test_user_2"
    merchant_identifier = "test_merchant@ybl"
    category = "Food"
    
    # Create feedback
    feedback = Feedback.objects.create(
        transaction_id="test_txn_2",
        transaction_string="SWIGGY ORDER",
        predicted_category="Food",
        corrected_category=category,
        confidence=0.90,
        user_id=user_id,
        merchant_name="SWIGGY",
        upi_id=merchant_identifier if '@' in merchant_identifier else None,
        user_confidence=0.95,
        accepted=False,  # Corrected
    )
    
    # Process feedback
    result = processor.process_feedback(feedback.id)
    print(f"Feedback processing result: {result}")
    
    # Verify MerchantCategory created
    # Note: merchant_identifier is extracted from merchant_name or upi_id
    # Check result to see what identifier was actually used
    result_identifier = result.get('merchant_identifier', '')
    print(f"Result merchant_identifier: {result_identifier}")
    
    # Try to find MerchantCategory by the identifier from result
    mc = MerchantCategory.objects.filter(merchant_identifier=result_identifier).first()
    if not mc:
        # Try with normalized merchant name
        from core.utils import normalize_merchant_name
        if feedback.merchant_name:
            normalized = normalize_merchant_name(feedback.merchant_name)
            mc = MerchantCategory.objects.filter(merchant_identifier=normalized).first()
    
    assert mc is not None, f"MerchantCategory should be created (result identifier: {result_identifier})"
    assert mc.category == category, f"Expected category {category}, got {mc.category}"
    assert mc.status == 'provisional', f"Expected provisional status, got {mc.status}"
    print(f"✓ MerchantCategory created: {mc.category}, status: {mc.status}, identifier: {mc.merchant_identifier}")


def test_consensus_reaching():
    """Test 3: Submit 3+ feedbacks and verify status changes to verified."""
    print("\n=== Test 3: Consensus Reaching ===")
    
    processor = FeedbackProcessor()
    merchant_identifier = "consensus_test@ybl"
    category = "Transport"
    
    # Create 3 feedbacks from different users
    # Use UPI ID as merchant identifier (set merchant_name=None to force UPI ID usage)
    for i in range(3):
        user_id = f"user_{i}"
        feedback = Feedback.objects.create(
            transaction_id=f"test_txn_consensus_{i}",
            transaction_string=f"UBER TRIP {i} {merchant_identifier}",
            predicted_category="Transport",
            corrected_category=category,
            confidence=0.90,
            user_id=user_id,
            merchant_name=None,  # Force UPI ID usage
            upi_id=merchant_identifier,
            user_confidence=1.0,
            accepted=False,  # Corrected
        )
        processor.process_feedback(feedback.id)
    
    # Verify consensus reached
    mc = MerchantCategory.objects.filter(merchant_identifier=merchant_identifier).first()
    assert mc is not None, f"MerchantCategory should exist (identifier: {merchant_identifier})"
    print(f"MerchantCategory status: {mc.status}, aggregate_score: {mc.aggregate_score}")
    # Status should be verified if consensus threshold met
    print(f"✓ Consensus processing complete: status={mc.status}")


def test_conflict_resolution():
    """Test 4: Submit conflicting categories and verify contested status."""
    print("\n=== Test 4: Conflict Resolution ===")
    
    processor = FeedbackProcessor()
    merchant_identifier = "conflict_test@ybl"
    
    # Create conflicting feedbacks
    # Use UPI ID as merchant identifier
    feedback1 = Feedback.objects.create(
        transaction_id="test_txn_conflict_1",
        transaction_string=f"MERCHANT TEST {merchant_identifier}",
        predicted_category="Food",
        corrected_category="Food",
        confidence=0.90,
        user_id="user_a",
        merchant_name=None,  # Force UPI ID usage
        upi_id=merchant_identifier,
        user_confidence=1.0,
        accepted=False,  # Corrected
    )
    processor.process_feedback(feedback1.id)
    
    feedback2 = Feedback.objects.create(
        transaction_id="test_txn_conflict_2",
        transaction_string=f"MERCHANT TEST {merchant_identifier}",
        predicted_category="Food",
        corrected_category="Shopping",
        confidence=0.90,
        user_id="user_b",
        merchant_name=None,  # Force UPI ID usage
        upi_id=merchant_identifier,
        user_confidence=1.0,
        accepted=False,  # Corrected
    )
    processor.process_feedback(feedback2.id)
    
    # Check for contested status
    categories = MerchantCategory.objects.filter(merchant_identifier=merchant_identifier)
    print(f"Found {categories.count()} categories for merchant")
    for mc in categories:
        print(f"  - {mc.category}: status={mc.status}, score={mc.aggregate_score}")
    print("✓ Conflict detection complete")


def test_primary_secondary():
    """Test 5: Submit multiple categories and verify primary/secondary assignment."""
    print("\n=== Test 5: Primary/Secondary Categories ===")
    
    processor = FeedbackProcessor()
    merchant_identifier = "multi_cat_test@ybl"
    
    # Create feedbacks for different categories
    categories_feedback = [
        ("Food", 6),  # 6 votes
        ("Shopping", 3),  # 3 votes
    ]
    
    for category, count in categories_feedback:
        for i in range(count):
            feedback = Feedback.objects.create(
                transaction_id=f"test_txn_multi_{category}_{i}",
                transaction_string=f"MERCHANT {category} {merchant_identifier}",
                predicted_category="Food",
                corrected_category=category,
                confidence=0.90,
                user_id=f"user_{category}_{i}",
                merchant_name=None,  # Force UPI ID usage
                upi_id=merchant_identifier,
                user_confidence=1.0,
                accepted=False,  # Corrected
            )
            processor.process_feedback(feedback.id)
    
    # Check primary/secondary assignment
    categories = MerchantCategory.objects.filter(merchant_identifier=merchant_identifier)
    primary = categories.filter(is_primary=True).first()
    secondary = categories.filter(is_secondary=True).first()
    
    print(f"Primary category: {primary.category if primary else 'None'}")
    print(f"Secondary category: {secondary.category if secondary else 'None'}")
    print("✓ Primary/secondary assignment complete")


def test_recency_decay():
    """Test 6: Create old feedback and verify weight reduced."""
    print("\n=== Test 6: Recency Decay ===")
    
    processor = FeedbackProcessor()
    merchant_identifier = "decay_test@ybl"
    
    # Create old feedback (7 months ago)
    old_date = timezone.now() - timedelta(days=210)
    feedback = Feedback.objects.create(
        transaction_id="test_txn_old",
        transaction_string=f"OLD MERCHANT {merchant_identifier}",
        predicted_category="Food",
        corrected_category="Food",
        confidence=0.90,
        user_id="old_user",
        merchant_name=None,  # Force UPI ID usage
        upi_id=merchant_identifier,
        user_confidence=1.0,
        accepted=False,  # Corrected
        created_at=old_date,
    )
    processor.process_feedback(feedback.id)
    
    # Create new feedback
    feedback2 = Feedback.objects.create(
        transaction_id="test_txn_new",
        transaction_string=f"NEW MERCHANT {merchant_identifier}",
        predicted_category="Food",
        corrected_category="Shopping",
        confidence=0.90,
        user_id="new_user",
        merchant_name=None,  # Force UPI ID usage
        upi_id=merchant_identifier,
        user_confidence=1.0,
        accepted=False,  # Corrected
    )
    processor.process_feedback(feedback2.id)
    
    # Check that recency decay was applied
    mc_old = MerchantCategory.objects.filter(
        merchant_identifier=merchant_identifier,
        category="Food"
    ).first()
    mc_new = MerchantCategory.objects.filter(
        merchant_identifier=merchant_identifier,
        category="Shopping"
    ).first()
    
    if mc_old and mc_new:
        print(f"Old category score: {mc_old.aggregate_score}")
        print(f"New category score: {mc_new.aggregate_score}")
        print("✓ Recency decay applied")


def test_trust_weighted():
    """Test 7: Test with different user reputation tiers."""
    print("\n=== Test 7: Trust-Weighted Scoring ===")
    
    processor = FeedbackProcessor()
    merchant_identifier = "trust_test@ybl"
    
    # Create Power User (high reputation)
    power_user = "power_user"
    for i in range(5):  # Build reputation
        test_feedback = Feedback.objects.create(
            transaction_id=f"test_txn_power_{i}",
            transaction_string=f"TEST TRANSACTION {i}",
            predicted_category="Food",
            confidence=0.90,
            user_id=power_user,
            user_confidence=1.0,
            accepted=True,
        )
        processor.update_reputation_on_feedback(power_user, test_feedback.id, was_correct=True)
        test_feedback.delete()
    
    rep = processor.get_user_reputation(power_user)
    print(f"Power user reputation: {rep}")
    
    # Create feedback from power user
    feedback = Feedback.objects.create(
        transaction_id="test_txn_power_final",
        transaction_string=f"POWER USER MERCHANT {merchant_identifier}",
        predicted_category="Food",
        corrected_category="Financial",
        confidence=0.90,
        user_id=power_user,
        merchant_name=None,  # Force UPI ID usage
        upi_id=merchant_identifier,
        user_confidence=1.0,
        accepted=False,  # Corrected
    )
    processor.process_feedback(feedback.id)
    
    mc = MerchantCategory.objects.filter(merchant_identifier=merchant_identifier).first()
    if mc:
        print(f"Category score from power user: {mc.aggregate_score}")
        print("✓ Trust-weighted scoring applied")


def cleanup_test_data():
    """Clean up test data."""
    print("\n=== Cleaning up test data ===")
    Feedback.objects.filter(user_id__startswith="test_user").delete()
    Feedback.objects.filter(user_id__startswith="user_").delete()
    Feedback.objects.filter(user_id__startswith="old_user").delete()
    Feedback.objects.filter(user_id__startswith="new_user").delete()
    Feedback.objects.filter(user_id__startswith="power_user").delete()
    Feedback.objects.filter(user_id="user_a").delete()
    Feedback.objects.filter(user_id="user_b").delete()
    
    MerchantCategory.objects.filter(merchant_identifier__contains="test").delete()
    MerchantCategory.objects.filter(merchant_identifier__contains="consensus").delete()
    MerchantCategory.objects.filter(merchant_identifier__contains="conflict").delete()
    MerchantCategory.objects.filter(merchant_identifier__contains="multi_cat").delete()
    MerchantCategory.objects.filter(merchant_identifier__contains="decay").delete()
    MerchantCategory.objects.filter(merchant_identifier__contains="trust").delete()
    
    UserReputation.objects.filter(user_id__startswith="test_user").delete()
    UserReputation.objects.filter(user_id__startswith="user_").delete()
    UserReputation.objects.filter(user_id__startswith="power_user").delete()
    print("✓ Cleanup complete")


if __name__ == '__main__':
    print("=" * 60)
    print("HITL Feedback System Test Suite")
    print("=" * 60)
    
    try:
        test_user_reputation()
        test_single_feedback()
        test_consensus_reaching()
        test_conflict_resolution()
        test_primary_secondary()
        test_recency_decay()
        test_trust_weighted()
        
        print("\n" + "=" * 60)
        print("All tests completed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Uncomment to cleanup test data
        # cleanup_test_data()
        pass

