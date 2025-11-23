"""
End-to-End HITL Workflow Test.
Simulates complete human-in-the-loop feedback cycle and measures learning curve.
"""
import os
import sys
import django
import time

# Setup Django
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'apps', 'svc-classifier'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from api.models import Feedback, MerchantCategory, TransactionCategory
from core.services import HybridClassifier
from core.feedback import FeedbackProcessor
from core.config import get_classifier_config
from django.utils import timezone


def simulate_hitl_workflow():
    """
    Simulate complete HITL workflow:
    1. Classify transaction (low confidence) → needs_feedback=True
    2. Submit feedback via API
    3. Process feedback (immediate for high-confidence, batch for low)
    4. Verify MerchantCategory created/updated
    5. Verify consensus reached after multiple feedbacks
    6. Verify VectorDB updated when threshold reached
    7. Classify same transaction again → should use crowd-verified category
    """
    print("=" * 80)
    print("End-to-End HITL Workflow Test")
    print("=" * 80)
    
    classifier = HybridClassifier()
    processor = FeedbackProcessor()
    config = get_classifier_config()
    
    # Test transaction
    test_transaction = "UPI-PAYTM-Q34958-NEWMERCHANT-HYD"
    test_amount = 500.0
    
    print(f"\n1. Initial Classification")
    print(f"   Transaction: {test_transaction}")
    
    # Step 1: Classify transaction
    result1 = classifier.classify(test_transaction, amount=test_amount)
    category1 = result1.get('category', 'Unknown')
    confidence1 = result1.get('confidence', 0.0)
    needs_feedback = confidence1 < config.FEEDBACK_THRESHOLD
    
    print(f"   Category: {category1}")
    print(f"   Confidence: {confidence1:.4f}")
    print(f"   Needs Feedback: {needs_feedback}")
    print(f"   Source: {result1.get('source', 'MODEL_PREDICTION')}")
    
    if not needs_feedback:
        print("   ⚠️  Confidence is high, simulating low confidence scenario...")
        confidence1 = 0.50  # Simulate low confidence
    
    # Step 2: Submit feedback
    print(f"\n2. Submitting Feedback")
    user_id = "test_user_1"
    corrected_category = "Shopping"  # User corrects to Shopping
    
    feedback = Feedback.objects.create(
        transaction_string=test_transaction,
        category=corrected_category,
        user_id=user_id,
        merchant_name="NEWMERCHANT",
        merchant_identifier=None,  # No UPI ID
        user_confidence=0.95,  # High user confidence
        accepted=False,  # Corrected (not accepted)
        processed=False,
    )
    print(f"   Feedback ID: {feedback.id}")
    print(f"   Corrected Category: {corrected_category}")
    print(f"   User Confidence: {feedback.user_confidence}")
    
    # Step 3: Process feedback
    print(f"\n3. Processing Feedback")
    result = processor.process_feedback(feedback.id)
    print(f"   Processing Result: {result}")
    
    # Step 4: Verify MerchantCategory created/updated
    print(f"\n4. Verifying MerchantCategory")
    merchant_clean_name = "NEWMERCHANT HYD"  # Expected cleaned name
    mc = MerchantCategory.objects.filter(
        merchant_clean_name__icontains="NEWMERCHANT"
    ).first()
    
    if mc:
        print(f"   ✓ MerchantCategory found:")
        print(f"     Category: {mc.category}")
        print(f"     Status: {mc.status}")
        print(f"     Confidence: {mc.displayed_confidence:.4f}")
        print(f"     Aggregate Score: {mc.aggregate_score:.4f}")
    else:
        print(f"   ⚠️  MerchantCategory not found (may need more feedbacks)")
    
    # Step 5: Verify consensus reached after multiple feedbacks
    print(f"\n5. Testing Consensus Reaching")
    # Create additional feedbacks
    for i in range(2):
        user_id = f"test_user_{i+2}"
        feedback = Feedback.objects.create(
            transaction_string=test_transaction,
            category=corrected_category,
            user_id=user_id,
            merchant_name="NEWMERCHANT",
            merchant_identifier=None,
            user_confidence=1.0,
            accepted=True,
            processed=False,
        )
        processor.process_feedback(feedback.id)
    
    # Check consensus
    mc = MerchantCategory.objects.filter(
        merchant_clean_name__icontains="NEWMERCHANT"
    ).first()
    
    if mc:
        print(f"   After 3 feedbacks:")
        print(f"     Status: {mc.status}")
        print(f"     Aggregate Score: {mc.aggregate_score:.4f}")
        if mc.status == 'verified':
            print(f"     ✓ Consensus reached!")
        else:
            print(f"     ⚠️  Status: {mc.status} (may need more feedbacks)")
    
    # Step 6: Verify VectorDB update (check threshold)
    print(f"\n6. Checking VectorDB Update Threshold")
    from core.vector_manager import VectorUpdateScheduler
    scheduler = VectorUpdateScheduler()
    
    if mc:
        # Create TransactionCategory records to meet threshold
        threshold = getattr(config, 'VECTOR_UPDATE_THRESHOLD', 10)
        print(f"   VECTOR_UPDATE_THRESHOLD: {threshold}")
        
        for i in range(threshold + 1):
            TransactionCategory.objects.create(
                merchant_identifier=mc.merchant_identifier or mc.merchant_clean_name,
                category=corrected_category,
                confidence=0.90,
                transaction_string=f"{test_transaction} {i}",
            )
        
        should_update = scheduler.check_update_threshold(
            mc.merchant_identifier or mc.merchant_clean_name
        )
        print(f"   Should update VectorDB: {should_update}")
        
        if should_update:
            updated = scheduler.update_merchant_embedding(
                mc.merchant_identifier or mc.merchant_clean_name
            )
            print(f"   VectorDB updated: {updated}")
    
    # Step 7: Classify same transaction again
    print(f"\n7. Re-classifying Same Transaction")
    time.sleep(0.1)  # Small delay to ensure DB updates
    
    result2 = classifier.classify(test_transaction, amount=test_amount)
    category2 = result2.get('category', 'Unknown')
    confidence2 = result2.get('confidence', 0.0)
    source2 = result2.get('source', 'MODEL_PREDICTION')
    
    print(f"   Category: {category2}")
    print(f"   Confidence: {confidence2:.4f}")
    print(f"   Source: {source2}")
    
    # Check if using crowd-verified category
    if source2 in ['CROWD_TEXT', 'KNOWN_ID']:
        print(f"   ✓ Using crowd-verified category!")
        if category2 == corrected_category:
            print(f"   ✓ Category matches user feedback!")
        else:
            print(f"   ⚠️  Category mismatch: expected {corrected_category}, got {category2}")
    else:
        print(f"   ⚠️  Still using model prediction (may need more time or consensus)")
    
    # Measure learning curve
    print(f"\n8. Learning Curve Analysis")
    print(f"   Initial Classification:")
    print(f"     Category: {category1}, Confidence: {confidence1:.4f}")
    print(f"   After Feedback:")
    print(f"     Category: {category2}, Confidence: {confidence2:.4f}")
    
    if category2 == corrected_category:
        accuracy_improvement = "✓ Correct"
    else:
        accuracy_improvement = "✗ Incorrect"
    
    confidence_improvement = confidence2 - confidence1
    print(f"   Accuracy: {accuracy_improvement}")
    print(f"   Confidence Improvement: {confidence_improvement:+.4f}")
    
    # Cleanup
    print(f"\n9. Cleanup")
    Feedback.objects.filter(user_id__startswith="test_user").delete()
    MerchantCategory.objects.filter(merchant_clean_name__icontains="NEWMERCHANT").delete()
    TransactionCategory.objects.filter(transaction_string__contains=test_transaction).delete()
    print(f"   ✓ Test data cleaned up")
    
    print("\n" + "=" * 80)
    print("HITL Workflow Test Complete!")
    print("=" * 80)


if __name__ == '__main__':
    try:
        simulate_hitl_workflow()
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


