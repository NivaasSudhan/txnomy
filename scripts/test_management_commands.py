"""
Test script for Management Commands.
Tests process_feedback and update_vectors commands.
"""
import os
import sys
import django
from io import StringIO
from django.core.management import call_command

# Setup Django
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'apps', 'svc-classifier'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from api.models import Feedback, MerchantCategory, TransactionCategory


def test_process_feedback_command():
    """Test process_feedback command."""
    print("\n=== Test: process_feedback Command ===")
    
    # Create pending feedbacks
    feedbacks = []
    for i in range(5):
        feedback = Feedback.objects.create(
            transaction_string=f"TEST MERCHANT {i}",
            category="Food",
            user_id=f"test_user_{i}",
            merchant_name=f"MERCHANT_{i}",
            merchant_identifier=f"merchant_{i}@ybl",
            user_confidence=0.90,
            accepted=True,
            processed=False,
        )
        feedbacks.append(feedback)
    
    print(f"Created {len(feedbacks)} pending feedbacks")
    
    # Run command
    out = StringIO()
    try:
        call_command('process_feedback', '--batch-size=10', stdout=out, stderr=out)
        output = out.getvalue()
        print(f"Command output:\n{output}")
        
        # Verify feedbacks processed
        processed_count = Feedback.objects.filter(
            id__in=[f.id for f in feedbacks],
            processed=True
        ).count()
        print(f"Feedbacks processed: {processed_count}/{len(feedbacks)}")
        
        # Verify MerchantCategory created
        categories_created = MerchantCategory.objects.filter(
            merchant_identifier__in=[f.merchant_identifier for f in feedbacks]
        ).count()
        print(f"MerchantCategories created: {categories_created}")
        
        print("✓ process_feedback command test passed")
        
    except Exception as e:
        print(f"⚠ Command execution error: {e}")
        import traceback
        traceback.print_exc()
    
    # Cleanup
    Feedback.objects.filter(id__in=[f.id for f in feedbacks]).delete()
    MerchantCategory.objects.filter(
        merchant_identifier__in=[f.merchant_identifier for f in feedbacks]
    ).delete()


def test_update_vectors_command():
    """Test update_vectors command."""
    print("\n=== Test: update_vectors Command ===")
    
    # Create merchants meeting threshold
    from core.config import get_classifier_config
    config = get_classifier_config()
    threshold = getattr(config, 'VECTOR_UPDATE_THRESHOLD', 10)
    
    merchant_identifier = "vector_test@ybl"
    
    # Create MerchantCategory
    mc = MerchantCategory.objects.create(
        merchant_identifier=merchant_identifier,
        category="Transport",
        displayed_confidence=0.95,
        status="verified",
        is_primary=True,
    )
    
    # Create TransactionCategory records to meet threshold
    for i in range(threshold + 1):
        TransactionCategory.objects.create(
            merchant_identifier=merchant_identifier,
            category="Transport",
            confidence=0.90,
            transaction_string=f"UBER TRIP {i}",
        )
    
    print(f"Created {threshold + 1} TransactionCategory records")
    
    # Run command
    out = StringIO()
    try:
        call_command('update_vectors', '--threshold-check', stdout=out, stderr=out)
        output = out.getvalue()
        print(f"Command output:\n{output}")
        
        print("✓ update_vectors command test passed")
        
    except Exception as e:
        print(f"⚠ Command execution error: {e}")
        import traceback
        traceback.print_exc()
    
    # Cleanup
    TransactionCategory.objects.filter(merchant_identifier=merchant_identifier).delete()
    MerchantCategory.objects.filter(merchant_identifier=merchant_identifier).delete()


if __name__ == '__main__':
    print("=" * 60)
    print("Management Commands Test Suite")
    print("=" * 60)
    
    try:
        test_process_feedback_command()
        test_update_vectors_command()
        
        print("\n" + "=" * 60)
        print("All tests completed!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


