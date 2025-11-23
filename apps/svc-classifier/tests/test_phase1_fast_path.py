"""
Test script for Phase 1.1: Database Schema & Fast Path
Run this after migrations to verify everything works.
"""
import os
import django

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from api.models import MerchantProfile
from core.cache import CacheManager
from core.utils import normalize_merchant_name
from core.services import FastPathClassifier

def test_database_schema():
    """Test that all models are created correctly."""
    print("✓ Testing database schema...")
    
    # Create a test merchant
    merchant = MerchantProfile.objects.create(
        merchant_name="STARBUCKS",
        normalized_name="starbucks",
        consensus_category="Food & Dining",
        confidence=0.95,
        vote_count=10
    )
    print(f"  Created merchant: {merchant}")
    
    # Query it back
    found = MerchantProfile.objects.get(normalized_name="starbucks")
    assert found.consensus_category == "Food & Dining"
    print(f"  Retrieved merchant: {found}")
    
    # Clean up
    merchant.delete()
    print("  ✓ Database schema working!")

def test_cache():
    """Test Redis caching."""
    print("\n✓ Testing Redis cache...")
    
    cache = CacheManager()
    
    # Set a merchant category
    cache.set_merchant_category(
        normalized_name="test_merchant",
        category="Shopping",
        confidence=0.90,
        vote_count=5
    )
    print("  Set cache entry")
    
    # Get it back
    result = cache.get_merchant_category("test_merchant")
    assert result is not None
    assert result['category'] == "Shopping"
    assert result['confidence'] == 0.90
    print(f"  Retrieved from cache: {result}")
    
    # Invalidate
    cache.invalidate_merchant("test_merchant")
    result = cache.get_merchant_category("test_merchant")
    assert result is None
    print("  ✓ Cache working!")

def test_normalization():
    """Test merchant name normalization."""
    print("\n✓ Testing normalization...")
    
    tests = [
        ("STARBUCKS COFFEE", "starbucks coffee"),
        ("UPI-PAYTM-STARBUCKS", "starbucks"),
        ("  Starbucks  ", "starbucks"),
        ("POS AMAZON.COM", "amazon com"),
    ]
    
    for input_name, expected in tests:
        result = normalize_merchant_name(input_name)
        assert result == expected, f"Expected '{expected}', got '{result}'"
        print(f"  '{input_name}' → '{result}' ✓")
    
    print("  ✓ Normalization working!")

def test_fast_path_classifier():
    """Test FastPathClassifier with database lookup."""
    print("\n✓ Testing FastPathClassifier...")
    
    # Create a test merchant
    merchant = MerchantProfile.objects.create(
        merchant_name="AMAZON",
        normalized_name="amazon",
        consensus_category="Shopping",
        confidence=0.92,
        vote_count=15
    )
    print(f"  Created test merchant: {merchant}")
    
    # Test classification
    classifier = FastPathClassifier()
    result = classifier.classify("AMAZON.COM SEATTLE WA")
    
    print(f"  Classification result:")
    print(f"    Category: {result['category']}")
    print(f"    Confidence: {result['confidence']}")
    print(f"    Source: {result['source']}")
    print(f"    Reasons: {result['reasons']}")
    
    assert result['category'] == "Shopping"
    assert result['source'] in ['database', 'cache']
    
    # Test again (should hit cache)
    result2 = classifier.classify("AMAZON.COM SEATTLE WA")
    assert result2['source'] == 'cache'
    print(f"  Second call hit cache: {result2['source']} ✓")
    
    # Clean up
    merchant.delete()
    print("  ✓ FastPathClassifier working!")

def test_unknown_merchant():
    """Test fallback to mock classifier for unknown merchants."""
    print("\n✓ Testing unknown merchant fallback...")
    
    classifier = FastPathClassifier()
    result = classifier.classify("UNKNOWN MERCHANT XYZ")
    
    print(f"  Classification result for unknown merchant:")
    print(f"    Category: {result['category']}")
    print(f"    Source: {result['source']}")
    
    assert result['source'] == 'ml_pipeline'
    print("  ✓ Fallback to ML pipeline working!")

if __name__ == '__main__':
    print("=" * 60)
    print("Phase 1.1 Test Suite")
    print("=" * 60)
    
    try:
        test_database_schema()
        test_cache()
        test_normalization()
        test_fast_path_classifier()
        test_unknown_merchant()
        
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED!")
        print("=" * 60)
        print("\nPhase 1.1 is complete and working correctly.")
        print("Ready to proceed to Phase 1.2 (ML Models).")
        
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()

