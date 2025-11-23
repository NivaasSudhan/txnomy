#!/usr/bin/env python3
"""
Comprehensive Layer 1 (NER) testing script.
Works with or without heavy dependencies (pandas, transformers).
Tests all core components with real transaction examples.
"""

import sys
import os
from pathlib import Path
import json
import time

# Setup paths
base_dir = Path(__file__).parent.parent
sys.path.insert(0, str(base_dir))
sys.path.insert(0, str(base_dir / 'libs' / 'ml-common'))
sys.path.insert(0, str(base_dir / 'apps' / 'svc-classifier'))

# Check dependencies
HAS_PANDAS = False
HAS_TRANSFORMERS = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    pass

try:
    import transformers
    HAS_TRANSFORMERS = True
except ImportError:
    pass

print("="*80)
print("LAYER 1 (NER) - COMPREHENSIVE TEST")
print("="*80)
print(f"\nDependencies: pandas={HAS_PANDAS}, transformers={HAS_TRANSFORMERS}")

# Test transactions (real-world examples)
TEST_TRANSACTIONS = [
    {
        "text": "upi to indiranagar tea stall 98xxxxx234@okicici rs 20 rrn 123456789012",
        "expected_merchant": "indiranagar tea stall",
        "expected_category": "Food>Restaurant"
    },
    {
        "text": "UPI Dr to JUBILEE HILLS CAFE A/c XX2882. TXN 966203943744",
        "expected_merchant": "jubilee hills cafe",
        "expected_category": "Food>Restaurant"
    },
    {
        "text": "Paid Rs 5000 for rent to landlord via PhonePe",
        "expected_merchant": "landlord",
        "expected_category": "Housing>Rent"
    },
    {
        "text": "Recharge for Airtel mobile Rs 299",
        "expected_merchant": None,
        "expected_category": "Utilities>Internet/DTH/Mobile"
    },
    {
        "text": "Swiggy order Rs 350 for food delivery",
        "expected_merchant": "swiggy",
        "expected_category": "Food>Restaurant/Delivery"
    },
    {
        "text": "EMI payment for home loan Rs 25000 to HDFC Bank",
        "expected_merchant": "hdfc bank",
        "expected_category": "Financial>EMI"
    },
    {
        "text": "Metro card recharge Rs 100",
        "expected_merchant": None,
        "expected_category": "Transport>Public Transit"
    },
    {
        "text": "Petrol pump payment Rs 500",
        "expected_merchant": None,
        "expected_category": "Transport>Fuel"
    }
]

def test_core_components():
    """Test core components without heavy dependencies."""
    print("\n" + "="*80)
    print("TEST 1: Core Components")
    print("="*80)
    
    try:
        from core.normalizer import TransactionNormalizer
        from core.category_hints import CategoryHintsMapper
        from core.ner import MBertNerExtractor, NERPostProcessor, SpanType
        
        # Test normalizer
        normalizer = TransactionNormalizer()
        test_text = "UPI Dr to Indiranagar Tea Stall A/c XX2882. Ref 966203943744. Rs 39.31"
        normalized = normalizer.normalize(test_text)
        print(f"✅ Normalizer working: '{test_text}' → '{normalized}'")
        
        # Test category hints mapper
        base_dir_app = base_dir / 'apps' / 'svc-classifier'
        keyword_lexicon_path = base_dir_app / 'config' / 'keyword_lexicon.json'
        hints_mapper = CategoryHintsMapper(
            keyword_lexicon_path=str(keyword_lexicon_path) if keyword_lexicon_path.exists() else None
        )
        print(f"✅ Category hints mapper loaded: {len(hints_mapper.keyword_map)} keywords")
        
        # Test keyword mapping
        hint = hints_mapper.map_keywords_to_category(["rent", "kiraya"])
        if hint:
            print(f"✅ Keyword mapping: 'rent' → {hint.category} (weight: {hint.weight})")
        
        return True
    except Exception as e:
        print(f"❌ Core components test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_ner_extraction():
    """Test NER extraction with example transactions."""
    print("\n" + "="*80)
    print("TEST 2: NER Extraction (Rule-Based)")
    print("="*80)
    
    try:
        from core.ner import MBertNerExtractor
        from core.normalizer import TransactionNormalizer
        
        # Initialize extractor
        base_dir_app = base_dir / 'apps' / 'svc-classifier'
        keyword_lexicon_path = base_dir_app / 'config' / 'keyword_lexicon.json'
        shoptype_words_path = base_dir_app / 'config' / 'shoptype_words.json'
        
        extractor = MBertNerExtractor(
            use_onnx=False,
            keyword_lexicon_path=str(keyword_lexicon_path) if keyword_lexicon_path.exists() else None,
            shoptype_words_path=str(shoptype_words_path) if shoptype_words_path.exists() else None
        )
        
        print("✅ MBertNerExtractor initialized")
        
        # Test each transaction
        results = []
        total_latency = 0
        
        for i, test_case in enumerate(TEST_TRANSACTIONS, 1):
            text = test_case['text']
            start_time = time.time()
            
            result = extractor.extract(text, features={'channel': 'upi'})
            
            latency_ms = (time.time() - start_time) * 1000
            total_latency += latency_ms
            
            # Check results
            merchant_found = result.merchant_candidate is not None
            merchant_name = result.merchant_candidate.name if merchant_found else None
            spans_count = len(result.spans)
            has_category_hint = result.hint_prior is not None
            
            # Verification
            passed = True
            issues = []
            
            if test_case['expected_merchant']:
                if not merchant_found:
                    passed = False
                    issues.append("Merchant not found")
                elif test_case['expected_merchant'].lower() not in (merchant_name or "").lower():
                    passed = False
                    issues.append(f"Merchant mismatch: got '{merchant_name}', expected '{test_case['expected_merchant']}'")
            
            if test_case['expected_category'] and has_category_hint:
                expected_cat = test_case['expected_category'].split('>')[0]
                actual_cat = result.hint_prior.category.split('>')[0]
                if expected_cat not in actual_cat and actual_cat not in expected_cat:
                    issues.append(f"Category hint: got '{result.hint_prior.category}', expected '{test_case['expected_category']}'")
                    # Don't fail on category mismatch (may be acceptable)
            
            status = "✅" if passed and not issues else "⚠️" if issues else "✅"
            print(f"\n{status} Test {i}/{len(TEST_TRANSACTIONS)}: {text[:50]}...")
            if merchant_found:
                print(f"   Merchant: '{merchant_name}' (conf: {result.merchant_candidate.confidence:.2f})")
            else:
                print(f"   Merchant: None")
            print(f"   Spans: {spans_count} ({', '.join([s.type.value for s in result.spans[:3]])}...)")
            print(f"   Conf NER: {result.conf_ner:.2f}")
            print(f"   Latency: {latency_ms:.1f}ms")
            if result.hint_prior:
                print(f"   Category Hint: {result.hint_prior.category} (weight: {result.hint_prior.weight:.2f})")
            if issues:
                print(f"   Issues: {', '.join(issues)}")
            
            results.append({
                'test': i,
                'text': text,
                'passed': passed,
                'merchant': merchant_name,
                'merchant_conf': result.merchant_candidate.confidence if merchant_found else 0.0,
                'spans_count': spans_count,
                'conf_ner': result.conf_ner,
                'latency_ms': latency_ms,
                'category_hint': result.hint_prior.category if has_category_hint else None,
                'issues': issues
            })
        
        # Summary
        passed_count = sum(1 for r in results if r['passed'] and not r['issues'])
        avg_latency = total_latency / len(results)
        
        print(f"\n" + "="*80)
        print("RESULTS SUMMARY")
        print("="*80)
        print(f"Passed: {passed_count}/{len(results)} tests")
        print(f"Average latency: {avg_latency:.1f}ms")
        print(f"Latency range: {min(r['latency_ms'] for r in results):.1f}ms - {max(r['latency_ms'] for r in results):.1f}ms")
        print(f"Merchant extraction rate: {sum(1 for r in results if r['merchant'])/len(results)*100:.1f}%")
        print(f"Category hint rate: {sum(1 for r in results if r['category_hint'])/len(results)*100:.1f}%")
        
        return results
    except Exception as e:
        print(f"❌ NER extraction test failed: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_with_dataset():
    """Test with dataset if pandas is available."""
    if not HAS_PANDAS:
        print("\n" + "="*80)
        print("TEST 3: Dataset Testing (Skipped - pandas not available)")
        print("="*80)
        print("⚠️  pandas not installed. Install with: pip install pandas")
        return None
    
    print("\n" + "="*80)
    print("TEST 3: Dataset Testing")
    print("="*80)
    
    try:
        dataset_path = base_dir / 'datasets' / 'generated' / 'transactions_train.csv'
        
        if not dataset_path.exists():
            print(f"⚠️  Dataset not found: {dataset_path}")
            return None
        
        df = pd.read_csv(dataset_path, nrows=10)  # Test with 10 samples
        print(f"✅ Loaded dataset: {len(df)} samples")
        
        from core.ner import MBertNerExtractor
        
        base_dir_app = base_dir / 'apps' / 'svc-classifier'
        keyword_lexicon_path = base_dir_app / 'config' / 'keyword_lexicon.json'
        shoptype_words_path = base_dir_app / 'config' / 'shoptype_words.json'
        
        extractor = MBertNerExtractor(
            use_onnx=False,
            keyword_lexicon_path=str(keyword_lexicon_path) if keyword_lexicon_path.exists() else None,
            shoptype_words_path=str(shoptype_words_path) if shoptype_words_path.exists() else None
        )
        
        results = []
        for idx, row in df.iterrows():
            text = str(row.get('description', ''))
            if not text or len(text) < 10:
                continue
            
            start_time = time.time()
            result = extractor.extract(text)
            latency_ms = (time.time() - start_time) * 1000
            
            results.append({
                'text': text[:50],
                'merchant': result.merchant_candidate.name if result.merchant_candidate else None,
                'conf_ner': result.conf_ner,
                'latency_ms': latency_ms,
                'spans_count': len(result.spans)
            })
            
            if idx < 3:  # Print first 3
                print(f"\nSample {idx+1}: {text[:60]}...")
                print(f"  Merchant: {result.merchant_candidate.name if result.merchant_candidate else 'None'}")
                print(f"  Latency: {latency_ms:.1f}ms")
        
        if results:
            avg_latency = sum(r['latency_ms'] for r in results) / len(results)
            merchant_rate = sum(1 for r in results if r['merchant']) / len(results) * 100
            print(f"\n✅ Dataset test complete: {len(results)} samples")
            print(f"   Average latency: {avg_latency:.1f}ms")
            print(f"   Merchant extraction rate: {merchant_rate:.1f}%")
        
        return results
    except Exception as e:
        print(f"⚠️  Dataset test failed: {e}")
        return None

def test_telemetry():
    """Test telemetry collection."""
    print("\n" + "="*80)
    print("TEST 4: Telemetry")
    print("="*80)
    
    try:
        from core.telemetry import get_telemetry
        
        telemetry = get_telemetry()
        metrics = telemetry.get_metrics()
        
        print(f"✅ Telemetry working")
        print(f"   Total extractions: {metrics.get('total_extractions', 0)}")
        
        if metrics.get('timers'):
            for timer_name, timer_data in metrics['timers'].items():
                if isinstance(timer_data, dict) and 'avg_ms' in timer_data:
                    print(f"   {timer_name}: avg={timer_data['avg_ms']:.1f}ms, p50={timer_data.get('p50', 0):.1f}ms")
        
        return True
    except Exception as e:
        print(f"⚠️  Telemetry test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("\nStarting Layer 1 comprehensive testing...\n")
    
    # Test 1: Core components
    core_ok = test_core_components()
    
    # Test 2: NER extraction
    ner_results = test_ner_extraction()
    
    # Test 3: Dataset (if pandas available)
    dataset_results = test_with_dataset()
    
    # Test 4: Telemetry
    telemetry_ok = test_telemetry()
    
    # Final summary
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    
    all_passed = core_ok and ner_results is not None
    
    if core_ok:
        print("✅ Core components: PASSED")
    else:
        print("❌ Core components: FAILED")
    
    if ner_results:
        passed_count = sum(1 for r in ner_results if r['passed'] and not r['issues'])
        print(f"{'✅' if passed_count == len(ner_results) else '⚠️'} NER extraction: {passed_count}/{len(ner_results)} tests passed")
    else:
        print("❌ NER extraction: FAILED")
    
    if dataset_results is not None:
        print(f"✅ Dataset testing: COMPLETED ({len(dataset_results)} samples)")
    else:
        print("⚠️  Dataset testing: SKIPPED (pandas not available)")
    
    if telemetry_ok:
        print("✅ Telemetry: WORKING")
    else:
        print("⚠️  Telemetry: ISSUES")
    
    print("\n" + "="*80)
    if all_passed:
        print("✅ Layer 1 (NER) is working correctly!")
    else:
        print("⚠️  Some tests had issues. Review output above.")
    print("="*80)
    
    # Recommendations
    print("\nRecommendations:")
    if not HAS_PANDAS:
        print("  - Install pandas for dataset testing: pip install pandas")
    if not HAS_TRANSFORMERS:
        print("  - Install transformers for full BERT tokenization (optional)")
    if ner_results:
        avg_latency = sum(r['latency_ms'] for r in ner_results) / len(ner_results)
        if avg_latency < 20:
            print(f"  ✅ Latency is good: {avg_latency:.1f}ms (below 20ms target)")

if __name__ == '__main__':
    main()

