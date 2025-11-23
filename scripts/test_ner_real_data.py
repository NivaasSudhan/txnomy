#!/usr/bin/env python3
"""
Test NER extraction with real transaction data.

Tests the NER layer end-to-end with actual transaction descriptions.
"""

import sys
import os
from pathlib import Path
import json

# Add parent directory to path
base_dir = Path(__file__).parent.parent
sys.path.insert(0, str(base_dir))

# Add apps directory to path
apps_dir = base_dir / 'apps' / 'svc-classifier'
sys.path.insert(0, str(apps_dir))

# Add libs to path for ml_common
libs_dir = base_dir / 'libs'
sys.path.insert(0, str(libs_dir))

# Set up Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')

try:
    import django
    django.setup()
except Exception:
    pass  # Django not available, continue without it

from core.ner import MBertNerExtractor
from core.ner_adapter import NERAdapter
from core.enricher import InputEnricher
from core.telemetry import get_telemetry


def test_single_transaction(text: str, amount: float = None, channel: str = None):
    """Test NER on a single transaction."""
    print(f"\n{'='*80}")
    print(f"Transaction: {text}")
    print(f"{'='*80}")
    
    # Initialize components
    enricher = InputEnricher()
    adapter = NERAdapter()
    
    # Get config paths
    base_dir = apps_dir
    keyword_lexicon_path = base_dir / 'config' / 'keyword_lexicon.json'
    shoptype_words_path = base_dir / 'config' / 'shoptype_words.json'
    
    extractor = MBertNerExtractor(
        use_onnx=False,
        keyword_lexicon_path=str(keyword_lexicon_path) if keyword_lexicon_path.exists() else None,
        shoptype_words_path=str(shoptype_words_path) if shoptype_words_path.exists() else None
    )
    
    # Enrich input
    enrichment = enricher.enrich(text)
    print(f"Enriched text: {enrichment.enriched_text}")
    
    # Extract features
    features = {}
    if amount:
        features['amount'] = amount
    if channel:
        features['channel'] = channel
    
    # Adapt to NER input
    ner_input = adapter.adapt(enrichment, features)
    
    # Extract entities
    result = extractor.extract(
        text=ner_input['raw_norm'],
        features=ner_input.get('features'),
        hints=ner_input.get('hints')
    )
    
    # Display results
    print(f"\n✅ MERCHANT:")
    if result.merchant_candidate:
        print(f"   Name: '{result.merchant_candidate.name}'")
        print(f"   Confidence: {result.merchant_candidate.confidence:.3f}")
    else:
        print("   ⚠️  None found (confidence too low)")
    
    print(f"\n📊 SPANS ({len(result.spans)} found):")
    for span in result.spans:
        conf_str = f" {span.conf:.2f}" if span.conf else ""
        print(f"   [{span.type.value:12s}] {span.text[:50]:50s} conf:{conf_str}")
    
    print(f"\n🔖 TOKENS ({len(result.tokens)}):")
    print(f"   {' '.join(result.tokens[:15])}...")
    
    print(f"\n💡 CATEGORY HINT:")
    if result.hint_prior:
        print(f"   Category: {result.hint_prior.category}")
        print(f"   Weight: {result.hint_prior.weight:.3f}")
    else:
        print("   None")
    
    print(f"\n📈 NER Confidence: {result.conf_ner:.3f}")
    print(f"🚫 Ignored: {', '.join(result.ignored_spans) if result.ignored_spans else 'None'}")
    
    return result


def test_example_transactions():
    """Test with example transactions from spec."""
    
    test_cases = [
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
        }
    ]
    
    print("\n" + "="*80)
    print("TESTING NER LAYER WITH EXAMPLE TRANSACTIONS")
    print("="*80)
    
    results = []
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n\n{'='*80}")
        print(f"TEST CASE {i}/{len(test_cases)}")
        print(f"{'='*80}")
        
        result = test_single_transaction(test_case['text'])
        
        # Check results
        passed = True
        issues = []
        
        if test_case['expected_merchant']:
            if not result.merchant_candidate:
                passed = False
                issues.append("Merchant not found")
            elif test_case['expected_merchant'].lower() not in result.merchant_candidate.name.lower():
                passed = False
                issues.append(f"Merchant mismatch: expected '{test_case['expected_merchant']}', got '{result.merchant_candidate.name}'")
        
        if test_case['expected_category']:
            if not result.hint_prior:
                issues.append("No category hint (may be acceptable)")
            elif test_case['expected_category'] not in result.hint_prior.category:
                issues.append(f"Category mismatch: expected '{test_case['expected_category']}', got '{result.hint_prior.category}'")
        
        results.append({
            'test': i,
            'text': test_case['text'],
            'passed': passed and len(issues) == 0,
            'issues': issues,
            'merchant': result.merchant_candidate.name if result.merchant_candidate else None,
            'merchant_conf': result.merchant_candidate.confidence if result.merchant_candidate else 0.0,
            'category': result.hint_prior.category if result.hint_prior else None,
            'ner_conf': result.conf_ner
        })
        
        if issues:
            print(f"\n⚠️  ISSUES: {', '.join(issues)}")
        else:
            print(f"\n✅ PASSED")
    
    # Summary
    print("\n\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    passed_count = sum(1 for r in results if r['passed'])
    print(f"Passed: {passed_count}/{len(results)}")
    
    for r in results:
        status = "✅" if r['passed'] else "⚠️"
        print(f"{status} Test {r['test']}: {r['merchant'] or 'No merchant'} (conf: {r['merchant_conf']:.2f})")
        if r['issues']:
            print(f"   Issues: {', '.join(r['issues'])}")
    
    # Telemetry
    telemetry = get_telemetry()
    metrics = telemetry.get_metrics()
    print(f"\n📊 TELEMETRY:")
    print(f"   Total extractions: {metrics['total_extractions']}")
    print(f"   Merchant present rate: {metrics['merchant_present_rate']:.1%}")
    print(f"   Keyword hit rate: {metrics['keyword_hit_rate']:.1%}")
    print(f"   Latency P50: {metrics['ner_ms_total']['p50']:.1f}ms")
    print(f"   Latency P95: {metrics['ner_ms_total']['p95']:.1f}ms")
    
    return results


def main():
    """Main test function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test NER with real transaction data')
    parser.add_argument('--text', type=str, default=None,
                        help='Single transaction text to test')
    parser.add_argument('--examples', action='store_true',
                        help='Run example test cases')
    
    args = parser.parse_args()
    
    if args.text:
        test_single_transaction(args.text)
    else:
        test_example_transactions()


if __name__ == '__main__':
    main()

