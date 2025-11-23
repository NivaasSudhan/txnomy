#!/usr/bin/env python3
"""
Test NER layer with the exact spec example to verify output matches.

Tests the example from the spec:
Input: "upi to indiranagar tea stall 98xxxxx234@okicici rs 20 rrn 123456789012"
Expected output structure with merchant, spans, tokens, hint_prior, etc.
"""

import sys
import os
from pathlib import Path
import json

# Setup paths
base_dir = Path(__file__).parent.parent
sys.path.insert(0, str(base_dir))
sys.path.insert(0, str(base_dir / 'libs' / 'ml-common'))
sys.path.insert(0, str(base_dir / 'apps' / 'svc-classifier'))

from core.ner import MBertNerExtractor
from core.ner_adapter import NERAdapter
from core.enricher import InputEnricher


def test_spec_example():
    """Test with exact spec example."""
    
    # Spec example input
    raw_input = "upi to indiranagar tea stall 98xxxxx234@okicici rs 20 rrn 123456789012"
    
    print("="*80)
    print("TESTING SPEC EXAMPLE")
    print("="*80)
    print(f"Input (raw_norm): {raw_input}")
    print()
    
    # Initialize components
    enricher = InputEnricher()
    adapter = NERAdapter()
    
    base_dir_app = base_dir / 'apps' / 'svc-classifier'
    keyword_lexicon_path = base_dir_app / 'config' / 'keyword_lexicon.json'
    shoptype_words_path = base_dir_app / 'config' / 'shoptype_words.json'
    
    extractor = MBertNerExtractor(
        use_onnx=False,
        keyword_lexicon_path=str(keyword_lexicon_path) if keyword_lexicon_path.exists() else None,
        shoptype_words_path=str(shoptype_words_path) if shoptype_words_path.exists() else None
    )
    
    # Enrich input (simulating Input Enricher output)
    enrichment = enricher.enrich(raw_input)
    
    # Adapt to NER input
    ner_input = adapter.adapt(enrichment, features={'channel': 'upi'})
    
    # Extract entities
    result = extractor.extract(
        text=ner_input['raw_norm'],
        features=ner_input.get('features'),
        hints=ner_input.get('hints')
    )
    
    # Build output matching spec format
    output = {
        "merchant_candidate": None,
        "spans": [],
        "tokens": result.tokens,
        "hint_prior": None,
        "conf_ner": result.conf_ner,
        "ignored_spans": result.ignored_spans
    }
    
    # Format merchant candidate
    if result.merchant_candidate:
        output["merchant_candidate"] = {
            "name": result.merchant_candidate.name,
            "confidence": round(result.merchant_candidate.confidence, 2)
        }
    
    # Format spans
    for span in result.spans:
        span_dict = {
            "type": span.type.value,
            "text": span.text,
            "start": span.start,
            "end": span.end
        }
        if span.conf:
            span_dict["conf"] = round(span.conf, 2)
        output["spans"].append(span_dict)
    
    # Format hint_prior
    if result.hint_prior:
        output["hint_prior"] = {
            "category": result.hint_prior.category,
            "weight": round(result.hint_prior.weight, 2)
        }
    
    # Display output
    print("Output:")
    print(json.dumps(output, indent=2))
    print()
    
    # Verify against spec
    print("="*80)
    print("VERIFICATION")
    print("="*80)
    
    checks = []
    
    # Check merchant candidate
    if output["merchant_candidate"]:
        merchant_name = output["merchant_candidate"]["name"].lower()
        expected_name = "indiranagar tea stall"
        if expected_name in merchant_name or merchant_name in expected_name:
            checks.append(("✅ Merchant name matches", True))
        else:
            checks.append((f"⚠️  Merchant name: got '{merchant_name}', expected contains '{expected_name}'", False))
        
        if output["merchant_candidate"]["confidence"] >= 0.5:
            checks.append(("✅ Merchant confidence >= 0.5", True))
        else:
            checks.append((f"⚠️  Merchant confidence too low: {output['merchant_candidate']['confidence']}", False))
    else:
        checks.append(("⚠️  No merchant candidate found", False))
    
    # Check spans
    has_merchant_span = any(s["type"] == "MERCHANT" for s in output["spans"])
    has_channel_span = any(s["type"] == "CHANNEL" for s in output["spans"])
    
    if has_merchant_span:
        checks.append(("✅ MERCHANT span found", True))
    else:
        checks.append(("⚠️  No MERCHANT span found", False))
    
    if has_channel_span:
        checks.append(("✅ CHANNEL span found", True))
    else:
        checks.append(("⚠️  No CHANNEL span found", False))
    
    # Check tokens
    expected_tokens_roughly = ["upi", "to", "indiranagar", "tea", "stall", "<NUM>"]
    found_tokens = [t.lower() for t in output["tokens"][:10]]
    matches = sum(1 for et in expected_tokens_roughly if any(et in ft for ft in found_tokens))
    if matches >= 3:
        checks.append(("✅ Tokens contain expected words", True))
    else:
        checks.append((f"⚠️  Token mismatch: {found_tokens[:10]}", False))
    
    # Check hint_prior
    if output["hint_prior"]:
        if "Restaurant" in output["hint_prior"]["category"] or "Food" in output["hint_prior"]["category"]:
            checks.append(("✅ Category hint matches (Food/Restaurant)", True))
        else:
            checks.append((f"⚠️  Category hint: {output['hint_prior']['category']}", False))
    else:
        checks.append(("ℹ️  No category hint (may be acceptable)", True))
    
    # Check ignored_spans
    if "REF_CODE" in output["ignored_spans"]:
        checks.append(("✅ REF_CODE in ignored_spans", True))
    else:
        checks.append(("⚠️  REF_CODE not in ignored_spans", False))
    
    # Check confidence
    if output["conf_ner"] >= 0.0 and output["conf_ner"] <= 1.0:
        checks.append(("✅ conf_ner in [0, 1]", True))
    else:
        checks.append((f"⚠️  conf_ner out of range: {output['conf_ner']}", False))
    
    # Display checks
    print()
    for check, passed in checks:
        print(check)
    
    passed_count = sum(1 for _, p in checks if p)
    total_count = len(checks)
    
    print()
    print("="*80)
    print(f"RESULTS: {passed_count}/{total_count} checks passed")
    print("="*80)
    
    return output


if __name__ == '__main__':
    test_spec_example()

