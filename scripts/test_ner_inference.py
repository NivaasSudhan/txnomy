"""
Test NER inference with real transaction data.

Tests the NER layer with sample transactions from the dataset.
"""

import sys
import os
from pathlib import Path
import pandas as pd
import json
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Add apps directory to path
apps_dir = Path(__file__).parent.parent / 'apps' / 'svc-classifier'
sys.path.insert(0, str(apps_dir))

from core.ner import MBertNerExtractor
from core.ner_adapter import NERAdapter
from core.enricher import InputEnricher
from core.telemetry import get_telemetry


def test_ner_extraction(text: str, features: dict = None):
    """Test NER extraction on a single transaction."""
    print(f"\n{'='*80}")
    print(f"Testing: {text}")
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
    
    # Adapt to NER input
    ner_features = features or {}
    ner_input = adapter.adapt(enrichment, ner_features)
    
    # Extract entities
    result = extractor.extract(
        text=ner_input['raw_norm'],
        features=ner_input.get('features'),
        hints=ner_input.get('hints')
    )
    
    # Display results
    print(f"\n✅ Merchant Candidate:")
    if result.merchant_candidate:
        print(f"   Name: {result.merchant_candidate.name}")
        print(f"   Confidence: {result.merchant_candidate.confidence:.3f}")
    else:
        print("   None found")
    
    print(f"\n📊 Spans ({len(result.spans)} total):")
    for span in result.spans[:10]:  # Show first 10
        conf_str = f" (conf: {span.conf:.2f})" if span.conf else ""
        print(f"   {span.type.value:12s} | {span.text[:40]:40s} | [{span.start:3d}:{span.end:3d}]{conf_str}")
    
    if len(result.spans) > 10:
        print(f"   ... and {len(result.spans) - 10} more spans")
    
    print(f"\n🔖 Tokens ({len(result.tokens)} total):")
    print(f"   {' '.join(result.tokens[:20])}")
    if len(result.tokens) > 20:
        print(f"   ... and {len(result.tokens) - 20} more tokens")
    
    print(f"\n💡 Category Hint:")
    if result.hint_prior:
        print(f"   Category: {result.hint_prior.category}")
        print(f"   Weight: {result.hint_prior.weight:.3f}")
    else:
        print("   None")
    
    print(f"\n📈 Confidence: {result.conf_ner:.3f}")
    print(f"🚫 Ignored Spans: {result.ignored_spans}")
    
    return result


def test_with_dataset(dataset_path: str, num_samples: int = 10):
    """Test NER with samples from dataset."""
    print(f"\n{'='*80}")
    print(f"Testing with {num_samples} samples from {dataset_path}")
    print(f"{'='*80}")
    
    # Load dataset
    df = pd.read_csv(dataset_path, nrows=num_samples)
    
    results = []
    for idx, row in df.iterrows():
        description = str(row.get('description', ''))
        if not description:
            continue
        
        # Extract features
        features = {}
        if 'amount' in row:
            try:
                features['amount'] = float(row['amount'])
            except:
                pass
        
        if 'ts' in row:
            try:
                features['ts'] = datetime.fromisoformat(str(row['ts']).replace('Z', '+00:00'))
            except:
                pass
        
        if 'channel' in row:
            features['channel'] = str(row['channel'])
        
        # Test extraction
        result = test_ner_extraction(description, features)
        results.append({
            'description': description,
            'merchant': result.merchant_candidate.name if result.merchant_candidate else None,
            'confidence': result.merchant_candidate.confidence if result.merchant_candidate else 0.0,
            'ner_confidence': result.conf_ner,
            'hint_category': result.hint_prior.category if result.hint_prior else None,
            'num_spans': len(result.spans)
        })
    
    # Summary statistics
    print(f"\n{'='*80}")
    print("Summary Statistics")
    print(f"{'='*80}")
    
    merchants_found = sum(1 for r in results if r['merchant'])
    avg_confidence = sum(r['confidence'] for r in results if r['merchant']) / merchants_found if merchants_found > 0 else 0.0
    avg_ner_confidence = sum(r['ner_confidence'] for r in results) / len(results) if results else 0.0
    
    print(f"Total samples: {len(results)}")
    print(f"Merchants found: {merchants_found} ({merchants_found/len(results)*100:.1f}%)")
    print(f"Avg merchant confidence: {avg_confidence:.3f}")
    print(f"Avg NER confidence: {avg_ner_confidence:.3f}")
    
    # Get telemetry
    telemetry = get_telemetry()
    metrics = telemetry.get_metrics()
    print(f"\n📊 Telemetry Metrics:")
    print(f"   Spans per label: {metrics['spans_per_label']}")
    print(f"   Merchant present rate: {metrics['merchant_present_rate']:.3f}")
    print(f"   Keyword hit rate: {metrics['keyword_hit_rate']:.3f}")
    print(f"   NER latency P50: {metrics['ner_ms_total']['p50']:.2f}ms")
    print(f"   NER latency P95: {metrics['ner_ms_total']['p95']:.2f}ms")
    
    return results


def main():
    """Main test function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Test NER inference')
    parser.add_argument('--dataset', type=str, 
                        default='datasets/generated/transactions_train.csv',
                        help='Path to test dataset')
    parser.add_argument('--num-samples', type=int, default=10,
                        help='Number of samples to test')
    parser.add_argument('--text', type=str, default=None,
                        help='Single text to test (overrides dataset)')
    
    args = parser.parse_args()
    
    if args.text:
        # Test single text
        test_ner_extraction(args.text)
    else:
        # Test with dataset
        dataset_path = Path(__file__).parent.parent / args.dataset
        if not dataset_path.exists():
            print(f"Error: Dataset not found at {dataset_path}")
            return
        
        test_with_dataset(str(dataset_path), args.num_samples)


if __name__ == '__main__':
    main()

