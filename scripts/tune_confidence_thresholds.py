"""
Tune confidence thresholds for NER layer.

Tests different confidence thresholds and evaluates performance.
"""

import sys
import os
from pathlib import Path
import pandas as pd
import json
from typing import Dict, List, Tuple

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Add apps directory to path
apps_dir = Path(__file__).parent.parent / 'apps' / 'svc-classifier'
sys.path.insert(0, str(apps_dir))

from core.ner import MBertNerExtractor
from core.ner_adapter import NERAdapter
from core.enricher import InputEnricher


def evaluate_thresholds(
    dataset_path: str,
    thresholds: List[float] = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
) -> Dict[float, Dict]:
    """
    Evaluate different confidence thresholds.
    
    Args:
        dataset_path: Path to test dataset
        thresholds: List of confidence thresholds to test
        
    Returns:
        Dict mapping threshold to metrics
    """
    # Load dataset
    df = pd.read_csv(dataset_path, nrows=100)  # Use 100 samples for tuning
    
    # Initialize components
    enricher = InputEnricher()
    adapter = NERAdapter()
    
    base_dir = apps_dir
    keyword_lexicon_path = base_dir / 'config' / 'keyword_lexicon.json'
    shoptype_words_path = base_dir / 'config' / 'shoptype_words.json'
    
    extractor = MBertNerExtractor(
        use_onnx=False,
        keyword_lexicon_path=str(keyword_lexicon_path) if keyword_lexicon_path.exists() else None,
        shoptype_words_path=str(shoptype_words_path) if shoptype_words_path.exists() else None
    )
    
    # Store original threshold (if we had one configurable)
    # For now, we'll modify the resolve_merchant_candidate method behavior
    
    results_by_threshold = {}
    
    for threshold in thresholds:
        print(f"\n{'='*80}")
        print(f"Testing threshold: {threshold}")
        print(f"{'='*80}")
        
        merchants_found = 0
        high_confidence_merchants = 0
        total_confidence = 0.0
        total_samples = 0
        
        for idx, row in df.iterrows():
            description = str(row.get('description', ''))
            if not description:
                continue
            
            total_samples += 1
            
            # Enrich and extract
            enrichment = enricher.enrich(description)
            ner_input = adapter.adapt(enrichment)
            result = extractor.extract(
                text=ner_input['raw_norm'],
                features=ner_input.get('features'),
                hints=ner_input.get('hints')
            )
            
            # Check merchant candidate
            if result.merchant_candidate:
                merchants_found += 1
                conf = result.merchant_candidate.confidence
                total_confidence += conf
                
                if conf >= threshold:
                    high_confidence_merchants += 1
        
        metrics = {
            'threshold': threshold,
            'total_samples': total_samples,
            'merchants_found': merchants_found,
            'merchant_rate': merchants_found / total_samples if total_samples > 0 else 0.0,
            'high_confidence_merchants': high_confidence_merchants,
            'high_confidence_rate': high_confidence_merchants / total_samples if total_samples > 0 else 0.0,
            'avg_confidence': total_confidence / merchants_found if merchants_found > 0 else 0.0
        }
        
        results_by_threshold[threshold] = metrics
        
        print(f"   Total samples: {total_samples}")
        print(f"   Merchants found: {merchants_found} ({merchants_found/total_samples*100:.1f}%)")
        print(f"   High confidence (≥{threshold}): {high_confidence_merchants} ({high_confidence_merchants/total_samples*100:.1f}%)")
        print(f"   Avg confidence: {total_confidence/merchants_found:.3f}" if merchants_found > 0 else "   Avg confidence: N/A")
    
    return results_by_threshold


def recommend_threshold(results: Dict[float, Dict]) -> float:
    """
    Recommend best threshold based on metrics.
    
    Strategy: Balance between high confidence rate and merchant rate.
    Target: At least 70% merchant rate with ≥80% of those being high confidence.
    """
    best_threshold = 0.5
    best_score = 0.0
    
    for threshold, metrics in results.items():
        merchant_rate = metrics['merchant_rate']
        high_conf_rate = metrics['high_confidence_rate']
        
        # Score: merchant_rate * high_conf_rate (balance both)
        # But we want merchant_rate >= 0.7 and high_conf_rate >= 0.8 * merchant_rate
        if merchant_rate >= 0.7:
            # Check if high confidence rate is reasonable
            expected_high_conf = merchant_rate * 0.8
            if high_conf_rate >= expected_high_conf:
                score = merchant_rate * (high_conf_rate / merchant_rate)
                if score > best_score:
                    best_score = score
                    best_threshold = threshold
    
    return best_threshold


def main():
    """Main tuning function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Tune NER confidence thresholds')
    parser.add_argument('--dataset', type=str,
                        default='datasets/generated/transactions_val.csv',
                        help='Path to validation dataset')
    parser.add_argument('--thresholds', type=float, nargs='+',
                        default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                        help='Thresholds to test')
    
    args = parser.parse_args()
    
    dataset_path = Path(__file__).parent.parent / args.dataset
    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}")
        return
    
    # Evaluate thresholds
    results = evaluate_thresholds(str(dataset_path), args.thresholds)
    
    # Recommend best threshold
    recommended = recommend_threshold(results)
    
    print(f"\n{'='*80}")
    print("Recommendation")
    print(f"{'='*80}")
    print(f"Recommended threshold: {recommended}")
    print(f"\nMetrics at recommended threshold:")
    rec_metrics = results[recommended]
    for key, value in rec_metrics.items():
        if isinstance(value, float):
            print(f"   {key}: {value:.3f}")
        else:
            print(f"   {key}: {value}")
    
    # Save results
    output_path = Path(__file__).parent.parent / 'evaluation_results_ner_thresholds.json'
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")


if __name__ == '__main__':
    main()

