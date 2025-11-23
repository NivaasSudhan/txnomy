#!/usr/bin/env python3
"""
Simple NER test script - minimal dependencies for quick testing.
"""

import sys
import os
from pathlib import Path

# Setup paths
base_dir = Path(__file__).parent.parent
sys.path.insert(0, str(base_dir))
sys.path.insert(0, str(base_dir / 'libs'))
sys.path.insert(0, str(base_dir / 'apps' / 'svc-classifier'))

# Test imports
try:
    from core.ner import MBertNerExtractor
    from core.normalizer import TransactionNormalizer
    from core.category_hints import CategoryHintsMapper
    print("✅ All imports successful!")
except Exception as e:
    print(f"❌ Import error: {e}")
    sys.exit(1)

# Test with simple transaction
text = "upi to indiranagar tea stall rs 20 rrn 123456789012"
print(f"\n{'='*80}")
print(f"Testing NER with: {text}")
print(f"{'='*80}\n")

try:
    # Initialize normalizer
    normalizer = TransactionNormalizer()
    normalized = normalizer.normalize(text)
    print(f"Normalized: {normalized}")
    
    # Initialize extractor (without loading full model)
    base_dir = Path(__file__).parent.parent / 'apps' / 'svc-classifier'
    keyword_lexicon_path = base_dir / 'config' / 'keyword_lexicon.json'
    shoptype_words_path = base_dir / 'config' / 'shoptype_words.json'
    
    # Test category hints mapper
    hints_mapper = CategoryHintsMapper(
        keyword_lexicon_path=str(keyword_lexicon_path) if keyword_lexicon_path.exists() else None
    )
    print(f"\n✅ Category hints mapper loaded")
    print(f"   Keywords loaded: {len(hints_mapper.keyword_map)}")
    
    # Test keyword mapping
    hint = hints_mapper.map_keywords_to_category(["canteen", "mess"])
    if hint:
        print(f"   Category hint for 'canteen': {hint.category} (weight: {hint.weight})")
    
    print(f"\n✅ Basic components working!")
    print(f"\nNote: Full NER extraction requires transformers library.")
    print(f"Install with: pip install transformers torch")
    print(f"Or use virtual environment: source venv/bin/activate")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

