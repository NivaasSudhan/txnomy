# ML Common Library

Shared machine learning interfaces and utilities for TXNomy.

## Overview

This library provides:

- **Interfaces**: Abstract base classes for ML components (DIP principle)
- **Mock Implementations**: Stub implementations for rapid prototyping
- **Taxonomy Management**: Category hierarchy configuration
- **Metrics**: Evaluation metrics for classification performance

## Structure

```
ml_common/
├── __init__.py
├── interfaces.py       # Abstract base classes
├── embeddings.py       # Embedder implementations
├── ner.py             # NER extractor implementations
├── taxonomy.py        # Taxonomy loader
├── taxonomy.json      # Category hierarchy configuration
└── metrics.py         # Evaluation metrics
```

## Usage

### Loading Taxonomy

```python
from ml_common.taxonomy import TaxonomyLoader

loader = TaxonomyLoader()
categories = loader.get_categories()
examples = loader.get_category_examples("Food & Dining")
```

### Sentence Transformer Embeddings

```python
from ml_common.embeddings import SentenceTransformerEmbedder

embedder = SentenceTransformerEmbedder()
embedding = embedder.embed("STARBUCKS SEATTLE WA")

# Direct semantic matching
similar_texts = embedder.find_most_similar(
    query_text="food delivery",
    candidate_texts=["restaurant", "grocery", "shopping", "transport"],
    top_k=3
)
```

### Mock NER

```python
from ml_common.ner import MockNERExtractor

extractor = MockNERExtractor()
entities = extractor.extract_entities("STARBUCKS SEATTLE WA")
merchant = extractor.extract_merchant("STARBUCKS SEATTLE WA")
```

## TODO

- [ ] Implement `SpacyNERExtractor` with spaCy model
- [ ] Implement actual metrics calculations using sklearn
- [ ] Add unit tests for all components
- [ ] Add benchmarking utilities

