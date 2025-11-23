# TXNomy Classifier

Core transaction classification engine for TXNomy. Standalone package that works without Django.

## Installation

```bash
cd libs/txnomy-classifier
pip install -e .
```

## Usage

### Basic Usage

```python
from txnomy_classifier import Classifier

# Initialize classifier
classifier = Classifier()

# Classify single transaction
result = classifier.classify("UPI payment to STARBUCKS COFFEE")
print(result['category'])  # "Food"
print(result['confidence'])  # 0.95

# Classify batch
transactions = [
    "UPI payment to STARBUCKS COFFEE",
    "Payment to OYO ROOMS",
    "Transfer to APOLLO PHARMACY"
]
results = classifier.classify(transactions)
for result in results:
    print(f"{result['category']}: {result['confidence']}")
```

### With Custom Data Store and Cache

```python
from txnomy_classifier import Classifier
from txnomy_classifier.adapters import GenericDataStoreAdapter, GenericCacheAdapter

# Use generic adapters (for non-Django usage)
data_store = GenericDataStoreAdapter(db_connection=your_db_connection)
cache = GenericCacheAdapter(cache_backend=your_cache_backend)

classifier = Classifier(
    data_store=data_store,
    cache=cache
)
```

### With Django (Default)

If Django is available, the classifier automatically uses Django adapters:

```python
from txnomy_classifier import Classifier

# Automatically uses DjangoDataStoreAdapter and DjangoCacheAdapter
classifier = Classifier()
```

## Model Paths

The classifier uses fine-tuned models for NER and sentence transformers. Model paths are resolved in the following priority:

1. **Constructor parameters** (highest priority)
2. **Environment variables**
3. **Default paths** (relative to package installation)

### Environment Variables

```bash
# NER model path
export NER_MODEL_PATH=/absolute/path/to/models/ner_weak_ner

# Sentence transformer model
export SENTENCE_MODEL_NAME=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

# Config files
export KEYWORD_LEXICON_PATH=/path/to/keyword_lexicon.json
export SHOPTYPE_WORDS_PATH=/path/to/shoptype_words.json

# ONNX (optional)
export NER_USE_ONNX=true
export ONNX_MODEL_PATH=/path/to/model.onnx
```

### Constructor Parameters

```python
classifier = Classifier(
    ner_model_path="/custom/path/to/ner/model",
    sentence_model_name="custom-model-name",
    keyword_lexicon_path="/custom/path/to/lexicon.json",
    shoptype_words_path="/custom/path/to/shoptype.json",
    use_onnx=True
)
```

### Default Paths

If no environment variables or constructor parameters are provided, the classifier uses default paths relative to the package root:

- `NER_MODEL_PATH`: `models/ner_weak_ner/`
- `KEYWORD_LEXICON_PATH`: `config/keyword_lexicon.json`
- `SHOPTYPE_WORDS_PATH`: `config/shoptype_words.json`

### Deploying Models

When deploying the package to another project:

1. **Include models directory**: Copy the `models/` directory to your deployment
2. **Set environment variables**: Set `NER_MODEL_PATH` to the absolute path of your models
3. **Or use constructor**: Pass model paths during initialization

Example:

```python
# Option 1: Set environment variable
import os
os.environ['NER_MODEL_PATH'] = '/deployment/path/models/ner_weak_ner'

# Option 2: Pass to constructor
classifier = Classifier(
    ner_model_path='/deployment/path/models/ner_weak_ner'
)
```

**Note**: Fine-tuned models are just files on disk. When you import the package elsewhere, the models are loaded from the configured paths. Training is preserved - you just need to ensure the model files are accessible.

## Architecture

The classifier uses a hybrid approach:

1. **Input Enrichment**: Normalizes and enriches transaction text
2. **NER Layer**: Extracts merchant names and entities
3. **Semantic Search**: Finds similar merchants/descriptions using embeddings
4. **Keyword Matching**: Matches keywords from lexicon
5. **Pattern Rules**: Applies high-confidence pattern rules
6. **Ensemble Fusion**: Combines all signals for final classification

## Components

- `classifier.py`: Main Classifier class
- `interfaces.py`: Abstract interfaces (IDataStore, ICache)
- `adapters.py`: Django and generic adapters
- `config.py`: Model path configuration
- `components/`: Core classification components

## Dependencies

- `ml-common`: Shared ML utilities (must be in Python path)
- `transformers`: For NER model
- `sentence-transformers`: For semantic embeddings
- `onnxruntime`: Optional, for ONNX inference

## Testing

```bash
python -m pytest tests/
```

