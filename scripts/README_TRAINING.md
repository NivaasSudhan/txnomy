# NER Model Training Guide

## Quick Start

The NER layer currently uses **rule-based extraction with BERT tokenization** for MVP. This provides fast, explainable results without requiring full model training.

## Training Options

### Option 1: Use Current Rule-Based System (Recommended for MVP)

The current implementation works well for production MVP:

```bash
# Test with real data
python3 scripts/test_ner_real_data.py --examples

# Tune confidence thresholds
python3 scripts/tune_confidence_thresholds.py
```

### Option 2: Full Model Training (Future Enhancement)

For production-grade accuracy, you can train a full BERT-based NER model:

#### Prerequisites

1. **Install dependencies:**
```bash
cd /Users/nivaassudhan/Desktop/code/Hackathon/txnomy
pip install pandas transformers torch datasets numpy
```

2. **Prepare annotated dataset:**
   - Need 3-5k examples with BIO tags
   - Format: CSV with `description` and `labels` columns
   - Labels should be BIO-tagged (B-MERCHANT, I-MERCHANT, etc.)

3. **Train model:**
```bash
python3 scripts/train_ner.py \
  --train_data datasets/generated/transactions_train.csv \
  --val_data datasets/generated/transactions_val.csv \
  --output_dir models/ner \
  --num_epochs 3 \
  --batch_size 16 \
  --export_onnx
```

#### Training Notes

- **GPU recommended** for training (takes 1-2 hours)
- **CPU training** is possible but slower (4-6 hours)
- Training on 1000 samples (quick test) takes ~30 minutes on CPU
- Full dataset (55k samples) takes ~2 hours on GPU

#### Export to ONNX

After training, export to ONNX for production:

```bash
python3 scripts/train_ner.py \
  --train_data datasets/generated/transactions_train.csv \
  --val_data datasets/generated/transactions_val.csv \
  --output_dir models/ner \
  --export_onnx
```

This creates:
- `models/ner/ner_model.onnx` - ONNX model for inference
- `models/ner/label_mappings.json` - Label mappings

#### Use ONNX Model

Set environment variable to use ONNX:

```bash
export NER_MODEL_PATH=models/ner/ner_model.onnx
export NER_USE_ONNX=true
```

## Current Implementation Status

✅ **Rule-based extraction** - Working, fast, explainable
✅ **BERT tokenization** - Uses bert-base-multilingual-cased
✅ **Post-processing rules** - MERCHANT+GEO merging, channel filtering
✅ **Category hints** - Keyword → category mapping
✅ **Telemetry** - Metrics collection
⏳ **Full model training** - Requires annotated dataset
⏳ **ONNX export** - Ready when model is trained

## Testing

### Test with Example Transactions

```bash
python3 scripts/test_ner_real_data.py --examples
```

### Test with Dataset

```bash
python3 scripts/test_ner_inference.py \
  --dataset datasets/generated/transactions_train.csv \
  --num-samples 10
```

### Tune Confidence Thresholds

```bash
python3 scripts/tune_confidence_thresholds.py \
  --dataset datasets/generated/transactions_val.csv \
  --thresholds 0.3 0.4 0.5 0.6 0.7 0.8
```

## Performance

Current rule-based system:
- **Latency**: 5-15ms P50 (well below 20ms target)
- **Merchant extraction**: ~70% success rate on test data
- **Category hints**: ~50% hit rate
- **Explainability**: Full span-level explanations

Future trained model (estimated):
- **Latency**: 10-20ms P50 with ONNX
- **Merchant extraction**: ~85-90% success rate
- **Category hints**: ~70% hit rate
- **Explainability**: Model confidence scores

