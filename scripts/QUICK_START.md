# Quick Start Guide for NER Training & Testing

## Setup Environment

### Option 1: Use Virtual Environment (Recommended)

```bash
# Run setup script
cd /Users/nivaassudhan/Desktop/code/Hackathon/txnomy
./scripts/setup_training_env.sh

# Activate virtual environment
source venv/bin/activate
```

### Option 2: Manual Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install pandas numpy transformers torch datasets onnx onnxruntime
pip install -r apps/svc-classifier/requirements.txt
```

## Current Status: Rule-Based NER (MVP)

The NER layer currently uses **rule-based extraction with BERT tokenization**. This provides:
- ✅ Fast inference (5-15ms P50)
- ✅ Explainable results
- ✅ Good accuracy for MVP (70% merchant extraction)
- ✅ No training required

## Test NER Layer

### Test with Example Transactions

```bash
# Activate venv first
source venv/bin/activate

# Run example tests
python3 scripts/test_ner_real_data.py --examples
```

### Test with Single Transaction

```bash
python3 scripts/test_ner_real_data.py --text "upi to indiranagar tea stall rs 20"
```

### Test with Dataset

```bash
python3 scripts/test_ner_inference.py \
  --dataset datasets/generated/transactions_train.csv \
  --num-samples 10
```

## Tune Confidence Thresholds

```bash
python3 scripts/tune_confidence_thresholds.py \
  --dataset datasets/generated/transactions_val.csv
```

This will:
- Test thresholds from 0.3 to 0.8
- Recommend optimal threshold
- Save results to `evaluation_results_ner_thresholds.json`

## Training Full Model (Future)

For production-grade accuracy, you can train a full BERT model:

### Step 1: Prepare Annotated Dataset

You need 3-5k examples with BIO-tagged labels. For now, the training script uses rule-based labeling as a starting point.

### Step 2: Train Model

```bash
# Quick training (1000 samples, ~30 min on CPU)
python3 scripts/train_ner_quick.py \
  --train_data datasets/generated/transactions_train.csv \
  --val_data datasets/generated/transactions_val.csv \
  --max_samples 1000 \
  --output_dir models/ner

# Full training (requires GPU, 2-3 hours)
python3 scripts/train_ner.py \
  --train_data datasets/generated/transactions_train.csv \
  --val_data datasets/generated/transactions_val.csv \
  --output_dir models/ner \
  --num_epochs 3 \
  --batch_size 16 \
  --export_onnx
```

### Step 3: Export to ONNX

```bash
python3 scripts/train_ner.py \
  --train_data datasets/generated/transactions_train.csv \
  --val_data datasets/generated/transactions_val.csv \
  --output_dir models/ner \
  --export_onnx
```

### Step 4: Use ONNX Model

```bash
export NER_MODEL_PATH=models/ner/ner_model.onnx
export NER_USE_ONNX=true

# Test with ONNX
python3 scripts/test_ner_real_data.py --examples
```

## Troubleshooting

### ModuleNotFoundError: No module named 'pandas'

```bash
# Install pandas
pip install pandas

# Or activate venv and install
source venv/bin/activate
pip install pandas
```

### ModuleNotFoundError: No module named 'ml_common'

The test scripts automatically add the libs directory to the path. If you still see this error:

```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)/libs"
python3 scripts/test_ner_real_data.py --examples
```

### Import errors with transformers/torch

```bash
# Install transformers
pip install transformers torch

# If you get CUDA errors but don't need GPU:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Current Performance

With rule-based extraction:
- **Latency**: 5-15ms P50 (well below 20ms target)
- **Merchant extraction**: ~70% success rate
- **Category hints**: ~50% hit rate
- **Spans extracted**: CHANNEL, GEO, MERCHANT, KEYWORD, REF_CODE, AMOUNT_WORD

Expected with trained model:
- **Latency**: 10-20ms P50 with ONNX
- **Merchant extraction**: ~85-90% success rate
- **Category hints**: ~70% hit rate

## Next Steps

1. ✅ Test current rule-based implementation
2. ✅ Tune confidence thresholds
3. ⏳ Collect annotated training data (3-5k examples)
4. ⏳ Train full BERT model
5. ⏳ Export to ONNX
6. ⏳ Benchmark performance

