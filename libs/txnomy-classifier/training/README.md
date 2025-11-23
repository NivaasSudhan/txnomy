# TXNomy Fine-Tuning Training

This directory contains the training infrastructure for fine-tuning the sentence transformer model on transaction data.

## Overview

The training pipeline fine-tunes `paraphrase-multilingual-MiniLM-L12-v2` on transaction data using contrastive learning with triplet loss.

## Files

- `config.py`: Training configuration (hyperparameters, data sources)
- `data_loader.py`: Data loading and triplet generation
- `train.py`: Main training script
- `README.md`: This file

## Usage

### 1. Install Dependencies

```bash
pip install sentence-transformers torch pandas numpy scikit-learn
```

### 2. Run Training

```bash
cd libs/txnomy-classifier/training
python train.py
```

### 3. Verify Model

```bash
python -c "from sentence_transformers import SentenceTransformer; m = SentenceTransformer('models/txnomy-fin-v1'); print(f'Model loaded: {m.get_sentence_embedding_dimension()} dims')"
```

### 4. Evaluate

```bash
python scripts/evaluate_robustness.py --output-dir out/post_training/
```

## Configuration

Edit `config.py` to adjust:
- Epochs (default: 5)
- Batch size (default: 16)
- Learning rate (default: 2e-5)
- Data sources and weights

## Training Process

1. **Data Loading**: Loads and mixes data from multiple sources (synthetic + realistic)
2. **Triplet Generation**: Creates (anchor, positive, negative) triplets for contrastive learning
3. **Hard Negative Mining**: Selects negatives from same batch (harder negatives improve learning)
4. **Training**: Fine-tunes model using MultipleNegativesRankingLoss
5. **Evaluation**: Validates on held-out set during training
6. **Saving**: Saves best model to `models/txnomy-fin-v1/`

## Expected Results

- **Baseline ML-Only F1**: ~0.30
- **Target ML-Only F1**: >0.60 (double baseline)
- **Training Time**: ~30-60 minutes (depending on data size)

## Notes

- Model must maintain 384-dim embeddings for compatibility
- Training uses 60% synthetic + 40% realistic data
- Hard negative mining improves learning efficiency
- Best model (lowest validation loss) is automatically saved


