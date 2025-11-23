"""
Training Configuration for Fine-Tuning Sentence Transformer Model

This configuration defines the training parameters for fine-tuning
paraphrase-multilingual-MiniLM-L12-v2 on transaction data.
"""
import os
from pathlib import Path

# Base model (must match production model)
BASE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Output directory for fine-tuned model (updated for robust model)
OUTPUT_DIR = Path("models/model_robust_v1")

# Training hyperparameters
EPOCHS = 5  # Increased from 1 for better convergence
BATCH_SIZE = 16
LEARNING_RATE = 1e-5  # Reduced by 50% to prevent overfitting on smaller hard mode data
WARMUP_STEPS = 100

# Loss function
LOSS = "MultipleNegativesRankingLoss"

# Data splits
TRAIN_SPLIT = 0.7
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Data sources (with weights for mixing)
# Updated to use hard mode data (masked IDs, no known merchants)
DATA_SOURCES = {
    'hard_mode': {
        'path': 'datasets/hard_mode_train.csv',
        'weight': 1.0,  # 100% hard mode data (no known merchants, masked IDs)
        'description': 'Hard mode training data (masked IDs, no known merchants)'
    }
}

# Training configuration dictionary
TRAINING_CONFIG = {
    'base_model': BASE_MODEL,
    'output_dir': str(OUTPUT_DIR),
    'epochs': EPOCHS,
    'batch_size': BATCH_SIZE,
    'learning_rate': LEARNING_RATE,
    'warmup_steps': WARMUP_STEPS,
    'loss': LOSS,
    'train_split': TRAIN_SPLIT,
    'val_split': VAL_SPLIT,
    'test_split': TEST_SPLIT,
    'data_sources': DATA_SOURCES
}

# Validation
assert TRAIN_SPLIT + VAL_SPLIT + TEST_SPLIT == 1.0, "Splits must sum to 1.0"
assert abs(sum(src['weight'] for src in DATA_SOURCES.values()) - 1.0) < 1e-6, "Data source weights must sum to 1.0"


