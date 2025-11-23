#!/usr/bin/env python3
"""
Train a sentence-transformer model for TXNomy category classification.

This script fine-tunes a multilingual MiniLM model on weak/synthetic labels
using the existing transaction datasets (category_l1) and exports the model
for use by SemanticRAGLayer via SENTENCE_MODEL_NAME.

CPU-friendly: small batch sizes, limited samples, few epochs.
"""

import argparse
import os
from pathlib import Path
from typing import List

import pandas as pd
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses


def load_examples(csv_path: str, max_samples: int = 20000) -> List[InputExample]:
    """
    Load transaction examples as (text, category) pairs for contrastive training.
    
    Uses category_l1 as the label (top-level category) and builds
    InputExample(texts=[transaction_text, category_label]).
    """
    df = pd.read_csv(csv_path)
    if max_samples and max_samples > 0:
        df = df.head(max_samples)

    examples: List[InputExample] = []
    for _, row in df.iterrows():
        text = str(row.get("description", "")).strip()
        label = str(row.get("category_l1", "")).strip()
        if not text or not label:
            continue
        examples.append(InputExample(texts=[text, label]))
    return examples


def train_sentence_model(
    train_csv: str,
    val_csv: str,
    output_dir: str,
    base_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
    epochs: int = 2,
    batch_size: int = 16,
    max_train_samples: int = 20000,
    max_val_samples: int = 5000,
):
    """
    Fine-tune sentence transformer on transaction → category_l1 classification.
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading training data from {train_csv} (max={max_train_samples})...")
    train_examples = load_examples(train_csv, max_samples=max_train_samples)
    print(f"Loaded {len(train_examples)} training examples.")

    print(f"Loading validation data from {val_csv} (max={max_val_samples})...")
    val_examples = load_examples(val_csv, max_samples=max_val_samples)
    print(f"Loaded {len(val_examples)} validation examples.")

    if not train_examples or not val_examples:
        print("No training/validation examples loaded. Aborting.")
        return

    # Initialize base model
    print(f"Loading base model: {base_model}")
    model = SentenceTransformer(base_model)
    embedding_dim = model.get_sentence_embedding_dimension()
    print(f"Embedding dimension: {embedding_dim}")

    # Data loaders
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    val_dataloader = DataLoader(val_examples, shuffle=False, batch_size=batch_size)
    
    # Loss: MultipleNegativesRankingLoss on (transaction, category_label) pairs
    train_loss = losses.MultipleNegativesRankingLoss(model=model)

    warmup_steps = int(len(train_dataloader) * epochs * 0.1)
    print(f"Training for {epochs} epochs, batch_size={batch_size}, warmup_steps={warmup_steps}")

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=epochs,
        warmup_steps=warmup_steps,
        evaluator=None,  # Optional: could add evaluator with accuracy/F1
        show_progress_bar=True,
    )

    # Save model
    model.save(output_dir)
    print(f"Model saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train sentence-transformer for TXNomy categories")
    parser.add_argument(
        "--train_csv",
        type=str,
        default="datasets/generated/transactions_train.csv",
        help="Path to training CSV with description and category_l1",
    )
    parser.add_argument(
        "--val_csv",
        type=str,
        default="datasets/generated/transactions_val.csv",
        help="Path to validation CSV with description and category_l1",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="models/sentence-transformers/txnomy-minilm",
        help="Directory to save fine-tuned model",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="paraphrase-multilingual-MiniLM-L12-v2",
        help="Base sentence-transformer model name",
    )
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=20000,
        help="Maximum number of training samples (CPU safety)",
    )
    parser.add_argument(
        "--max_val_samples",
        type=int,
        default=5000,
        help="Maximum number of validation samples (CPU safety)",
    )

    args = parser.parse_args()

    train_sentence_model(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        output_dir=args.output_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )


if __name__ == "__main__":
    main()


