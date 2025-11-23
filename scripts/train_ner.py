"""
Train NER model for transaction text classification.

Fine-tunes bert-base-multilingual-cased on BIO-tagged NER task.
Exports to ONNX format for production inference.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Any
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)
from datasets import Dataset as HFDataset
import numpy as np


# Label schema for NER
LABELS = ['O', 'B-MERCHANT', 'I-MERCHANT', 'B-PRODUCT', 'I-PRODUCT',
          'B-GEO', 'I-GEO', 'B-CHANNEL', 'I-CHANNEL', 'B-REF_CODE', 'I-REF_CODE',
          'B-AMOUNT_WORD', 'I-AMOUNT_WORD', 'B-KEYWORD', 'I-KEYWORD']

LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}


class TransactionNERDataset(Dataset):
    """Dataset for NER training."""
    
    def __init__(self, texts: List[str], labels: List[List[int]], tokenizer):
        """
        Initialize dataset.
        
        Args:
            texts: List of text strings
            labels: List of label sequences (token-level)
            tokenizer: Tokenizer instance
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        labels = self.labels[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt'
        )
        
        # Align labels with tokenization
        token_labels = self._align_labels(text, labels, encoding)
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(token_labels, dtype=torch.long)
        }
    
    def _align_labels(self, text: str, labels: List[int], encoding) -> List[int]:
        """Align labels with tokenization."""
        # Align labels with wordpiece tokenization
        token_labels = []
        word_ids = encoding.word_ids(batch_index=0) if hasattr(encoding, 'word_ids') else None
        
        if word_ids is None:
            # Fallback: use offset mapping
            offsets = encoding.get('offset_mapping', [])
            # Simple mapping - assign label to first token of each word
            prev_word_id = None
            label_idx = 0
            for offset in offsets:
                if offset[0] == offset[1]:  # Special token
                    token_labels.append(-100)
                else:
                    if label_idx < len(labels):
                        token_labels.append(labels[label_idx])
                        label_idx += 1
                    else:
                        token_labels.append(LABEL2ID['O'])
        else:
            # Use word_ids for proper alignment
            prev_word_id = None
            label_idx = 0
            for word_id in word_ids:
                if word_id is None:
                    token_labels.append(-100)  # Ignore special tokens
                elif word_id != prev_word_id:
                    # New word - get label
                    if label_idx < len(labels):
                        token_labels.append(labels[label_idx])
                        label_idx += 1
                    else:
                        token_labels.append(LABEL2ID['O'])
                    prev_word_id = word_id
                else:
                    # Subword - use I- prefix if needed or -100
                    if label_idx > 0 and labels[label_idx - 1] != LABEL2ID['O']:
                        # Check if previous label is B- tag
                        prev_label_id = labels[label_idx - 1]
                        prev_label = ID2LABEL.get(prev_label_id, 'O')
                        if prev_label.startswith('B-'):
                            # Convert to I- tag
                            i_label = 'I-' + prev_label[2:]
                            if i_label in LABEL2ID:
                                token_labels.append(LABEL2ID[i_label])
                            else:
                                token_labels.append(prev_label_id)
                        else:
                            token_labels.append(prev_label_id)
                    else:
                        token_labels.append(-100)
        
        return token_labels


def load_training_data(data_path: str, label_source: str = "heuristic", max_samples: int = None) -> Tuple[List[str], List[List[int]]]:
    """
    Load training data from CSV file.
    
    Args:
        data_path: Path to training CSV file
        
    Returns:
        Tuple of (texts, labels)
    """
    df = pd.read_csv(data_path)
    
    texts: List[str] = []
    labels: List[List[int]] = []
    
    # Optional subsampling to keep CPU usage low
    if max_samples is not None and max_samples > 0:
        df = df.head(max_samples)
    
    # For MVP, allow two weak-labeling strategies:
    # - 'heuristic': simple word-based rules
    # - 'ner': use rule-based NER extractor to generate BIO spans
    use_ner_labels = label_source == "ner"
    
    # Lazy import to avoid overhead when not needed
    ner_extractor = None
    normalizer = None
    if use_ner_labels:
        # Ensure both libs/ml-common and apps/svc-classifier are on sys.path
        project_root = Path(__file__).parent.parent
        sys.path.insert(0, str(project_root / "libs" / "ml-common"))
        sys.path.insert(0, str(project_root / "apps" / "svc-classifier"))
        from core.ner import MBertNerExtractor, SpanType  # type: ignore
        from core.normalizer import TransactionNormalizer  # type: ignore
        ner_extractor = MBertNerExtractor(use_onnx=False)
        normalizer = TransactionNormalizer()
    
    for _, row in df.iterrows():
        description = str(row.get('description', ''))
        if not description:
            continue
        
        if use_ner_labels and ner_extractor is not None and normalizer is not None:
            # Use rule-based NER to generate BIO labels on normalized text
            norm_text = normalizer.normalize(description)
            tokens, token_spans = ner_extractor._tokenize(norm_text)  # type: ignore[attr-defined]
            spans = ner_extractor._extract_with_rules(norm_text, tokens, token_spans)  # type: ignore[attr-defined]
            
            # Initialize all tokens as 'O'
            token_labels_str: List[str] = ["O"] * len(tokens)
            
            # Assign BIO tags for each span
            for span in spans:
                span_type = span.type
                if span_type == SpanType.MERCHANT:
                    prefix_b = "B-MERCHANT"
                    prefix_i = "I-MERCHANT"
                elif span_type == SpanType.PRODUCT:
                    prefix_b = "B-PRODUCT"
                    prefix_i = "I-PRODUCT"
                elif span_type == SpanType.GEO:
                    prefix_b = "B-GEO"
                    prefix_i = "I-GEO"
                elif span_type == SpanType.CHANNEL:
                    prefix_b = "B-CHANNEL"
                    prefix_i = "I-CHANNEL"
                elif span_type == SpanType.REF_CODE:
                    prefix_b = "B-REF_CODE"
                    prefix_i = "I-REF_CODE"
                elif span_type == SpanType.AMOUNT_WORD:
                    prefix_b = "B-AMOUNT_WORD"
                    prefix_i = "I-AMOUNT_WORD"
                elif span_type == SpanType.KEYWORD:
                    prefix_b = "B-KEYWORD"
                    prefix_i = "I-KEYWORD"
                else:
                    continue
                
                # Determine which tokens fall inside this span
                for i, (start, end) in enumerate(token_spans):
                    if start >= span.start and end <= span.end:
                        if token_labels_str[i] != "O":
                            continue  # Don't overwrite existing labels
                        # B- for first token in span, I- for subsequent tokens
                        token_labels_str[i] = prefix_b if start == span.start else prefix_i
            
            # Convert label strings to IDs
            text_labels = [LABEL2ID.get(lbl, LABEL2ID["O"]) for lbl in token_labels_str]
        else:
            # Fallback: simple heuristic word-based labels
            words = description.lower().split()
            text_labels = generate_labels(description, words)
        
        texts.append(description)
        labels.append(text_labels)
    
    return texts, labels


def generate_labels(text: str, words: List[str]) -> List[int]:
    """
    Generate BIO labels for text (rule-based for MVP).
    
    Args:
        text: Input text
        words: Tokenized words
        
    Returns:
        List of label IDs
    """
    labels = []
    
    text_lower = text.lower()
    
    for word in words:
        word_lower = word.lower()
        
        # Check for MERCHANT (text after "to")
        if 'to' in text_lower and text_lower.index('to') < text_lower.index(word_lower):
            labels.append(LABEL2ID['B-MERCHANT'])
        # Check for CHANNEL
        elif word_lower in ['upi', 'gpay', 'phonepe', 'paytm', 'imps', 'card']:
            labels.append(LABEL2ID['B-CHANNEL'])
        # Check for GEO
        elif word_lower in ['indiranagar', 'ameerpet', 'bangalore', 'mumbai', 'delhi']:
            labels.append(LABEL2ID['B-GEO'])
        # Check for REF_CODE
        elif word_lower in ['rrn', 'utr', 'ref']:
            labels.append(LABEL2ID['B-REF_CODE'])
        # Check for AMOUNT_WORD
        elif word_lower in ['rs', 'inr', '₹']:
            labels.append(LABEL2ID['B-AMOUNT_WORD'])
        # Check for KEYWORD
        elif word_lower in ['rent', 'emi', 'recharge', 'broadband', 'dth', 'canteen']:
            labels.append(LABEL2ID['B-KEYWORD'])
        else:
            labels.append(LABEL2ID['O'])
    
    return labels


def train_model(
    model_name: str,
    train_texts: List[str],
    train_labels: List[List[int]],
    val_texts: List[str],
    val_labels: List[List[int]],
    output_dir: str,
    num_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5
):
    """
    Train NER model.
    
    Args:
        model_name: Model name (e.g., 'bert-base-multilingual-cased')
        train_texts: Training texts
        train_labels: Training labels
        val_texts: Validation texts
        val_labels: Validation labels
        output_dir: Output directory
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
    """
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )
    
    # Create datasets
    train_dataset = TransactionNERDataset(train_texts, train_labels, tokenizer)
    val_dataset = TransactionNERDataset(val_texts, val_labels, tokenizer)
    
    # Data collator
    data_collator = DataCollatorForTokenClassification(tokenizer)
    
    # Training arguments (kept minimal for compatibility / CPU safety)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        logging_dir=f'{output_dir}/logs',
        logging_steps=100,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    # Train
    print("Starting training...")
    trainer.train()
    
    # Save model
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"Model saved to {output_dir}")


def export_to_onnx(model_path: str, output_path: str):
    """
    Export model to ONNX format.
    
    Args:
        model_path: Path to trained model
        output_path: Path to save ONNX model
    """
    try:
        from transformers import AutoModelForTokenClassification
        import torch.onnx
        
        # Load model
        model = AutoModelForTokenClassification.from_pretrained(model_path)
        model.eval()
        
        # Create dummy input
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        dummy_text = "upi to indiranagar tea stall 98xxxxx234@okicici rs 20"
        encoding = tokenizer(dummy_text, return_tensors='pt', padding=True, truncation=True)
        
        # Export to ONNX
        torch.onnx.export(
            model,
            (encoding['input_ids'], encoding['attention_mask']),
            output_path,
            input_names=['input_ids', 'attention_mask'],
            output_names=['logits'],
            dynamic_axes={
                'input_ids': {0: 'batch_size', 1: 'sequence_length'},
                'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
                'logits': {0: 'batch_size', 1: 'sequence_length'}
            },
            opset_version=11
        )
        
        print(f"ONNX model exported to {output_path}")
    except Exception as e:
        print(f"Error exporting to ONNX: {e}")
        print("ONNX export failed. Model saved in PyTorch format.")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train NER model')
    parser.add_argument('--train_data', type=str, required=True,
                        help='Path to training CSV file')
    parser.add_argument('--val_data', type=str, required=True,
                        help='Path to validation CSV file')
    parser.add_argument('--model_name', type=str, default='bert-base-multilingual-cased',
                        help='Model name')
    parser.add_argument('--output_dir', type=str, default='models/ner',
                        help='Output directory')
    parser.add_argument('--num_epochs', type=int, default=3,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--export_onnx', action='store_true',
                        help='Export to ONNX format')
    parser.add_argument('--label_source', type=str, default='heuristic',
                        choices=['heuristic', 'ner'],
                        help='Source of weak labels: simple heuristics or rule-based NER.')
    parser.add_argument('--max_train_samples', type=int, default=5000,
                        help='Maximum number of training samples (to keep CPU load manageable).')
    parser.add_argument('--max_val_samples', type=int, default=1000,
                        help='Maximum number of validation samples.')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load training data
    print("Loading training data...")
    train_texts, train_labels = load_training_data(
        args.train_data,
        label_source=args.label_source,
        max_samples=args.max_train_samples
    )
    val_texts, val_labels = load_training_data(
        args.val_data,
        label_source=args.label_source,
        max_samples=args.max_val_samples
    )
    
    print(f"Training samples: {len(train_texts)}")
    print(f"Validation samples: {len(val_texts)}")
    
    # Train model
    train_model(
        model_name=args.model_name,
        train_texts=train_texts,
        train_labels=train_labels,
        val_texts=val_texts,
        val_labels=val_labels,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate
    )
    
    # Export to ONNX if requested
    if args.export_onnx:
        onnx_path = os.path.join(args.output_dir, 'ner_model.onnx')
        export_to_onnx(args.output_dir, onnx_path)
    
    # Save label mappings
    label_mappings = {
        'label2id': LABEL2ID,
        'id2label': ID2LABEL,
        'labels': LABELS
    }
    with open(os.path.join(args.output_dir, 'label_mappings.json'), 'w') as f:
        json.dump(label_mappings, f, indent=2)
    
    print("Training completed!")


if __name__ == '__main__':
    main()


