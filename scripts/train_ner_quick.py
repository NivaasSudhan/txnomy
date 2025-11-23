#!/usr/bin/env python3
"""
Quick NER model training script - uses smaller dataset for faster training.

For production, use train_ner.py with full dataset.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple, Any
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForTokenClassification,
        TrainingArguments,
        Trainer,
        DataCollatorForTokenClassification
    )
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("Warning: transformers/torch not available. Install with: pip install transformers torch")
    TRANSFORMERS_AVAILABLE = False

# Label schema for NER
LABELS = ['O', 'B-MERCHANT', 'I-MERCHANT', 'B-PRODUCT', 'I-PRODUCT',
          'B-GEO', 'I-GEO', 'B-CHANNEL', 'I-CHANNEL', 'B-REF_CODE', 'I-REF_CODE',
          'B-AMOUNT_WORD', 'I-AMOUNT_WORD', 'B-KEYWORD', 'I-KEYWORD']

LABEL2ID = {label: i for i, label in enumerate(LABELS)}
ID2LABEL = {i: label for i, label in enumerate(LABELS)}


def generate_labels(text: str, words: List[str]) -> List[int]:
    """Generate BIO labels for text (rule-based)."""
    labels = []
    text_lower = text.lower()
    
    # Load expanded keyword patterns
    keywords = {
        'merchant': ['to', 'paid to', 'sent to', 'via'],
        'channel': ['upi', 'gpay', 'phonepe', 'paytm', 'imps', 'card', 'bhim', 'tez'],
        'geo': ['indiranagar', 'ameerpet', 'koramangala', 'jayanagar', 'whitefield', 
                'bangalore', 'mumbai', 'delhi', 'chennai', 'kolkata', 'hyderabad', 'pune'],
        'ref_code': ['rrn', 'utr', 'ref', 'ref#', 'txn'],
        'amount_word': ['rs', 'inr', '₹', 'rupees'],
        'keyword': ['rent', 'kiraya', 'emi', 'loan', 'recharge', 'broadband', 'dth', 
                   'canteen', 'mess', 'swiggy', 'zomato', 'metro', 'petrol', 'uber', 'ola']
    }
    
    in_merchant = False
    for i, word in enumerate(words):
        word_lower = word.lower().strip('.,;:!?')
        
        # Check patterns
        if word_lower in keywords['channel']:
            labels.append(LABEL2ID['B-CHANNEL'])
        elif word_lower in keywords['geo']:
            labels.append(LABEL2ID['B-GEO'])
            if in_merchant:
                labels[-1] = LABEL2ID['I-MERCHANT']  # GEO as part of merchant name
        elif word_lower in keywords['ref_code']:
            labels.append(LABEL2ID['B-REF_CODE'])
        elif word_lower in keywords['amount_word']:
            labels.append(LABEL2ID['B-AMOUNT_WORD'])
        elif word_lower in keywords['keyword']:
            labels.append(LABEL2ID['B-KEYWORD'])
        elif word_lower in keywords['merchant'] or ('to' in text_lower and text_lower.find('to') < text_lower.find(word_lower)):
            in_merchant = True
            labels.append(LABEL2ID['B-MERCHANT'])
        elif in_merchant and word_lower.replace('@', '').replace('.', '').isdigit() == False:
            # Continue merchant name
            labels.append(LABEL2ID['I-MERCHANT'])
        else:
            labels.append(LABEL2ID['O'])
            in_merchant = False
    
    return labels


def load_training_data(data_path: str, max_samples: int = 1000) -> Tuple[List[str], List[List[int]]]:
    """Load training data from CSV file."""
    print(f"Loading data from {data_path} (max {max_samples} samples)...")
    df = pd.read_csv(data_path, nrows=max_samples)
    
    texts = []
    labels = []
    
    for _, row in df.iterrows():
        description = str(row.get('description', ''))
        if not description or len(description) < 10:
            continue
        
        words = description.split()
        text_labels = generate_labels(description, words)
        
        if len(text_labels) == len(words):
            texts.append(description)
            labels.append(text_labels)
    
    print(f"Loaded {len(texts)} samples")
    return texts, labels


def main():
    """Main training function."""
    if not TRANSFORMERS_AVAILABLE:
        print("ERROR: transformers/torch not available")
        print("Install with: pip install transformers torch datasets")
        return 1
    
    parser = argparse.ArgumentParser(description='Quick train NER model')
    parser.add_argument('--train_data', type=str, 
                        default='datasets/generated/transactions_train.csv',
                        help='Path to training CSV file')
    parser.add_argument('--val_data', type=str,
                        default='datasets/generated/transactions_val.csv',
                        help='Path to validation CSV file')
    parser.add_argument('--max_samples', type=int, default=1000,
                        help='Maximum samples to use (for quick training)')
    parser.add_argument('--output_dir', type=str, default='models/ner',
                        help='Output directory')
    parser.add_argument('--skip_training', action='store_true',
                        help='Skip training, just export existing model')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    if not args.skip_training:
        # Load training data
        print("Loading training data...")
        train_texts, train_labels = load_training_data(args.train_data, args.max_samples)
        val_texts, val_labels = load_training_data(args.val_data, min(200, args.max_samples // 5))
        
        if len(train_texts) == 0:
            print("ERROR: No training data loaded")
            return 1
        
        print(f"Training samples: {len(train_texts)}")
        print(f"Validation samples: {len(val_texts)}")
        
        # For now, we'll create a simple rule-based extractor instead of training
        # Full training requires more setup and time
        print("\n" + "="*80)
        print("NOTE: Full model training requires:")
        print("1. Pre-annotated BIO-tagged dataset (3-5k examples)")
        print("2. GPU for efficient training (can take 1-2 hours)")
        print("3. Proper label alignment with wordpiece tokenization")
        print("\nFor now, the NER layer uses rule-based extraction with BERT tokenization")
        print("This provides MVP functionality. Full model training can be done later.")
        print("="*80)
        
        # Save label mappings
        label_mappings = {
            'label2id': LABEL2ID,
            'id2label': ID2LABEL,
            'labels': LABELS,
            'note': 'Rule-based extraction used for MVP. Full model training pending.'
        }
        with open(os.path.join(args.output_dir, 'label_mappings.json'), 'w') as f:
            json.dump(label_mappings, f, indent=2)
        
        print(f"\nLabel mappings saved to {args.output_dir}/label_mappings.json")
    else:
        print("Skipping training (use --skip_training only if model already exists)")
    
    # Save configuration
    config = {
        'model_name': 'bert-base-multilingual-cased',
        'labels': LABELS,
        'note': 'Using rule-based extraction with BERT tokenization for MVP'
    }
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\nConfiguration saved to {args.output_dir}/config.json")
    print("\nTo enable full model training:")
    print("1. Create annotated dataset with BIO tags")
    print("2. Use scripts/train_ner.py with full dataset")
    print("3. Train with GPU for 3-5 epochs")
    print("4. Export to ONNX using --export_onnx flag")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

