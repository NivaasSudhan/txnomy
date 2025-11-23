#!/usr/bin/env python3
"""
Training Script for Fine-Tuning Sentence Transformer Model

Fine-tunes paraphrase-multilingual-MiniLM-L12-v2 on transaction data
using contrastive learning with MultipleNegativesRankingLoss.
"""
import sys
import os
from pathlib import Path
import logging
import random
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer, InputExample, losses, evaluation
    from torch.utils.data import DataLoader
except ImportError:
    logger.error("sentence-transformers not installed. Install with: pip install sentence-transformers")
    sys.exit(1)

from training.config import TRAINING_CONFIG
from training.data_loader import (
    load_training_data,
    get_taxonomy_descriptions,
    generate_triplets,
    split_triplets
)


def train_model():
    """Main training function."""
    # Set random seeds for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    logger.info("=" * 80)
    logger.info("TXNomy Fine-Tuning Training")
    logger.info("=" * 80)
    
    # Load configuration
    config = TRAINING_CONFIG
    logger.info(f"Base model: {config['base_model']}")
    logger.info(f"Output directory: {config['output_dir']}")
    logger.info(f"Epochs: {config['epochs']}")
    logger.info(f"Batch size: {config['batch_size']}")
    logger.info(f"Learning rate: {config['learning_rate']}")
    
    # Load training data
    logger.info("\n" + "=" * 80)
    logger.info("Loading Training Data")
    logger.info("=" * 80)
    df = load_training_data(config)
    
    # Validate training data
    if df is None or len(df) == 0:
        raise ValueError("No training data loaded! Check data sources in config.")
    
    if len(df) < config['batch_size']:
        raise ValueError(f"Insufficient training data: {len(df)} samples, need at least {config['batch_size']} (batch_size)")
    
    # Check for empty transaction strings
    empty_count = df['transaction_string'].str.strip().eq('').sum()
    if empty_count > 0:
        logger.warning(f"Found {empty_count} empty transaction strings, filtering them out...")
        df = df[df['transaction_string'].str.strip().ne('')].copy()
    
    if len(df) < config['batch_size']:
        raise ValueError(f"After filtering empty strings: {len(df)} samples, need at least {config['batch_size']}")
    
    logger.info(f"✓ Loaded {len(df)} valid training samples")
    
    # Calculate class distribution and weights
    logger.info("\n" + "=" * 80)
    logger.info("Class Distribution Analysis")
    logger.info("=" * 80)
    category_counts = df['category'].value_counts()
    total_samples = len(df)
    num_classes = len(category_counts)
    
    logger.info(f"Total categories: {num_classes}")
    logger.info(f"Category distribution:")
    for cat, count in category_counts.items():
        percentage = (count / total_samples) * 100
        logger.info(f"  {cat}: {count} ({percentage:.1f}%)")
    
    # Calculate class weights for potential weighted sampling
    # Weight = total_samples / (num_classes * samples_per_class)
    # Higher weight = underrepresented class (should be sampled more)
    class_weights = {}
    for cat, count in category_counts.items():
        if count > 0:
            weight = total_samples / (num_classes * count)
            class_weights[cat] = weight
        else:
            class_weights[cat] = 0.0
    
    logger.info(f"\nClass weights (for reference):")
    for cat, weight in sorted(class_weights.items(), key=lambda x: x[1], reverse=True)[:10]:
        logger.info(f"  {cat}: {weight:.3f}")
    
    # Note: MultipleNegativesRankingLoss doesn't directly support class weights
    # We use balanced shuffling (already done) and smaller learning rate to handle imbalance
    logger.info("\nNote: Using balanced shuffling and reduced learning rate for class imbalance")
    
    # Load taxonomy descriptions
    logger.info("\nLoading taxonomy descriptions...")
    taxonomy_descriptions = get_taxonomy_descriptions()
    
    if not taxonomy_descriptions or len(taxonomy_descriptions) == 0:
        raise ValueError("No taxonomy descriptions loaded! Check taxonomy.json file.")
    
    logger.info(f"✓ Loaded {len(taxonomy_descriptions)} category descriptions")
    
    # Validate categories in training data exist in taxonomy
    data_categories = set(df['category'].unique())
    taxonomy_categories = set(taxonomy_descriptions.keys())
    missing_categories = data_categories - taxonomy_categories
    
    if missing_categories:
        logger.warning(f"Found {len(missing_categories)} categories in data but not in taxonomy: {missing_categories}")
        logger.warning("These categories will use category name as description. Consider adding them to taxonomy.json")
        # Add missing categories with their names as descriptions
        for cat in missing_categories:
            taxonomy_descriptions[cat] = cat
    
    # Generate triplets
    logger.info("\n" + "=" * 80)
    logger.info("Generating Triplets")
    logger.info("=" * 80)
    triplets = generate_triplets(df, taxonomy_descriptions, batch_size=config['batch_size'])
    
    # Split into train/val/test
    logger.info("\n" + "=" * 80)
    logger.info("Splitting Data")
    logger.info("=" * 80)
    train_triplets, val_triplets, test_triplets = split_triplets(
        triplets,
        train_split=config['train_split'],
        val_split=config['val_split'],
        test_split=config['test_split']
    )
    
    # Convert triplets to InputExample format
    # Note: MultipleNegativesRankingLoss expects pairs (anchor, positive), not triplets.
    # The loss function automatically treats other samples in the batch as negatives.
    logger.info("\nConverting triplets to pairs for InputExample format...")
    
    # Filter out empty strings
    train_examples = []
    for anchor, positive, _ in train_triplets:
        anchor = str(anchor).strip()
        positive = str(positive).strip()
        if anchor and positive:  # Skip empty strings
            train_examples.append(InputExample(texts=[anchor, positive]))
    
    val_examples = []
    for anchor, positive, _ in val_triplets:
        anchor = str(anchor).strip()
        positive = str(positive).strip()
        if anchor and positive:  # Skip empty strings
            val_examples.append(InputExample(texts=[anchor, positive]))
    
    # Validate we have enough examples
    if len(train_examples) < config['batch_size']:
        raise ValueError(f"Insufficient training examples after filtering: {len(train_examples)}, need at least {config['batch_size']}")
    
    logger.info(f"✓ Train examples: {len(train_examples)}")
    logger.info(f"✓ Val examples: {len(val_examples)}")
    
    # Initialize model
    logger.info("\n" + "=" * 80)
    logger.info("Initializing Model")
    logger.info("=" * 80)
    logger.info(f"Loading base model: {config['base_model']}")
    model = SentenceTransformer(config['base_model'])
    logger.info(f"✓ Model loaded: {model.get_sentence_embedding_dimension()} dimensions")
    
    # Verify embedding dimension (must be 384 for compatibility)
    assert model.get_sentence_embedding_dimension() == 384, \
        f"Expected 384-dim embeddings, got {model.get_sentence_embedding_dimension()}"
    
    # Create data loaders
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=config['batch_size'])
    
    # Calculate evaluation steps (evaluate twice per epoch, but at least once)
    num_batches = len(train_dataloader)
    evaluation_steps = max(1, num_batches // 2) if num_batches > 0 else None
    logger.info(f"Training batches per epoch: {num_batches}, evaluation steps: {evaluation_steps}")
    
    # Initialize loss function
    logger.info("\nInitializing loss function...")
    train_loss = losses.MultipleNegativesRankingLoss(model)
    logger.info(f"✓ Loss: {config['loss']}")
    
    # Setup evaluation (optional but recommended)
    logger.info("\nSetting up evaluation...")
    evaluator = None
    if len(val_examples) > 0:
        # Create evaluation examples (anchor, positive pairs)
        # Limit to 1000 examples for speed during training evaluation
        eval_limit = min(1000, len(val_triplets))
        eval_examples = []
        for anchor, positive, _ in val_triplets[:eval_limit]:
            anchor = str(anchor).strip()
            positive = str(positive).strip()
            if anchor and positive:  # Skip empty strings
                eval_examples.append(InputExample(texts=[anchor, positive]))
        
        if len(eval_examples) > 0:
            evaluator = evaluation.EmbeddingSimilarityEvaluator.from_input_examples(
                eval_examples,
                name='validation'
            )
            logger.info(f"✓ Evaluator created with {len(eval_examples)} examples")
        else:
            logger.warning("No valid evaluation examples after filtering empty strings")
    
    # Create output directory
    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"✓ Output directory: {output_dir.absolute()}")
    
    # Training
    logger.info("\n" + "=" * 80)
    logger.info("Starting Training")
    logger.info("=" * 80)
    logger.info(f"Training for {config['epochs']} epochs...")
    
    # Prepare training arguments
    fit_kwargs = {
        'train_objectives': [(train_dataloader, train_loss)],
        'epochs': config['epochs'],
        'warmup_steps': config['warmup_steps'],
        'optimizer_params': {'lr': config['learning_rate']},  # Pass learning rate
        'output_path': str(output_dir),
        'save_best_model': True,
        'show_progress_bar': True
    }
    
    # Add evaluator and evaluation_steps if evaluator exists
    if evaluator is not None and evaluation_steps is not None:
        fit_kwargs['evaluator'] = evaluator
        fit_kwargs['evaluation_steps'] = evaluation_steps
    else:
        logger.warning("Running training without evaluator (no validation metrics)")
    
    model.fit(**fit_kwargs)
    
    # Explicitly save the final model (in case save_best_model didn't work due to evaluator issues)
    logger.info("\nSaving final model...")
    model.save(str(output_dir))
    logger.info(f"✓ Final model saved to: {output_dir.absolute()}")
    
    logger.info("\n" + "=" * 80)
    logger.info("Training Complete!")
    logger.info("=" * 80)
    logger.info(f"✓ Model saved to: {output_dir.absolute()}")
    logger.info(f"\nNext steps:")
    logger.info(f"  1. Verify model loads: python -c \"from sentence_transformers import SentenceTransformer; m = SentenceTransformer('{output_dir}'); print(f'Model loaded: {{m.get_sentence_embedding_dimension()}} dims')\"")
    logger.info(f"  2. Run evaluation: python scripts/evaluate_robustness.py --output-dir out/post_training/")
    logger.info(f"  3. Compare with baseline: diff out/baseline/ out/post_training/")


if __name__ == '__main__':
    try:
        train_model()
    except KeyboardInterrupt:
        logger.info("\n⚠️  Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\n❌ Training failed: {e}", exc_info=True)
        sys.exit(1)

