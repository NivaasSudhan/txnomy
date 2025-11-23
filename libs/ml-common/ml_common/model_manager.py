"""
Model Manager for lazy loading ML models.
Singleton pattern ensures models are loaded only once and shared across requests.
"""
from typing import Optional
import logging
import os

logger = logging.getLogger(__name__)


class ModelManager:
    """
    Singleton manager for ML models.
    Implements lazy loading: models are loaded on first use, not at startup.
    
    This approach:
    - Speeds up Django startup (no model loading delay)
    - Loads models only when needed
    - Shares loaded models across all requests (memory efficient)
    """
    
    _instance = None
    _ner_model = None
    _embedder_model = None
    
    def __new__(cls):
        """Singleton pattern: only one instance exists."""
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
        return cls._instance
    
    @classmethod
    def get_embedder(cls):
        """
        Get sentence transformer embedder model.
        Loads on first call, returns cached instance on subsequent calls.
        
        Priority:
        1. Robust model: models/model_robust_v1/ (if exists) - Operation Lobotomy
        2. Fine-tuned model: models/txnomy-fin-v1/ (if exists)
        3. Environment variable: SENTENCE_MODEL_NAME
        4. Default: paraphrase-multilingual-MiniLM-L12-v2
        
        Returns:
            SentenceTransformerEmbedder instance
        """
        if cls._embedder_model is None:
            from pathlib import Path
            from .embeddings import SentenceTransformerEmbedder
            
            project_root = Path(__file__).parent.parent.parent.parent
            
            # Priority 1: Check for robust model (Operation Lobotomy)
            robust_path = project_root / 'models' / 'model_robust_v1'
            if robust_path.exists() and robust_path.is_dir():
                # Check if it has model files (not just eval directory)
                has_model_files = any(
                    robust_path.glob('*.json') or robust_path.glob('*.bin') or 
                    robust_path.glob('*.safetensors') or robust_path.glob('*.pt')
                )
                if has_model_files:
                    logger.info(f"Loading Robust Model (Operation Lobotomy) from {robust_path}")
                    model_name = str(robust_path.absolute())
                    cls._embedder_model = SentenceTransformerEmbedder(model_name=model_name)
                    logger.info(f"✓ Robust model loaded: {cls._embedder_model.model_name}")
                    return cls._embedder_model
            
            # Priority 2: Check for fine-tuned model
            fine_tuned_path = project_root / 'models' / 'txnomy-fin-v1'
            if fine_tuned_path.exists() and fine_tuned_path.is_dir():
                has_model_files = any(
                    fine_tuned_path.glob('*.json') or fine_tuned_path.glob('*.bin') or 
                    fine_tuned_path.glob('*.safetensors') or fine_tuned_path.glob('*.pt')
                )
                if has_model_files:
                    logger.info(f"Loading Fine-Tuned Financial Brain from {fine_tuned_path}")
                    model_name = str(fine_tuned_path.absolute())
                else:
                    # Fallback to base model if fine-tuned directory is incomplete
                    model_name = os.getenv('SENTENCE_MODEL_NAME', 'paraphrase-multilingual-MiniLM-L12-v2')
                    logger.info("Fine-tuned model directory exists but incomplete, using base model")
            else:
                # Priority 3: Check environment variable
                model_name = os.getenv('SENTENCE_MODEL_NAME', 'paraphrase-multilingual-MiniLM-L12-v2')
                if model_name == 'paraphrase-multilingual-MiniLM-L12-v2':
                    logger.info("Loading Generic Brain (base model)")
                else:
                    logger.info(f"Loading model from environment: {model_name}")
            
            cls._embedder_model = SentenceTransformerEmbedder(model_name=model_name)
            logger.info(f"✓ Sentence Transformer model loaded: {cls._embedder_model.model_name}")
        return cls._embedder_model
    
    @classmethod
    def get_ner_model(cls):
        """
        Get NER model for merchant extraction.
        Loads on first call, returns cached instance on subsequent calls.
        
        Returns:
            MBertNERExtractor instance
        """
        if cls._ner_model is None:
            logger.info("Loading mBERT NER model (first time)...")
            from .ner import MBertNERExtractor
            cls._ner_model = MBertNERExtractor()
            logger.info("✓ mBERT NER model loaded")
        return cls._ner_model
    
    @classmethod
    def clear_models(cls):
        """
        Clear all loaded models (useful for testing or memory management).
        """
        logger.info("Clearing all loaded models...")
        cls._ner_model = None
        cls._embedder_model = None
        logger.info("✓ Models cleared")

