"""
TXNomy Classifier Configuration
Handles model paths, config file paths, and environment variables.
"""
import os
from pathlib import Path
from typing import Optional


def get_package_root() -> Path:
    """
    Get the root directory of the txnomy-classifier package.
    
    Returns:
        Path to package root (libs/txnomy-classifier/)
    """
    # This file is at libs/txnomy-classifier/txnomy_classifier/config.py
    # Package root is libs/txnomy-classifier/
    current_file = Path(__file__)
    return current_file.parent.parent


def resolve_model_path(
    env_var: str,
    default_relative: str,
    description: str = "model"
) -> str:
    """
    Resolve model path from environment variable or default.
    
    Priority:
    1. Environment variable (if set and absolute path)
    2. Environment variable (if set, relative to package root)
    3. Default relative path (relative to package root)
    4. Default relative path (relative to project root if package root not found)
    
    Args:
        env_var: Environment variable name
        default_relative: Default relative path from package root
        description: Description for error messages
    
    Returns:
        Resolved absolute path
    """
    package_root = get_package_root()
    
    # Check environment variable
    env_path = os.getenv(env_var)
    if env_path:
        if os.path.isabs(env_path):
            # Absolute path provided
            return env_path
        else:
            # Relative path - try relative to package root first
            candidate = package_root / env_path
            if candidate.exists():
                return str(candidate.resolve())
            # Try relative to current working directory
            cwd_path = Path.cwd() / env_path
            if cwd_path.exists():
                return str(cwd_path.resolve())
            # Return as-is (will be resolved later or error)
            return env_path
    
    # Use default relative path
    default_path = package_root / default_relative
    if default_path.exists():
        return str(default_path.resolve())
    
    # Try relative to project root (for backward compatibility)
    # Project root is typically 2 levels up from package root
    project_root = package_root.parent.parent
    project_default = project_root / default_relative
    if project_default.exists():
        return str(project_default.resolve())
    
    # Return default (may not exist yet - that's OK for lazy loading)
    return str(default_path.resolve())


def resolve_config_path(
    env_var: str,
    default_relative: str,
    description: str = "config file"
) -> str:
    """
    Resolve config file path from environment variable or default.
    
    Same priority as resolve_model_path.
    
    Args:
        env_var: Environment variable name
        default_relative: Default relative path from package root
        description: Description for error messages
    
    Returns:
        Resolved absolute path
    """
    return resolve_model_path(env_var, default_relative, description)


# Model path configuration
NER_MODEL_PATH = resolve_model_path(
    'NER_MODEL_PATH',
    'models/ner_weak_ner',
    'NER model'
)

SENTENCE_MODEL_NAME = os.getenv(
    'SENTENCE_MODEL_NAME',
    'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
)

KEYWORD_LEXICON_PATH = resolve_config_path(
    'KEYWORD_LEXICON_PATH',
    'config/keyword_lexicon.json',
    'keyword lexicon'
)

SHOPTYPE_WORDS_PATH = resolve_config_path(
    'SHOPTYPE_WORDS_PATH',
    'config/shoptype_words.json',
    'shoptype words'
)

# Taxonomy path configuration
TAXONOMY_PATH = resolve_config_path(
    'TAXONOMY_PATH',
    '../../libs/ml-common/ml_common/taxonomy.json',
    'taxonomy'
)

# ONNX configuration
NER_USE_ONNX = os.getenv('NER_USE_ONNX', 'false').lower() == 'true'
ONNX_MODEL_PATH = resolve_model_path(
    'ONNX_MODEL_PATH',
    'models/ner_weak_ner/model.onnx',
    'ONNX model'
)

