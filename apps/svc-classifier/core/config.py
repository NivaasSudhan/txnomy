"""
Classifier Configuration System
Loads settings from environment variables, config file, or Django settings.
"""
import os
import json
import yaml
from typing import Dict, Any, Optional
from pathlib import Path
from django.conf import settings


class ClassifierConfig:
    """
    Configuration manager for classifier settings.
    Loads from:
    1. Environment variables (.env file via python-dotenv)
    2. Config file (JSON/YAML) via CLASSIFIER_CONFIG_PATH env var
    3. Django settings (fallback)
    """
    
    # Default values
    DEFAULT_FEEDBACK_THRESHOLD = 0.70
    DEFAULT_UNKNOWN_CONFIDENCE_THRESHOLD = 0.25  # Lowered from 0.30 for better Unknown handling
    DEFAULT_CONSENSUS_THRESHOLD = 3.0
    DEFAULT_IMMEDIATE_FEEDBACK_CONFIDENCE = 0.90
    DEFAULT_VECTOR_UPDATE_THRESHOLD = 10
    DEFAULT_PRIMARY_THRESHOLD = 0.60
    DEFAULT_SECONDARY_THRESHOLD = 0.30
    DEFAULT_RECENCY_DECAY_DAYS = 180
    DEFAULT_RECENCY_DECAY_FACTOR = 0.5
    
    DEFAULT_REPUTATION_TIERS = {
        'new': 0.2,
        'regular': 1.0,
        'power': 3.0
    }
    
    DEFAULT_REPUTATION_THRESHOLDS = {
        'regular': 5,  # correct feedbacks needed
        'power': 20
    }
    
    def __init__(self):
        self._config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from multiple sources."""
        config = {}
        
        # 1. Load from config file if specified
        config_path = os.getenv('CLASSIFIER_CONFIG_PATH')
        if config_path and os.path.exists(config_path):
            config.update(self._load_config_file(config_path))
        
        # 2. Load from environment variables (override config file)
        config.update(self._load_from_env())
        
        # 3. Load from Django settings (fallback)
        config.update(self._load_from_django_settings())
        
        return config
    
    def _load_config_file(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from JSON or YAML file."""
        path = Path(config_path)
        if not path.exists():
            return {}
        
        try:
            with open(path, 'r') as f:
                if path.suffix in ['.yaml', '.yml']:
                    return yaml.safe_load(f) or {}
                else:
                    return json.load(f) or {}
        except Exception as e:
            print(f"Warning: Could not load config file {config_path}: {e}")
            return {}
    
    def _load_from_env(self) -> Dict[str, Any]:
        """Load configuration from environment variables."""
        config = {}
        
        # Feedback thresholds
        if os.getenv('FEEDBACK_THRESHOLD'):
            config['FEEDBACK_THRESHOLD'] = float(os.getenv('FEEDBACK_THRESHOLD'))
        if os.getenv('UNKNOWN_CONFIDENCE_THRESHOLD'):
            config['UNKNOWN_CONFIDENCE_THRESHOLD'] = float(os.getenv('UNKNOWN_CONFIDENCE_THRESHOLD'))
        if os.getenv('CONSENSUS_THRESHOLD'):
            config['CONSENSUS_THRESHOLD'] = float(os.getenv('CONSENSUS_THRESHOLD'))
        if os.getenv('IMMEDIATE_FEEDBACK_CONFIDENCE'):
            config['IMMEDIATE_FEEDBACK_CONFIDENCE'] = float(os.getenv('IMMEDIATE_FEEDBACK_CONFIDENCE'))
        if os.getenv('VECTOR_UPDATE_THRESHOLD'):
            config['VECTOR_UPDATE_THRESHOLD'] = int(os.getenv('VECTOR_UPDATE_THRESHOLD'))
        
        # Category thresholds
        if os.getenv('PRIMARY_THRESHOLD'):
            config['PRIMARY_THRESHOLD'] = float(os.getenv('PRIMARY_THRESHOLD'))
        if os.getenv('SECONDARY_THRESHOLD'):
            config['SECONDARY_THRESHOLD'] = float(os.getenv('SECONDARY_THRESHOLD'))
        
        # Recency decay
        if os.getenv('RECENCY_DECAY_DAYS'):
            config['RECENCY_DECAY_DAYS'] = int(os.getenv('RECENCY_DECAY_DAYS'))
        if os.getenv('RECENCY_DECAY_FACTOR'):
            config['RECENCY_DECAY_FACTOR'] = float(os.getenv('RECENCY_DECAY_FACTOR'))
        
        return config
    
    def _load_from_django_settings(self) -> Dict[str, Any]:
        """Load configuration from Django settings (fallback)."""
        config = {}
        
        # Check if classifier config exists in Django settings
        if hasattr(settings, 'CLASSIFIER_CONFIG'):
            config.update(settings.CLASSIFIER_CONFIG)
        
        return config
    
    @property
    def FEEDBACK_THRESHOLD(self) -> float:
        """Confidence threshold for triggering feedback (< this triggers feedback)."""
        return self._config.get('FEEDBACK_THRESHOLD', self.DEFAULT_FEEDBACK_THRESHOLD)
    
    @property
    def UNKNOWN_CONFIDENCE_THRESHOLD(self) -> float:
        """Confidence threshold below which Unknown category is returned."""
        return self._config.get('UNKNOWN_CONFIDENCE_THRESHOLD', self.DEFAULT_UNKNOWN_CONFIDENCE_THRESHOLD)
    
    @property
    def CONSENSUS_THRESHOLD(self) -> float:
        """Weighted consensus threshold (default 3.0)."""
        return self._config.get('CONSENSUS_THRESHOLD', self.DEFAULT_CONSENSUS_THRESHOLD)
    
    @property
    def IMMEDIATE_FEEDBACK_CONFIDENCE(self) -> float:
        """User confidence threshold for immediate processing (default 0.90)."""
        return self._config.get('IMMEDIATE_FEEDBACK_CONFIDENCE', self.DEFAULT_IMMEDIATE_FEEDBACK_CONFIDENCE)
    
    @property
    def VECTOR_UPDATE_THRESHOLD(self) -> int:
        """Number of successful categorizations before vector update."""
        return self._config.get('VECTOR_UPDATE_THRESHOLD', self.DEFAULT_VECTOR_UPDATE_THRESHOLD)
    
    @property
    def PRIMARY_THRESHOLD(self) -> float:
        """Primary category threshold (>60% of total score)."""
        return self._config.get('PRIMARY_THRESHOLD', self.DEFAULT_PRIMARY_THRESHOLD)
    
    @property
    def SECONDARY_THRESHOLD(self) -> float:
        """Secondary category threshold (30-60% of total score)."""
        return self._config.get('SECONDARY_THRESHOLD', self.DEFAULT_SECONDARY_THRESHOLD)
    
    @property
    def RECENCY_DECAY_DAYS(self) -> int:
        """Days for recency decay (default 180 = 6 months)."""
        return self._config.get('RECENCY_DECAY_DAYS', self.DEFAULT_RECENCY_DECAY_DAYS)
    
    @property
    def RECENCY_DECAY_FACTOR(self) -> float:
        """Recency decay factor (default 0.5 = 50% reduction)."""
        return self._config.get('RECENCY_DECAY_FACTOR', self.DEFAULT_RECENCY_DECAY_FACTOR)
    
    @property
    def REPUTATION_TIERS(self) -> Dict[str, float]:
        """Reputation tier weights."""
        return self._config.get('REPUTATION_TIERS', self.DEFAULT_REPUTATION_TIERS)
    
    @property
    def REPUTATION_THRESHOLDS(self) -> Dict[str, int]:
        """Reputation tier thresholds (correct feedbacks needed)."""
        return self._config.get('REPUTATION_THRESHOLDS', self.DEFAULT_REPUTATION_THRESHOLDS)
    
    def get_all_config(self) -> Dict[str, Any]:
        """Get all configuration values."""
        return {
            'FEEDBACK_THRESHOLD': self.FEEDBACK_THRESHOLD,
            'UNKNOWN_CONFIDENCE_THRESHOLD': self.UNKNOWN_CONFIDENCE_THRESHOLD,
            'CONSENSUS_THRESHOLD': self.CONSENSUS_THRESHOLD,
            'IMMEDIATE_FEEDBACK_CONFIDENCE': self.IMMEDIATE_FEEDBACK_CONFIDENCE,
            'VECTOR_UPDATE_THRESHOLD': self.VECTOR_UPDATE_THRESHOLD,
            'PRIMARY_THRESHOLD': self.PRIMARY_THRESHOLD,
            'SECONDARY_THRESHOLD': self.SECONDARY_THRESHOLD,
            'RECENCY_DECAY_DAYS': self.RECENCY_DECAY_DAYS,
            'RECENCY_DECAY_FACTOR': self.RECENCY_DECAY_FACTOR,
            'REPUTATION_TIERS': self.REPUTATION_TIERS,
            'REPUTATION_THRESHOLDS': self.REPUTATION_THRESHOLDS,
        }


# Singleton instance
_config_instance: Optional[ClassifierConfig] = None


def get_classifier_config() -> ClassifierConfig:
    """Get singleton ClassifierConfig instance."""
    global _config_instance
    if _config_instance is None:
        _config_instance = ClassifierConfig()
    return _config_instance

