"""
Bayesian fusion for ensemble classification.
Combines multiple signals using probabilistic reasoning.
"""
from typing import Dict, List, Tuple, Optional
import math
from .category_constants import is_filtered_category, is_dataset_category


class BayesianFusion:
    """
    Bayesian fusion for combining classification signals.
    
    Uses Bayes' rule to combine probabilities from multiple sources:
    P(category | signals) ∝ P(signals | category) * P(category)
    
    Advantages:
    - Probabilistically principled
    - Handles uncertainty naturally
    - Can incorporate prior knowledge
    - Adaptive weighting based on signal quality
    """
    
    def __init__(
        self,
        base_priors: Optional[Dict[str, float]] = None,
        signal_quality_weights: Optional[Dict[str, float]] = None
    ):
        """
        Initialize Bayesian fusion.
        
        Args:
            base_priors: Base category priors (if None, use uniform)
            signal_quality_weights: Quality weights for each signal type
        """
        self.base_priors = base_priors or self._uniform_priors()
        self.signal_quality_weights = signal_quality_weights or {
            'pattern': 1.0,  # Pattern rules are high quality
            'keyword': 0.8,  # Keywords are reliable
            'semantic': 0.7,  # Semantic similarity is moderate quality
            'ner': 0.6,  # NER extraction quality varies
            'crowd': 0.9,  # Crowd consensus is high quality
            'history': 0.5  # History is lower quality (not implemented)
        }
    
    def _uniform_priors(self) -> Dict[str, float]:
        """Generate uniform priors for all categories."""
        categories = [
            'Entertainment', 'Financial', 'Food', 'Health', 'Housing',
            'Personal', 'Personal Care', 'Shopping', 'Transport', 'Travel', 'Utilities'
        ]
        prior = 1.0 / len(categories)
        return {cat: prior for cat in categories}
    
    def fuse(
        self,
        signals: Dict[str, Dict[str, float]],
        categories: List[str]
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Fuse multiple signals using Bayesian inference.
        
        Args:
            signals: Dict mapping signal_type -> {category: probability}
            categories: List of all possible categories
        
        Returns:
            Tuple of (best_category, confidence, category_probabilities)
        """
        # Initialize category probabilities with priors
        category_probs = {cat: self.base_priors.get(cat, 0.01) for cat in categories}
        
        # Combine signals using Bayes' rule
        for signal_type, signal_probs in signals.items():
            quality_weight = self.signal_quality_weights.get(signal_type, 0.5)
            
            # Update probabilities: P(cat | signal) ∝ P(signal | cat) * P(cat)
            for category in categories:
                signal_prob = signal_probs.get(category, 0.0)
                
                # Convert confidence to probability if needed
                if signal_prob > 1.0:
                    signal_prob = signal_prob / 100.0  # Assume percentage
                
                # Bayesian update with quality weighting
                # Use log-space for numerical stability
                if signal_prob > 0:
                    likelihood = math.log(signal_prob + 1e-10) * quality_weight
                    category_probs[category] += likelihood
        
        # Normalize probabilities (convert from log-space)
        max_log_prob = max(category_probs.values())
        category_probs = {
            cat: math.exp(prob - max_log_prob)
            for cat, prob in category_probs.items()
        }
        
        # Normalize to sum to 1
        total_prob = sum(category_probs.values())
        if total_prob > 0:
            category_probs = {cat: prob / total_prob for cat, prob in category_probs.items()}
        
        # Find best category
        best_category = max(category_probs.items(), key=lambda x: x[1])[0]
        confidence = category_probs[best_category]
        
        return best_category, confidence, category_probs
    
    def adaptive_fuse(
        self,
        signals: Dict[str, Dict[str, float]],
        signal_uncertainties: Dict[str, float],
        categories: List[str]
    ) -> Tuple[str, float, Dict[str, float]]:
        """
        Adaptive fusion that adjusts weights based on signal uncertainty.
        
        Args:
            signals: Dict mapping signal_type -> {category: probability}
            signal_uncertainties: Dict mapping signal_type -> uncertainty (0-1, lower is better)
            categories: List of all possible categories
        
        Returns:
            Tuple of (best_category, confidence, category_probabilities)
        """
        # Adjust quality weights based on uncertainty
        adjusted_weights = {}
        for signal_type, base_weight in self.signal_quality_weights.items():
            uncertainty = signal_uncertainties.get(signal_type, 0.5)
            # Lower uncertainty = higher weight
            adjusted_weights[signal_type] = base_weight * (1.0 - uncertainty)
        
        # Temporarily update weights
        old_weights = self.signal_quality_weights.copy()
        self.signal_quality_weights = adjusted_weights
        
        try:
            result = self.fuse(signals, categories)
        finally:
            # Restore original weights
            self.signal_quality_weights = old_weights
        
        return result


class CalibratedConfidence:
    """
    Calibrates confidence scores using Platt scaling or isotonic regression.
    
    Calibration ensures that a confidence of 0.8 means 80% of predictions
    with that confidence are correct.
    """
    
    def __init__(self, method: str = 'platt'):
        """
        Initialize calibrator.
        
        Args:
            method: Calibration method ('platt' or 'isotonic')
        """
        self.method = method
        self.calibrator = None
        self.is_fitted = False
    
    def fit(self, confidences: List[float], labels: List[bool]):
        """
        Fit calibrator on validation data.
        
        Args:
            confidences: List of confidence scores
            labels: List of True/False indicating correctness
        """
        try:
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.linear_model import LogisticRegression
            
            if self.method == 'platt':
                # Platt scaling (sigmoid)
                self.calibrator = LogisticRegression()
            else:
                # Isotonic regression
                from sklearn.isotonic import IsotonicRegression
                self.calibrator = IsotonicRegression(out_of_bounds='clip')
            
            import numpy as np
            X = np.array(confidences).reshape(-1, 1)
            y = np.array(labels)
            
            self.calibrator.fit(X, y)
            self.is_fitted = True
        except ImportError:
            # sklearn not available, use identity mapping
            self.is_fitted = False
    
    def calibrate(self, confidence: float) -> float:
        """
        Calibrate a confidence score.
        
        Args:
            confidence: Raw confidence score
        
        Returns:
            Calibrated confidence score
        """
        if not self.is_fitted:
            return confidence
        
        try:
            import numpy as np
            calibrated = self.calibrator.predict_proba(np.array([[confidence]]))[0][1]
            return float(calibrated)
        except Exception:
            return confidence

