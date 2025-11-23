"""
Online learning for adaptive ensemble weights.
Adapts signal weights based on feedback and performance.
"""
from typing import Dict, List, Optional, Tuple
from collections import deque
import statistics


class AdaptiveWeightLearner:
    """
    Learns optimal ensemble weights from feedback.
    
    Uses exponential moving average to adapt weights based on:
    - Classification accuracy per signal
    - Signal confidence calibration
    - User feedback (correct/incorrect)
    """
    
    def __init__(
        self,
        initial_weights: Optional[Dict[str, float]] = None,
        learning_rate: float = 0.01,
        window_size: int = 100
    ):
        """
        Initialize adaptive weight learner.
        
        Args:
            initial_weights: Initial signal weights
            learning_rate: Learning rate for weight updates (0.01 = 1%)
            window_size: Number of recent examples to consider
        """
        self.learning_rate = learning_rate
        self.window_size = window_size
        
        # Default initial weights
        self.weights = initial_weights or {
            'pattern': 0.25,
            'keyword': 0.35,
            'semantic': 0.40,
            'ner': 0.15,
            'crowd': 0.30,
            'history': 0.00
        }
        
        # Track performance per signal
        self.signal_performance: Dict[str, deque] = {
            signal: deque(maxlen=window_size)
            for signal in self.weights.keys()
        }
        
        # Track accuracy per signal
        self.signal_accuracy: Dict[str, float] = {
            signal: 0.5  # Start with neutral accuracy
            for signal in self.weights.keys()
        }
    
    def update(
        self,
        signal_predictions: Dict[str, str],
        actual_category: str,
        signal_confidences: Dict[str, float]
    ):
        """
        Update weights based on feedback.
        
        Args:
            signal_predictions: Dict mapping signal_type -> predicted_category
            actual_category: Actual category (ground truth)
            signal_confidences: Dict mapping signal_type -> confidence
        """
        # Calculate accuracy per signal
        for signal, predicted in signal_predictions.items():
            if signal not in self.signal_performance:
                continue
            
            is_correct = (predicted == actual_category)
            self.signal_performance[signal].append(1.0 if is_correct else 0.0)
            
            # Update accuracy (exponential moving average)
            accuracy = statistics.mean(self.signal_performance[signal])
            self.signal_accuracy[signal] = accuracy
        
        # Update weights based on accuracy
        self._update_weights()
    
    def _update_weights(self):
        """Update weights based on signal accuracy."""
        # Normalize accuracies to [0, 1] range
        min_accuracy = min(self.signal_accuracy.values())
        max_accuracy = max(self.signal_accuracy.values())
        if max_accuracy == min_accuracy:
            return  # All signals have same accuracy, no update needed
        
        # Calculate weight adjustments
        for signal in self.weights.keys():
            accuracy = self.signal_accuracy[signal]
            normalized_accuracy = (accuracy - min_accuracy) / (max_accuracy - min_accuracy)
            
            # Increase weight for high-accuracy signals, decrease for low-accuracy
            adjustment = (normalized_accuracy - 0.5) * self.learning_rate
            self.weights[signal] = max(0.0, min(1.0, self.weights[signal] + adjustment))
        
        # Normalize weights to sum to original total
        total_original = sum(self.weights.values())
        current_total = sum(self.weights.values())
        if current_total > 0:
            scale = total_original / current_total
            self.weights = {signal: weight * scale for signal, weight in self.weights.items()}
    
    def get_weights(self) -> Dict[str, float]:
        """Get current adaptive weights."""
        return self.weights.copy()
    
    def get_signal_accuracy(self) -> Dict[str, float]:
        """Get current signal accuracy estimates."""
        return self.signal_accuracy.copy()
    
    def reset(self):
        """Reset learning state."""
        for signal in self.signal_performance.keys():
            self.signal_performance[signal].clear()
            self.signal_accuracy[signal] = 0.5


class ConfidenceCalibrator:
    """
    Calibrates confidence scores using Platt scaling or isotonic regression.
    
    Ensures that a confidence of 0.8 means 80% of predictions with that
    confidence are actually correct.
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
        self.confidences: List[float] = []
        self.labels: List[bool] = []
    
    def add_example(self, confidence: float, is_correct: bool):
        """
        Add a calibration example.
        
        Args:
            confidence: Predicted confidence score
            is_correct: Whether prediction was correct
        """
        self.confidences.append(confidence)
        self.labels.append(is_correct)
    
    def fit(self):
        """Fit calibrator on collected examples."""
        if len(self.confidences) < 10:
            return  # Need at least 10 examples
        
        try:
            import numpy as np
            from sklearn.calibration import CalibratedClassifierCV
            from sklearn.linear_model import LogisticRegression
            
            if self.method == 'platt':
                # Platt scaling (sigmoid)
                self.calibrator = LogisticRegression()
            else:
                # Isotonic regression
                from sklearn.isotonic import IsotonicRegression
                self.calibrator = IsotonicRegression(out_of_bounds='clip')
            
            X = np.array(self.confidences).reshape(-1, 1)
            y = np.array(self.labels)
            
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
        if not self.is_fitted or self.calibrator is None:
            return confidence
        
        try:
            import numpy as np
            calibrated = self.calibrator.predict_proba(np.array([[confidence]]))[0][1]
            return float(calibrated)
        except Exception:
            return confidence
    
    def reset(self):
        """Reset calibrator."""
        self.confidences.clear()
        self.labels.clear()
        self.calibrator = None
        self.is_fitted = False

