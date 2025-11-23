"""
NER Adapter - Converts EnrichmentResult to NER input DTO.

Adapts the Input Enricher output to the NER layer input format.
"""

from typing import Dict, Optional, Any
from datetime import datetime
from .enricher import EnrichmentResult


class NERAdapter:
    """
    Adapter to convert EnrichmentResult to NER input DTO.
    
    Converts:
    - EnrichmentResult.enriched_text → raw_norm
    - EnrichmentResult.hints → hints dict
    - Additional features → features dict
    """
    
    def __init__(self):
        """Initialize NER adapter."""
        pass
    
    def adapt(
        self,
        enrichment: EnrichmentResult,
        features: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Convert EnrichmentResult to NER input DTO.
        
        Args:
            enrichment: EnrichmentResult from Input Enricher
            features: Optional features {amount, ts, channel, tod_band}
            
        Returns:
            Dict with keys: raw_norm, features, hints
        """
        # Extract raw_norm from enriched_text
        raw_norm = enrichment.enriched_text
        
        # Extract hints from enrichment
        hints = enrichment.hints.copy() if enrichment.hints else {}
        
        # Build features dict
        ner_features = {}
        if features:
            ner_features.update(features)
        
        # Add timestamp if available
        if 'ts' in ner_features:
            # Convert to datetime if string
            ts = ner_features['ts']
            if isinstance(ts, str):
                try:
                    ner_features['ts'] = datetime.fromisoformat(ts.replace('Z', '+00:00'))
                except Exception:
                    pass  # Keep as string if parsing fails
        
        # Build NER input DTO
        ner_input = {
            'raw_norm': raw_norm,
            'features': ner_features if ner_features else None,
            'hints': hints if hints else None
        }
        
        return ner_input
    
    def extract_features_from_transaction(
        self,
        transaction_string: str,
        amount: Optional[float] = None,
        timestamp: Optional[datetime] = None,
        channel: Optional[str] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Extract features from transaction data.
        
        Args:
            transaction_string: Transaction string
            amount: Transaction amount
            timestamp: Transaction timestamp
            channel: Payment channel
            **kwargs: Additional features
            
        Returns:
            Features dict
        """
        features = {}
        
        if amount is not None:
            features['amount'] = amount
        
        if timestamp is not None:
            features['ts'] = timestamp
        
        if channel is not None:
            features['channel'] = channel
        
        # Extract time of day band if timestamp available
        if timestamp:
            hour = timestamp.hour
            if 6 <= hour < 12:
                features['tod_band'] = 'morning'
            elif 12 <= hour < 17:
                features['tod_band'] = 'afternoon'
            elif 17 <= hour < 22:
                features['tod_band'] = 'evening'
            else:
                features['tod_band'] = 'night'
        
        # Add any additional features
        features.update(kwargs)
        
        return features


