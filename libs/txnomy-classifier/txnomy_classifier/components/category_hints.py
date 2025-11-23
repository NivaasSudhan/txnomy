"""
Category Hints Mapper - Maps KEYWORD spans to L2 categories.

Provides:
- Keyword → category mapping
- Amount/time boosts
- Hint prior computation
"""

import json
import os
from typing import Dict, Optional, List
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime


@dataclass
class CategoryHint:
    """Category hint with weight."""
    category: str
    weight: float


class CategoryHintsMapper:
    """
    Maps KEYWORD spans to L2 categories.
    
    Applies:
    - Keyword → category mapping from lexicon
    - Amount/time boosts (e.g., rent + day 1-5 → +0.05)
    - Returns hint_prior with category and weight
    """
    
    def __init__(self, keyword_lexicon_path: Optional[str] = None):
        """
        Initialize category hints mapper.
        
        Args:
            keyword_lexicon_path: Path to keyword lexicon JSON file
        """
        if keyword_lexicon_path is None:
            # Default path relative to this file
            base_dir = Path(__file__).parent.parent
            keyword_lexicon_path = base_dir / 'config' / 'keyword_lexicon.json'
        
        self.keyword_lexicon_path = keyword_lexicon_path
        self.keyword_map = self._load_keyword_lexicon()
    
    def _load_keyword_lexicon(self) -> Dict[str, Dict[str, any]]:
        """
        Load keyword lexicon from JSON file.
        
        Returns:
            Dict mapping keywords to category configs
        """
        try:
            with open(self.keyword_lexicon_path, 'r') as f:
                lexicon = json.load(f)
            
            # Create reverse mapping: keyword → category config
            keyword_map = {}
            for category_key, config in lexicon.items():
                keywords = config.get('keywords', [])
                for keyword in keywords:
                    keyword_lower = keyword.lower()
                    if keyword_lower not in keyword_map:
                        keyword_map[keyword_lower] = {
                            'category': config['category'],
                            'weight': config['weight']
                        }
            
            return keyword_map
        except Exception as e:
            # Return empty map if file not found or invalid
            print(f"Warning: Failed to load keyword lexicon from {self.keyword_lexicon_path}: {e}")
            return {}
    
    def map_keywords_to_category(
        self,
        keyword_spans: List[str],
        amount: Optional[float] = None,
        timestamp: Optional[datetime] = None,
        features: Optional[Dict] = None
    ) -> Optional[CategoryHint]:
        """
        Map KEYWORD spans to category hint.
        
        Args:
            keyword_spans: List of keyword text spans
            amount: Transaction amount (optional)
            timestamp: Transaction timestamp (optional)
            features: Additional features (optional)
            
        Returns:
            CategoryHint if mapping found, None otherwise
        """
        if not keyword_spans:
            return None
        
        # Find best matching keyword
        best_match = None
        best_weight = 0.0
        
        for keyword_span in keyword_spans:
            keyword_lower = keyword_span.lower().strip()
            
            # Direct match
            if keyword_lower in self.keyword_map:
                config = self.keyword_map[keyword_lower]
                if config['weight'] > best_weight:
                    best_match = config
                    best_weight = config['weight']
            
            # Partial match (keyword contains mapped keyword)
            for mapped_keyword, config in self.keyword_map.items():
                if mapped_keyword in keyword_lower:
                    if config['weight'] > best_weight:
                        best_match = config
                        best_weight = config['weight']
        
        if not best_match:
            return None
        
        category = best_match['category']
        weight = best_match['weight']
        
        # Apply amount/time boosts
        weight = self._apply_boosts(
            category=category,
            keyword_spans=keyword_spans,
            base_weight=weight,
            amount=amount,
            timestamp=timestamp,
            features=features
        )
        
        return CategoryHint(category=category, weight=weight)
    
    def _apply_boosts(
        self,
        category: str,
        keyword_spans: List[str],
        base_weight: float,
        amount: Optional[float] = None,
        timestamp: Optional[datetime] = None,
        features: Optional[Dict] = None
    ) -> float:
        """
        Apply amount/time boosts to weight.
        
        Rules:
        - Rent + day 1-5 → +0.05
        - High amount transactions → +0.02 (if applicable)
        
        Args:
            category: Category string
            keyword_spans: List of keyword spans
            base_weight: Base weight
            amount: Transaction amount
            timestamp: Transaction timestamp
            features: Additional features
            
        Returns:
            Adjusted weight
        """
        weight = base_weight
        
        # Check for rent + day 1-5 boost
        if 'rent' in category.lower() or any('rent' in span.lower() for span in keyword_spans):
            if timestamp:
                day_of_month = timestamp.day
                if 1 <= day_of_month <= 5:
                    weight += 0.05
            elif features and 'tod_band' in features:
                # If we have time of day band, we might infer monthly pattern
                # For now, skip this boost if no timestamp
                pass
        
        # Check for high-value transactions (optional boost)
        if amount and amount > 10000:
            # High-value transactions might have higher confidence
            # But this is category-agnostic, so don't boost
            pass
        
        # Clamp weight to [0, 1]
        weight = min(1.0, max(0.0, weight))
        
        return weight


