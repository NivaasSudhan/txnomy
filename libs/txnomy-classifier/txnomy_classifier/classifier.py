"""
TXNomy Classifier - Core Classification Engine
Standalone classifier that works without Django.
"""
from typing import Dict, List, Any, Optional, Union
import re
import sys
import os

# Add ml-common to path
_package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_project_root = os.path.dirname(os.path.dirname(_package_root))
_ml_common_path = os.path.join(_project_root, 'libs', 'ml-common')
if _ml_common_path not in sys.path:
    sys.path.insert(0, _ml_common_path)

from .interfaces import IClassifier, IDataStore, ICache
from .adapters import DjangoDataStoreAdapter, DjangoCacheAdapter, GenericDataStoreAdapter, GenericCacheAdapter
from .config import (
    NER_MODEL_PATH, SENTENCE_MODEL_NAME, KEYWORD_LEXICON_PATH, 
    SHOPTYPE_WORDS_PATH, NER_USE_ONNX, TAXONOMY_PATH
)

# Lazy imports for components
_components_imported = False


def _import_components():
    """Lazy import components to avoid circular dependencies."""
    global _components_imported
    if _components_imported:
        return
    
    # Import components (will be moved to components/ directory)
    # For now, import from original location
    import sys
    _core_path = os.path.join(_project_root, 'apps', 'svc-classifier', 'core')
    if _core_path not in sys.path:
        sys.path.insert(0, _core_path)
    
    _components_imported = True


class Classifier(IClassifier):
    """
    Core transaction classifier.
    
    Unified classify() method handles both single and batch classification.
    Works standalone without Django dependencies.
    """
    
    def __init__(
        self,
        data_store: Optional[IDataStore] = None,
        cache: Optional[ICache] = None,
        ner_model_path: Optional[str] = None,
        sentence_model_name: Optional[str] = None,
        keyword_lexicon_path: Optional[str] = None,
        shoptype_words_path: Optional[str] = None,
        taxonomy_path: Optional[str] = None,
        use_onnx: Optional[bool] = None
    ):
        """
        Initialize classifier.
        
        Args:
            data_store: Data store adapter (defaults to Django adapter if Django available)
            cache: Cache adapter (defaults to Django cache if Django available)
            ner_model_path: Path to NER model (overrides config)
            sentence_model_name: Sentence transformer model name (overrides config)
            keyword_lexicon_path: Path to keyword lexicon JSON (overrides config)
            shoptype_words_path: Path to shoptype words JSON (overrides config)
            taxonomy_path: Path to taxonomy.json file (overrides config, for custom taxonomies)
            use_onnx: Whether to use ONNX for NER (overrides config)
        """
        _import_components()
        
        # Initialize adapters
        if data_store is None:
            try:
                self.data_store = DjangoDataStoreAdapter()
            except ImportError:
                self.data_store = GenericDataStoreAdapter()
        else:
            self.data_store = data_store
        
        if cache is None:
            try:
                self.cache = DjangoCacheAdapter()
            except ImportError:
                self.cache = GenericCacheAdapter()
        else:
            self.cache = cache
        
        # Model paths (use provided or config defaults)
        self.ner_model_path = ner_model_path or NER_MODEL_PATH
        self.sentence_model_name = sentence_model_name or SENTENCE_MODEL_NAME
        self.keyword_lexicon_path = keyword_lexicon_path or KEYWORD_LEXICON_PATH
        self.shoptype_words_path = shoptype_words_path or SHOPTYPE_WORDS_PATH
        self.taxonomy_path = taxonomy_path or TAXONOMY_PATH
        self.use_onnx = use_onnx if use_onnx is not None else NER_USE_ONNX
        
        # Lazy load components
        self._enricher = None
        self._ner_model = None
        self._semantic_classifier = None
        self._semantic_layer = None
        self._ensemble_router = None
        self._pattern_rules = None
        self._keyword_classifier = None
    
    def classify(
        self, 
        transaction_string: Union[str, List[str]], 
        **kwargs
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Classify single transaction or batch of transactions.
        
        Args:
            transaction_string: Single transaction string or list of transaction strings
            **kwargs: Optional parameters (amount, timestamp, etc.)
        
        Returns:
            Single result dict or list of result dicts with:
                - category: Predicted category
                - confidence: Confidence score (0-1)
                - decision: AUTO/SUGGEST/ASK
                - reasons: List of explanation strings
                - evidence: List of evidence items
        """
        # Handle batch
        if isinstance(transaction_string, list):
            return [self._classify_single(txn, **kwargs) for txn in transaction_string]
        
        # Handle single
        return self._classify_single(transaction_string, **kwargs)
    
    def _classify_single(self, transaction_string: str, **kwargs) -> Dict[str, Any]:
        """
        Classify a single transaction.
        
        This implements the full HybridClassifier logic using adapters.
        """
        # Import components from components directory
        from .components.enricher import InputEnricher
        from .components.semantic_classifier import MiniLMSemanticClassifier, SemanticInput, SemanticOutput
        from .components.semantic_layer import SemanticRAGLayer
        from .components.ensemble import EnsembleRouter
        from .components.keyword_classifier import KeywordClassifier
        from .components.rules import PatternRuleClassifier
        from .components.utils import normalize_merchant_name
        from .components.ner_adapter import NERAdapter
        from ml_common.model_manager import ModelManager
        
        # Initialize components with adapters
        if self._enricher is None:
            self._enricher = InputEnricher(cache=self.cache, data_store=self.data_store)
        
        if self._ner_model is None:
            # Create NER model with configured paths
            from .components.ner import MBertNerExtractor
            self._ner_model = MBertNerExtractor(
                model_path=self.ner_model_path,
                use_onnx=self.use_onnx,
                keyword_lexicon_path=self.keyword_lexicon_path,
                shoptype_words_path=self.shoptype_words_path
            )
            self._ner_adapter = NERAdapter()
        
        if self._semantic_classifier is None:
            self._semantic_classifier = MiniLMSemanticClassifier(
                alpha=0.25, beta=0.20, gamma=0.40, delta=0.05, epsilon=0.20,
                enable_input_prior=True
            )
        
        if self._semantic_layer is None:
            self._semantic_layer = SemanticRAGLayer()
        
        if self._ensemble_router is None:
            self._ensemble_router = EnsembleRouter()
        
        if self._pattern_rules is None:
            category_mapping = self._extract_category_mapping(self.taxonomy_path)
            self._pattern_rules = PatternRuleClassifier(
                taxonomy_path=self.taxonomy_path,
                category_mapping=category_mapping
            )
        
        if self._keyword_classifier is None:
            self._keyword_classifier = KeywordClassifier()
        
        # Extract amount early
        amount = self._extract_amount(transaction_string, kwargs)
        if amount:
            kwargs['amount'] = amount
        
        # Step 0: Enrich input
        enrichment = self._enricher.enrich(transaction_string)
        
        # Step 0.5: Check pattern rules FIRST
        pattern_result = self._pattern_rules.match(transaction_string, amount=amount)
        if pattern_result:
            pattern_confidence = pattern_result.get('confidence', 0)
            if pattern_confidence >= 0.95 or (pattern_confidence >= 0.90 and pattern_result.get('category') == 'Education'):
                pattern_result['source'] = 'pattern_rule'
                return pattern_result
        
        # Step 1: Check if we can skip ML pipeline
        if enrichment.should_skip_ml:
            return self._return_from_hints(enrichment)
        
        # Step 1.5: Try keyword classification
        keyword_result = self._keyword_classifier.classify(enrichment.enriched_text, amount=amount)
        
        # Filter keyword result to prefer dataset categories
        from .components.classification_helpers import filter_keyword_result
        keyword_result = filter_keyword_result(keyword_result, min_confidence=0.80)
        keyword_confidence = keyword_result.get('confidence', 0)
        keyword_category = keyword_result.get('category', 'Other')
        
        # Build features from kwargs and enrichment
        features = kwargs.copy()
        if 'amount' not in features and amount:
            features['amount'] = amount
        
        # Step 2: Extract merchant via NER
        # Use NER adapter to convert enrichment to NER input
        ner_input = self._ner_adapter.adapt(enrichment, features=features)
        ner_result_obj = self._ner_model.extract(
            text=ner_input['raw_norm'],
            features=ner_input.get('features'),
            hints=ner_input.get('hints')
        )
        # Convert NER result to dict format
        from .components.classification_helpers import convert_ner_result_to_dict
        ner_result = convert_ner_result_to_dict(ner_result_obj)
        merchant_name = ner_result['merchant']
        
        # Step 3: Semantic search
        semantic_hints = enrichment.hints.copy()
        if merchant_name:
            semantic_hints['merchant_candidates'] = [{
                'name': merchant_name,
                'id': None,
                'votes': 0,
                'vote_confidence': 0.0
            }]
        
        semantic_enriched_text = self._enricher.enrich_for_semantic(
            transaction_string=enrichment.original_text,
            amount=amount
        )
        
        semantic_input = SemanticInput(
            enriched_text=semantic_enriched_text,
            hints=semantic_hints,
            features=features
        )
        
        semantic_output = self._semantic_classifier.classify(semantic_input)
        
        # Convert semantic output to result format
        from .components.classification_helpers import convert_semantic_output_to_result, filter_semantic_result
        semantic_result = convert_semantic_output_to_result(semantic_output)
        
        # Filter semantic results to prefer dataset categories
        semantic_result = filter_semantic_result(semantic_result, semantic_output, min_confidence=0.85)
        
        # Fallback to old semantic layer if needed (rare - semantic_classifier returns "Other" not "Unknown")
        # Keep as safety net but likely never triggered
        if semantic_output.cat_prior == 'Unknown' and self._semantic_layer:
            try:
                fallback_result = self._semantic_layer.classify(
                    transaction_string=semantic_enriched_text,
                    merchant_name=merchant_name,
                    top_k=5
                )
                if fallback_result.get('confidence', 0) > semantic_output.conf_sem:
                    semantic_result = fallback_result
            except Exception:
                # If fallback fails, continue with semantic_classifier result
                pass
        
        # Step 4: Get crowd consensus (using data_store adapter)
        crowd_result = None
        normalized_name = normalize_merchant_name(merchant_name)
        if normalized_name and self.data_store:
            merchant_data = self.data_store.get_merchant_profile(normalized_name)
            if merchant_data:
                crowd_result = {
                    'category': merchant_data['consensus_category'],
                    'confidence': merchant_data['confidence'],
                    'vote_count': merchant_data['vote_count'],
                }
                
                # Cache for next time
                if self.cache:
                    self.cache.set_merchant_category(
                        normalized_name=normalized_name,
                        category=merchant_data['consensus_category'],
                        confidence=merchant_data['confidence'],
                        vote_count=merchant_data['vote_count'],
                    )
        
        # Step 4.5: Keyword short-circuit logic
        from .components.classification_helpers import (
            should_short_circuit_keyword,
            should_prefer_keyword_over_filtered,
            format_keyword_result
        )
        
        if should_short_circuit_keyword(keyword_result, semantic_result):
            return format_keyword_result(keyword_result, "Cold-start classification (strong keyword evidence)")
        elif should_prefer_keyword_over_filtered(keyword_result, semantic_result):
            return format_keyword_result(keyword_result, "Preferred over filtered semantic category (strong keyword evidence)")
        
        # Step 4.6: Weak signals fallback
        if keyword_confidence < 0.20 and semantic_result.get('confidence', 0) < 0.30:
            semantic_result['source'] = 'semantic_taxonomy'
            semantic_result['decision'] = 'ASK'
            return {
                'category': semantic_result.get('predicted_category', 'Other'),
                'confidence': semantic_result.get('confidence', 0.2),
                'decision': 'ASK',
                'reasons': [
                    "Low confidence classification",
                    f"Semantic similarity: {semantic_result.get('confidence', 0):.0%}",
                    "No clear keyword or pattern matches - manual review recommended"
                ],
                'source': 'semantic_taxonomy_fallback',
                'evidence': semantic_result.get('evidence', [])[:3]
            }
        
        # Step 5: Ensemble fusion
        final_result = self._ensemble_router.fuse_signals(
            semantic_result=semantic_result,
            ner_result=ner_result,
            crowd_result=crowd_result,
            history_result=None,
            enrichment=enrichment,
            keyword_result=keyword_result,
            pattern_result=pattern_result
        )
        
        # Step 6: Learn from high-confidence results (using data_store adapter)
        if final_result['confidence'] >= 0.85 and merchant_name:
            self._learn_from_classification(
                transaction_string=transaction_string,
                merchant_name=merchant_name,
                result=final_result
            )
        
        final_result['source'] = 'hybrid_pipeline'
        return final_result
    
    def _return_from_hints(self, enrichment) -> Dict[str, Any]:
        """Return classification result from enrichment hints."""
        hints = enrichment.hints
        return {
            'category': hints['consensus_category'],
            'confidence': hints['confidence'],
            'decision': 'AUTO' if hints['confidence'] >= 0.85 else 'SUGGEST',
            'reasons': [
                f"Known merchant: {hints.get('merchant_name', 'N/A')}",
                f"Confirmed by {hints['vote_count']} users",
                "High-confidence hint (skipped ML)",
            ],
            'sub_category': None,
            'source': 'enrichment_hints',
            'evidence': [
                {'key': 'enrichment_hint', 'detail': f"Merchant found in knowledge base", 'score': hints['confidence']}
            ],
        }
    
    def _learn_from_classification(
        self,
        transaction_string: str,
        merchant_name: str,
        result: Dict[str, Any]
    ) -> None:
        """Learn from high-confidence classification using adapters."""
        if not merchant_name:
            return
        
        from .components.utils import normalize_merchant_name
        normalized = normalize_merchant_name(merchant_name)
        
        # Add to cache immediately
        if self.cache:
            self.cache.set_merchant_category(
                normalized_name=normalized,
                category=result['category'],
                confidence=result['confidence'],
                vote_count=1
            )
        
        # Add to data store if available
        if self.data_store:
            merchant_data = {
                'merchant_name': merchant_name,
                'normalized_name': normalized,
                'consensus_category': result['category'],
                'confidence': result['confidence'],
                'vote_count': 1
            }
            self.data_store.add_merchant_profile(merchant_data)
            
            # Add exemplar to vector store
            self.data_store.add_exemplar(
                transaction_string=transaction_string,
                category=result['category'],
                merchant_data=merchant_data,
                confidence=result['confidence']
            )
    
    def _extract_amount(self, transaction_string: str, kwargs: Dict[str, Any]) -> Optional[float]:
        """
        Extract amount from transaction string or kwargs.
        
        Args:
            transaction_string: Transaction description
            kwargs: Optional kwargs dict
        
        Returns:
            Amount as float or None
        """
        # Check kwargs first
        amount = kwargs.get('amount')
        if amount is not None:
            try:
                return float(amount)
            except (ValueError, TypeError):
                pass
        
        # Try to extract from transaction string
        amount_match = re.search(r'(?:rs\.?|inr|₹)\s*([\d,]+\.?\d*)', transaction_string, re.IGNORECASE)
        if amount_match:
            try:
                amount_str = amount_match.group(1).replace(',', '')
                return float(amount_str)
            except (ValueError, AttributeError):
                pass
        
        return None
    
    def _extract_category_mapping(self, taxonomy_path: Optional[str]) -> Dict[str, str]:
        """
        Extract category mapping from taxonomy metadata if available.
        
        Args:
            taxonomy_path: Path to taxonomy.json file
            
        Returns:
            Dict mapping standard category names to custom category names
        """
        if not taxonomy_path:
            return {}
        
        try:
            import json
            with open(taxonomy_path, 'r', encoding='utf-8') as f:
                taxonomy = json.load(f)
            
            metadata = taxonomy.get('metadata', {})
            taxonomy_mapping = metadata.get('category_mapping', {})
            
            if taxonomy_mapping:
                # Reverse mapping: taxonomy.json has custom -> standard, we need standard -> custom
                return {v: k for k, v in taxonomy_mapping.items()}
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            # If taxonomy file doesn't exist or doesn't have mapping, return empty dict
            pass
        
        return {}

