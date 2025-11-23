"""
Semantic RAG Layer for retrieval-augmented classification.
Uses vector similarity search across merchants, descriptions, and taxonomy.
"""
from typing import Dict, List, Any, Tuple
import numpy as np
import re
from collections import defaultdict

# Import VectorStore with fallback for different contexts
import sys
import os
from pathlib import Path

def _find_project_root():
    """Find the project root directory by looking for common markers."""
    current = Path(__file__).resolve()
    # Look for project root markers
    markers = ['docker-compose.yml', 'manage.py', 'apps', 'libs']
    for parent in [current] + list(current.parents):
        # Check if this directory contains project markers
        if any((parent / marker).exists() for marker in markers):
            # Check if apps/svc-classifier exists
            svc_classifier = parent / 'apps' / 'svc-classifier'
            if svc_classifier.exists():
                return str(svc_classifier)
    # Fallback: try common paths
    for path_str in ['/app/apps/svc-classifier', '/app', os.path.join(os.path.dirname(__file__), '../../../../apps/svc-classifier')]:
        path = Path(path_str)
        if path.exists():
            return str(path)
    return None

# Try to import VectorStore
try:
    from .vector_store import VectorStore
except ImportError:
    # Find project root and add to sys.path
    project_path = _find_project_root()
    if project_path and project_path not in sys.path:
        sys.path.insert(0, project_path)
    
    try:
        from core.vector_store import VectorStore
    except ImportError:
        raise ImportError(
            f"Could not import VectorStore. Tried paths: {project_path}, "
            f"sys.path includes: {[p for p in sys.path if 'svc' in p or 'app' in p]}"
        )

from ml_common.model_manager import ModelManager


class SemanticRAGLayer:
    """
    Semantic Retrieval-Augmented Generation layer.
    
    Retrieves similar merchants, descriptions, and categories from vector store
    and fuses evidence to produce category predictions with confidence scores.
    """
    
    def __init__(self):
        """Initialize Semantic RAG layer."""
        self.vector_store = VectorStore()
        self.embedder = None  # Lazy load
        self._taxonomy_cache = None  # Cache for taxonomy embeddings (for direct matching)
        self._taxonomy_embeddings = None  # Cached embeddings array
    
    def _get_embedder(self):
        """Lazy load embedder."""
        if self.embedder is None:
            self.embedder = ModelManager.get_embedder()
        return self.embedder
    
    def classify(
        self,
        transaction_string: str,
        merchant_name: str = None,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Classify transaction using semantic similarity.
        
        Args:
            transaction_string: Full transaction description
            merchant_name: Extracted merchant name (optional)
            top_k: Number of similar items to retrieve from each collection
        
        Returns:
            Dict with:
                - category_scores: Dict[category, score] for all categories
                - predicted_category: Top category
                - confidence: Confidence score (0-1)
                - evidence: List of evidence items with scores
                - sources: Breakdown by source (merchant/description/taxonomy)
        """
        # Generate embedding for the transaction
        embedder = self._get_embedder()
        
        # Enrich transaction string with context for better semantic matching
        # This helps match UPI-only transactions by adding contextual hints
        from .enricher import InputEnricher
        enricher = InputEnricher()
        
        # Extract amount if present in transaction string for enrichment
        amount = None
        amount_match = re.search(r'(?:rs\.?|inr|₹)\s*([\d,]+\.?\d*)', transaction_string, re.IGNORECASE)
        if amount_match:
            try:
                amount_str = amount_match.group(1).replace(',', '')
                amount = float(amount_str)
            except (ValueError, AttributeError):
                pass
        
        # Get enriched text with contextual hints
        enriched_query = enricher.enrich_for_semantic(transaction_string, amount=amount)
        query_text = enriched_query if enriched_query else transaction_string
        
        query_embedding = embedder.embed(query_text)
        
        # Search all three collections using vector DB
        merchant_results = self.vector_store.search_similar_merchants(
            query_embedding, top_k=top_k
        )
        description_results = self.vector_store.search_similar_descriptions(
            query_embedding, top_k=top_k
        )
        taxonomy_results = self.vector_store.search_similar_categories(
            query_embedding, top_k=top_k
        )
        
        # Perform direct semantic matching on input transaction
        # This ensures semantic matching happens directly using SentenceTransformer,
        # not just via vector DB lookups. This is especially important for cold-start
        # scenarios and UPI-only transactions.
        direct_taxonomy_matches = self._direct_semantic_match_taxonomy(
            query_text=query_text,
            query_embedding=query_embedding,
            top_k=top_k * 2  # Get more candidates for better merging
        )
        
        # Always combine vector DB results with direct semantic matching
        # Direct matching ensures semantic similarity is computed on input, not just
        # retrieved from DB. This improves accuracy, especially for edge cases.
        taxonomy_results = self._merge_taxonomy_results(
            taxonomy_results, direct_taxonomy_matches, top_k=top_k
        )
        
        # Collect evidence and scores
        evidence = []
        category_scores = defaultdict(float)
        
        # Adaptive weight configuration based on available data (cold-start aware)
        # If V_MER and V_DESC are empty (cold start), rely more on taxonomy
        if len(merchant_results) == 0 and len(description_results) == 0:
            # Cold start: primarily use taxonomy
            WEIGHT_MERCHANT = 0.00  # No merchant data
            WEIGHT_DESCRIPTION = 0.00  # No description data
            WEIGHT_TAXONOMY = 1.00  # Use taxonomy as primary signal
        else:
            # Warm start: use all signals
            WEIGHT_MERCHANT = 0.50  # Highest weight for known merchants
            WEIGHT_DESCRIPTION = 0.30  # Pattern similarity
            WEIGHT_TAXONOMY = 0.20  # Category semantics
        
        # Process merchant matches
        for merchant, similarity in merchant_results:
            category = merchant.consensus_category
            weighted_score = similarity * WEIGHT_MERCHANT
            category_scores[category] += weighted_score
            
            evidence.append({
                'source': 'merchant',
                'type': 'known_merchant',
                'detail': f"Similar to merchant: {merchant.merchant_name}",
                'category': category,
                'similarity': float(similarity),
                'weighted_score': float(weighted_score),
                'confidence': float(merchant.confidence),
                'vote_count': merchant.vote_count,
            })
        
        # Process description matches
        for exemplar, similarity in description_results:
            category = exemplar.category
            weighted_score = similarity * WEIGHT_DESCRIPTION
            category_scores[category] += weighted_score
            
            evidence.append({
                'source': 'description',
                'type': 'similar_transaction',
                'detail': f"Similar transaction: {exemplar.description[:60]}...",
                'category': category,
                'similarity': float(similarity),
                'weighted_score': float(weighted_score),
            })
        
        # Process taxonomy matches
        for taxonomy, similarity in taxonomy_results:
            category = taxonomy.category_name
            weighted_score = similarity * WEIGHT_TAXONOMY
            category_scores[category] += weighted_score
            
            evidence.append({
                'source': 'taxonomy',
                'type': 'category_match',
                'detail': f"Category match: {taxonomy.description[:60]}...",
                'category': category,
                'similarity': float(similarity),
                'weighted_score': float(weighted_score),
            })
        
        # Normalize scores and find top category
        if category_scores:
            max_score = max(category_scores.values())
            if max_score > 0:
                # Normalize to 0-1 range
                category_scores = {
                    cat: score / max_score
                    for cat, score in category_scores.items()
                }
            
            # Sort by score
            sorted_categories = sorted(
                category_scores.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            predicted_category = sorted_categories[0][0]
            confidence = sorted_categories[0][1]
            
            # Boost confidence if multiple evidence sources agree (for cold start)
            if len(taxonomy_results) > 0 and len(merchant_results) == 0 and len(description_results) == 0:
                # Cold start: if top taxonomy match is strong, boost confidence
                top_taxonomy_sim = taxonomy_results[0][1] if taxonomy_results else 0.0
                if top_taxonomy_sim > 0.75:
                    confidence = min(0.95, confidence * 1.15)  # Boost very strong taxonomy matches
                elif top_taxonomy_sim > 0.65:
                    confidence = min(0.85, confidence * 1.1)  # Boost strong taxonomy matches
                elif top_taxonomy_sim > 0.55:
                    confidence = min(0.75, confidence * 1.05)  # Boost moderate taxonomy matches
                
                # Also check if multiple taxonomy matches agree on category
                if len(taxonomy_results) >= 3:
                    top_3_categories = [tax[0].category_name for tax in taxonomy_results[:3]]
                    if top_3_categories[0] == top_3_categories[1] or top_3_categories[0] == top_3_categories[2]:
                        # Multiple taxonomy matches agree - boost confidence
                        confidence = min(0.95, confidence * 1.1)
        else:
            # No matches found
            predicted_category = "Other"
            confidence = 0.0
            category_scores = {"Other": 0.0}
        
        # Sort evidence by weighted score
        evidence.sort(key=lambda x: x['weighted_score'], reverse=True)
        
        # Calculate source breakdown
        sources = {
            'merchant': sum(1 for e in evidence if e['source'] == 'merchant'),
            'description': sum(1 for e in evidence if e['source'] == 'description'),
            'taxonomy': sum(1 for e in evidence if e['source'] == 'taxonomy'),
        }
        
        return {
            'predicted_category': predicted_category,
            'confidence': float(confidence),
            'category_scores': dict(category_scores),
            'evidence': evidence[:10],  # Top 10 evidence items
            'sources': sources,
            'total_evidence': len(evidence),
        }
    
    def get_category_explanation(
        self,
        result: Dict[str, Any],
        max_reasons: int = 3
    ) -> List[str]:
        """
        Generate human-readable explanation from semantic result.
        
        Args:
            result: Result from classify()
            max_reasons: Maximum number of reasons to return
        
        Returns:
            List of reason strings
        """
        reasons = []
        evidence = result.get('evidence', [])
        
        # Add top evidence as reasons
        for item in evidence[:max_reasons]:
            source = item['source']
            similarity = item['similarity']
            detail = item['detail']
            
            if source == 'merchant':
                vote_count = item.get('vote_count', 0)
                reasons.append(
                    f"Matched known merchant ({similarity:.0%} similar, "
                    f"{vote_count} confirmations): {detail}"
                )
            elif source == 'description':
                reasons.append(
                    f"Similar transaction found ({similarity:.0%} match): {detail}"
                )
            elif source == 'taxonomy':
                reasons.append(
                    f"Category semantic match ({similarity:.0%}): {detail}"
                )
        
        # Add confidence summary
        confidence = result.get('confidence', 0)
        if confidence >= 0.85:
            reasons.append(f"High confidence classification ({confidence:.0%})")
        elif confidence >= 0.60:
            reasons.append(f"Moderate confidence ({confidence:.0%}) - review recommended")
        else:
            reasons.append(f"Low confidence ({confidence:.0%}) - manual review needed")
        
        return reasons
    
    def _load_taxonomy_cache(self):
        """
        Load taxonomy embeddings into cache for direct semantic matching.
        
        This cache is used to avoid database queries on every classification.
        The cache is loaded once and reused for all subsequent classifications.
        """
        if self._taxonomy_cache is not None:
            return  # Already cached
        
        try:
            # Load all taxonomy categories from database
            from api.models import TaxonomyEmbedding
            taxonomy_categories = TaxonomyEmbedding.objects.all()
            
            if not taxonomy_categories.exists():
                self._taxonomy_cache = []
                self._taxonomy_embeddings = np.array([], dtype=np.float32).reshape(0, 384)
                return
            
            # Get embeddings for all taxonomy categories
            category_embeddings = []
            category_objects = []
            for taxonomy in taxonomy_categories:
                if taxonomy.embedding:
                    # Convert list to numpy array
                    emb = np.array(taxonomy.embedding, dtype=np.float32)
                    category_embeddings.append(emb)
                    category_objects.append(taxonomy)
            
            # Cache taxonomy objects and embeddings
            self._taxonomy_cache = category_objects
            if category_embeddings:
                self._taxonomy_embeddings = np.array(category_embeddings)
            else:
                self._taxonomy_embeddings = np.array([], dtype=np.float32).reshape(0, 384)
                
        except Exception as e:
            # If loading fails, use empty cache
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Failed to load taxonomy cache: {e}")
            self._taxonomy_cache = []
            self._taxonomy_embeddings = np.array([], dtype=np.float32).reshape(0, 384)
    
    def _direct_semantic_match_taxonomy(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> List[Tuple[Any, float]]:
        """
        Perform direct semantic matching against taxonomy categories.
        
        This method computes semantic similarity directly using the embedder,
        without relying solely on vector DB search. This ensures semantic matching
        happens on input transaction, not just via DB lookups.
        
        Uses cached taxonomy embeddings for efficiency.
        
        Args:
            query_text: Query text (for logging/debugging)
            query_embedding: Query embedding vector
            top_k: Number of top matches to return
        
        Returns:
            List of (TaxonomyEmbedding, similarity_score) tuples
        """
        try:
            # Load taxonomy cache if not already loaded
            self._load_taxonomy_cache()
            
            if not self._taxonomy_cache or self._taxonomy_embeddings.shape[0] == 0:
                return []
            
            # Compute similarities using embedder's direct matching
            embedder = self._get_embedder()
            
            # Use vectorized similarity computation for efficiency
            # Normalize query embedding
            query_norm = np.linalg.norm(query_embedding)
            if query_norm == 0:
                return []
            
            # Normalize all taxonomy embeddings
            taxonomy_norms = np.linalg.norm(self._taxonomy_embeddings, axis=1, keepdims=True)
            taxonomy_norms = np.where(taxonomy_norms == 0, 1, taxonomy_norms)  # Avoid division by zero
            
            # Normalized embeddings
            query_normalized = query_embedding / query_norm
            taxonomy_normalized = self._taxonomy_embeddings / taxonomy_norms
            
            # Compute cosine similarities (dot product of normalized vectors)
            similarities = np.dot(taxonomy_normalized, query_normalized)
            
            # Clip to [0, 1] range
            similarities = np.clip(similarities, 0.0, 1.0)
            
            # Get top_k indices
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            # Return results as tuples
            results = []
            for idx in top_indices:
                taxonomy = self._taxonomy_cache[idx]
                similarity = float(similarities[idx])
                results.append((taxonomy, similarity))
            
            return results
            
        except Exception as e:
            # If direct matching fails, fall back to vector DB results
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Direct semantic matching failed: {e}")
            return []
    
    def _merge_taxonomy_results(
        self,
        vector_db_results: List[Tuple[Any, float]],
        direct_matches: List[Tuple[Any, float]],
        top_k: int = 5
    ) -> List[Tuple[Any, float]]:
        """
        Merge vector DB results with direct semantic matching results.
        
        Combines results from both sources, preferring higher similarity scores,
        and ensures no duplicates. Direct semantic matching takes precedence when
        available, as it performs actual semantic similarity computation on input.
        
        Args:
            vector_db_results: Results from vector DB search (pgvector)
            direct_matches: Results from direct semantic matching (SentenceTransformer)
            top_k: Number of top results to return
        
        Returns:
            Merged list of (TaxonomyEmbedding, similarity_score) tuples
        """
        # If we have direct matches (semantic matching on input), prefer them
        # Direct matching ensures semantic similarity is computed, not just retrieved
        if direct_matches:
            # Use direct matches as primary source (they're computed on input)
            # But also include vector DB results for comprehensive coverage
            best_similarities = {}
            
            # Add direct matching results first (primary - computed on input)
            for taxonomy, similarity in direct_matches:
                category_name = taxonomy.category_name
                best_similarities[category_name] = (taxonomy, similarity)
            
            # Add vector DB results (supplement - can catch edge cases)
            for taxonomy, similarity in vector_db_results:
                category_name = taxonomy.category_name
                # Only add if not already present, or if similarity is significantly higher
                if category_name not in best_similarities:
                    best_similarities[category_name] = (taxonomy, similarity)
                elif similarity > best_similarities[category_name][1] + 0.05:
                    # Vector DB result is significantly better, use it
                    best_similarities[category_name] = (taxonomy, similarity)
            
            # Convert back to list and sort by similarity
            merged_results = list(best_similarities.values())
            merged_results.sort(key=lambda x: x[1], reverse=True)
            
            return merged_results[:top_k]
        else:
            # Fall back to vector DB results if direct matching unavailable
            return vector_db_results[:top_k]

