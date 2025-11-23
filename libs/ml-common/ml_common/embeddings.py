"""
ML Common Embeddings
Sentence Transformer implementation for generating text embeddings and semantic similarity matching.
"""
from typing import List, Tuple
import numpy as np
from .interfaces import IEmbedder


class SentenceTransformerEmbedder(IEmbedder):
    """
    Sentence Transformer embedder using paraphrase-multilingual-MiniLM-L12-v2.
    
    This model:
    - Supports 50+ languages (including Hindi, English)
    - Generates 384-dimensional embeddings
    - Fast inference: ~30-40ms per text
    - Good for semantic similarity matching
    """
    
    def __init__(self, model_name: str = 'paraphrase-multilingual-MiniLM-L12-v2'):
        """
        Initialize Sentence Transformer model.
        
        Supports both:
        - HuggingFace Hub model names (e.g., 'paraphrase-multilingual-MiniLM-L12-v2')
        - Local model paths (e.g., '/path/to/models/txnomy-fin-v1')
        
        Args:
            model_name: Name of pre-trained model from sentence-transformers or local path
        """
        from sentence_transformers import SentenceTransformer
        from pathlib import Path
        
        # Check if model_name is a local path
        model_path = Path(model_name)
        if model_path.exists() and model_path.is_dir():
            # Local fine-tuned model
            self.model_name = str(model_path.absolute())
            self.model = SentenceTransformer(self.model_name)
        else:
            # HuggingFace Hub model
            self.model_name = model_name
            self.model = SentenceTransformer(model_name)
        
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        # Verify dimension matches our schema (384)
        assert self.embedding_dim == 384, f"Expected 384-dim embeddings, got {self.embedding_dim}"
    
    def embed(self, text: str) -> np.ndarray:
        """
        Generate embedding for single text.
        
        Args:
            text: Input text string
        
        Returns:
            384-dimensional embedding vector
        """
        if not text or not text.strip():
            # Return zero vector for empty text
            return np.zeros(self.embedding_dim, dtype=np.float32)
        
        # Generate embedding
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        
        return embedding.astype(np.float32)
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings in batch for efficiency.
        
        Args:
            texts: List of input text strings
        
        Returns:
            2D array of embeddings (num_texts × 384)
        """
        if not texts:
            return np.array([], dtype=np.float32).reshape(0, self.embedding_dim)
        
        # Replace empty texts with placeholder
        processed_texts = [text if text and text.strip() else " " for text in texts]
        
        # Batch encode (much faster than individual encodes)
        embeddings = self.model.encode(
            processed_texts,
            batch_size=64,  # Process 64 texts at once
            convert_to_numpy=True,
            show_progress_bar=False
        )
        
        return embeddings.astype(np.float32)
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
        
        Returns:
            Cosine similarity score (0-1)
        """
        # Normalize embeddings
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        # Compute cosine similarity
        similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)
        
        # Clip to [0, 1] range (cosine similarity can be slightly outside due to floating point)
        return float(np.clip(similarity, 0.0, 1.0))
    
    def find_most_similar(
        self,
        query_text: str,
        candidate_texts: List[str],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Find most similar texts to query using semantic similarity.
        
        This method performs direct semantic matching on input texts without
        requiring vector DB storage. Useful for real-time classification and
        cold-start scenarios.
        
        Args:
            query_text: Query text to match against
            candidate_texts: List of candidate texts to compare
            top_k: Number of top matches to return
        
        Returns:
            List of (text, similarity_score) tuples, sorted by similarity (descending)
        """
        if not query_text or not candidate_texts:
            return []
        
        # Embed query and all candidates
        query_embedding = self.embed(query_text)
        candidate_embeddings = self.embed_batch(candidate_texts)
        
        # Compute similarities
        similarities = []
        for i, candidate_text in enumerate(candidate_texts):
            similarity = self.compute_similarity(query_embedding, candidate_embeddings[i])
            similarities.append((candidate_text, similarity))
        
        # Sort by similarity (descending) and return top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def find_most_similar_with_embeddings(
        self,
        query_embedding: np.ndarray,
        candidate_embeddings: np.ndarray,
        candidate_texts: List[str] = None,
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Find most similar embeddings to query embedding.
        
        This method performs direct semantic matching using pre-computed embeddings.
        More efficient when embeddings are already available.
        
        Args:
            query_embedding: Query embedding vector
            candidate_embeddings: Array of candidate embeddings (num_candidates × 384)
            candidate_texts: Optional list of candidate text labels (for result tuples)
            top_k: Number of top matches to return
        
        Returns:
            List of (text_or_index, similarity_score) tuples, sorted by similarity (descending)
            If candidate_texts is provided, returns (text, similarity)
            Otherwise, returns (index, similarity)
        """
        if candidate_embeddings.shape[0] == 0:
            return []
        
        # Compute similarities for all candidates
        similarities = []
        for i, candidate_emb in enumerate(candidate_embeddings):
            similarity = self.compute_similarity(query_embedding, candidate_emb)
            label = candidate_texts[i] if candidate_texts and i < len(candidate_texts) else str(i)
            similarities.append((label, similarity))
        
        # Sort by similarity (descending) and return top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

