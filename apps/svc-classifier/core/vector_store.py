"""
VectorStore for pgvector operations.
Handles CRUD and similarity search for merchant, description, and taxonomy embeddings.
"""
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from django.db import connection
from api.models import MerchantProfile, DescriptionExemplar, TaxonomyEmbedding


class VectorStore:
    """
    Vector database operations using pgvector.
    
    Supports three collections:
    - V_MER: Merchant embeddings (merchant_profiles table)
    - V_DESC: Description exemplars (description_exemplars table)
    - V_TAX: Taxonomy embeddings (taxonomy_embeddings table)
    """
    
    def __init__(self):
        """Initialize VectorStore."""
        pass
    
    # --- Merchant Profile Operations (V_MER) ---
    
    def upsert_merchant(
        self,
        merchant_name: str,
        normalized_name: str,
        embedding: np.ndarray,
        category: str,
        confidence: float = 0.0,
        vote_count: int = 0
    ) -> MerchantProfile:
        """
        Insert or update a merchant profile.
        
        Args:
            merchant_name: Original merchant name
            normalized_name: Normalized name for matching
            embedding: 384-dim embedding vector
            category: Consensus category
            confidence: Confidence score (0-1)
            vote_count: Number of user confirmations
        
        Returns:
            MerchantProfile instance
        """
        merchant, created = MerchantProfile.objects.update_or_create(
            normalized_name=normalized_name,
            defaults={
                'merchant_name': merchant_name,
                'embedding': embedding.tolist(),
                'consensus_category': category,
                'confidence': confidence,
                'vote_count': vote_count,
            }
        )
        return merchant
    
    def search_similar_merchants(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        category_filter: Optional[str] = None
    ) -> List[Tuple[MerchantProfile, float]]:
        """
        Find similar merchants using cosine similarity.
        
        Args:
            query_embedding: Query vector (384-dim)
            top_k: Number of results to return
            category_filter: Optional category to filter by
        
        Returns:
            List of (MerchantProfile, similarity_score) tuples
        """
        # Build query
        query = """
            SELECT id, 1 - (embedding <=> %s::vector) AS similarity
            FROM merchant_profiles
            WHERE embedding IS NOT NULL
        """
        params = [query_embedding.tolist()]
        
        if category_filter:
            query += " AND consensus_category = %s"
            params.append(category_filter)
        
        query += " ORDER BY embedding <=> %s::vector LIMIT %s"
        params.extend([query_embedding.tolist(), top_k])
        
        # Execute query
        with connection.cursor() as cursor:
            cursor.execute(query, params)
            results = cursor.fetchall()
        
        # Fetch merchant objects and return with scores
        merchant_scores = []
        for merchant_id, similarity in results:
            try:
                merchant = MerchantProfile.objects.get(id=merchant_id)
                merchant_scores.append((merchant, float(similarity)))
            except MerchantProfile.DoesNotExist:
                continue
        
        return merchant_scores
    
    # --- Description Exemplar Operations (V_DESC) ---
    
    def upsert_exemplar(
        self,
        description: str,
        embedding: np.ndarray,
        category: str,
        merchant: Optional[MerchantProfile] = None,
        similarity_cluster: Optional[int] = None
    ) -> DescriptionExemplar:
        """
        Insert a description exemplar.
        
        Args:
            description: Transaction description
            embedding: 384-dim embedding vector
            category: Category label
            merchant: Optional linked merchant
            similarity_cluster: Optional cluster ID for deduplication
        
        Returns:
            DescriptionExemplar instance
        """
        exemplar = DescriptionExemplar.objects.create(
            description=description,
            embedding=embedding.tolist(),
            category=category,
            merchant=merchant,
            similarity_cluster=similarity_cluster
        )
        return exemplar
    
    def search_similar_descriptions(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        category_filter: Optional[str] = None
    ) -> List[Tuple[DescriptionExemplar, float]]:
        """
        Find similar description exemplars using cosine similarity.
        
        Args:
            query_embedding: Query vector (384-dim)
            top_k: Number of results to return
            category_filter: Optional category to filter by
        
        Returns:
            List of (DescriptionExemplar, similarity_score) tuples
        """
        query = """
            SELECT id, 1 - (embedding <=> %s::vector) AS similarity
            FROM description_exemplars
        """
        params = [query_embedding.tolist()]
        
        if category_filter:
            query += " WHERE category = %s"
            params.append(category_filter)
        
        query += " ORDER BY embedding <=> %s::vector LIMIT %s"
        params.extend([query_embedding.tolist(), top_k])
        
        with connection.cursor() as cursor:
            cursor.execute(query, params)
            results = cursor.fetchall()
        
        exemplar_scores = []
        for exemplar_id, similarity in results:
            try:
                exemplar = DescriptionExemplar.objects.get(id=exemplar_id)
                exemplar_scores.append((exemplar, float(similarity)))
            except DescriptionExemplar.DoesNotExist:
                continue
        
        return exemplar_scores
    
    def deduplicate_exemplars(
        self,
        merchant: MerchantProfile,
        similarity_threshold: float = 0.97
    ) -> int:
        """
        Remove near-duplicate exemplars for a merchant.
        
        Args:
            merchant: Merchant to deduplicate exemplars for
            similarity_threshold: Cosine similarity threshold (default: 0.97)
        
        Returns:
            Number of exemplars removed
        """
        exemplars = list(DescriptionExemplar.objects.filter(merchant=merchant))
        if len(exemplars) < 2:
            return 0
        
        to_delete = set()
        
        # Compare all pairs
        for i in range(len(exemplars)):
            if i in to_delete:
                continue
            
            emb_i = np.array(exemplars[i].embedding)
            
            for j in range(i + 1, len(exemplars)):
                if j in to_delete:
                    continue
                
                emb_j = np.array(exemplars[j].embedding)
                
                # Cosine similarity
                similarity = np.dot(emb_i, emb_j) / (np.linalg.norm(emb_i) * np.linalg.norm(emb_j))
                
                if similarity > similarity_threshold:
                    # Keep older exemplar, delete newer
                    to_delete.add(j)
        
        # Delete duplicates
        if to_delete:
            ids_to_delete = [exemplars[i].id for i in to_delete]
            DescriptionExemplar.objects.filter(id__in=ids_to_delete).delete()
        
        return len(to_delete)
    
    # --- Taxonomy Embedding Operations (V_TAX) ---
    
    def upsert_taxonomy(
        self,
        category_name: str,
        description: str,
        embedding: np.ndarray,
        examples: List[str]
    ) -> TaxonomyEmbedding:
        """
        Insert or update a taxonomy embedding.
        
        Args:
            category_name: Category name
            description: Category description
            embedding: 384-dim embedding vector
            examples: List of example merchant names
        
        Returns:
            TaxonomyEmbedding instance
        """
        taxonomy, created = TaxonomyEmbedding.objects.update_or_create(
            category_name=category_name,
            defaults={
                'description': description,
                'embedding': embedding.tolist(),
                'examples': examples,
            }
        )
        return taxonomy
    
    def search_similar_categories(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> List[Tuple[TaxonomyEmbedding, float]]:
        """
        Find similar categories using cosine similarity.
        
        Args:
            query_embedding: Query vector (384-dim)
            top_k: Number of results to return
        
        Returns:
            List of (TaxonomyEmbedding, similarity_score) tuples
        """
        query = """
            SELECT id, 1 - (embedding <=> %s::vector) AS similarity
            FROM taxonomy_embeddings
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        params = [query_embedding.tolist(), query_embedding.tolist(), top_k]
        
        with connection.cursor() as cursor:
            cursor.execute(query, params)
            results = cursor.fetchall()
        
        taxonomy_scores = []
        for taxonomy_id, similarity in results:
            try:
                taxonomy = TaxonomyEmbedding.objects.get(id=taxonomy_id)
                taxonomy_scores.append((taxonomy, float(similarity)))
            except TaxonomyEmbedding.DoesNotExist:
                continue
        
        return taxonomy_scores
    
    # --- Batch Operations ---
    
    def batch_upsert_merchants(
        self,
        merchants_data: List[Dict[str, Any]]
    ) -> List[MerchantProfile]:
        """
        Batch insert/update merchants for efficiency.
        
        Args:
            merchants_data: List of dicts with merchant data
        
        Returns:
            List of MerchantProfile instances
        """
        merchants = []
        for data in merchants_data:
            merchant = self.upsert_merchant(**data)
            merchants.append(merchant)
        return merchants
    
    def batch_upsert_exemplars(
        self,
        exemplars_data: List[Dict[str, Any]]
    ) -> List[DescriptionExemplar]:
        """
        Batch insert exemplars for efficiency.
        
        Args:
            exemplars_data: List of dicts with exemplar data
        
        Returns:
            List of DescriptionExemplar instances
        """
        exemplars = []
        for data in exemplars_data:
            exemplar = self.upsert_exemplar(**data)
            exemplars.append(exemplar)
        return exemplars
    
    # --- Index Management ---
    
    def create_hnsw_indexes(self):
        """
        Create HNSW indexes for fast ANN search.
        
        HNSW parameters:
        - m: 16 (number of connections per layer)
        - ef_construction: 64 (quality of index construction)
        
        These provide good balance between speed and accuracy.
        """
        with connection.cursor() as cursor:
            # Merchant profiles index
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS merchant_embedding_hnsw_idx
                ON merchant_profiles
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
            """)
            
            # Description exemplars index
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS exemplar_embedding_hnsw_idx
                ON description_exemplars
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
            """)
            
            # Taxonomy embeddings index
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS taxonomy_embedding_hnsw_idx
                ON taxonomy_embeddings
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
            """)
    
    # --- Statistics ---
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the vector store.
        
        Returns:
            Dict with counts and other stats
        """
        return {
            'merchant_count': MerchantProfile.objects.count(),
            'exemplar_count': DescriptionExemplar.objects.count(),
            'taxonomy_count': TaxonomyEmbedding.objects.count(),
            'merchants_with_embeddings': MerchantProfile.objects.exclude(embedding__isnull=True).count(),
        }

