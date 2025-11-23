#!/usr/bin/env python3
"""Verify taxonomy embeddings are active and using new patterns."""
import os
import sys
import django

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../apps/svc-classifier'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from core.vector_store import VectorStore
from ml_common.model_manager import ModelManager

print("=" * 80)
print("TAXONOMY EMBEDDINGS VERIFICATION")
print("=" * 80)

vector_store = VectorStore()

# Get taxonomy embeddings from database
print("\n1. Checking Taxonomy Embeddings in Database")
print("-" * 80)

try:
    from api.models import TaxonomyEmbedding
    taxonomies = TaxonomyEmbedding.objects.all()
    print(f"Total taxonomy embeddings: {taxonomies.count()}")
    
    # Check a few examples
    print("\nSample taxonomy embeddings:")
    for tax in taxonomies[:5]:
        print(f"  {tax.category_name}: {tax.description[:60]}...")
        print(f"    Examples: {tax.examples[:3] if tax.examples else 'None'}")
    
    # Check if embeddings are populated
    embeddings_with_vectors = taxonomies.exclude(embedding__isnull=True)
    print(f"\nEmbeddings with vectors: {embeddings_with_vectors.count()}")
    
except Exception as e:
    print(f"Error accessing database: {e}")

# Test semantic matching
print("\n\n2. Testing Semantic Matching")
print("-" * 80)

embedder = ModelManager.get_embedder()

test_queries = [
    "UPI payment to restaurant",
    "Money sent to friend",
    "Flight booking payment",
    "Grocery store purchase",
    "Movie ticket booking",
]

for query in test_queries:
    query_embedding = embedder.embed(query)
    
    # Get top matches from taxonomy
    try:
        results = vector_store.search_taxonomy(query_embedding, top_k=3)
        print(f"\nQuery: '{query}'")
        for i, (tax, similarity) in enumerate(results, 1):
            print(f"  {i}. {tax.category_name}: {similarity:.3f}")
    except Exception as e:
        print(f"Error searching taxonomy: {e}")

# Check embedding quality
print("\n\n3. Checking Embedding Quality")
print("-" * 80)

# Test if new pattern-based embeddings work better
test_cases = [
    ("Food", "SWIGGY ORDER", 0.5),  # Should match Food
    ("Personal", "Money sent to 9876543210", 0.4),  # Should match Personal
    ("Travel", "IRCTC train ticket", 0.5),  # Should match Travel
]

for expected_category, query, min_similarity in test_cases:
    query_embedding = embedder.embed(query)
    try:
        results = vector_store.search_taxonomy(query_embedding, top_k=5)
        matched = False
        for tax, similarity in results:
            if tax.category_name == expected_category and similarity >= min_similarity:
                print(f"✓ '{query}' matched {expected_category} with similarity {similarity:.3f}")
                matched = True
                break
        if not matched:
            print(f"✗ '{query}' did NOT match {expected_category} (top match: {results[0][0].category_name if results else 'None'})")
    except Exception as e:
        print(f"Error: {e}")

print("\n" + "=" * 80)


