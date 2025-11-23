"""
Django management command to seed taxonomy embeddings.
Loads taxonomy.json and generates embeddings for all categories.

Usage:
    python manage.py seed_taxonomy
"""
from django.core.management.base import BaseCommand
import json
import sys
import os
import re

# Add libs to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../libs'))

from ml_common.model_manager import ModelManager
from core.vector_store import VectorStore


class Command(BaseCommand):
    help = 'Seed taxonomy embeddings from taxonomy.json'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--taxonomy-path',
            type=str,
            default=None,
            help='Path to taxonomy.json file'
        )
    
    def handle(self, *args, **options):
        taxonomy_path = options['taxonomy_path']
        
        # Auto-detect taxonomy path if not provided
        if not taxonomy_path:
            # Try multiple possible paths
            possible_paths = [
                # Relative to manage.py location
                os.path.join(os.path.dirname(__file__), '../../../../../libs/ml-common/ml_common/taxonomy.json'),
                # From ml_common package
                os.path.join(os.path.dirname(__file__), '../../../../../../libs/ml-common/ml_common/taxonomy.json'),
                # Workspace root (current location)
                '/Users/nivaassudhan/.cursor/worktrees/txnomy/jMSSP/libs/ml-common/ml_common/taxonomy.json',
                # Absolute path based on current file
                '/Users/nivaassudhan/Desktop/code/Hackathon/txnomy/libs/ml-common/ml_common/taxonomy.json',
                # Docker path (for container)
                '/app/libs/ml-common/ml_common/taxonomy.json',
                # Relative from cwd
                'libs/ml-common/ml_common/taxonomy.json',
                '../../libs/ml-common/ml_common/taxonomy.json',
            ]
            
            for path in possible_paths:
                abs_path = os.path.abspath(path)
                if os.path.exists(abs_path):
                    taxonomy_path = abs_path
                    break
            
            if not taxonomy_path:
                self.stdout.write(self.style.ERROR('Could not find taxonomy.json'))
                self.stdout.write('Tried paths:')
                for p in possible_paths:
                    self.stdout.write(f'  - {os.path.abspath(p)}')
                return
        
        self.stdout.write(self.style.SUCCESS('=' * 60))
        self.stdout.write(self.style.SUCCESS('Seeding Taxonomy Embeddings (V_TAX)'))
        self.stdout.write(self.style.SUCCESS('=' * 60))
        
        # Load taxonomy
        self.stdout.write(f'\n📖 Loading taxonomy from: {taxonomy_path}')
        
        try:
            with open(taxonomy_path, 'r') as f:
                taxonomy = json.load(f)
        except FileNotFoundError:
            self.stdout.write(self.style.ERROR(f'File not found: {taxonomy_path}'))
            return
        
        categories = taxonomy.get('categories', [])
        
        # Ensure Unknown category exists (add if missing)
        unknown_exists = any(cat.get('name') == 'Unknown' for cat in categories)
        if not unknown_exists:
            self.stdout.write('   ⚠️  Unknown category not found, adding it...')
            unknown_category = {
                "name": "Unknown",
                "description": "Ambiguous or unclassifiable transactions that cannot be reliably categorized",
                "subcategories": [],
                "examples": ["Transaction cannot be categorized", "Insufficient information", "Unclear transaction"],
                "transaction_examples": [
                    "UPI transaction with insufficient details",
                    "Ambiguous payment description",
                    "Transaction cannot be reliably categorized"
                ],
                "keywords": ["unknown", "ambiguous", "unclear", "unclassified", "insufficient", "uncertain"]
            }
            categories.append(unknown_category)
            self.stdout.write('   ✓ Unknown category added')
        
        self.stdout.write(f'   Found {len(categories)} categories')
        
        # Initialize embedder
        self.stdout.write('\n🤖 Loading Sentence Transformer model...')
        embedder = ModelManager.get_embedder()
        self.stdout.write('   ✓ Model loaded')
        
        # Initialize vector store
        vector_store = VectorStore()
        
        # Create HNSW indexes
        self.stdout.write('\n🔧 Creating HNSW indexes...')
        try:
            vector_store.create_hnsw_indexes()
            self.stdout.write('   ✓ Indexes created')
        except Exception as e:
            self.stdout.write(f'   ⚠️  Index creation warning: {e}')
        
        # Process each category
        self.stdout.write('\n📊 Processing categories:')
        for i, category in enumerate(categories, 1):
            category_name = category['name']
            description = category['description']
            
            self.stdout.write(f'\n   [{i}/{len(categories)}] {category_name}')
            self.stdout.write(f'       Description: {description[:60]}...')
            
            # Extract examples for database storage
            examples = category.get('examples', [])
            transaction_examples = category.get('transaction_examples', [])
            
            # Use centroid pooling if examples available, otherwise fallback to text method (MAJOR FIX 13)
            if len(examples) > 0 or len(transaction_examples) > 0:
                # Generate centroid embedding (CRITICAL FIX 5)
                embedding = self._generate_centroid_taxonomy_embedding(category, embedder)
                self.stdout.write(f'       Embedding shape: {embedding.shape} (centroid pooling)')
            else:
                # Fallback to text-based embedding for categories without examples
                text_to_embed = self._generate_taxonomy_embedding_text(category)
                embedding = embedder.embed(text_to_embed)
                self.stdout.write(f'       Embedding shape: {embedding.shape} (text-based, no examples)')
            
            # Upsert to database
            taxonomy_obj = vector_store.upsert_taxonomy(
                category_name=category_name,
                description=description,
                embedding=embedding,
                examples=examples
            )
            
            self.stdout.write(f'       ✓ Saved to database (ID: {taxonomy_obj.id})')
        
        # Show statistics
        stats = vector_store.get_stats()
        self.stdout.write('\n' + '=' * 60)
        self.stdout.write(self.style.SUCCESS('✓ Taxonomy Seeding Complete!'))
        self.stdout.write('=' * 60)
        self.stdout.write(f'\nStatistics:')
        self.stdout.write(f'  - Taxonomy categories: {stats["taxonomy_count"]}')
        self.stdout.write(f'  - Merchant profiles: {stats["merchant_count"]}')
        self.stdout.write(f'  - Description exemplars: {stats["exemplar_count"]}')
        
        self.stdout.write('\n✨ Ready for semantic category matching!')
    
    def _generate_taxonomy_embedding_text(self, category: dict) -> str:
        """
        Generate rich, transaction-aware embedding text for taxonomy category.
        
        Creates embeddings that match real UPI transaction patterns by:
        1. Including category name and description
        2. Listing common merchants (transaction context)
        3. Extracting patterns from transaction examples (remove amounts/UPI IDs)
        4. Including specific keywords (prioritized over generic)
        5. Adding subcategories for hierarchical context
        
        Args:
            category: Category dictionary from taxonomy.json
        
        Returns:
            Rich text string for embedding generation
        """
        name = category['name']
        description = category['description']
        examples = category.get('examples', [])
        transaction_examples = category.get('transaction_examples', [])
        keywords = category.get('keywords', [])
        subcategories = category.get('subcategories', [])
        
        parts = []
        
        # 1. Category name and description (foundation)
        parts.append(f"{name}. {description}.")
        
        # 2. Common merchants (transaction context - what users see)
        if examples:
            merchant_list = ', '.join(examples[:10])  # Top 10 merchants
            parts.append(f"Common merchants: {merchant_list}.")
        
        # 3. Transaction patterns (extract patterns from examples)
        if transaction_examples:
            patterns = []
            for ex in transaction_examples[:5]:  # Use top 5 examples
                # Remove amounts, UPI IDs, ref numbers to get semantic patterns
                pattern = re.sub(r'Rs?\s*[\d,]+\.?\d*', 'AMOUNT', ex, flags=re.IGNORECASE)
                pattern = re.sub(r'[\w\.-]+@[\w\.-]+', 'UPI_ID', pattern)
                pattern = re.sub(r'Ref\s+\d+', 'REF', pattern, flags=re.IGNORECASE)
                pattern = re.sub(r'TXN\s+\d+', 'TXN_ID', pattern, flags=re.IGNORECASE)
                pattern = re.sub(r'UTR\s+\d+', 'UTR', pattern, flags=re.IGNORECASE)
                # Clean up extra spaces
                pattern = re.sub(r'\s+', ' ', pattern).strip()
                if pattern and len(pattern) > 10:  # Only keep meaningful patterns
                    patterns.append(pattern)
            if patterns:
                parts.append(f"Transaction patterns: {'; '.join(patterns)}.")
        
        # 4. Keywords (prioritize specific over generic)
        if keywords:
            # Filter out generic keywords that don't add semantic value
            generic_keywords = {'food', 'meal', 'eat', 'order', 'buy', 'shop', 'payment', 'paid'}
            specific_keywords = [
                kw for kw in keywords 
                if kw.lower() not in generic_keywords and len(kw) > 2
            ]
            if specific_keywords:
                # Prioritize merchant names and category-specific terms
                parts.append(f"Keywords: {', '.join(specific_keywords[:20])}.")
        
        # 5. Subcategories (hierarchical context)
        if subcategories:
            parts.append(f"Subcategories: {', '.join(subcategories)}.")
        
        return ' '.join(parts)
    
    def _generate_centroid_taxonomy_embedding(self, category: dict, embedder) -> 'np.ndarray':
        """
        Generate centroid embedding by encoding examples separately then mean pooling.
        
        CRITICAL FIX 5: Memory explosion prevention - limits examples and processes in batches.
        
        Args:
            category: Category dictionary from taxonomy.json
            embedder: Embedder instance (ModelManager.get_embedder())
            
        Returns:
            NumPy array of mean embedding (384 dimensions)
        """
        import numpy as np
        
        examples = category.get('examples', [])
        transaction_examples = category.get('transaction_examples', [])
        
        # Limit examples to prevent memory issues (CRITICAL FIX 5)
        MAX_EXAMPLES = 20
        MAX_TX_EXAMPLES = 10
        
        # Fallback if no examples (MAJOR FIX 13)
        if len(examples) == 0 and len(transaction_examples) == 0:
            text_to_embed = self._generate_taxonomy_embedding_text(category)
            embedding = embedder.embed(text_to_embed)
            return embedding
        
        # Prepare texts for embedding
        texts = []
        
        # Add category name and description as base
        texts.append(f"{category['name']}. {category['description']}.")
        
        # Add examples (merchant names)
        texts.extend([str(ex) for ex in examples[:MAX_EXAMPLES]])
        
        # Add transaction examples (cleaned patterns)
        for ex in transaction_examples[:MAX_TX_EXAMPLES]:
            # Clean transaction example (remove amounts, UPI IDs, ref numbers)
            cleaned = re.sub(r'Rs?\s*[\d,]+\.?\d*', 'AMOUNT', ex, flags=re.IGNORECASE)
            cleaned = re.sub(r'[\w\.-]+@[\w\.-]+', 'UPI_ID', cleaned)
            cleaned = re.sub(r'Ref\s+\d+', 'REF', cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r'TXN\s+\d+', 'TXN_ID', cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r'UTR\s+\d+', 'UTR', cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r'\s+', ' ', cleaned).strip()
            if cleaned and len(cleaned) > 10:  # Only keep meaningful patterns
                texts.append(cleaned)
        
        # Process in batches to avoid memory issues (CRITICAL FIX 5)
        batch_size = 32
        embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Try batch embedding if available, otherwise embed one by one
            if hasattr(embedder, 'embed_batch'):
                batch_embeddings = embedder.embed_batch(batch_texts)
            else:
                batch_embeddings = [embedder.embed(text) for text in batch_texts]
            
            embeddings.extend(batch_embeddings)
        
        # Convert to numpy array and mean pool (centroid)
        embeddings_array = np.array(embeddings)
        mean_embedding = np.mean(embeddings_array, axis=0)
        
        # Validate embedding (MAJOR FIX 15)
        assert mean_embedding.shape == (384,), f"Expected 384-dim, got {mean_embedding.shape}"
        assert not np.isnan(mean_embedding).any(), "Embedding contains NaN"
        assert not np.isinf(mean_embedding).any(), "Embedding contains Inf"
        
        return mean_embedding


