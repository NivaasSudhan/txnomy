"""
Django management command to seed merchant profiles and exemplars.
Loads realistic_txnomy dataset and creates merchant embeddings.

Usage:
    python manage.py seed_merchants
"""
from django.core.management.base import BaseCommand
import csv
import sys
import os
from collections import defaultdict

# Add libs to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../libs'))

from ml_common.model_manager import ModelManager
from core.vector_store import VectorStore
from core.utils import normalize_merchant_name


class Command(BaseCommand):
    help = 'Seed merchant profiles and exemplars from realistic dataset'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--dataset-path',
            type=str,
            default='datasets/realistic_txnomy/transactions_complete.csv',
            help='Path to transactions CSV file'
        )
        parser.add_argument(
            '--max-merchants',
            type=int,
            default=100,
            help='Maximum number of merchants to seed (for testing)'
        )
        parser.add_argument(
            '--max-exemplars-per-merchant',
            type=int,
            default=10,
            help='Maximum exemplars per merchant'
        )
    
    def handle(self, *args, **options):
        dataset_path = options['dataset_path']
        max_merchants = options['max_merchants']
        max_exemplars = options['max_exemplars_per_merchant']
        
        self.stdout.write(self.style.SUCCESS('=' * 60))
        self.stdout.write(self.style.SUCCESS('Seeding Merchant Profiles & Exemplars'))
        self.stdout.write(self.style.SUCCESS('=' * 60))
        
        # Load dataset
        self.stdout.write(f'\n📖 Loading dataset from: {dataset_path}')
        
        transactions = []
        try:
            with open(dataset_path, 'r') as f:
                reader = csv.DictReader(f)
                transactions = list(reader)
        except FileNotFoundError:
            self.stdout.write(self.style.ERROR(f'   ✗ File not found: {dataset_path}'))
            return
        
        self.stdout.write(f'   Found {len(transactions)} transactions')
        
        # Initialize models
        self.stdout.write('\n🤖 Loading ML models...')
        embedder = ModelManager.get_embedder()
        ner = ModelManager.get_ner_model()
        self.stdout.write('   ✓ Models loaded')
        
        # Initialize vector store
        vector_store = VectorStore()
        
        # Group transactions by merchant
        self.stdout.write('\n🔍 Extracting merchants from transactions...')
        merchant_groups = defaultdict(list)
        
        for txn in transactions:
            description = txn.get('description', '')
            category = txn.get('category_l1', 'Other')
            
            if not description:
                continue
            
            # Extract merchant name
            entities = ner.extract_entities(description)
            merchant_name = entities.get('merchant', '')
            
            if not merchant_name:
                continue
            
            normalized_name = normalize_merchant_name(merchant_name)
            
            if normalized_name:
                merchant_groups[normalized_name].append({
                    'description': description,
                    'category': category,
                    'merchant_name': merchant_name,
                })
        
        self.stdout.write(f'   Found {len(merchant_groups)} unique merchants')
        
        # Limit merchants for testing
        merchant_names = list(merchant_groups.keys())[:max_merchants]
        self.stdout.write(f'   Processing {len(merchant_names)} merchants (limited)')
        
        # Process each merchant
        self.stdout.write('\n📊 Processing merchants:')
        merchants_created = 0
        exemplars_created = 0
        
        for i, normalized_name in enumerate(merchant_names, 1):
            txns = merchant_groups[normalized_name]
            
            # Determine consensus category (most common)
            category_counts = defaultdict(int)
            for txn in txns:
                category_counts[txn['category']] += 1
            
            consensus_category = max(category_counts.items(), key=lambda x: x[1])[0]
            vote_count = len(txns)
            confidence = category_counts[consensus_category] / vote_count
            
            merchant_name = txns[0]['merchant_name']
            
            self.stdout.write(f'\n   [{i}/{len(merchant_names)}] {merchant_name}')
            self.stdout.write(f'       Normalized: {normalized_name}')
            self.stdout.write(f'       Category: {consensus_category}')
            self.stdout.write(f'       Confidence: {confidence:.2f} ({vote_count} transactions)')
            
            # Generate merchant embedding (average of all transaction descriptions)
            descriptions = [txn['description'] for txn in txns[:max_exemplars]]
            merchant_text = f"{merchant_name} {consensus_category}"
            merchant_embedding = embedder.embed(merchant_text)
            
            # Upsert merchant profile
            merchant_obj = vector_store.upsert_merchant(
                merchant_name=merchant_name,
                normalized_name=normalized_name,
                embedding=merchant_embedding,
                category=consensus_category,
                confidence=confidence,
                vote_count=vote_count
            )
            merchants_created += 1
            
            self.stdout.write(f'       ✓ Merchant saved (ID: {merchant_obj.id})')
            
            # Create exemplars (sample of transactions)
            exemplar_txns = txns[:max_exemplars]
            for j, txn in enumerate(exemplar_txns):
                exemplar_embedding = embedder.embed(txn['description'])
                
                exemplar_obj = vector_store.upsert_exemplar(
                    description=txn['description'],
                    embedding=exemplar_embedding,
                    category=txn['category'],
                    merchant=merchant_obj
                )
                exemplars_created += 1
            
            self.stdout.write(f'       ✓ Created {len(exemplar_txns)} exemplars')
            
            # Deduplicate exemplars
            if len(exemplar_txns) > 1:
                removed = vector_store.deduplicate_exemplars(merchant_obj)
                if removed > 0:
                    self.stdout.write(f'       ℹ️  Removed {removed} duplicate exemplars')
        
        # Show statistics
        stats = vector_store.get_stats()
        self.stdout.write('\n' + '=' * 60)
        self.stdout.write(self.style.SUCCESS('✓ Merchant Seeding Complete!'))
        self.stdout.write('=' * 60)
        self.stdout.write(f'\nStatistics:')
        self.stdout.write(f'  - Merchants created: {merchants_created}')
        self.stdout.write(f'  - Exemplars created: {exemplars_created}')
        self.stdout.write(f'  - Total merchants in DB: {stats["merchant_count"]}')
        self.stdout.write(f'  - Total exemplars in DB: {stats["exemplar_count"]}')
        self.stdout.write(f'  - Taxonomy categories: {stats["taxonomy_count"]}')
        
        self.stdout.write('\n✨ Ready for semantic merchant matching!')

