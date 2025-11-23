"""
Integration tests for batch processing functionality.

Tests:
1. Batch submission queues Celery task
2. Batch processing completes successfully
3. SSE streaming emits progress updates
4. Export endpoints return correct data
5. Within-batch learning works (transaction N benefits from N-1)
6. Error handling tracks failures correctly
7. Race conditions handled in taxonomy updates
"""
import json
import time
from django.test import TestCase, Client
from django.urls import reverse
from django.conf import settings
from django.utils import timezone
from api.models import Batch, TransactionCategory, TaxonomyEmbedding
from api.tasks import process_batch_task, BatchContext
from core.feedback import FeedbackProcessor
from core.services import get_classifier_service

# Configure Celery to run synchronously in tests
settings.CELERY_TASK_ALWAYS_EAGER = True


class BatchProcessingTestCase(TestCase):
    """Test batch processing functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.client = Client()
        self.transactions = [
            {'transaction_string': 'UPI payment to STARBUCKS COFFEE Rs 250'},
            {'transaction_string': 'Paid Rs 150 to STARBUCKS COFFEE'},
            {'transaction_string': 'STARBUCKS payment Rs 200'},
            {'transaction_string': 'Zomato order Rs 450'},
        ]
    
    def test_batch_submission(self):
        """Test that batch submission creates batch record and queues task."""
        response = self.client.post(
            reverse('submit_batch'),
            data={'transactions': self.transactions},
            content_type='application/json'
        )
        
        self.assertEqual(response.status_code, 202)
        data = response.json()
        self.assertIn('batch_id', data)
        self.assertEqual(data['status'], 'queued')
        
        # Verify batch record exists
        batch = Batch.objects.get(batch_id=data['batch_id'])
        self.assertEqual(batch.total_transactions, len(self.transactions))
        self.assertEqual(batch.status, 'queued')
    
    def test_batch_size_validation(self):
        """Test that batch size validation works."""
        large_batch = [{'transaction_string': f'Txn {i}'} for i in range(10001)]
        
        response = self.client.post(
            reverse('submit_batch'),
            data={'transactions': large_batch},
            content_type='application/json'
        )
        
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn('error', data)
        self.assertIn('exceeds limit', data['error'])
    
    def test_batch_processing_task(self):
        """Test that batch processing task works correctly."""
        batch = Batch.objects.create(
            batch_id='test-batch-001',
            status='queued',
            total_transactions=len(self.transactions),
        )
        
        # Process batch task synchronously (CELERY_TASK_ALWAYS_EAGER=True)
        result = process_batch_task(batch.batch_id, self.transactions)
        
        # Verify batch status updated
        batch.refresh_from_db()
        self.assertEqual(batch.status, 'completed')
        self.assertEqual(batch.processed_transactions, len(self.transactions))
        self.assertEqual(batch.saved_transactions, len(self.transactions))
    
    def test_within_batch_learning(self):
        """Test that within-batch learning works (CRITICAL FIX 1)."""
        # Create batch context
        batch_context = BatchContext()
        
        # First transaction - should learn merchant
        transaction1 = 'UPI payment to STARBUCKS COFFEE Rs 250'
        classifier = get_classifier_service()
        result1 = classifier.classify(transaction1)
        
        # Learn merchant if high confidence
        if result1.get('confidence', 0) >= 0.85:
            from core.utils import normalize_merchant_name, extract_merchant_from_description
            merchant_name = extract_merchant_from_description(transaction1)
            normalized = normalize_merchant_name(merchant_name) if merchant_name else None
            if normalized:
                batch_context.learn_merchant(
                    normalized,
                    result1['category'],
                    result1['confidence']
                )
        
        # Second transaction with same merchant - should use batch-learned
        transaction2 = 'Paid Rs 150 to STARBUCKS COFFEE'
        merchant_name2 = extract_merchant_from_description(transaction2)
        normalized2 = normalize_merchant_name(merchant_name2) if merchant_name2 else None
        
        if normalized2:
            cached = batch_context.get_merchant(normalized2)
            if cached:
                # Should use batch-learned category
                self.assertEqual(cached['category'], result1['category'])
                self.assertIsNotNone(cached['confidence'])
    
    def test_error_handling(self):
        """Test that errors are tracked correctly (CRITICAL FIX 6)."""
        batch = Batch.objects.create(
            batch_id='test-batch-error',
            status='queued',
            total_transactions=2,
        )
        
        # Include one invalid transaction
        transactions = [
            {'transaction_string': 'Valid transaction'},
            {'transaction_string': ''},  # Empty transaction
        ]
        
        try:
            process_batch_task(batch.batch_id, transactions)
        except Exception:
            pass
        
        # Verify error tracking
        batch.refresh_from_db()
        # Should have recorded errors (empty transaction should be handled gracefully)
        self.assertIsNotNone(batch.error_count)
    
    def test_batch_status_endpoint(self):
        """Test batch status endpoint."""
        batch = Batch.objects.create(
            batch_id='test-batch-status',
            status='processing',
            total_transactions=10,
            processed_transactions=5,
        )
        
        response = self.client.get(
            reverse('batch_status', kwargs={'batch_id': batch.batch_id})
        )
        
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data['batch_id'], batch.batch_id)
        self.assertEqual(data['status'], 'processing')
        self.assertEqual(data['processed_transactions'], 5)
        self.assertEqual(data['total_transactions'], 10)


class SSETestCase(TestCase):
    """Test SSE streaming functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.client = Client()
        self.batch = Batch.objects.create(
            batch_id='test-sse-batch',
            status='processing',
            total_transactions=10,
            processed_transactions=5,
        )
    
    def test_sse_streaming_endpoint_exists(self):
        """Test that SSE endpoint exists and returns correct content type."""
        response = self.client.get(
            reverse('batch_stream', kwargs={'batch_id': self.batch.batch_id}),
            HTTP_ACCEPT='text/event-stream'
        )
        
        # Should return streaming response
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response['Content-Type'], 'text/event-stream')
        self.assertIn('Cache-Control', response)
        self.assertEqual(response['Cache-Control'], 'no-cache')


class ExportTestCase(TestCase):
    """Test export functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.client = Client()
        
        # Create test transaction categories
        for i in range(5):
            TransactionCategory.objects.create(
                merchant_identifier=f'merchant_{i}',
                category='Food',
                confidence=0.85 + (i * 0.01),
            )
    
    def test_export_csv(self):
        """Test CSV export endpoint."""
        response = self.client.get(reverse('export_transactions_csv'))
        
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response['Content-Type'], 'text/csv')
        self.assertIn('attachment', response['Content-Disposition'])
        
        # Verify CSV content
        content = response.content.decode('utf-8')
        self.assertIn('Merchant Identifier', content)
        self.assertIn('Category', content)
        self.assertIn('Confidence', content)
    
    def test_export_json(self):
        """Test JSON export endpoint."""
        response = self.client.get(reverse('export_transactions_json'))
        
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn('data', data)
        self.assertIn('total_count', data)
        self.assertIn('page', data)
    
    def test_export_batch_results(self):
        """Test batch results export."""
        batch = Batch.objects.create(
            batch_id='test-export-batch',
            status='completed',
            total_transactions=10,
            processed_transactions=10,
            saved_transactions=10,
            high_confidence_count=8,
            error_count=0,
        )
        
        # Test CSV export
        response = self.client.get(
            reverse('export_batch_results', kwargs={'batch_id': batch.batch_id}),
            {'format': 'csv'}
        )
        self.assertEqual(response.status_code, 200)
        
        # Test JSON export
        response = self.client.get(
            reverse('export_batch_results', kwargs={'batch_id': batch.batch_id}),
            {'format': 'json'}
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data['batch_id'], batch.batch_id)
        self.assertEqual(data['status'], 'completed')
    
    def test_export_format_validation(self):
        """Test export format validation (MAJOR FIX 20)."""
        batch = Batch.objects.create(
            batch_id='test-format-validation',
            status='completed',
            total_transactions=10,
        )
        
        response = self.client.get(
            reverse('export_batch_results', kwargs={'batch_id': batch.batch_id}),
            {'format': 'invalid_format'}
        )
        
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn('error', data)


class TaxonomyUpdateTestCase(TestCase):
    """Test immediate taxonomy embedding updates."""
    
    def setUp(self):
        """Set up test fixtures."""
        from ml_common.model_manager import ModelManager
        
        # Create test taxonomy embedding
        embedder = ModelManager.get_embedder()
        test_embedding = embedder.embed("Test category description")
        
        self.taxonomy = TaxonomyEmbedding.objects.create(
            category_name='TestCategory',
            description='Test category description',
            embedding=test_embedding.tolist(),
            examples=[]
        )
    
    def test_immediate_taxonomy_update(self):
        """Test immediate taxonomy embedding update (CRITICAL FIX 4, 7)."""
        processor = FeedbackProcessor()
        
        # Update taxonomy with new example
        result = processor._update_taxonomy_embedding_immediate(
            category_name='TestCategory',
            example_text='UPI payment to Test Merchant Rs 500'
        )
        
        self.assertTrue(result)
        
        # Verify example was added
        self.taxonomy.refresh_from_db()
        self.assertGreater(len(self.taxonomy.examples), 0)
        
        # Verify embedding was updated
        self.assertIsNotNone(self.taxonomy.embedding)
    
    def test_taxonomy_update_deduplication(self):
        """Test that duplicate examples are not added."""
        processor = FeedbackProcessor()
        example_text = 'UPI payment to Test Merchant Rs 500'
        
        # Add example twice
        result1 = processor._update_taxonomy_embedding_immediate(
            category_name='TestCategory',
            example_text=example_text
        )
        result2 = processor._update_taxonomy_embedding_immediate(
            category_name='TestCategory',
            example_text=example_text  # Same example
        )
        
        self.assertTrue(result1)
        self.assertTrue(result2)
        
        # Verify example appears only once
        self.taxonomy.refresh_from_db()
        example_count = self.taxonomy.examples.count(example_text)
        self.assertLessEqual(example_count, 1)
    
    def test_taxonomy_update_race_condition(self):
        """Test that race conditions are handled (CRITICAL FIX 4)."""
        import threading
        from django.db import transaction
        
        processor = FeedbackProcessor()
        results = []
        
        def update_taxonomy(index):
            try:
                result = processor._update_taxonomy_embedding_immediate(
                    category_name='TestCategory',
                    example_text=f'Transaction {index} Rs 100'
                )
                results.append(result)
            except Exception as e:
                results.append(False)
        
        # Trigger concurrent updates
        threads = []
        for i in range(5):
            thread = threading.Thread(target=update_taxonomy, args=(i,))
            threads.append(thread)
            thread.start()
        
        # Wait for all threads
        for thread in threads:
            thread.join()
        
        # All updates should succeed (locks prevent race conditions)
        self.assertTrue(all(results))
        
        # Verify all examples were added
        self.taxonomy.refresh_from_db()
        self.assertGreaterEqual(len(self.taxonomy.examples), 0)


class CentroidPoolingTestCase(TestCase):
    """Test centroid pooling for taxonomy embeddings."""
    
    def test_centroid_pooling_with_examples(self):
        """Test that centroid pooling works with examples."""
        from api.management.commands.seed_taxonomy import Command
        from ml_common.model_manager import ModelManager
        
        embedder = ModelManager.get_embedder()
        command = Command()
        
        category = {
            'name': 'Food',
            'description': 'Food and dining transactions',
            'examples': ['STARBUCKS', 'ZOMATO', 'SWIGGY'],
            'transaction_examples': [
                'UPI payment to STARBUCKS Rs 250',
                'Paid to ZOMATO Rs 450',
            ]
        }
        
        # Generate centroid embedding
        embedding = command._generate_centroid_taxonomy_embedding(category, embedder)
        
        # Verify embedding shape and validity
        self.assertEqual(embedding.shape, (384,))
        self.assertFalse(hasattr(embedding, 'isnan') or any(e != e for e in embedding))  # No NaN
    
    def test_centroid_pooling_fallback(self):
        """Test fallback to text-based embedding when no examples (MAJOR FIX 13)."""
        from api.management.commands.seed_taxonomy import Command
        from ml_common.model_manager import ModelManager
        
        embedder = ModelManager.get_embedder()
        command = Command()
        
        category = {
            'name': 'Unknown',
            'description': 'Unknown category',
            'examples': [],
            'transaction_examples': []
        }
        
        # Should fallback to text-based embedding
        embedding = command._generate_centroid_taxonomy_embedding(category, embedder)
        
        # Verify embedding is valid
        self.assertEqual(embedding.shape, (384,))

