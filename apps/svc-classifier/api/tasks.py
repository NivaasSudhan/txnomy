"""
Celery tasks for TXNomy batch processing.

CRITICAL: Sequential processing maintains within-batch learning.
"""
import logging
from datetime import timedelta
from typing import List, Dict, Any
from django.utils import timezone
from django.conf import settings
from celery import shared_task
from api.models import Batch
from core.services import get_classifier_service
from core.utils import normalize_merchant_name, extract_merchant_from_description

logger = logging.getLogger(__name__)


class BatchContext:
    """
    In-memory merchant cache for batch processing.
    
    CRITICAL FIX 1: Maintains merchant learning within a batch so that
    transaction N can benefit from classification of transaction N-1.
    """
    def __init__(self):
        self.merchant_cache = {}  # normalized_name -> category, confidence
    
    def get_merchant(self, normalized_name: str) -> Dict[str, Any] | None:
        """Get cached merchant classification if available."""
        return self.merchant_cache.get(normalized_name)
    
    def learn_merchant(self, normalized_name: str, category: str, confidence: float):
        """Learn merchant classification for within-batch reuse."""
        self.merchant_cache[normalized_name] = {
            'category': category,
            'confidence': confidence
        }


@shared_task(bind=True, max_retries=3)
def process_batch_task(self, batch_id: str, transactions: List[Dict[str, Any]]):
    """
    Process a batch of transactions sequentially.
    
    CRITICAL: Processes transactions one-by-one to maintain within-batch learning.
    Transaction N benefits from classification of transaction N-1.
    
    Args:
        batch_id: Unique batch identifier
        transactions: List of transaction dictionaries with 'transaction_string' key
    """
    batch = Batch.objects.get(batch_id=batch_id)
    batch.status = 'processing'
    batch.save()
    
    # Create batch context for within-batch learning (CRITICAL FIX 1)
    batch_context = BatchContext()
    
    # Get classifier service
    classifier = get_classifier_service()
    
    failed_txns = []
    results = []
    start_time = timezone.now()
    
    try:
        for idx, txn_data in enumerate(transactions):
            # Check timeout (MAJOR FIX 16)
            elapsed = (timezone.now() - start_time).total_seconds()
            if elapsed > batch.timeout_seconds:
                raise TimeoutError(f"Batch exceeded timeout of {batch.timeout_seconds}s")
            
            try:
                transaction_string = txn_data.get('transaction_string', '')
                if not transaction_string:
                    # Skip empty transactions
                    results.append({
                        'category': 'Unknown',
                        'confidence': 0.0,
                        'error': 'Empty transaction string',
                        'source': 'ERROR'
                    })
                    continue
                
                # Extract merchant for within-batch learning check
                merchant_name = extract_merchant_from_description(transaction_string)
                normalized_name = normalize_merchant_name(merchant_name) if merchant_name else None
                
                # Check batch context first (CRITICAL FIX 1)
                cached = None
                if normalized_name:
                    cached = batch_context.get_merchant(normalized_name)
                
                if cached:
                    # Use batch-learned category
                    result = {
                        'category': cached['category'],
                        'confidence': cached['confidence'],
                        'source': 'BATCH_LEARNING',
                        'method': 'RULE',
                        'is_ambiguous': False,
                        'reasons': [f'Learned from previous transaction in batch: {normalized_name}']
                    }
                else:
                    # Classify normally
                    # Remove transaction_string from kwargs to avoid duplicate argument
                    kwargs = {k: v for k, v in txn_data.items() if k != 'transaction_string'}
                    result = classifier.classify(transaction_string, **kwargs)
                    
                    # Learn for next transaction (CRITICAL FIX 1)
                    if result.get('confidence', 0) >= 0.85 and normalized_name:
                        batch_context.learn_merchant(
                            normalized_name,
                            result.get('category', 'Unknown'),
                            result.get('confidence', 0.0)
                        )
                
                # Store full result with transaction details for export
                full_result = {
                    'index': idx,
                    'transaction_string': transaction_string,
                    'category': result.get('category', 'Unknown'),
                    'confidence': result.get('confidence', 0.0),
                    'sub_category': result.get('sub_category'),
                    'source': result.get('source', 'MODEL_PREDICTION'),
                    'decision': result.get('decision', 'ASK'),
                    'reasons': result.get('reasons', []),
                    'merchant_clean_name': result.get('merchant_clean_name'),
                    'merchant_identifier': result.get('merchant_identifier'),
                    'id': f"{batch_id}_{idx}",
                    'transaction_id': f"{batch_id}_{idx}",
                }
                results.append(full_result)
                
                # Track confidence statistics
                confidence = result.get('confidence', 0.0)
                batch.total_confidence_sum += confidence
                batch.confidence_count += 1
                
                # Track low confidence
                if confidence < 0.65:
                    batch.low_confidence.append({
                        'index': idx,
                        'confidence': confidence,
                        'category': result.get('category', 'Unknown'),
                        'transaction_string': transaction_string[:100] if transaction_string else ''
                    })
                    batch.clean_low_confidence()
                else:
                    batch.high_confidence_count += 1
                
                # Update progress every 100 transactions
                if (idx + 1) % 100 == 0:
                    batch.processed_transactions = idx + 1
                    batch.save(update_fields=[
                        'processed_transactions', 
                        'low_confidence', 
                        'high_confidence_count',
                        'total_confidence_sum',
                        'confidence_count'
                    ])
                    logger.info(f"Batch {batch_id}: Processed {idx + 1}/{batch.total_transactions}")
            
            except Exception as e:
                # Error handling (CRITICAL FIX 6)
                failed_txns.append({
                    'index': idx,
                    'text': transaction_string[:100] if transaction_string else '',
                    'error': str(e),
                    'timestamp': timezone.now().isoformat()
                })
                logger.error(f"Batch {batch_id}, transaction {idx}: {e}", exc_info=True)
                
                # Add error result (don't count in confidence stats)
                results.append({
                    'category': 'Unknown',
                    'confidence': 0.0,
                    'error': str(e),
                    'source': 'ERROR'
                })
                # Note: Don't update confidence stats for errors
                
                # Retry logic for transient failures
                if isinstance(e, (ConnectionError, TimeoutError)) and self.request.retries < self.max_retries:
                    # Will retry entire batch task
                    pass
        
        # Store error tracking
        batch.error_count = len(failed_txns)
        batch.errors = failed_txns[:100]  # Limit to 100
        batch.failed_transactions = [e['index'] for e in failed_txns]
        batch.saved_transactions = len(results)
        batch.processed_transactions = len(transactions)
        # CRITICAL: Store ALL results for export
        batch.all_results = results
        batch.status = 'completed'
        batch.save()
        
        logger.info(f"Batch {batch_id} completed: {len(results)} results, {len(failed_txns)} errors")
        
    except Exception as e:
        batch.status = 'failed'
        error_info = {
            'error': str(e),
            'timestamp': timezone.now().isoformat(),
            'traceback': str(self.request.traceback) if hasattr(self.request, 'traceback') else None
        }
        if not batch.errors:
            batch.errors = []
        batch.errors.append(error_info)
        batch.save()
        logger.error(f"Batch {batch_id} failed: {e}", exc_info=True)
        raise

