"""
TXNomy API Views
Stub implementations returning mock data (SRP: HTTP handling only).
"""
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from django.shortcuts import get_object_or_404
import uuid

from .serializers import (
    ClassifyRequestSerializer,
    ClassifyResponseSerializer,
    BatchSubmitRequestSerializer,
    BatchSubmitResponseSerializer,
    BatchStatusResponseSerializer,
    FeedbackRequestSerializer,
    FeedbackResponseSerializer,
)
from .models import Batch, Feedback
from django.utils import timezone
import logging

logger = logging.getLogger(__name__)

# Try to use standalone classifier package, fallback to legacy
try:
    from txnomy_classifier import Classifier
    _classifier_instance = None
    
    def get_classifier():
        """Get or create classifier instance."""
        global _classifier_instance
        if _classifier_instance is None:
            _classifier_instance = Classifier()
        return _classifier_instance
except ImportError:
    # Fallback to legacy service
    from core.services import get_classifier_service as get_classifier


@api_view(['POST'])
def classify_transaction(request):
    """
    Classify a single transaction.
    SRP: Handle HTTP only; delegate to service layer.
    """
    # Validate request
    serializer = ClassifyRequestSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
    
    # Get classifier (standalone package or legacy)
    classifier = get_classifier()
    
    # Classify transaction
    transaction_string = serializer.validated_data['transaction_string']
    amount = serializer.validated_data.get('amount')
    
    # Use unified classify() method (handles both single and batch)
    result = classifier.classify(transaction_string, amount=amount)
    
    # Check if feedback is needed (confidence < FEEDBACK_THRESHOLD)
    from core.config import get_classifier_config
    config = get_classifier_config()
    needs_feedback = result['confidence'] < config.FEEDBACK_THRESHOLD
    
    # Return response
    response_data = {
        'id': str(uuid.uuid4()),
        'transaction_string': transaction_string,
        'category': result['category'],
        'confidence': result['confidence'],
        'needs_feedback': needs_feedback,
        'reasons': result['reasons'],
        'sub_category': result.get('sub_category', None),
        'source': result.get('source', 'MODEL_PREDICTION'),  # NEW: Classification source
        'merchant_clean_name': result.get('merchant_clean_name', None),  # NEW: Cleaned merchant name
        'merchant_identifier': result.get('merchant_identifier', None),  # NEW: Merchant identifier (UPI ID)
    }
    
    return Response(response_data, status=status.HTTP_200_OK)


@api_view(['POST'])
def submit_batch(request):
    """
    Submit a batch of transactions for classification.
    SRP: Handle HTTP only; create batch record.
    """
    from django.conf import settings
    from datetime import timedelta
    from django.utils import timezone
    from api.tasks import process_batch_task
    
    # Validate request
    serializer = BatchSubmitRequestSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
    
    transactions = serializer.validated_data['transactions']
    
    # Validate batch size (MAJOR FIX 9)
    MAX_BATCH_SIZE = getattr(settings, 'MAX_BATCH_SIZE', 10000)
    if len(transactions) > MAX_BATCH_SIZE:
        return Response(
            {'error': f'Batch size exceeds limit of {MAX_BATCH_SIZE} transactions'},
            status=status.HTTP_400_BAD_REQUEST
        )
    
    batch_id = str(uuid.uuid4())
    
    # Create batch record
    batch = Batch.objects.create(
        batch_id=batch_id,
        status='queued',
        total_transactions=len(transactions),
        processed_transactions=0,
        expires_at=timezone.now() + timedelta(hours=24),
        timeout_seconds=getattr(settings, 'BATCH_TIMEOUT_SECONDS', 7200),  # 2 hours
    )
    
    # Queue Celery task for async processing
    process_batch_task.delay(batch_id, transactions)
    
    response_data = {
        'batch_id': batch.batch_id,
        'status': batch.status,
        'total_transactions': batch.total_transactions,
    }
    
    return Response(response_data, status=status.HTTP_202_ACCEPTED)


@api_view(['GET'])
def batch_stream(request, batch_id):
    """
    SSE streaming endpoint for batch progress updates.
    
    CRITICAL FIX 3: Uses connection pooling and proper connection management
    to prevent database connection exhaustion.
    
    Args:
        batch_id: Unique batch identifier
        
    Returns:
        Server-Sent Events stream with progress updates
    """
    import json
    import time
    from django.db import connections
    from django.http import StreamingHttpResponse
    from django.conf import settings
    
    def event_stream():
        connection = connections['default']
        last_event_id = request.GET.get('last_event_id', '0')
        
        # Get configurable interval (MAJOR FIX 19)
        interval = getattr(settings, 'BATCH_STREAM_INTERVAL', 1.0)
        min_interval = getattr(settings, 'BATCH_STREAM_MIN_INTERVAL', 0.1)
        max_interval = getattr(settings, 'BATCH_STREAM_MAX_INTERVAL', 10.0)
        interval = min(max(interval, min_interval), max_interval)
        
        try:
            while True:
                # Use select_for_update to prevent stale reads (CRITICAL FIX 3)
                try:
                    batch = Batch.objects.select_for_update(nowait=True).get(batch_id=batch_id)
                except Batch.DoesNotExist:
                    yield f"data: {json.dumps({'error': 'Batch not found'})}\n\n"
                    break
                except Exception:
                    # Another connection has a lock, just read without lock
                    try:
                        batch = Batch.objects.get(batch_id=batch_id)
                    except Batch.DoesNotExist:
                        yield f"data: {json.dumps({'error': 'Batch not found'})}\n\n"
                        break
                
                payload = {
                    'batch_id': batch_id,
                    'status': batch.status,
                    'processed': batch.processed_transactions,
                    'total': batch.total_transactions,
                    'progress': batch.processed_transactions / batch.total_transactions if batch.total_transactions > 0 else 0,
                    'error_count': batch.error_count,
                    'high_confidence_count': batch.high_confidence_count,
                }
                
                yield f"data: {json.dumps(payload)}\n\n"
                
                if batch.status in ('completed', 'failed'):
                    break
                
                time.sleep(interval)
                
        except BrokenPipeError:
            # Client disconnected (CRITICAL FIX 3)
            pass
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        finally:
            connection.close()
    
    response = StreamingHttpResponse(event_stream(), content_type='text/event-stream')
    response['Cache-Control'] = 'no-cache'
    response['X-Accel-Buffering'] = 'no'
    response['Connection'] = 'keep-alive'
    return response


@api_view(['GET'])
def batch_status(request, batch_id):
    """
    Get status of a batch processing job.
    SRP: Handle HTTP only; retrieve batch status.
    """
    batch = get_object_or_404(Batch, batch_id=batch_id)
    
    # Calculate real statistics from stored data
    avg_confidence = None
    if batch.confidence_count > 0:
        avg_confidence = batch.total_confidence_sum / batch.confidence_count
    else:
        avg_confidence = 0.0
    
    low_confidence_count = len(batch.low_confidence) if batch.low_confidence else 0
    
    # Calculate category distribution from low_confidence items
    category_distribution = {}
    if batch.low_confidence:
        for item in batch.low_confidence:
            category = item.get('category', 'Unknown')
            category_distribution[category] = category_distribution.get(category, 0) + 1
    
    response_data = {
        'batch_id': batch.batch_id,
        'status': batch.status,
        'total_transactions': batch.total_transactions,
        'processed_transactions': batch.processed_transactions,
        'saved_transactions': batch.saved_transactions,
        'summary': {
            'avg_confidence': round(avg_confidence, 3) if avg_confidence is not None else None,
            'low_confidence_count': low_confidence_count,
            'high_confidence_count': batch.high_confidence_count,
            'error_count': batch.error_count,
            'category_distribution': category_distribution,
        },
        'progress': {
            'percentage': round((batch.processed_transactions / batch.total_transactions * 100), 1) if batch.total_transactions > 0 else 0,
            'processed': batch.processed_transactions,
            'total': batch.total_transactions,
        },
        'errors': {
            'count': batch.error_count,
            'failed_transactions': len(batch.failed_transactions) if batch.failed_transactions else 0,
            'sample_errors': batch.errors[:5] if batch.errors else [],  # Show first 5 errors
        } if batch.error_count > 0 else None,
        'metrics': {
            # TODO: Add actual metrics if batch is completed (would need ground truth)
            'macro_f1': None,
        } if batch.status == 'completed' else None,
        'created_at': batch.created_at.isoformat() if batch.created_at else None,
        'updated_at': batch.updated_at.isoformat() if batch.updated_at else None,
    }
    
    return Response(response_data, status=status.HTTP_200_OK)


@api_view(['GET'])
def export_transactions_csv(request):
    """
    Export all transactions as CSV with pagination (MAJOR FIX 11).
    
    Args:
        page: Page number (default: 1)
        page_size: Records per page (default: 1000, max: 10000)
    
    Returns:
        CSV file with transaction data
    """
    import csv
    from django.http import HttpResponse
    from api.models import TransactionCategory
    
    page = int(request.GET.get('page', 1))
    page_size = min(int(request.GET.get('page_size', 1000)), 10000)  # Max 10K per page
    
    # Use iterator for memory efficiency
    transactions = TransactionCategory.objects.all().order_by('-created_at').iterator(chunk_size=page_size)
    
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = f'attachment; filename="transactions_page_{page}.csv"'
    
    writer = csv.writer(response)
    writer.writerow(['Merchant Identifier', 'Category', 'Confidence', 'UPI ID', 'Created At'])
    
    # Stream write
    count = 0
    skip = (page - 1) * page_size
    for txn in transactions:
        if count < skip:
            count += 1
            continue
        if count >= skip + page_size:
            break
        writer.writerow([
            txn.merchant_identifier,
            txn.category,
            txn.confidence,
            txn.upi_id or '',
            txn.created_at.isoformat() if txn.created_at else ''
        ])
        count += 1
    
    return response


@api_view(['GET'])
def export_transactions_json(request):
    """
    Export all transactions as JSON with pagination (MAJOR FIX 11).
    
    Args:
        page: Page number (default: 1)
        page_size: Records per page (default: 1000, max: 10000)
    
    Returns:
        JSON array of transaction data
    """
    from api.models import TransactionCategory
    from django.core.paginator import Paginator
    
    page = int(request.GET.get('page', 1))
    page_size = min(int(request.GET.get('page_size', 1000)), 10000)  # Max 10K per page
    
    queryset = TransactionCategory.objects.all().order_by('-created_at')
    paginator = Paginator(queryset, page_size)
    
    page_obj = paginator.get_page(page)
    
    data = [
        {
            'merchant_identifier': txn.merchant_identifier,
            'category': txn.category,
            'confidence': txn.confidence,
            'upi_id': txn.upi_id,
            'created_at': txn.created_at.isoformat() if txn.created_at else None
        }
        for txn in page_obj
    ]
    
    response_data = {
        'page': page,
        'page_size': page_size,
        'total_pages': paginator.num_pages,
        'total_count': paginator.count,
        'data': data
    }
    
    return Response(response_data, status=status.HTTP_200_OK)


@api_view(['GET'])
def export_batch_results(request, batch_id):
    """
    Export specific batch results (MAJOR FIX 11).
    
    Args:
        batch_id: Batch identifier
        format: Export format - 'csv' or 'json' (default: 'json') (MAJOR FIX 20)
    
    Returns:
        CSV or JSON file with batch results
    """
    import csv
    import json
    import logging
    from django.http import HttpResponse, JsonResponse
    
    logger = logging.getLogger(__name__)
    
    # Log the batch_id for debugging - THIS SHOULD APPEAR IF VIEW IS CALLED
    format_param = request.GET.get('format', 'json')
    logger.info(f"[EXPORT] View called for batch_id: {batch_id}, format: {format_param}, method: {request.method}, path: {request.path}")
    
    # CRITICAL: If this log doesn't appear, the view isn't being called (URL routing issue)
    # If this log appears but we still get 404, it's an exception in the view
    
    # Try to get the batch
    try:
        batch = Batch.objects.get(batch_id=batch_id)
        logger.info(f"Batch found: {batch.batch_id}, status: {batch.status}")
    except Batch.DoesNotExist:
        logger.error(f"Batch not found: {batch_id}")
        # Check if any batches exist (for debugging)
        all_batches = list(Batch.objects.all().values_list('batch_id', flat=True)[:5])
        logger.error(f"Available batch_ids (first 5): {all_batches}")
        return Response(
            {
                'error': f'Batch {batch_id} not found',
                'message': 'Please ensure the batch has been processed and exists in the database.',
            },
            status=status.HTTP_404_NOT_FOUND
        )
    except Exception as e:
        logger.error(f"Error fetching batch {batch_id}: {str(e)}", exc_info=True)
        return Response(
            {
                'error': 'Database error',
                'message': f'Failed to fetch batch: {str(e)}',
            },
            status=status.HTTP_500_INTERNAL_SERVER_ERROR
        )
    
    format_type = request.GET.get('format', 'json').lower()
    
    # Validate format (MAJOR FIX 20)
    if format_type not in ['csv', 'json']:
        return Response(
            {'error': f'Invalid format. Must be "csv" or "json", got "{format_type}"'},
            status=status.HTTP_400_BAD_REQUEST
        )
    
    if format_type == 'csv':
        # Create CSV content in memory
        import io
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write comprehensive header with all fields
        writer.writerow([
            'Transaction ID',
            'Transaction String',
            'Category',
            'Sub Category',
            'Confidence',
            'Source',
            'Decision',
            'Reasons',
            'Merchant Name',
            'Merchant Identifier',
            'Error'
        ])
        
        # Get ALL results (from all_results if available, otherwise reconstruct from low_confidence + errors)
        all_results = batch.all_results if batch.all_results else []
        
        # If all_results is empty, reconstruct from low_confidence and errors
        if not all_results:
            # Reconstruct from low_confidence
            for item in batch.low_confidence:
                all_results.append({
                    'index': item.get('index'),
                    'transaction_string': item.get('transaction_string', ''),
                    'category': item.get('category', 'Unknown'),
                    'confidence': item.get('confidence', 0.0),
                    'source': 'MODEL_PREDICTION',
                    'decision': 'ASK',
                    'reasons': [],
                    'id': f"{batch_id}_{item.get('index', 'unknown')}",
                })
            # Add errors
            for err in batch.errors:
                all_results.append({
                    'index': err.get('index'),
                    'transaction_string': err.get('text', err.get('transaction_string', '')),
                    'category': 'ERROR',
                    'confidence': 0.0,
                    'source': 'ERROR',
                    'decision': 'ERROR',
                    'reasons': [],
                    'error': err.get('error', 'Unknown error'),
                    'id': f"{batch_id}_{err.get('index', 'unknown')}",
                })
        
        # Sort by index to maintain order
        all_results = sorted(all_results, key=lambda x: x.get('index', 999999))
        
        # Write all results
        for result in all_results:
            transaction_id = result.get('id') or result.get('transaction_id') or f"{batch_id}_{result.get('index', 'unknown')}"
            reasons_str = '; '.join(result.get('reasons', [])) if isinstance(result.get('reasons'), list) else str(result.get('reasons', ''))
            
            writer.writerow([
                transaction_id,
                result.get('transaction_string', ''),
                result.get('category', 'Unknown'),
                result.get('sub_category', ''),
                f"{result.get('confidence', 0.0):.4f}",
                result.get('source', 'MODEL_PREDICTION'),
                result.get('decision', 'ASK'),
                reasons_str,
                result.get('merchant_clean_name', ''),
                result.get('merchant_identifier', ''),
                result.get('error', '')
            ])
        
        logger.info(f"CSV export completed: {len(all_results)} rows written for batch {batch_id}")
        
        # Get CSV content
        csv_content = output.getvalue()
        output.close()
        
        # Return HttpResponse with proper headers
        response = HttpResponse(csv_content, content_type='text/csv; charset=utf-8')
        response['Content-Disposition'] = f'attachment; filename="batch_{batch_id}_results.csv"'
        response['Content-Length'] = str(len(csv_content.encode('utf-8')))
        
        logger.info(f"CSV response created: {len(csv_content)} chars, Content-Length: {response['Content-Length']}")
        
        return response
    else:  # JSON
        # Get ALL results (from all_results if available, otherwise reconstruct)
        all_results = batch.all_results if batch.all_results else []
        
        # If all_results is empty, reconstruct from low_confidence and errors
        if not all_results:
            # Reconstruct from low_confidence
            for item in batch.low_confidence:
                all_results.append({
                    'index': item.get('index'),
                    'transaction_string': item.get('transaction_string', ''),
                    'category': item.get('category', 'Unknown'),
                    'confidence': item.get('confidence', 0.0),
                    'source': item.get('source', 'MODEL_PREDICTION'),
                    'decision': item.get('decision', 'ASK'),
                    'reasons': item.get('reasons', []),
                    'id': f"{batch_id}_{item.get('index', 'unknown')}",
                    'transaction_id': f"{batch_id}_{item.get('index', 'unknown')}",
                })
            # Add errors
            for err in batch.errors:
                all_results.append({
                    'index': err.get('index'),
                    'transaction_string': err.get('text', err.get('transaction_string', '')),
                    'category': 'ERROR',
                    'confidence': 0.0,
                    'source': 'ERROR',
                    'decision': 'ERROR',
                    'reasons': [],
                    'error': err.get('error', 'Unknown error'),
                    'id': f"{batch_id}_{err.get('index', 'unknown')}",
                    'transaction_id': f"{batch_id}_{err.get('index', 'unknown')}",
                })
        
        # Sort by index to maintain order
        all_results = sorted(all_results, key=lambda x: x.get('index', 999999))
        
        # Ensure all results have IDs
        for result in all_results:
            if 'id' not in result:
                result['id'] = f"{batch_id}_{result.get('index', 'unknown')}"
            if 'transaction_id' not in result:
                result['transaction_id'] = result['id']
        
        response_data = {
            'batch_id': batch.batch_id,
            'status': batch.status,
            'total_transactions': batch.total_transactions,
            'processed_transactions': batch.processed_transactions,
            'error_count': batch.error_count,
            'high_confidence_count': batch.high_confidence_count,
            'low_confidence_count': len(batch.low_confidence) if batch.low_confidence else 0,
            'results': all_results,  # ALL results with full details
            'summary': {
                'total': batch.total_transactions,
                'processed': batch.processed_transactions,
                'high_confidence': batch.high_confidence_count,
                'low_confidence': len(batch.low_confidence) if batch.low_confidence else 0,
                'errors': batch.error_count,
            }
        }
        
        return Response(response_data, status=status.HTTP_200_OK)


@api_view(['POST'])
def submit_feedback(request):
    """
    Submit user feedback on a classification result.
    SRP: Handle HTTP only; store feedback and process through FeedbackProcessor.
    """
    # Validate request
    serializer = FeedbackRequestSerializer(data=request.data)
    if not serializer.is_valid():
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)
    
    # Get user ID
    user_id = request.data.get('user_id')
    if not user_id:
        user_id = request.user.id if hasattr(request, 'user') and request.user.is_authenticated else 'anonymous'
    
    # Extract merchant name and UPI ID from transaction string
    from core.utils import extract_merchant_from_description
    import re
    
    transaction_string = serializer.validated_data.get('transaction_string', '')
    merchant_name = extract_merchant_from_description(transaction_string)
    
    # Extract UPI ID
    upi_id_pattern = re.compile(r'\b\d{6,10}@[a-z]+\b', re.IGNORECASE)
    upi_match = upi_id_pattern.search(transaction_string)
    upi_id = upi_match.group(0) if upi_match else None
    
    # Get user confidence (default 1.0)
    user_confidence = request.data.get('user_confidence', 1.0)
    
    # Create feedback record with all fields
    feedback_data = serializer.validated_data.copy()
    feedback_data.update({
        'user_id': str(user_id),
        'merchant_name': merchant_name,
        'upi_id': upi_id,
        'transaction_string': transaction_string,
        'user_confidence': float(user_confidence),
        'processed': False
    })
    
    feedback = Feedback.objects.create(**feedback_data)
    
    # Process through FeedbackProcessor
    from core.feedback import FeedbackProcessor
    from core.vector_manager import VectorUpdateScheduler
    from core.config import get_classifier_config
    
    processor = FeedbackProcessor()
    scheduler = VectorUpdateScheduler()
    config = get_classifier_config()
    
    # Process immediately if high-confidence, otherwise mark for batch
    if user_confidence >= config.IMMEDIATE_FEEDBACK_CONFIDENCE:
        result = processor.process_feedback(feedback.id)
        
        # Check if vector update needed
        if result.get('success'):
            merchant_identifier = result.get('merchant_identifier')
            if merchant_identifier and scheduler.check_update_threshold(merchant_identifier):
                scheduler.update_merchant_embedding(merchant_identifier)
                scheduler.update_description_exemplars(merchant_identifier)
    else:
        # Mark for batch processing
        result = {'success': True, 'status': 'pending_batch'}
    
    # Get updated user reputation
    user_reputation, user_tier = processor.get_user_reputation(str(user_id))
    
    # CRITICAL FIX: Update batch results if transaction_id contains batch_id
    # Format: {batch_id}_{index} (e.g., "0d6b8861-aa09-4ff2-88e8-0ab41b7fea77_1")
    transaction_id = serializer.validated_data.get('transaction_id')
    if transaction_id and '_' in transaction_id:
        try:
            # Extract batch_id from transaction_id
            # Format: batch_id_index (UUID_index)
            parts = transaction_id.rsplit('_', 1)  # Split from right, max 1 split
            if len(parts) == 2:
                batch_id_str = parts[0]  # Everything before the last underscore
                
                # Try to find and update the batch
                try:
                    batch = Batch.objects.get(batch_id=batch_id_str)
                    corrected_category = serializer.validated_data.get('corrected_category') or serializer.validated_data.get('predicted_category')
                    
                    if not corrected_category:
                        # If no corrected category, use predicted (for "accept" case)
                        corrected_category = serializer.validated_data.get('predicted_category')
                    
                    # Update the transaction in batch.low_confidence if it exists
                    updated_low_conf = False
                    if batch.low_confidence:
                        for item in batch.low_confidence:
                            # Match by transaction_id or transaction_string
                            item_id = f"{batch.batch_id}_{item.get('index', 'unknown')}"
                            if item_id == transaction_id or item.get('transaction_string') == transaction_string:
                                # Update category and confidence
                                item['category'] = corrected_category
                                item['confidence'] = 0.95  # High confidence after correction
                                item['source'] = 'HITL'  # Human-in-the-Loop correction (single user)
                                item['corrected'] = True
                                item['corrected_at'] = timezone.now().isoformat()
                                updated_low_conf = True
                                logger.info(f"Updating batch {batch.batch_id} transaction {transaction_id} in low_confidence: {item.get('category')} -> {corrected_category}")
                                break
                    
                    # CRITICAL: Also update all_results if it exists
                    updated_all_results = False
                    if batch.all_results:
                        for result in batch.all_results:
                            # Match by transaction_id or transaction_string
                            result_id = result.get('id') or result.get('transaction_id') or f"{batch.batch_id}_{result.get('index', 'unknown')}"
                            if result_id == transaction_id or result.get('transaction_string') == transaction_string:
                                # Update category and confidence
                                result['category'] = corrected_category
                                result['confidence'] = 0.95  # High confidence after correction
                                result['source'] = 'HITL'  # Human-in-the-Loop correction (single user)
                                result['corrected'] = True
                                result['corrected_at'] = timezone.now().isoformat()
                                updated_all_results = True
                                logger.info(f"Updating batch {batch.batch_id} transaction {transaction_id} in all_results: {result.get('category')} -> {corrected_category}")
                                break
                    
                    # Save batch if any updates were made
                    update_fields = []
                    if updated_low_conf:
                        update_fields.append('low_confidence')
                    if updated_all_results:
                        update_fields.append('all_results')
                    
                    if update_fields:
                        batch.save(update_fields=update_fields)
                        logger.info(f"Updated batch {batch.batch_id} transaction {transaction_id} to category {corrected_category} (fields: {update_fields})")
                    else:
                        logger.warning(f"Transaction {transaction_id} not found in batch {batch.batch_id} (checked low_confidence and all_results)")
                except Batch.DoesNotExist:
                    # Batch not found, that's okay - might be from a different source
                    logger.debug(f"Batch {batch_id_str} not found for transaction {transaction_id}")
        except Exception as e:
            # Don't fail feedback submission if batch update fails
            logger.warning(f"Failed to update batch results for transaction {transaction_id}: {str(e)}", exc_info=True)
    
    response_data = {
        'accepted': True,
        'message': 'Feedback recorded successfully',
        'status': result.get('status', 'pending'),
        'merchant_identifier': result.get('merchant_identifier'),
        'category': result.get('category'),
        'user_reputation': user_reputation,
        'user_tier': user_tier,
    }
    
    return Response(response_data, status=status.HTTP_201_CREATED)


@api_view(['GET'])
def batch_list(request):
    """
    Get list of batches with pagination and filtering.
    
    Query parameters:
    - page: Page number (default: 1)
    - page_size: Records per page (default: 20, max: 100)
    - status: Filter by status (queued/processing/completed/failed)
    
    Returns:
    List of batches with metadata
    """
    from django.core.paginator import Paginator
    
    page = int(request.GET.get('page', 1))
    page_size = min(int(request.GET.get('page_size', 20)), 100)
    status_filter = request.GET.get('status')
    
    queryset = Batch.objects.all().order_by('-created_at')
    
    if status_filter:
        queryset = queryset.filter(status=status_filter)
    
    paginator = Paginator(queryset, page_size)
    page_obj = paginator.get_page(page)
    
    batches = [
        {
            'batch_id': batch.batch_id,
            'status': batch.status,
            'total_transactions': batch.total_transactions,
            'processed_transactions': batch.processed_transactions,
            'created_at': batch.created_at.isoformat() if batch.created_at else None,
            'updated_at': batch.updated_at.isoformat() if batch.updated_at else None,
        }
        for batch in page_obj
    ]
    
    response_data = {
        'count': paginator.count,
        'page': page,
        'page_size': page_size,
        'total_pages': paginator.num_pages,
        'results': batches,
    }
    
    return Response(response_data, status=status.HTTP_200_OK)


@api_view(['GET'])
def taxonomy_categories(request):
    """
    Get list of taxonomy categories from taxonomy.json.
    
    Returns:
    List of category names with descriptions
    """
    import json
    import os
    from django.conf import settings
    
    # Try to load from ml-common
    taxonomy_paths = [
        os.path.join(settings.BASE_DIR, '..', 'libs', 'ml-common', 'ml_common', 'taxonomy.json'),
        os.path.join(settings.BASE_DIR, 'libs', 'ml-common', 'ml_common', 'taxonomy.json'),
    ]
    
    taxonomy_data = None
    for path in taxonomy_paths:
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    taxonomy_data = json.load(f)
                break
            except Exception:
                continue
    
    if not taxonomy_data:
        return Response(
            {'error': 'Taxonomy file not found'},
            status=status.HTTP_404_NOT_FOUND
        )
    
    # Extract categories from taxonomy structure
    categories = []
    
    # Handle different taxonomy structures
    if isinstance(taxonomy_data, dict):
        if 'categories' in taxonomy_data:
            taxonomy_data = taxonomy_data['categories']  # This is now a list!
        
        # After extracting categories, check if it's a list or dict
        if isinstance(taxonomy_data, list):
            # Handle list format (current taxonomy.json structure)
            categories = [
                {
                    'name': item.get('name', '') if isinstance(item, dict) else str(item),
                    'description': item.get('description', '') if isinstance(item, dict) else '',
                    'subcategories': item.get('subcategories', []) if isinstance(item, dict) else [],
                }
                for item in taxonomy_data
            ]
        elif isinstance(taxonomy_data, dict):
            # Handle dict format (legacy format)
            for category_name, category_data in taxonomy_data.items():
                if isinstance(category_data, dict):
                    categories.append({
                        'name': category_name,
                        'description': category_data.get('description', ''),
                        'subcategories': category_data.get('subcategories', []),
                    })
                elif isinstance(category_data, str):
                    categories.append({
                        'name': category_name,
                        'description': category_data,
                        'subcategories': [],
                    })
                else:
                    categories.append({
                        'name': category_name,
                        'description': '',
                        'subcategories': [],
                    })
    elif isinstance(taxonomy_data, list):
        # Direct list format
        categories = [
            {
                'name': item if isinstance(item, str) else item.get('name', ''),
                'description': item.get('description', '') if isinstance(item, dict) else '',
                'subcategories': item.get('subcategories', []) if isinstance(item, dict) else [],
            }
            for item in taxonomy_data
        ]
    
    return Response(categories, status=status.HTTP_200_OK)


@api_view(['GET', 'HEAD'])
def health_check(request):
    """Simple health check endpoint."""
    return Response({'status': 'healthy'}, status=status.HTTP_200_OK)

