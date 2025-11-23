"""
TXNomy Batch Processing Pipeline
Orchestrates batch classification workflow.
"""
from typing import Dict, List, Any
from .services import get_classifier_service


def process_batch_async(batch_id: str, transactions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Process a batch of transactions asynchronously.
    This should be called from a background worker (Celery).
    
    Args:
        batch_id: Unique batch identifier
        transactions: List of transaction dictionaries
    
    Returns:
        Dict with processing results
    """
    classifier = get_classifier_service()
    
    # Extract transaction strings
    transaction_strings = [txn.get('transaction_string', '') for txn in transactions]
    
    # Classify batch using unified classify() method
    results = classifier.classify(transaction_strings)
    
    # Format results
    formatted_results = []
    for txn, result in zip(transactions, results):
        formatted_results.append({
            'transaction': txn,
            'classification': result,
        })
    
    return {
        'batch_id': batch_id,
        'status': 'completed',
        'total': len(transactions),
        'results': formatted_results,
        'metrics': {
            'avg_confidence': sum(r['classification']['confidence'] for r in formatted_results) / len(formatted_results) if formatted_results else 0,
            'low_confidence_count': sum(1 for r in formatted_results if r['classification']['confidence'] < 0.85),
        }
    }


def calculate_batch_metrics(results: List[Dict[str, Any]], ground_truth: List[str] = None) -> Dict[str, Any]:
    """
    Calculate evaluation metrics for batch results.
    
    Args:
        results: List of classification results
        ground_truth: Optional ground truth labels for evaluation
    
    Returns:
        Dict with metrics (macro_f1, per_class_f1, confusion_matrix, etc.)
    """
    # TODO: Implement actual metrics calculation using ml_common.metrics
    # TODO: Generate confusion matrix
    # TODO: Calculate macro F1, per-class F1
    # TODO: Calculate accuracy, precision, recall
    
    return {
        'macro_f1': None,  # TODO: Calculate from ml_common.metrics
        'accuracy': None,
        'per_class_metrics': {},
        'confusion_matrix': None,
    }

