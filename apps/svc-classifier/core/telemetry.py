"""
Telemetry for NER Layer - Metrics collection and logging.

Provides:
- Spans per label counter
- Merchant present rate gauge
- Keyword hit rate gauge
- NER latency timer
- Sampled logs with hashed spans
"""

import time
import hashlib
import logging
from typing import Dict, List, Optional, Any
from collections import defaultdict, deque
from datetime import datetime
import json

logger = logging.getLogger(__name__)


class NERTelemetry:
    """
    Telemetry for NER layer.
    
    Metrics:
    - spans_per_label: Counter per label type
    - merchant_present_rate: Gauge (merchant found / total)
    - keyword_hit_rate: Gauge (keyword found / total)
    - ner_ms_total: Timer (latency histogram)
    """
    
    def __init__(self, sample_rate: float = 0.1):
        """
        Initialize NER telemetry.
        
        Args:
            sample_rate: Fraction of requests to log (0.0-1.0)
        """
        self.sample_rate = sample_rate
        self.spans_per_label = defaultdict(int)
        self.merchant_present_count = 0
        self.keyword_hit_count = 0
        self.total_count = 0
        self.latencies = deque(maxlen=1000)  # Keep last 1000 latencies
        self.request_counter = 0
        
    def record_extraction(
        self,
        spans: List[Any],
        merchant_candidate: Optional[Any],
        keyword_spans: List[str],
        latency_ms: float,
        raw_text: Optional[str] = None
    ):
        """
        Record NER extraction metrics.
        
        Args:
            spans: List of extracted spans
            merchant_candidate: Merchant candidate (if found)
            keyword_spans: List of keyword spans
            latency_ms: Extraction latency in milliseconds
            raw_text: Original text (for sampled logging)
        """
        self.total_count += 1
        self.request_counter += 1
        
        # Record spans per label
        for span in spans:
            label = span.type.value if hasattr(span, 'type') else span.get('type', 'UNKNOWN')
            self.spans_per_label[label] += 1
        
        # Record merchant present
        if merchant_candidate:
            self.merchant_present_count += 1
        
        # Record keyword hits
        if keyword_spans:
            self.keyword_hit_count += 1
        
        # Record latency
        self.latencies.append(latency_ms)
        
        # Sampled logging
        if self.request_counter % int(1.0 / self.sample_rate) == 0:
            self._log_sampled(spans, merchant_candidate, keyword_spans, raw_text)
    
    def _log_sampled(
        self,
        spans: List[Any],
        merchant_candidate: Optional[Any],
        keyword_spans: List[str],
        raw_text: Optional[str]
    ):
        """
        Log sampled extraction results (with hashed spans, never raw UPI).
        
        Args:
            spans: List of spans
            merchant_candidate: Merchant candidate
            keyword_spans: Keyword spans
            raw_text: Original text (will be hashed)
        """
        # Hash raw text for privacy
        text_hash = None
        if raw_text:
            text_hash = hashlib.sha256(raw_text.encode()).hexdigest()[:16]
        
        # Get top 3 span texts (hashed)
        top_spans = []
        for span in spans[:3]:
            span_text = span.text if hasattr(span, 'text') else span.get('text', '')
            span_hash = hashlib.sha256(span_text.encode()).hexdigest()[:16]
            span_type = span.type.value if hasattr(span, 'type') else span.get('type', 'UNKNOWN')
            top_spans.append({
                'type': span_type,
                'text_hash': span_hash,
                'conf': span.conf if hasattr(span, 'conf') else span.get('conf')
            })
        
        # Log sampled result
        log_data = {
            'timestamp': datetime.now().isoformat(),
            'text_hash': text_hash,
            'merchant_found': merchant_candidate is not None,
            'merchant_name_hash': hashlib.sha256(
                merchant_candidate.name.encode()
            ).hexdigest()[:16] if merchant_candidate else None,
            'keyword_count': len(keyword_spans),
            'top_spans': top_spans,
            'total_spans': len(spans)
        }
        
        logger.info(f"NER extraction sampled: {json.dumps(log_data)}")
    
    def get_metrics(self) -> Dict[str, Any]:
        """
        Get current metrics.
        
        Returns:
            Dict with metrics
        """
        merchant_present_rate = (
            self.merchant_present_count / self.total_count
            if self.total_count > 0 else 0.0
        )
        
        keyword_hit_rate = (
            self.keyword_hit_count / self.total_count
            if self.total_count > 0 else 0.0
        )
        
        # Compute latency statistics
        latency_p50 = 0.0
        latency_p95 = 0.0
        latency_p99 = 0.0
        latency_mean = 0.0
        
        if self.latencies:
            sorted_latencies = sorted(self.latencies)
            n = len(sorted_latencies)
            
            latency_p50 = sorted_latencies[n // 2]
            latency_p95 = sorted_latencies[int(n * 0.95)]
            latency_p99 = sorted_latencies[int(n * 0.99)]
            latency_mean = sum(sorted_latencies) / n
        
        return {
            'spans_per_label': dict(self.spans_per_label),
            'merchant_present_rate': merchant_present_rate,
            'keyword_hit_rate': keyword_hit_rate,
            'ner_ms_total': {
                'mean': latency_mean,
                'p50': latency_p50,
                'p95': latency_p95,
                'p99': latency_p99,
                'count': len(self.latencies)
            },
            'total_extractions': self.total_count
        }
    
    def reset(self):
        """Reset all metrics."""
        self.spans_per_label.clear()
        self.merchant_present_count = 0
        self.keyword_hit_count = 0
        self.total_count = 0
        self.latencies.clear()
        self.request_counter = 0


# Global telemetry instance
_telemetry = None


def get_telemetry() -> NERTelemetry:
    """Get global telemetry instance."""
    global _telemetry
    if _telemetry is None:
        _telemetry = NERTelemetry()
    return _telemetry


def reset_telemetry():
    """Reset global telemetry."""
    global _telemetry
    if _telemetry:
        _telemetry.reset()


