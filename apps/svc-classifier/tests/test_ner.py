"""
Tests for NER Layer 1.

Tests:
- Normalizer pre-processing
- NER extraction
- Post-processor rules
- Category hints mapper
- Integration tests
"""

import unittest
from unittest.mock import Mock, patch
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.normalizer import TransactionNormalizer
from core.ner import MBertNerExtractor, NERPostProcessor, SpanType, Span, MerchantCandidate
from core.category_hints import CategoryHintsMapper, CategoryHint
from core.ner_adapter import NERAdapter
from core.enricher import EnrichmentResult


class TestTransactionNormalizer(unittest.TestCase):
    """Tests for TransactionNormalizer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.normalizer = TransactionNormalizer()
    
    def test_normalize_unicode(self):
        """Test Unicode NFKC normalization."""
        text = "upi to indiranagar tea stall"
        normalized = self.normalizer.normalize(text)
        self.assertIsInstance(normalized, str)
        self.assertIn("indiranagar", normalized.lower())
    
    def test_mask_long_numerics(self):
        """Test masking long numerics."""
        text = "upi to merchant 123456789012 rrn 123456789012"
        normalized = self.normalizer.normalize(text)
        self.assertIn("<NUM>", normalized)
    
    def test_mask_account_numbers(self):
        """Test masking account numbers."""
        text = "upi to merchant XX1234"
        normalized = self.normalizer.normalize(text)
        self.assertIn("XX", normalized)
    
    def test_strip_boilerplate(self):
        """Test boilerplate stripping."""
        text = "UPI Dr to merchant Rs 20 Ref:12345"
        cleaned = self.normalizer.strip_boilerplate(text.lower())
        self.assertNotIn("upi", cleaned.lower())
        self.assertNotIn("ref", cleaned.lower())
    
    def test_normalize_separators(self):
        """Test merchant separator normalization."""
        text = "paid to merchant"
        normalized = self.normalizer.normalize(text)
        self.assertIn("to", normalized.lower())


class TestNERPostProcessor(unittest.TestCase):
    """Tests for NERPostProcessor."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.processor = NERPostProcessor()
    
    def test_drop_ref_code_spans(self):
        """Test dropping REF_CODE spans."""
        spans = [
            Span(type=SpanType.MERCHANT, text="indiranagar tea stall", start=7, end=30, conf=0.86),
            Span(type=SpanType.REF_CODE, text="rrn 123456789012", start=50, end=65, conf=0.95),
            Span(type=SpanType.CHANNEL, text="upi", start=0, end=3, conf=0.99)
        ]
        processed, ignored = self.processor.process(spans, [], "test text")
        self.assertIn("REF_CODE", ignored)
        self.assertFalse(any(s.type == SpanType.REF_CODE for s in processed))
    
    def test_merge_merchant_geo(self):
        """Test merging MERCHANT + GEO adjacently."""
        text = "upi to indiranagar tea stall rs 20"
        spans = [
            Span(type=SpanType.MERCHANT, text="tea stall", start=20, end=29, conf=0.75),
            Span(type=SpanType.GEO, text="indiranagar", start=7, end=19, conf=0.85)
        ]
        processed, _ = self.processor.process(spans, [], text)
        merchant_spans = [s for s in processed if s.type == SpanType.MERCHANT]
        self.assertTrue(len(merchant_spans) > 0)
    
    def test_filter_channels(self):
        """Test channel whitelist filtering."""
        spans = [
            Span(type=SpanType.CHANNEL, text="upi", start=0, end=3, conf=0.99),
            Span(type=SpanType.CHANNEL, text="invalid_channel", start=10, end=25, conf=0.50)
        ]
        processed, _ = self.processor.process(spans, [], "test text")
        channel_spans = [s for s in processed if s.type == SpanType.CHANNEL]
        self.assertEqual(len(channel_spans), 1)
        self.assertEqual(channel_spans[0].text, "upi")
    
    def test_resolve_merchant_candidate(self):
        """Test merchant candidate resolution."""
        spans = [
            Span(type=SpanType.MERCHANT, text="indiranagar tea stall", start=7, end=30, conf=0.86),
            Span(type=SpanType.CHANNEL, text="upi", start=0, end=3, conf=0.99)
        ]
        tokens = ["upi", "to", "indiranagar", "tea", "stall"]
        candidate = self.processor.resolve_merchant_candidate(spans, tokens)
        self.assertIsNotNone(candidate)
        self.assertIsInstance(candidate, MerchantCandidate)
        self.assertGreaterEqual(candidate.confidence, 0.5)


class TestCategoryHintsMapper(unittest.TestCase):
    """Tests for CategoryHintsMapper."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Use default config path
        base_dir = Path(__file__).parent.parent
        keyword_lexicon_path = base_dir / 'config' / 'keyword_lexicon.json'
        self.mapper = CategoryHintsMapper(keyword_lexicon_path=str(keyword_lexicon_path))
    
    def test_map_keywords_to_category(self):
        """Test keyword to category mapping."""
        keyword_spans = ["rent", "kiraya"]
        hint = self.mapper.map_keywords_to_category(keyword_spans)
        self.assertIsNotNone(hint)
        self.assertIsInstance(hint, CategoryHint)
        self.assertIn("Housing", hint.category)
        self.assertGreater(hint.weight, 0.0)
    
    def test_map_keywords_emi(self):
        """Test EMI keyword mapping."""
        keyword_spans = ["emi", "loan"]
        hint = self.mapper.map_keywords_to_category(keyword_spans)
        self.assertIsNotNone(hint)
        self.assertIn("Financial", hint.category)
    
    def test_map_keywords_recharge(self):
        """Test recharge keyword mapping."""
        keyword_spans = ["recharge", "broadband"]
        hint = self.mapper.map_keywords_to_category(keyword_spans)
        self.assertIsNotNone(hint)
        self.assertIn("Utilities", hint.category)


class TestMBertNerExtractor(unittest.TestCase):
    """Tests for MBertNerExtractor."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Use mock tokenizer to avoid downloading model in tests
        with patch('core.ner.AutoTokenizer') as mock_tokenizer:
            mock_tokenizer.from_pretrained.return_value = Mock()
            self.extractor = MBertNerExtractor(use_onnx=False)
    
    def test_extract_merchant(self):
        """Test merchant extraction."""
        text = "upi to indiranagar tea stall 98xxxxx234@okicici rs 20 rrn 123456789012"
        result = self.extractor.extract(text)
        self.assertIsNotNone(result)
        self.assertIsNotNone(result.merchant_candidate)
        self.assertGreaterEqual(result.merchant_candidate.confidence, 0.0)
    
    def test_extract_spans(self):
        """Test span extraction."""
        text = "upi to indiranagar tea stall rs 20"
        result = self.extractor.extract(text)
        self.assertGreater(len(result.spans), 0)
        self.assertTrue(any(s.type == SpanType.CHANNEL for s in result.spans))
    
    def test_extract_keywords(self):
        """Test keyword extraction."""
        text = "upi to merchant rent rs 20"
        result = self.extractor.extract(text)
        keyword_spans = [s for s in result.spans if s.type == SpanType.KEYWORD]
        self.assertGreater(len(keyword_spans), 0)
    
    def test_compute_confidence(self):
        """Test confidence computation."""
        text = "upi to indiranagar tea stall rs 20"
        result = self.extractor.extract(text)
        self.assertGreaterEqual(result.conf_ner, 0.0)
        self.assertLessEqual(result.conf_ner, 1.0)


class TestNERAdapter(unittest.TestCase):
    """Tests for NERAdapter."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.adapter = NERAdapter()
    
    def test_adapt_enrichment(self):
        """Test adapting EnrichmentResult to NER input."""
        enrichment = EnrichmentResult(
            enriched_text="upi to indiranagar tea stall",
            original_text="UPI to indiranagar tea stall",
            masked_text="UPI to indiranagar tea stall",
            hints={},
            should_skip_ml=False
        )
        features = {'amount': 20.0, 'channel': 'upi'}
        ner_input = self.adapter.adapt(enrichment, features)
        self.assertIn('raw_norm', ner_input)
        self.assertIn('features', ner_input)
        self.assertEqual(ner_input['features']['amount'], 20.0)
    
    def test_extract_features(self):
        """Test feature extraction."""
        from datetime import datetime
        timestamp = datetime(2024, 1, 15, 10, 30, 0)
        features = self.adapter.extract_features_from_transaction(
            transaction_string="test",
            amount=20.0,
            timestamp=timestamp,
            channel='upi'
        )
        self.assertEqual(features['amount'], 20.0)
        self.assertEqual(features['channel'], 'upi')
        self.assertIn('tod_band', features)


class TestNERIntegration(unittest.TestCase):
    """Integration tests for NER layer."""
    
    def test_end_to_end_extraction(self):
        """Test end-to-end NER extraction."""
        text = "upi to indiranagar tea stall 98xxxxx234@okicici rs 20 rrn 123456789012"
        
        # Create extractor
        with patch('core.ner.AutoTokenizer') as mock_tokenizer:
            mock_tokenizer.from_pretrained.return_value = Mock()
            extractor = MBertNerExtractor(use_onnx=False)
        
        # Extract
        result = extractor.extract(text)
        
        # Verify result
        self.assertIsNotNone(result)
        self.assertIsNotNone(result.merchant_candidate)
        self.assertGreater(len(result.spans), 0)
        self.assertGreaterEqual(result.conf_ner, 0.0)
        self.assertLessEqual(result.conf_ner, 1.0)
        
        # Verify merchant candidate
        self.assertGreaterEqual(result.merchant_candidate.confidence, 0.0)
        self.assertLessEqual(len(result.merchant_candidate.name), 40)
        
        # Verify spans
        self.assertTrue(any(s.type == SpanType.CHANNEL for s in result.spans))
        
        # Verify ignored spans
        self.assertIn("REF_CODE", result.ignored_spans)


if __name__ == '__main__':
    unittest.main()


