"""
NER (Named Entity Recognition) Layer 1 - Inference Layer.

Extracts merchant candidates, spans, tokens, and category hints from
normalized transaction text using BIO-tagged NER.
"""

import re
import time
import os
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import sys

# Add ml-common to path (package root → project root → libs/ml-common)
_package_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_project_root = os.path.dirname(os.path.dirname(_package_root))
_ml_common_path = os.path.join(_project_root, 'libs', 'ml-common')
if _ml_common_path not in sys.path:
    sys.path.insert(0, _ml_common_path)

from ml_common.interfaces import INERExtractor
from .normalizer import TransactionNormalizer
from .category_hints import CategoryHintsMapper, CategoryHint


class SpanType(Enum):
    """Span types for NER."""
    MERCHANT = "MERCHANT"
    PRODUCT = "PRODUCT"
    GEO = "GEO"
    CHANNEL = "CHANNEL"
    REF_CODE = "REF_CODE"
    AMOUNT_WORD = "AMOUNT_WORD"
    KEYWORD = "KEYWORD"
    O = "O"  # Outside (not an entity)


@dataclass
class Span:
    """A labeled span of text."""
    type: SpanType
    text: str
    start: int
    end: int
    conf: Optional[float] = None


@dataclass
class MerchantCandidate:
    """Merchant candidate with confidence."""
    name: str
    confidence: float


@dataclass
class NERResult:
    """Result of NER extraction."""
    merchant_candidate: Optional[MerchantCandidate] = None
    spans: List[Span] = field(default_factory=list)
    tokens: List[str] = field(default_factory=list)
    conf_ner: float = 0.0
    ignored_spans: List[str] = field(default_factory=list)
    hint_prior: Optional[CategoryHint] = None


class NERPostProcessor:
    """
    Post-processes NER spans with precision-boosting rules.
    
    Rules:
    - Drop REF_CODE spans and <NUM> neighbors
    - Merge MERCHANT + GEO adjacently
    - Channel whitelist filtering
    - Keyword whitelist attachment
    """
    
    # Channel whitelist
    CHANNEL_WHITELIST = {
        'upi', 'gpay', 'phonepe', 'paytm', 'imps', 'card',
        'google pay', 'bhim', 'tez'
    }
    
    def __init__(self, shoptype_words_path: Optional[str] = None):
        """
        Initialize post-processor.
        
        Args:
            shoptype_words_path: Path to shoptype words JSON file
        """
        import json
        from pathlib import Path
        
        if shoptype_words_path is None:
            base_dir = Path(__file__).parent.parent
            shoptype_words_path = base_dir / 'config' / 'shoptype_words.json'
        
        try:
            with open(shoptype_words_path, 'r') as f:
                config = json.load(f)
                self.shoptype_words = set(word.lower() for word in config.get('shoptype_words', []))
        except Exception as e:
            print(f"Warning: Failed to load shoptype words from {shoptype_words_path}: {e}")
            self.shoptype_words = {
                'kirana', 'bakery', 'medicals', 'hotel', 'mess', 'canteen',
                'saloon', 'salon', 'motors', 'store', 'shop', 'mart'
            }
    
    def process(
        self,
        spans: List[Span],
        tokens: List[str],
        original_text: str
    ) -> Tuple[List[Span], List[str]]:
        """
        Post-process spans with precision rules.
        
        Args:
            spans: Raw spans from NER model
            tokens: Tokenized text
            original_text: Original text
            
        Returns:
            Tuple of (processed_spans, ignored_spans_types)
        """
        processed_spans = []
        ignored_types = []
        
        # Step 1: Filter REF_CODE spans
        ref_code_spans = [s for s in spans if s.type == SpanType.REF_CODE]
        if ref_code_spans:
            ignored_types.append('REF_CODE')
        
        # Step 2: Drop REF_CODE and <NUM> neighbors
        spans_to_keep = []
        for span in spans:
            if span.type == SpanType.REF_CODE:
                continue  # Drop REF_CODE
            
            # Drop spans that are just <NUM>
            if span.text.strip() == '<NUM>':
                continue
            
            spans_to_keep.append(span)
        
        # Step 3: Merge MERCHANT + GEO adjacently
        merged_spans = self._merge_adjacent_merchant_geo(spans_to_keep, original_text)
        
        # Step 4: Channel whitelist filtering
        filtered_spans = self._filter_channels(merged_spans)
        
        # Step 5: Keyword whitelist attachment (keywords are already in spans)
        
        processed_spans = filtered_spans
        
        return processed_spans, ignored_types
    
    def _merge_adjacent_merchant_geo(
        self,
        spans: List[Span],
        original_text: str
    ) -> List[Span]:
        """Merge MERCHANT and GEO spans that appear adjacently."""
        if not spans:
            return spans
        
        # Sort spans by start position
        sorted_spans = sorted(spans, key=lambda s: s.start)
        merged = []
        i = 0
        
        while i < len(sorted_spans):
            current = sorted_spans[i]
            
            # Check if next span is adjacent GEO
            if (i + 1 < len(sorted_spans) and
                current.type == SpanType.MERCHANT and
                sorted_spans[i + 1].type == SpanType.GEO and
                sorted_spans[i + 1].start == current.end):
                
                # Merge MERCHANT + GEO
                geo_span = sorted_spans[i + 1]
                merged_text = original_text[current.start:geo_span.end]
                merged_span = Span(
                    type=SpanType.MERCHANT,
                    text=merged_text,
                    start=current.start,
                    end=geo_span.end,
                    conf=current.conf if current.conf else 0.8
                )
                merged.append(merged_span)
                i += 2  # Skip both spans
            else:
                merged.append(current)
                i += 1
        
        return merged
    
    def _filter_channels(self, spans: List[Span]) -> List[Span]:
        """Filter CHANNEL spans by whitelist."""
        filtered = []
        for span in spans:
            if span.type == SpanType.CHANNEL:
                channel_lower = span.text.lower().strip()
                if channel_lower in self.CHANNEL_WHITELIST:
                    filtered.append(span)
                # Else drop it
            else:
                filtered.append(span)
        return filtered
    
    def resolve_merchant_candidate(
        self,
        spans: List[Span],
        tokens: List[str]
    ) -> Optional[MerchantCandidate]:
        """
        Resolve merchant candidate from MERCHANT spans.
        
        Strategy:
        1. Rank MERCHANT spans by model logits (conf)
        2. Tie-break with presence of ShopType words
        3. Compute conf_merchant with adjustments
        
        Args:
            spans: Processed spans
            tokens: Tokenized text
            
        Returns:
            MerchantCandidate if found, None otherwise
        """
        merchant_spans = [s for s in spans if s.type == SpanType.MERCHANT]
        
        if not merchant_spans:
            return None
        
        # Rank by confidence (logits)
        merchant_spans.sort(key=lambda s: s.conf or 0.0, reverse=True)
        
        best_span = merchant_spans[0]
        merchant_text = best_span.text.strip()
        
        if not merchant_text or len(merchant_text) < 3:
            return None
        
        # Compute confidence with adjustments
        conf_merchant = best_span.conf or 0.7
        
        # +0.05 if adjacent GEO/ShopType exists
        merchant_lower = merchant_text.lower()
        has_shoptype = any(word in merchant_lower for word in self.shoptype_words)
        if has_shoptype:
            conf_merchant += 0.05
        
        # Check for adjacent GEO
        has_geo = any(
            s.type == SpanType.GEO and abs(s.start - best_span.end) <= 1
            for s in spans
        )
        if has_geo:
            conf_merchant += 0.05
        
        # -0.05 if token length < 3 or all caps abbreviations
        if len(merchant_text) < 3:
            conf_merchant -= 0.05
        
        if merchant_text.isupper() and len(merchant_text) <= 5:
            # Likely abbreviation
            conf_merchant -= 0.05
        
        # Clamp to [0, 1]
        conf_merchant = max(0.0, min(1.0, conf_merchant))
        
        # Only return if confidence >= 0.5 (per spec)
        if conf_merchant < 0.5:
            return None
        
        # Privacy and sanitization (per spec):
        # - Truncate merchant_candidate to 40 chars
        # - Strip potential PII tokens (account patterns, phone patterns, UPI IDs)
        merchant_text = merchant_text[:40]
        
        # Strip PII tokens
        import re
        pii_patterns = [
            r'\b\d{10,}\b',  # Long numbers (phone/account) - 10+ digits
            r'\b\d{4,}@\w+\b',  # UPI IDs (4+ digits @ domain)
            r'\bXX\d{4}\b',  # Account masks
            r'\b<UPI_ID>\b',  # Masked UPI IDs
            r'\b<NUM>\b',  # Masked numbers
        ]
        for pattern in pii_patterns:
            merchant_text = re.sub(pattern, '', merchant_text)
        
        # Clean up spaces
        merchant_text = ' '.join(merchant_text.split())
        merchant_text = merchant_text.strip()
        
        # Final validation
        if not merchant_text or len(merchant_text) < 3:
            return None
        
        return MerchantCandidate(name=merchant_text, confidence=conf_merchant)


class MBertNerExtractor(INERExtractor):
    """
    mBERT-based NER extractor for transaction text.
    
    Uses bert-base-multilingual-cased for token classification.
    For MVP, uses rule-based extraction with transformer tokenization.
    Can be extended with ONNX Runtime for production.
    """
    
    # Label schema
    LABELS = ['O', 'B-MERCHANT', 'I-MERCHANT', 'B-PRODUCT', 'I-PRODUCT',
              'B-GEO', 'I-GEO', 'B-CHANNEL', 'I-CHANNEL', 'B-REF_CODE', 'I-REF_CODE',
              'B-AMOUNT_WORD', 'I-AMOUNT_WORD', 'B-KEYWORD', 'I-KEYWORD']
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        use_onnx: bool = False,
        keyword_lexicon_path: Optional[str] = None,
        shoptype_words_path: Optional[str] = None
    ):
        """
        Initialize mBERT NER extractor.
        
        Args:
            model_path: Path to ONNX model (if use_onnx=True)
            use_onnx: Whether to use ONNX Runtime
            keyword_lexicon_path: Path to keyword lexicon JSON
            shoptype_words_path: Path to shoptype words JSON
        """
        from transformers import AutoTokenizer
        import os
        
        self.use_onnx = use_onnx
        # Use provided path or environment variable
        self.model_path = model_path or os.environ.get('NER_MODEL_PATH', None)
        
        # Initialize tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained('bert-base-multilingual-cased')
        
        # Initialize normalizer
        self.normalizer = TransactionNormalizer()
        
        # Initialize post-processor
        self.post_processor = NERPostProcessor(shoptype_words_path=shoptype_words_path)
        
        # Initialize category hints mapper
        self.hints_mapper = CategoryHintsMapper(keyword_lexicon_path=keyword_lexicon_path)
        
        # Initialize ONNX session if needed
        self.onnx_session = None
        if use_onnx and self.model_path and os.path.exists(self.model_path):
            try:
                import onnxruntime
                self.onnx_session = onnxruntime.InferenceSession(self.model_path)
            except Exception as e:
                print(f"Warning: Failed to load ONNX model from {self.model_path}: {e}")
                print("Falling back to rule-based extraction")
                self.use_onnx = False
        
        # Patterns for rule-based extraction (MVP)
        self._init_patterns()
    
    def _init_patterns(self):
        """Initialize regex patterns for rule-based extraction."""
        # Channel patterns
        self.channel_pattern = re.compile(
            r'\b(upi|gpay|phonepe|paytm|imps|card|google pay|bhim|tez)\b',
            re.IGNORECASE
        )
        
        # GEO patterns (Indian cities and localities)
        self.geo_pattern = re.compile(
            r'\b(indiranagar|ameerpet|koramangala|jayanagar|whitefield|'
            r'bangalore|mumbai|delhi|chennai|kolkata|hyderabad|pune|'
            r'ahmedabad|jaipur|lucknow|gurgaon|noida)\b',
            re.IGNORECASE
        )
        
        # REF_CODE patterns
        self.ref_code_pattern = re.compile(
            r'\b(rrn|utr|ref|ref#)\s*:?\s*\w+\b',
            re.IGNORECASE
        )
        
        # AMOUNT_WORD patterns
        self.amount_word_pattern = re.compile(
            r'\b(rs|inr|₹)\b',
            re.IGNORECASE
        )
        
        # KEYWORD patterns (loaded from lexicon)
        # Will be populated from keyword_lexicon.json
        self.keyword_patterns = []
        try:
            keyword_map = self.hints_mapper.keyword_map
            keywords = [k for k in keyword_map.keys()]
            if keywords:
                self.keyword_pattern = re.compile(
                    r'\b(' + '|'.join(re.escape(k) for k in keywords) + r')\b',
                    re.IGNORECASE
                )
            else:
                self.keyword_pattern = None
        except Exception:
            self.keyword_pattern = None
    
    def extract(self, text: str, features: Optional[Dict] = None, hints: Optional[Dict] = None) -> NERResult:
        """
        Extract entities from transaction text.
        
        Args:
            text: Normalized transaction text (raw_norm)
            features: Optional features {amount, ts, channel, tod_band}
            hints: Optional hints {consensus_category?, aliases?, merchant_candidates?}
            
        Returns:
            NERResult with merchant_candidate, spans, tokens, conf_ner, etc.
        """
        import time
        start_time = time.time()
        
        if not text or not text.strip():
            return NERResult()
        
        # Step 1: Normalize text
        normalized_text = self.normalizer.normalize(text)
        
        # Step 2: Tokenize
        tokens, token_spans = self._tokenize(normalized_text)
        
        # Step 3: Run NER (rule-based for MVP)
        if self.use_onnx and self.onnx_session:
            spans = self._extract_with_onnx(normalized_text, tokens)
        else:
            spans = self._extract_with_rules(normalized_text, tokens, token_spans)
        
        # Step 4: Post-process spans
        processed_spans, ignored_spans = self.post_processor.process(
            spans, tokens, normalized_text
        )
        
        # Step 5: Resolve merchant candidate
        # CRITICAL FIX: For UPI transactions, extract UPI ID first as merchant
        # This ensures "UPI-987654@paytm-Rs 1200-Grocery Store" uses "987654@paytm" as merchant
        from ml_common.utils.extractors import extract_merchant_identifier
        upi_id = extract_merchant_identifier(normalized_text)
        
        if upi_id:
            # For UPI transactions, use UPI ID as merchant candidate (highest priority)
            merchant_candidate = MerchantCandidate(
                name=upi_id.lower(),
                confidence=0.95  # High confidence for UPI ID extraction
            )
        else:
            # For non-UPI transactions, use NER spans to extract merchant
            merchant_candidate = self.post_processor.resolve_merchant_candidate(
                processed_spans, tokens
            )
        
        # Step 5.5: Fallback to Input Enricher merchant_candidates if over-fragmented
        # Per spec: Over-fragmented spans → fall back to Input Enricher merchant_candidates
        if not merchant_candidate and hints:
            merchant_candidates_from_hints = hints.get('merchant_candidates', [])
            if merchant_candidates_from_hints:
                # Use first candidate from hints
                hint_merchant = merchant_candidates_from_hints[0]
                if isinstance(hint_merchant, dict):
                    hint_name = hint_merchant.get('name', str(hint_merchant))
                    hint_conf = hint_merchant.get('confidence', 0.6)
                else:
                    hint_name = str(hint_merchant)
                    hint_conf = 0.6
                
                if hint_name and len(hint_name) >= 3:
                    # Privacy: Truncate to 40 chars
                    hint_name = hint_name[:40]
                    merchant_candidate = MerchantCandidate(
                        name=hint_name,
                        confidence=hint_conf
                    )
        
        # Step 6: Extract KEYWORD spans for category hints
        # Per spec: If no MERCHANT found but KEYWORD exists → still emit hint_prior
        keyword_spans = [s.text for s in processed_spans if s.type == SpanType.KEYWORD]
        hint_prior = None
        if keyword_spans:
            timestamp = features.get('ts') if features else None
            amount = features.get('amount') if features else None
            hint_prior = self.hints_mapper.map_keywords_to_category(
                keyword_spans=keyword_spans,
                amount=amount,
                timestamp=timestamp,
                features=features
            )
        
        # Step 7: Handle edge cases (per spec)
        # If only REF_CODE/CHANNEL found → set conf_ner low (≤0.3)
        has_merchant = merchant_candidate is not None
        has_keyword = len(keyword_spans) > 0
        has_channel = any(s.type == SpanType.CHANNEL for s in processed_spans)
        has_ref_code = 'REF_CODE' in ignored_spans or any(s.type == SpanType.REF_CODE for s in spans)
        has_other_entities = any(s.type not in [SpanType.CHANNEL, SpanType.REF_CODE, SpanType.AMOUNT_WORD] 
                                  for s in processed_spans)
        
        # Edge case: Only REF_CODE/CHANNEL found (no merchant, no keywords, no other entities)
        if not has_merchant and not has_keyword and not has_other_entities and (has_channel or has_ref_code):
            conf_ner = 0.25  # Low confidence per spec
        else:
            # Step 7: Compute confidence
            conf_ner = self._compute_confidence(processed_spans, merchant_candidate, keyword_spans)
        
        # Step 8: Compute latency
        latency_ms = (time.time() - start_time) * 1000
        
        # Step 9: Record telemetry
        try:
            from .telemetry import get_telemetry
            telemetry = get_telemetry()
            telemetry.record_extraction(
                spans=processed_spans,
                merchant_candidate=merchant_candidate,
                keyword_spans=keyword_spans,
                latency_ms=latency_ms,
                raw_text=text
            )
        except Exception as e:
            # Don't fail if telemetry fails
            pass
        
        result = NERResult(
            merchant_candidate=merchant_candidate,
            spans=processed_spans,
            tokens=tokens,
            conf_ner=conf_ner,
            ignored_spans=ignored_spans,
            hint_prior=hint_prior
        )
        
        return result
    
    def extract_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract entities (legacy interface compatibility).
        
        Args:
            text: Transaction string
            
        Returns:
            Dict with extracted entities
        """
        result = self.extract(text)
        
        # Convert to legacy format
        return {
            'merchant': result.merchant_candidate.name if result.merchant_candidate else '',
            'confidence': result.merchant_candidate.confidence if result.merchant_candidate else 0.0,
            'spans': [
                {
                    'type': s.type.value,
                    'text': s.text,
                    'start': s.start,
                    'end': s.end,
                    'conf': s.conf
                }
                for s in result.spans
            ],
            'tokens': result.tokens,
            'raw_text': text,
        }
    
    def extract_merchant(self, text: str) -> str:
        """
        Extract merchant name (legacy interface compatibility).
        
        Args:
            text: Transaction string
            
        Returns:
            Merchant name string
        """
        result = self.extract(text)
        return result.merchant_candidate.name if result.merchant_candidate else ''
    
    def _tokenize(self, text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
        """
        Tokenize text using BERT tokenizer.
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (tokens, token_spans) where token_spans are (start, end) positions
        """
        # Tokenize with BERT tokenizer
        encoded = self.tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=False,
            return_tensors=None
        )
        
        # Extract tokens and offsets
        token_ids = encoded['input_ids']
        offsets = encoded['offset_mapping']
        
        # Convert IDs to tokens
        tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
        
        # Convert wordpieces to words (merge subwords)
        merged_tokens = []
        merged_spans = []
        i = 0
        while i < len(tokens):
            token = tokens[i]
            start, end = offsets[i]
            
            # Merge subwords (## prefix)
            if token.startswith('##'):
                if merged_tokens:
                    # Remove ## prefix and merge
                    merged_tokens[-1] += token[2:]
                    merged_spans[-1] = (merged_spans[-1][0], end)
            else:
                # Clean up token (remove ## if present, though it shouldn't be)
                clean_token = token.replace('##', '')
                merged_tokens.append(clean_token)
                merged_spans.append((start, end))
            
            i += 1
        
        return merged_tokens, merged_spans
    
    def _extract_with_rules(
        self,
        text: str,
        tokens: List[str],
        token_spans: List[Tuple[int, int]]
    ) -> List[Span]:
        """
        Extract spans using rule-based patterns (MVP).
        
        Args:
            text: Normalized text
            tokens: Tokenized text
            token_spans: Token spans (start, end)
            
        Returns:
            List of spans
        """
        spans = []
        
        # Extract CHANNEL
        for match in self.channel_pattern.finditer(text):
            spans.append(Span(
                type=SpanType.CHANNEL,
                text=match.group(0),
                start=match.start(),
                end=match.end(),
                conf=0.99
            ))
        
        # Extract GEO
        for match in self.geo_pattern.finditer(text):
            spans.append(Span(
                type=SpanType.GEO,
                text=match.group(0),
                start=match.start(),
                end=match.end(),
                conf=0.85
            ))
        
        # Extract REF_CODE
        for match in self.ref_code_pattern.finditer(text):
            spans.append(Span(
                type=SpanType.REF_CODE,
                text=match.group(0),
                start=match.start(),
                end=match.end(),
                conf=0.95
            ))
        
        # Extract AMOUNT_WORD
        for match in self.amount_word_pattern.finditer(text):
            spans.append(Span(
                type=SpanType.AMOUNT_WORD,
                text=match.group(0),
                start=match.start(),
                end=match.end(),
                conf=0.99
            ))
        
        # Extract KEYWORD
        if self.keyword_pattern:
            for match in self.keyword_pattern.finditer(text):
                spans.append(Span(
                    type=SpanType.KEYWORD,
                    text=match.group(0),
                    start=match.start(),
                    end=match.end(),
                    conf=0.80
                ))
        
        # Extract MERCHANT (heuristic: text between "to" and UPI ID or numbers)
        merchant_spans = self._extract_merchant_heuristic(text)
        spans.extend(merchant_spans)
        
        # Sort spans by start position
        spans.sort(key=lambda s: s.start)
        
        return spans
    
    def _extract_merchant_heuristic(self, text: str) -> List[Span]:
        """
        Extract MERCHANT spans using heuristics.
        
        Strategy:
        1. Find text after "to" separator
        2. Stop at UPI ID, REF_CODE, or long numbers
        3. Extract merchant name candidate
        
        Args:
            text: Normalized text
            
        Returns:
            List of MERCHANT spans
        """
        spans = []
        
        # Pattern: "to <merchant> ..."
        to_pattern = re.compile(r'\bto\s+([^@\d]+?)(?:\s+\d{6,}@|\s+rrn|\s+utr|\s+ref|\s*$)', re.IGNORECASE)
        
        for match in to_pattern.finditer(text):
            merchant_text = match.group(1).strip()
            if len(merchant_text) >= 3:
                # Remove trailing numbers and special chars
                merchant_text = re.sub(r'\s+\d+.*$', '', merchant_text)
                merchant_text = merchant_text.strip()
                
                if len(merchant_text) >= 3:
                    spans.append(Span(
                        type=SpanType.MERCHANT,
                        text=merchant_text,
                        start=match.start(1),
                        end=match.start(1) + len(merchant_text),
                        conf=0.75
                    ))
        
        # Alternative: Extract words that look like merchant names
        # (not in channel, geo, ref_code lists)
        words = text.split()
        merchant_words = []
        start_pos = 0
        
        for word in words:
            word_lower = word.lower()
            # Skip if it's a known channel, geo, or ref_code
            if (self.channel_pattern.match(word) or
                self.geo_pattern.match(word) or
                self.ref_code_pattern.match(word) or
                word_lower in ['to', 'rs', 'inr'] or
                word.isdigit()):
                if merchant_words:
                    # Create span from collected words
                    merchant_text = ' '.join(merchant_words)
                    if len(merchant_text) >= 3:
                        spans.append(Span(
                            type=SpanType.MERCHANT,
                            text=merchant_text,
                            start=start_pos,
                            end=start_pos + len(merchant_text),
                            conf=0.70
                        ))
                    merchant_words = []
                continue
            
            if not merchant_words:
                start_pos = text.find(word, start_pos)
            
            merchant_words.append(word)
        
        # Add final merchant words if any
        if merchant_words:
            merchant_text = ' '.join(merchant_words)
            if len(merchant_text) >= 3:
                spans.append(Span(
                    type=SpanType.MERCHANT,
                    text=merchant_text,
                    start=start_pos,
                    end=start_pos + len(merchant_text),
                    conf=0.70
                ))
        
        return spans
    
    def _extract_with_onnx(self, text: str, tokens: List[str]) -> List[Span]:
        """
        Extract spans using ONNX model (future implementation).
        
        Args:
            text: Normalized text
            tokens: Tokenized text
            
        Returns:
            List of spans
        """
        # TODO: Implement ONNX inference
        # For now, fall back to rules
        return self._extract_with_rules(text, tokens, [])
    
    def _compute_confidence(
        self,
        spans: List[Span],
        merchant_candidate: Optional[MerchantCandidate],
        keyword_spans: List[str]
    ) -> float:
        """
        Compute NER confidence.
        
        Formula: conf_ner = min(1.0, 0.7·p_merchant + 0.2·p_keywords + 0.1·p_channel)
        
        Args:
            spans: Processed spans
            merchant_candidate: Merchant candidate
            keyword_spans: KEYWORD span texts
            
        Returns:
            Confidence score [0, 1]
        """
        # p_merchant: confidence of merchant extraction
        p_merchant = merchant_candidate.confidence if merchant_candidate else 0.0
        
        # p_keywords: presence of keywords
        # Strong keywords (common intent cues) vs weak keywords
        strong_keywords = {'rent', 'kiraya', 'emi', 'loan', 'recharge', 'broadband', 
                          'dth', 'canteen', 'mess', 'swiggy', 'zomato', 'metro', 
                          'petrol', 'uber', 'ola'}
        if keyword_spans:
            keyword_texts_lower = [kw.lower() for kw in keyword_spans]
            has_strong_keyword = any(kw in strong_keywords for kw in keyword_texts_lower)
            if has_strong_keyword:
                p_keywords = 1.0  # Strong keyword
            else:
                p_keywords = 0.6  # Weak keyword
        else:
            p_keywords = 0.0  # No keywords
        
        # p_channel: presence of channel
        has_channel = any(s.type == SpanType.CHANNEL for s in spans)
        p_channel = 1.0 if has_channel else 0.6
        
        # Compute weighted confidence
        conf_ner = min(1.0, 0.7 * p_merchant + 0.2 * p_keywords + 0.1 * p_channel)
        
        return conf_ner

