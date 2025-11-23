# Semantic Layer Analysis

## Summary

**Decision**: Keep `semantic_layer.py` as optional fallback, but it's rarely used.

## Analysis

### semantic_classifier.py (Primary)
- **Purpose**: Retrieval-augmented classification with input priors
- **Features**:
  - Query understanding (embedding + keyword/amount priors)
  - Evidence retrieval from V_MER, V_DESC, V_TAX
  - Weighted fusion with configurable weights
  - Input prior integration for cold-start
- **Returns**: Never returns "Unknown" - returns "Other" with low confidence in cold-start scenarios (line 1177-1185)

### semantic_layer.py (Fallback)
- **Purpose**: Direct semantic similarity search
- **Features**:
  - Direct taxonomy matching
  - Vector similarity search across all collections
  - Simpler fusion logic
- **Usage**: Only triggered if `semantic_classifier` returns "Unknown" (which it doesn't)

## Conclusion

The fallback to `semantic_layer` is **rarely if ever triggered** because:
1. `semantic_classifier` returns "Other" instead of "Unknown" in cold-start
2. The fallback check is `if semantic_output.cat_prior == 'Unknown'`

**Recommendation**: 
- Keep `semantic_layer` as optional fallback for safety
- Make it lazy-loaded and wrapped in try-except
- Consider removing in future if never triggered in production

