#!/usr/bin/env python3
"""
Action plan to fix ML accuracy issues.
Identifies specific problems and proposes concrete fixes.
"""
import os
import sys

print("=" * 80)
print("ML ACCURACY FIX - ACTION PLAN")
print("=" * 80)

print("""
## Problem Summary

1. ML Accuracy: 34.9% (low and volatile)
2. ML Coverage: 26.1% (stable, not improving)
3. Trend: 34.5% → 36.0% → 34.9% (no consistent improvement)
4. Re-seeding embeddings doesn't improve the model

## Root Causes

1. **Semantic Matching Quality**: Taxonomy embeddings may not match well
2. **Signal Fusion Issues**: Weights and conflict detection may be suboptimal
3. **Category Imbalance**: Some categories have very few examples
4. **Cold-Start Problem**: Unknown merchants rely solely on semantic matching
5. **No Actual Learning**: Model isn't being trained/fine-tuned

## Immediate Fixes Needed

### 1. Analyze Actual ML Failures
   - Run detailed analysis on ML predictions
   - Identify misclassification patterns
   - Find high-confidence failures

### 2. Fix Signal Fusion
   - Tune fusion weights (alpha, beta, gamma, delta, epsilon)
   - Improve conflict detection logic
   - Better confidence calibration

### 3. Improve Semantic Matching
   - Verify taxonomy embeddings are being used correctly
   - Check similarity thresholds (currently 0.25)
   - Verify top-k retrieval (currently 20)

### 4. Address Category Imbalance
   - Use generated training data (14,797 samples)
   - Focus on weak categories (Education, Income, Emerging, Housing)

### 5. Improve Cold-Start Defaults
   - Better fallback strategies for unknown merchants
   - Improve input priors for cold-start

## Long-term Solutions

1. **Model Training**: Fine-tune sentence transformer on transaction data
2. **Active Learning**: Use feedback to improve model
3. **Ensemble Improvements**: Better signal fusion logic
4. **Category-Specific Models**: Specialized models for weak categories

## Next Steps

1. Run: python scripts/analyze_ml_root_cause.py
2. Review: ML failure patterns and misclassifications
3. Fix: Signal fusion and confidence calibration
4. Test: Re-run evaluation to measure improvements
""")

print("=" * 80)
print("💡 Key Insight:")
print("   Re-seeding embeddings updates static embeddings,")
print("   but doesn't improve the model itself.")
print("   We need actual model training/fine-tuning for real improvement.")
print("=" * 80)


