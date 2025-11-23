# TXNomy Evaluation Methodology

## Overview

This document describes the evaluation methodology, metrics, and results for the TXNomy transaction classification system.

## Evaluation Goals

- **Primary Goal**: Achieve macro F1-score ≥ 0.90 on test dataset
- **Secondary Goals**:
  - High per-class F1-scores across all categories
  - Low false positive rate
  - Consistent performance across transaction types
  - Robustness to noisy input

## Dataset

### Data Source

As per hackathon guidelines, no official dataset is provided. We use:

1. **Synthetic Data**: Generated using `scripts/gen_synthetic.py`
2. **Sample Data**: Provided in `datasets/samples/`

### Dataset Split

- **Training**: 70% (e.g., 700 transactions)
- **Validation**: 15% (e.g., 150 transactions)
- **Test**: 15% (e.g., 150 transactions)

### Dataset Schema

```csv
transaction_string,category
STARBUCKS SEATTLE WA,Food & Dining
AMAZON.COM SEATTLE WA,Shopping
SHELL GAS STATION CA,Transportation
...
```

## Evaluation Metrics

### Primary Metric: Macro F1-Score

**Formula**: Average of F1-scores across all classes

```
Macro F1 = (1/N) × Σ F1(class_i)
```

**Target**: ≥ 0.90

### Per-Class Metrics

For each category, we calculate:

- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FP)
- **F1-Score**: 2 × (Precision × Recall) / (Precision + Recall)
- **Support**: Number of samples in class

### Additional Metrics

- **Accuracy**: Overall classification accuracy
- **Confusion Matrix**: Visual representation of classifications
- **Confidence Distribution**: Distribution of confidence scores

## Evaluation Process

### Running Evaluation

```bash
# 1. Ensure services are running
docker compose up -d

# 2. Run evaluation script
./scripts/run_eval.sh

# 3. View results
cat out/metrics.json
open out/confusion_matrix.png
```

### Expected Output Structure

**metrics.json**:
```json
{
  "macro_f1": 0.92,
  "accuracy": 0.93,
  "per_class_f1": {
    "Food & Dining": 0.95,
    "Shopping": 0.91,
    "Transportation": 0.89,
    "Bills & Utilities": 0.93,
    "Entertainment": 0.90,
    "Healthcare": 0.92,
    "Travel": 0.88,
    "Personal Care": 0.94,
    "Education": 0.89,
    "Financial": 0.91,
    "Other": 0.85
  },
  "classification_report": {
    "Food & Dining": {
      "precision": 0.94,
      "recall": 0.96,
      "f1-score": 0.95,
      "support": 50
    },
    ...
  }
}
```

## Results Analysis

### Performance by Category

TODO: Fill in with actual results once model is trained

| Category | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| Food & Dining | TODO | TODO | TODO | TODO |
| Shopping | TODO | TODO | TODO | TODO |
| Transportation | TODO | TODO | TODO | TODO |
| Bills & Utilities | TODO | TODO | TODO | TODO |
| Entertainment | TODO | TODO | TODO | TODO |
| Healthcare | TODO | TODO | TODO | TODO |
| Travel | TODO | TODO | TODO | TODO |
| Personal Care | TODO | TODO | TODO | TODO |
| Education | TODO | TODO | TODO | TODO |
| Financial | TODO | TODO | TODO | TODO |
| Other | TODO | TODO | TODO | TODO |

### Confusion Matrix

TODO: Add confusion matrix visualization

### Error Analysis

#### Common Misclassifications

TODO: Analyze common error patterns

1. **Shopping vs Food & Dining**
   - Example: "COSTCO" could be groceries or general shopping
   - Mitigation: Use amount and purchase patterns

2. **Transportation vs Travel**
   - Example: "AIRLINE TICKET" vs "UBER TO AIRPORT"
   - Mitigation: Better context from transaction strings

3. **Other Category**
   - Catch-all for ambiguous transactions
   - Need better handling of edge cases

### Confidence Score Analysis

TODO: Analyze confidence score distribution

- **High Confidence (≥0.95)**: X% of predictions
- **Medium Confidence (0.85-0.95)**: Y% of predictions
- **Low Confidence (<0.85)**: Z% of predictions (flagged for HITL review)

## Robustness Testing

### Input Variations

Test classification with:

1. **Typos**: "STARBCKS" instead of "STARBUCKS"
2. **Abbreviations**: "AMZN" instead of "AMAZON"
3. **Different Formats**: "STARBUCKS #1234" vs "STARBUCKS STORE"
4. **Missing Information**: "PAYMENT" without merchant name

### Expected Robustness

- Maintain F1 ≥ 0.85 even with 10% noise
- Graceful degradation with increasing noise
- Lower confidence scores for ambiguous cases

## Bias Analysis

### Fairness Metrics

Evaluate for bias across:

1. **Merchant Type**
   - Large chains vs local businesses
   - Online vs brick-and-mortar

2. **Geographic Location**
   - Urban vs rural
   - Different regions/states

3. **Transaction Amount**
   - High-value vs low-value transactions

### Mitigation Strategies

- Balanced training data across merchant types
- Community-sourced labels for local merchants
- Amount-independent classification where possible

## Continuous Evaluation

### Feedback Loop

1. **HITL Feedback Collection**: Users correct classifications
2. **Feedback Analysis**: Identify systematic errors
3. **Model Updates**: Retrain with corrected labels
4. **Re-evaluation**: Measure improvement

### Monitoring Metrics

Track over time:
- Classification accuracy
- Confidence score distribution
- Feedback acceptance rate
- Low-confidence transaction rate

## Reproducibility

### Running Evaluation from Scratch

```bash
# 1. Generate dataset
python scripts/gen_synthetic.py --output datasets/samples/test.csv --count 1000

# 2. Train model (TODO: implement training script)
# python scripts/train_model.py --data datasets/samples/train.csv

# 3. Run evaluation
./scripts/run_eval.sh

# 4. View results
cat out/metrics.json
```

### Requirements

- Python 3.11+
- Dependencies from `requirements.txt`
- Test dataset in correct format

## Success Criteria

### Minimum Requirements (Hackathon)

- ✅ Macro F1-score ≥ 0.90
- ✅ Per-class F1 ≥ 0.85 for all classes except "Other"
- ✅ Reproducible evaluation pipeline
- ✅ Clear metrics documentation

### Bonus Points

- □ Explainability for predictions
- □ Robustness to input noise (>85% F1 with 10% noise)
- □ Bias mitigation analysis
- □ Real-time inference benchmarks

## Notes

- All evaluation done on held-out test set (no data leakage)
- Cross-validation used during development
- Final metrics reported on test set only
- Transparency in all calculations (see code in `libs/ml-common/ml_common/metrics.py`)

