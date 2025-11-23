# Robustness Evaluation Framework

## Overview

This framework evaluates classifier robustness across **multiple datasets** with varying characteristics to ensure production readiness.

## Quick Start

### Evaluate All Datasets (Limited Samples)

```bash
python scripts/evaluate_robustness.py --max-samples 500
```

### Evaluate Specific Datasets

```bash
python scripts/evaluate_robustness.py --datasets realistic_complete,generated_test,ambiguous_test --max-samples 1000
```

### Full Evaluation (All Samples)

```bash
python scripts/evaluate_robustness.py
```

## Available Datasets

### Production-Like Datasets
- **realistic_complete**: Realistic TXNomy dataset with ground truth (5k transactions)
  - Characteristics: Zipf merchant distribution, crowd-sourced, P2P-heavy
- **realistic_raw**: Realistic TXNomy dataset without categories (raw input)
  - Characteristics: Zipf merchants, crowd-sourced, P2P-heavy

### Synthetic Datasets
- **generated_test**: Synthetic test dataset (11.8k transactions)
  - Characteristics: Balanced distribution, clean, merchant names
- **generated_train**: Synthetic training dataset (55k transactions)
  - Characteristics: Balanced distribution, clean, merchant names

### Edge Case Datasets
- **ambiguous_test**: 100% UPI-only, no merchant names (789 transactions)
  - Characteristics: UPI-only, ambiguous, low confidence expected
- **batch_mixed_ambiguous**: Mixed ambiguous transactions
  - Characteristics: Ambiguous, low confidence, mixed
- **batch_crypto_emerging**: Crypto/emerging category batch
  - Characteristics: Emerging categories, crypto, rare

### Persona-Based Datasets
- **batch_daily_routine**: Daily routine persona (500 transactions)
  - Characteristics: Regular patterns, typical user, Food/Transport heavy
- **batch_travel_week**: Travel week persona (500 transactions)
  - Characteristics: Travel-heavy, temporal variation
- **batch_student_budget**: Student budget persona (500 transactions)
  - Characteristics: Low-value, food-heavy, budget-constrained
- **batch_retiree_fixed**: Retiree fixed income persona (500 transactions)
  - Characteristics: Recurring, utilities-heavy, predictable
- **batch_freelancer_irregular**: Freelancer irregular income persona (500 transactions)
  - Characteristics: Irregular, variable amounts, mixed categories
- **batch_high_value_txns**: High-value transactions batch (500 transactions)
  - Characteristics: High amounts, financial-heavy, shopping-heavy

## Output

The script generates two reports:

### 1. JSON Report (`out/robustness_evaluation.json`)

Machine-readable format with:
- Overall statistics (mean, std, min, max for F1/accuracy)
- Per-dataset results (metrics, confusion matrices, source distribution)
- Confidence statistics

### 2. Markdown Report (`out/robustness_evaluation.md`)

Human-readable format with:
- Executive summary
- Per-dataset breakdown
- Performance by dataset type
- Performance by characteristics
- Confidence analysis

## Metrics Reported

For each dataset with ground truth:
- **Macro F1**: Average F1-score across all categories
- **Accuracy**: Overall classification accuracy
- **Weighted F1**: Weighted average F1-score
- **Macro Precision**: Average precision across categories
- **Macro Recall**: Average recall across categories
- **Per-Class Metrics**: Precision, recall, F1 for each category
- **Confusion Matrix**: Category-wise confusion
- **Source Distribution**: Pipeline path usage (KNOWN_ID, MODEL_PREDICTION, etc.)
- **Confidence Statistics**: Mean, median, distribution of confidence scores

## Robustness Analysis

The framework analyzes:
1. **Performance Across Dataset Types**: Compare production-like vs synthetic vs edge cases
2. **Performance by Characteristics**: Analyze performance for different data characteristics (UPI-only, balanced, ambiguous, etc.)
3. **Consistency**: Measure standard deviation of F1 scores across datasets

## Usage Examples

### Quick Sanity Check

```bash
# Evaluate on 3 key datasets with 500 samples each
python scripts/evaluate_robustness.py \
    --datasets realistic_complete,generated_test,ambiguous_test \
    --max-samples 500
```

### Comprehensive Testing

```bash
# Evaluate all datasets with full sample sizes
python scripts/evaluate_robustness.py
```

### Focused Testing (Specific Personas)

```bash
# Test on persona-based datasets
python scripts/evaluate_robustness.py \
    --datasets batch_daily_routine,batch_travel_week,batch_student_budget \
    --max-samples 500
```

### Edge Case Testing

```bash
# Test on edge cases
python scripts/evaluate_robustness.py \
    --datasets ambiguous_test,batch_mixed_ambiguous,batch_crypto_emerging \
    --max-samples 500
```

## Interpreting Results

### Good Robustness Indicators

- ✅ **Macro F1 > 0.85** across most datasets
- ✅ **Low standard deviation** (< 0.05) across datasets
- ✅ **High fast-path usage** (> 80%) for known merchants
- ✅ **Consistent performance** across dataset types

### Potential Issues

- ⚠️ **Large F1 variance** (> 0.10) suggests dataset-specific problems
- ⚠️ **Low F1 on specific characteristics** (e.g., UPI-only) indicates gaps
- ⚠️ **High MODEL_PREDICTION usage** (> 20%) suggests limited fast-path coverage

## Adding New Datasets

To add a new dataset, edit `DATASET_CONFIGS` in `scripts/evaluate_robustness.py`:

```python
DATASET_CONFIGS = {
    'my_new_dataset': {
        'path': 'datasets/my_new_dataset/transactions.csv',
        'description': 'My new dataset description',
        'type': 'synthetic',  # or 'production-like', 'edge_case', 'persona'
        'characteristics': ['balanced', 'clean'],  # List of characteristics
    },
}
```

## Best Practices

1. **Start with limited samples** (`--max-samples 500`) for quick iteration
2. **Run full evaluation** before major releases
3. **Compare results over time** to track regressions
4. **Focus on production-like datasets** for primary metrics
5. **Use edge cases** to identify improvement areas

## Troubleshooting

### "No ground truth category column found"

- Check that the dataset CSV has a `category_l1`, `category`, or `l1_category` column
- Some datasets (e.g., `realistic_raw`) intentionally don't have ground truth

### "Dataset not found"

- Verify the path in `DATASET_CONFIGS` is correct relative to project root
- Check that the dataset file exists

### Low Performance on Specific Datasets

- Check dataset characteristics (may be edge cases or intentionally difficult)
- Review confusion matrix to identify common misclassifications
- Consider adding training data for underrepresented patterns


