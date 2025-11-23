# TXNomy Scripts

This directory contains utility scripts for the TXNomy project.

## Synthetic Data Generator

### Quick Start

**1. Install Dependencies:**

```bash
pip install -r scripts/requirements.txt
```

Required packages:
- `numpy>=1.24.0` - For statistical distributions
- `scikit-learn>=1.3.0` - Optional, for quality validation

**2. Generate Dataset:**

```bash
# Generate 75k transactions (full dataset)
python3 scripts/gen_synthetic.py \
  --rows 75000 \
  --output-dir datasets/generated/ \
  --generate-batches \
  --run-quality-checks

# Quick test (1k transactions, no validation)
python3 scripts/gen_synthetic.py \
  --rows 1000 \
  --output-dir datasets/test/
```

### Output

The script generates:
- `merchants.csv` - 8k merchant database
- `transactions_train.csv` - Training data (70%)
- `transactions_val.csv` - Validation data (15%)
- `transactions_test.csv` - Test data (15%)
- `quality_report.txt` - Quality metrics (if `--run-quality-checks`)
- `batches/` - Demo batches (if `--generate-batches`)

### CLI Options

```
--rows INT              Number of transactions (default: 75000)
--seed INT              Random seed (default: 42)
--noise {low,med,high}  Noise level (default: medium)
--train-split FLOAT     Training proportion (default: 0.7)
--val-split FLOAT       Validation proportion (default: 0.15)
--output-dir PATH       Output directory
--generate-batches      Create 12 demo batches
--run-quality-checks    Run baseline classifier (requires scikit-learn)
--taxonomy-path PATH    Custom taxonomy file
```

### Examples

**High noise dataset for robustness testing:**
```bash
python3 scripts/gen_synthetic.py \
  --rows 50000 \
  --noise high \
  --output-dir datasets/high_noise/
```

**Custom split for production:**
```bash
python3 scripts/gen_synthetic.py \
  --rows 100000 \
  --train-split 0.8 \
  --val-split 0.1 \
  --output-dir datasets/production/
```

**Reproducible generation:**
```bash
python3 scripts/gen_synthetic.py \
  --seed 42 \
  --rows 75000
```

### Troubleshooting

**"No module named 'numpy'":**
```bash
pip install numpy
```

**"No module named 'sklearn'":**
Either install:
```bash
pip install scikit-learn
```
Or skip quality checks:
```bash
python3 scripts/gen_synthetic.py --rows 1000  # without --run-quality-checks
```

**Low baseline F1 score:**
- Reduce noise: `--noise low`
- Increase data: `--rows 150000`
- Check `quality_report.txt` for class confusion

## Other Scripts

### Benchmarking

**HTTP Benchmark:**
```bash
./scripts/bench_http.sh
```

Tests API throughput and latency.

### Evaluation

**Run Evaluation:**
```bash
./scripts/run_eval.sh
```

Runs comprehensive model evaluation on test set.

## Documentation

For detailed information:
- [Synthetic Data Guide](../docs/SYNTHETIC_DATA.md) - Generation process, API samples
- [Dataset Card](../datasets/generated/DATASET_CARD.md) - Dataset documentation
- [Datasets README](../datasets/README.md) - Dataset overview

## Support

For issues:
- Check [GitHub Issues](repository-url)
- Review documentation in `docs/`
- Contact via hackathon Slack

