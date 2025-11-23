#!/bin/bash
# TXNomy Evaluation Script
# Runs classification on test set and generates metrics report

set -e

echo "TXNomy Evaluation Script"
echo "========================"
echo ""

# TODO: Implement actual evaluation pipeline
# 1. Load test dataset
# 2. Run classification on all transactions
# 3. Compare predictions with ground truth
# 4. Calculate metrics (macro F1, per-class F1, accuracy)
# 5. Generate confusion matrix
# 6. Write results to out/metrics.json
# 7. Generate out/confusion_matrix.png

echo "TODO: Implement evaluation pipeline"
echo ""
echo "Steps to implement:"
echo "1. python scripts/evaluate.py --dataset datasets/samples/test.csv"
echo "2. Calculate metrics using libs/ml-common/ml_common/metrics.py"
echo "3. Generate confusion matrix visualization"
echo "4. Save results:"
echo "   - out/metrics.json (numeric metrics)"
echo "   - out/confusion_matrix.png (visualization)"
echo "   - out/per_class_report.txt (detailed per-class metrics)"
echo ""
echo "Expected output format in metrics.json:"
echo "{"
echo "  \"macro_f1\": 0.92,"
echo "  \"accuracy\": 0.93,"
echo "  \"per_class_f1\": { ... },"
echo "  \"precision\": 0.91,"
echo "  \"recall\": 0.93"
echo "}"
echo ""
echo "For hackathon demo: Use the provided sample data"
echo "Ensure macro F1 >= 0.90 for the demonstration"

