#!/bin/bash
# Setup script for NER training environment

set -e

echo "Setting up NER training environment..."

# Navigate to project root
cd "$(dirname "$0")/.."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip --quiet

# Install training dependencies
echo "Installing training dependencies..."
pip install pandas numpy --quiet
pip install transformers torch datasets --quiet
pip install onnx onnxruntime --quiet

# Install app dependencies
echo "Installing app dependencies..."
if [ -f "apps/svc-classifier/requirements.txt" ]; then
    pip install -r apps/svc-classifier/requirements.txt --quiet
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "To use the environment:"
echo "  source venv/bin/activate"
echo ""
echo "Then you can run:"
echo "  python3 scripts/train_ner.py --help"
echo "  python3 scripts/test_ner_real_data.py --examples"
echo "  python3 scripts/tune_confidence_thresholds.py"

