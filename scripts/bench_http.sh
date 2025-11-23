#!/bin/bash
# TXNomy HTTP Benchmarking Script
# Measures API throughput and latency

set -e

echo "TXNomy HTTP Benchmarking"
echo "========================"
echo ""

API_BASE="${API_BASE:-http://localhost:8000}"
ENDPOINT="${API_BASE}/api/v1/classify/"

# Check if hey is installed
if ! command -v hey &> /dev/null; then
    echo "Error: 'hey' is not installed"
    echo ""
    echo "Install with:"
    echo "  macOS: brew install hey"
    echo "  Go: go install github.com/rakyll/hey@latest"
    echo ""
    echo "Alternative: Use autocannon (npm install -g autocannon)"
    exit 1
fi

# TODO: Implement actual benchmarking
echo "TODO: Run HTTP load tests"
echo ""
echo "Example commands:"
echo ""
echo "# Basic load test (100 requests, 10 concurrent)"
echo "hey -n 100 -c 10 -m POST -H 'Content-Type: application/json' \\"
echo "  -d '{\"transaction_string\":\"STARBUCKS SEATTLE WA\"}' \\"
echo "  ${ENDPOINT}"
echo ""
echo "# Sustained load (1000 requests, 50 concurrent)"
echo "hey -n 1000 -c 50 -m POST -H 'Content-Type: application/json' \\"
echo "  -d '{\"transaction_string\":\"AMAZON.COM SEATTLE WA\"}' \\"
echo "  ${ENDPOINT}"
echo ""
echo "# Alternative with autocannon:"
echo "autocannon -c 10 -d 30 -m POST \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -b '{\"transaction_string\":\"UBER TRIP SF\"}' \\"
echo "  ${ENDPOINT}"
echo ""
echo "Expected metrics to report:"
echo "- Throughput: requests/second"
echo "- Latency: p50, p95, p99 (milliseconds)"
echo "- Error rate: percentage"
echo ""
echo "For hackathon: Include benchmark results in docs/BENCHMARKS.md"

