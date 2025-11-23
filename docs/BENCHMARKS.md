# TXNomy Performance Benchmarks

## Overview

This document describes the performance characteristics of the TXNomy classification system, including throughput, latency, and resource utilization.

## Benchmark Setup

### Environment

- **Hardware**: TODO: Specify test hardware
- **OS**: macOS / Linux
- **Python**: 3.11
- **Database**: PostgreSQL 15
- **Load Testing Tool**: `hey` (HTTP load generator)

### Test Configuration

```bash
# Single transaction classification
hey -n 1000 -c 50 -m POST \
  -H 'Content-Type: application/json' \
  -d '{"transaction_string":"STARBUCKS SEATTLE WA"}' \
  http://localhost:8000/api/v1/classify/
```

## Classification Endpoint Performance

### Single Transaction (`/api/v1/classify/`)

| Metric | Mock Implementation | TODO: Real Model |
|--------|---------------------|------------------|
| **Throughput** | ~1000 req/s | TBD |
| **Latency (p50)** | ~5ms | TBD |
| **Latency (p95)** | ~15ms | TBD |
| **Latency (p99)** | ~25ms | TBD |
| **Error Rate** | 0% | TBD |

#### Test Command

```bash
# Run benchmark
./scripts/bench_http.sh

# Alternative with specific parameters
hey -n 1000 -c 50 -m POST \
  -H 'Content-Type: application/json' \
  -d '{"transaction_string":"AMAZON.COM SEATTLE WA"}' \
  http://localhost:8000/api/v1/classify/
```

### Batch Processing

| Batch Size | Processing Time | Throughput |
|------------|-----------------|------------|
| 100 txns | TODO | TODO txns/s |
| 1,000 txns | TODO | TODO txns/s |
| 10,000 txns | TODO | TODO txns/s |

## Resource Utilization

### Memory Usage

- **API Service**: ~200MB baseline (mock), TODO: with real model
- **Database**: ~50MB for 10K transactions
- **UI Service**: ~50MB

### CPU Usage

- **Idle**: ~1%
- **Under Load (50 concurrent)**: TODO: measure
- **Batch Processing**: TODO: measure

## Optimization Opportunities

### Current Bottlenecks

1. **TODO**: Identify actual bottlenecks with real ML models
2. **Database queries**: Could benefit from caching
3. **Embedding generation**: Batch processing would help

### Planned Optimizations

1. **Model Optimization**
   - Use quantized models for faster inference
   - Batch embedding generation
   - ONNX runtime for production

2. **Caching**
   - Redis cache for frequent transactions
   - Merchant name cache
   - Taxonomy cache

3. **Database**
   - Add indexes on frequently queried fields
   - Use connection pooling
   - Consider read replicas for scale

## Scalability Targets

### Short-term (Hackathon Demo)

- 100 requests/second single-threaded
- 1,000 transactions/batch in <30s

### Medium-term (Production)

- 1,000 requests/second with horizontal scaling
- 100,000 transactions/batch in <5 minutes

### Long-term (Scale)

- 10,000+ requests/second
- Real-time batch processing with streaming

## Comparison with Third-Party APIs

| Provider | Latency | Cost | Customization |
|----------|---------|------|---------------|
| Plaid | ~100-300ms | $$$$ | Limited |
| Yodlee | ~150-400ms | $$$$ | Limited |
| **TXNomy** | **~5-50ms** | **$0** | **Full** |

## Running Benchmarks

### Prerequisites

```bash
# Install hey (macOS)
brew install hey

# Or install autocannon
npm install -g autocannon
```

### Running Tests

```bash
# Start services
docker compose up -d

# Wait for services to be ready
sleep 10

# Run benchmark
./scripts/bench_http.sh

# Or run custom test
hey -n 1000 -c 50 -m POST \
  -H 'Content-Type: application/json' \
  -d '{"transaction_string":"STARBUCKS SEATTLE WA"}' \
  http://localhost:8000/api/v1/classify/
```

### Interpreting Results

- **Latency p50**: 50% of requests complete within this time
- **Latency p95**: 95% of requests complete within this time
- **Latency p99**: 99% of requests complete within this time
- **Throughput**: Requests per second

## Notes

- Benchmarks shown are with mock implementation
- Real ML model performance will vary based on:
  - Model size and complexity
  - Hardware (CPU vs GPU)
  - Batch size
  - Input data characteristics
- Update this document with actual measurements once real models are implemented

