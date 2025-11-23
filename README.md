# TXNomy - Privacy-First Transaction Classification System

**TXNomy** is a privacy-first, AI-powered transaction classification system that converts messy UPI/bank transaction descriptions into clear, explainable categories. It learns from community feedback to build merchant-level intelligence while never persisting user history.

## 🚀 Quick Start

### Prerequisites

- **Docker** (version 20.10 or higher)
- **Docker Compose** (version 2.0 or higher)

```bash
docker --version
docker compose version
```

### Start the Application

```bash
# Clone the repository
git clone <repository-url>
cd txnomy

# Start all services
cd infra
docker compose up
```

**First time?** The initial build takes a few minutes. Subsequent starts are faster (60-90 seconds).

### Access the Application

Once services are running:

- **Batch UI**: http://localhost:3000
- **API**: http://localhost:8000
- **API Health**: http://localhost:8000/api/v1/health/

### Stop the Application

```bash
docker compose down
```

To remove all data (database, volumes):
```bash
docker compose down -v
```

## 🎯 What is TXNomy?

TXNomy is a **privacy-first transaction taxonomy** that:

- **Never persists user history** - All classification happens on-demand
- **Learns from community feedback** - One user's correction helps everyone
- **Fast path classification** - Known merchants classified in <140ms
- **Explainable AI** - Clear reasons for every classification decision
- **Self-improving** - Gets better with more community feedback

### The Moat: Community Learning

TXNomy's competitive advantage is its **community-sourced merchant intelligence**:

1. **Cold-start**: Unknown merchant → Low confidence → User provides feedback
2. **Learning**: System updates merchant profile and VectorDB embeddings
3. **Fast path**: Same merchant → High confidence → Instant classification (<140ms)
4. **Privacy**: No user history stored, only merchant-level consensus

This creates a **network effect**: More users = Better accuracy = More value for everyone.

## ✨ Key Features

### 1. Fast Path Classification
- Known merchants classified instantly (<140ms P50)
- Redis caching for merchant profiles
- Static merchant map for popular brands

### 2. Explainable AI
- Confidence scores (0-1) for every classification
- Human-readable reason codes
- Evidence citations from VectorDB

### 3. Human-in-the-Loop (HITL) Feedback
- Users can approve or correct classifications
- Feedback updates merchant consensus
- Reputation system weights user contributions

### 4. Batch Processing
- Process thousands of transactions asynchronously
- Real-time progress tracking via SSE
- Export results as CSV/JSON

### 5. Hot-Reloadable Taxonomy
- Edit `libs/ml-common/ml_common/taxonomy.json`
- Reload without restarting services
- Changes apply immediately

## 🔌 API Examples

### Classify Single Transaction

```bash
curl -X POST http://localhost:8000/api/v1/classify/ \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_string": "STARBUCKS SEATTLE WA",
    "amount": 4.95
  }'
```

**Response:**
```json
{
  "id": "txn-123",
  "transaction_string": "STARBUCKS SEATTLE WA",
  "category": "Food & Dining",
  "confidence": 0.95,
  "needs_feedback": false,
  "reasons": [
    "Matched category pattern for 'Food & Dining'",
    "Known merchant: STARBUCKS"
  ],
  "source": "STATIC_MAP"
}
```

### Submit Feedback

```bash
curl -X POST http://localhost:8000/api/v1/feedback/ \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "txn-123",
    "transaction_string": "STARBUCKS SEATTLE WA",
    "predicted_category": "Food & Dining",
    "corrected_category": "Food & Dining",
    "confidence": 0.95,
    "accepted": true,
    "user_id": "user_1"
  }'
```

### Submit Batch

```bash
curl -X POST http://localhost:8000/api/v1/batch/submit/ \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [
      {"transaction_string": "STARBUCKS SEATTLE WA", "amount": 4.95},
      {"transaction_string": "AMAZON PRIME", "amount": 12.99}
    ]
  }'
```

## 🏗️ Architecture

```
┌─────────────┐
│   User      │
└──────┬──────┘
       │
       ▼
┌─────────────────┐     ┌──────────────┐
│  Fast Path      │────▶│   Redis      │
│  (Cache Hit)    │     │   Cache      │
└─────────────────┘     └──────────────┘
       │
       │ (Cache Miss)
       ▼
┌─────────────────┐     ┌──────────────┐
│  Hybrid         │────▶│  PostgreSQL │
│  Classifier     │     │  + pgvector │
└─────────────────┘     └──────────────┘
       │
       ├─▶ Pattern Rules
       ├─▶ Keyword Matching
       ├─▶ NER Extraction
       ├─▶ Semantic RAG (VectorDB)
       └─▶ Ensemble Fusion
       │
       ▼
┌─────────────────┐
│  Classification │
│  + Explainability│
└─────────────────┘
       │
       ▼
┌─────────────────┐     ┌──────────────┐
│  User Feedback   │────▶│  Community   │
│  (HITL)         │     │  Learning    │
└─────────────────┘     └──────────────┘
```

### Components

1. **Fast Path Classifier**: Checks Redis cache and PostgreSQL for known merchants
2. **Hybrid Classifier**: Multi-layer ML pipeline (Pattern → Keyword → NER → Semantic)
3. **VectorDB**: pgvector for semantic similarity search (V_MER, V_DESC, V_TAX)
4. **Feedback Processor**: Trust-weighted consensus building
5. **Vector Manager**: Incremental updates to embeddings

## 📊 Performance

- **Fast Path**: ≤140ms P50 (known merchants)
- **Hybrid Path**: ≤220ms P50 (unknown merchants)
- **Batch Processing**: 1000 transactions in <30s
- **Accuracy**: Macro F1 ≥ 0.88 (target)

## 🔧 Services

When you run `docker compose up`, these services start:

- **PostgreSQL** (port 5432): Database with pgvector extension
- **Redis** (port 6379): Caching and Celery broker
- **Django API** (port 8000): REST API backend
- **Celery Worker**: Async batch processing
- **React Batch UI** (port 3000): Frontend interface

## 🐛 Troubleshooting

### Services won't start

**Port conflicts**: Check if ports are already in use
```bash
lsof -i :3000
lsof -i :8000
lsof -i :5432
```

**Insufficient resources**: Ensure Docker has 4GB+ memory

**Check logs**:
```bash
docker compose logs api
docker compose logs batch-ui
```

### Database connection errors

- Wait for PostgreSQL healthcheck to pass (automatic)
- Verify postgres service is healthy: `docker compose ps`

### First request is very slow

**This is normal!** ML models load on first request (lazy loading):
- First request: 10-30 seconds (downloading models from HuggingFace)
- Subsequent requests: <200ms
- Models stay in memory for all requests

### Frontend not connecting to API

- Ensure API service is running: `docker compose ps`
- Check API health: http://localhost:8000/api/v1/health/
- Verify nginx proxy configuration

### Docker build context is large

The build context is optimized to exclude:
- `venv/` (1.3GB) - Docker builds its own Python environment
- `models/ner_weak_ner/` (4.6GB) - Not needed
- `models/sentence-transformers/` (479MB) - Cached downloads, not needed
- `datasets/` (77MB) - Not needed at build time

Only fine-tuned models (`model_robust_v1`, `txnomy-fin-v1`) are included.

## 📚 Documentation

- **PRD.md**: Product Requirements Document
- **docs/BENCHMARKS.md**: Performance benchmarks
- **docs/EVALUATION.md**: Evaluation methodology and metrics

## 🛠️ Development

### Local Development (without Docker)

```bash
# Start PostgreSQL and Redis
docker compose up postgres redis

# Start Django API
cd apps/svc-classifier
python manage.py migrate
python manage.py runserver

# Start Batch UI
cd apps/batch-ui
npm install
npm run dev
```

### Rebuild Services

```bash
# Rebuild all services
docker compose build

# Rebuild specific service
docker compose build batch-ui
docker compose build api
```

## 📝 License

MIT License - See LICENSE file for details
