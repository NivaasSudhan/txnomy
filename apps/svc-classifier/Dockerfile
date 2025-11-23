# TXNomy Classifier Service Dockerfile
# Multi-stage build for hackathon prototype

FROM python:3.11-slim as base

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    postgresql-client \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Copy ONLY requirements.txt first (better layer caching)
COPY apps/svc-classifier/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then copy libs and install (separate layer for better caching)
COPY libs/ml-common /app/libs/ml-common
RUN pip install -e /app/libs/ml-common

COPY libs/txnomy-classifier /app/libs/txnomy-classifier
RUN pip install -e /app/libs/txnomy-classifier

# Create models directory structure
RUN mkdir -p /app/models

# Copy only fine-tuned models (479MB + 479MB = ~958MB)
# These are needed for demo accuracy (copied before app code for better caching)
COPY models/model_robust_v1 /app/models/model_robust_v1
COPY models/txnomy-fin-v1 /app/models/txnomy-fin-v1

# Finally copy application code (changes most frequently)
COPY apps/svc-classifier /app

# Make entrypoint executable
RUN chmod +x /app/entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["python", "manage.py", "runserver", "0.0.0.0:8000"]

