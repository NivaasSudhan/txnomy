#!/bin/bash
# Celery worker with auto-reload using watchdog
# Falls back to standard worker if watchdog not available

if command -v watchdog &> /dev/null; then
    # Use Celery's built-in reload if available
    celery -A api.celery worker --loglevel=info --concurrency=2 --reload
else
    # Fallback: standard worker (manual restart required)
    echo "Warning: watchdog not installed, auto-reload disabled"
    celery -A api.celery worker --loglevel=info --concurrency=2
fi

