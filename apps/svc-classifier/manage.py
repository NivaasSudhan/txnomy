#!/usr/bin/env python
"""Django's command-line utility for administrative tasks."""
import os
import sys
from pathlib import Path

# Add libs to Python path BEFORE Django loads (critical for imports)
# manage.py is at: apps/svc-classifier/manage.py
# libs are at: libs/ml-common and libs/txnomy-classifier
BASE_DIR = Path(__file__).resolve().parent  # apps/svc-classifier
REPO_ROOT = BASE_DIR.parent.parent  # repo root
LIBS_DIR = REPO_ROOT / 'libs'
if LIBS_DIR.exists():
    sys.path.insert(0, str(LIBS_DIR))
    sys.path.insert(0, str(LIBS_DIR / 'ml-common'))
    sys.path.insert(0, str(LIBS_DIR / 'txnomy-classifier'))
# Also add /app/libs for Docker (where libs are copied)
DOCKER_LIBS = Path('/app/libs')
if DOCKER_LIBS.exists():
    sys.path.insert(0, str(DOCKER_LIBS))
    sys.path.insert(0, str(DOCKER_LIBS / 'ml-common'))
    sys.path.insert(0, str(DOCKER_LIBS / 'txnomy-classifier'))

def main():
    """Run administrative tasks."""
    os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "Couldn't import Django. Are you sure it's installed and "
            "available on your PYTHONPATH environment variable? Did you "
            "forget to activate a virtual environment?"
        ) from exc
    execute_from_command_line(sys.argv)


if __name__ == '__main__':
    main()

