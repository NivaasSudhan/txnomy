"""
WSGI config for TXNomy classifier service.
"""

import os
import sys
from pathlib import Path

# Add libs to Python path BEFORE Django loads (critical for imports)
# wsgi.py is at: apps/svc-classifier/classifier/wsgi.py
# libs are at: libs/ml-common and libs/txnomy-classifier
BASE_DIR = Path(__file__).resolve().parent.parent  # apps/svc-classifier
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

from django.core.wsgi import get_wsgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')

application = get_wsgi_application()

