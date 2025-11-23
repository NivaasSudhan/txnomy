# TXNomy Classifier Service

# This will make sure the app is always imported when
# Django starts so that shared_task will use this app.
try:
    from api.celery import app as celery_app
    __all__ = ('celery_app',)
except ImportError:
    # Celery not configured yet (e.g., during collectstatic)
    __all__ = ()

