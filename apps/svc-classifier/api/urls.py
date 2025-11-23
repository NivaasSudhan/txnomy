"""
TXNomy API URL Configuration
"""
from django.urls import path
from . import views

urlpatterns = [
    # Health check
    path('health/', views.health_check, name='health_check'),
    
    # Classification endpoints
    path('classify/', views.classify_transaction, name='classify_transaction'),
    
    # Batch processing endpoints
    path('batch/submit/', views.submit_batch, name='submit_batch'),
    path('batch/list/', views.batch_list, name='batch_list'),
    path('batch/<str:batch_id>/status/', views.batch_status, name='batch_status'),
    path('batch/<str:batch_id>/stream/', views.batch_stream, name='batch_stream'),
    # Export endpoint - must come before other batch/<id>/ paths to avoid conflicts
    path('batch/<str:batch_id>/export/', views.export_batch_results, name='export_batch_results'),
    
    # Export endpoints
    path('export/csv/', views.export_transactions_csv, name='export_transactions_csv'),
    path('export/json/', views.export_transactions_json, name='export_transactions_json'),
    
    # Feedback endpoint
    path('feedback/', views.submit_feedback, name='submit_feedback'),
    
    # Taxonomy endpoints
    path('taxonomy/categories/', views.taxonomy_categories, name='taxonomy_categories'),
]

