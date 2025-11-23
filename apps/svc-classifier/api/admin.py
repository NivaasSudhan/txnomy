"""
TXNomy API Admin
Register models for Django admin interface.
"""
from django.contrib import admin
from .models import Batch, Feedback


@admin.register(Batch)
class BatchAdmin(admin.ModelAdmin):
    list_display = ['batch_id', 'status', 'total_transactions', 'processed_transactions', 'created_at']
    list_filter = ['status', 'created_at']
    search_fields = ['batch_id']
    readonly_fields = ['created_at', 'updated_at']


@admin.register(Feedback)
class FeedbackAdmin(admin.ModelAdmin):
    list_display = ['transaction_id', 'predicted_category', 'corrected_category', 'accepted', 'created_at']
    list_filter = ['accepted', 'created_at']
    search_fields = ['transaction_id', 'predicted_category']
    readonly_fields = ['created_at']

