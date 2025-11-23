"""
TXNomy API Serializers
Pydantic-style validation for request/response schemas.
"""
from rest_framework import serializers
from .models import Batch, Feedback


class ClassifyRequestSerializer(serializers.Serializer):
    """Request schema for single transaction classification."""
    transaction_string = serializers.CharField(
        max_length=500,
        help_text="Raw transaction string (e.g., 'STARBUCKS SEATTLE WA')"
    )
    amount = serializers.DecimalField(
        max_digits=10,
        decimal_places=2,
        required=False,
        help_text="Transaction amount (optional, for context)"
    )
    merchant_hint = serializers.CharField(
        max_length=200,
        required=False,
        help_text="User-provided merchant name (optional)"
    )


class ClassifyResponseSerializer(serializers.Serializer):
    """Response schema for classification result."""
    id = serializers.CharField(help_text="Transaction identifier")
    transaction_string = serializers.CharField()
    category = serializers.CharField(help_text="Predicted category")
    confidence = serializers.FloatField(help_text="Confidence score (0-1)")
    needs_feedback = serializers.BooleanField(
        help_text="True if confidence < FEEDBACK_THRESHOLD, triggers user feedback"
    )
    reasons = serializers.ListField(
        child=serializers.CharField(),
        help_text="Explainability reasons for this classification"
    )
    sub_category = serializers.CharField(required=False)
    source = serializers.CharField(
        required=False,
        help_text="Classification source: KNOWN_ID, STATIC_MAP, CROWD_TEXT, MODEL_PREDICTION, or pattern_rule"
    )
    merchant_clean_name = serializers.CharField(
        required=False,
        help_text="Cleaned merchant name (after UPI cleaning)"
    )
    merchant_identifier = serializers.CharField(
        required=False,
        help_text="Merchant identifier (UPI ID or mobile number) if found"
    )


class BatchSubmitRequestSerializer(serializers.Serializer):
    """Request schema for batch submission."""
    transactions = serializers.ListField(
        child=serializers.DictField(),
        help_text="List of transaction objects to classify"
    )


class BatchSubmitResponseSerializer(serializers.Serializer):
    """Response schema for batch submission."""
    batch_id = serializers.CharField()
    status = serializers.CharField()
    total_transactions = serializers.IntegerField()


class BatchStatusResponseSerializer(serializers.Serializer):
    """Response schema for batch status."""
    batch_id = serializers.CharField()
    status = serializers.CharField()
    total_transactions = serializers.IntegerField()
    processed_transactions = serializers.IntegerField()
    summary = serializers.DictField(required=False)
    metrics = serializers.DictField(required=False)


class FeedbackRequestSerializer(serializers.Serializer):
    """Request schema for user feedback."""
    transaction_id = serializers.CharField(required=False, allow_blank=True, help_text="Transaction identifier (generated if not provided)")
    predicted_category = serializers.CharField()
    corrected_category = serializers.CharField(required=False, allow_null=True)
    confidence = serializers.FloatField()
    accepted = serializers.BooleanField()
    user_id = serializers.CharField(required=False, allow_null=True, help_text="User identifier for reputation tracking")
    transaction_string = serializers.CharField(required=False, help_text="Original transaction text")
    user_confidence = serializers.FloatField(required=False, default=1.0, help_text="User's confidence in correction")
    
    def validate(self, data):
        """Generate transaction_id if not provided."""
        if not data.get('transaction_id'):
            import uuid
            # Generate a transaction ID based on transaction_string hash or UUID
            transaction_string = data.get('transaction_string', '')
            if transaction_string:
                import hashlib
                # Create a deterministic ID from transaction string
                hash_obj = hashlib.md5(transaction_string.encode())
                data['transaction_id'] = f"txn_{hash_obj.hexdigest()[:16]}"
            else:
                # Fallback to UUID if no transaction string
                data['transaction_id'] = f"txn_{str(uuid.uuid4())[:8]}"
        return data


class FeedbackResponseSerializer(serializers.Serializer):
    """Response schema for feedback submission."""
    accepted = serializers.BooleanField()
    message = serializers.CharField()

