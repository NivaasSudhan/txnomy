"""
Utility functions for text processing.
"""
import re


def normalize_merchant_name(name: str) -> str:
    """
    Normalize merchant name for consistent matching.
    
    Transformations:
    - Lowercase
    - Strip whitespace
    - Remove common prefixes (POS, DEBIT, CREDIT, UPI)
    - Remove special characters
    
    Examples:
        "STARBUCKS COFFEE" → "starbucks coffee"
        "UPI-PAYTM-STARBUCKS" → "starbucks"
        "  Starbucks  " → "starbucks"
    
    Args:
        name: Raw merchant name from transaction
    
    Returns:
        Normalized name for matching
    """
    if not name:
        return ""
    
    # Lowercase
    name = name.lower()
    
    # Remove common transaction prefixes
    prefixes = ['upi-', 'upi/', 'upi ', 'pos-', 'pos/', 'pos ', 'debit-', 'debit ', 'credit-', 'credit ', 'payment-', 'payment ']
    for prefix in prefixes:
        if name.startswith(prefix):
            name = name[len(prefix):]
    
    # Remove special characters (keep alphanumeric and spaces)
    name = re.sub(r'[^a-z0-9\s]', ' ', name)
    
    # Collapse multiple spaces
    name = re.sub(r'\s+', ' ', name)
    
    # Strip leading/trailing whitespace
    name = name.strip()
    
    return name


def extract_merchant_from_description(description: str) -> str:
    """
    Extract likely merchant name from full transaction description.
    
    CRITICAL FIX: For UPI transactions, prioritize UPI ID as merchant identifier.
    This ensures that "UPI-987654@paytm-Rs 1200-Grocery Store" uses "987654@paytm"
    as the merchant identifier, not "grocery store", so future transactions with
    the same UPI ID (without description) can be matched.
    
    Examples:
        "UPI-987654@paytm-Rs 1200-Grocery Store" → "987654@paytm" (UPI ID)
        "UPI Dr to 762176@okicici, Rs 170.47" → "762176@okicici" (UPI ID)
        "STARBUCKS SEATTLE WA" → "starbucks seattle wa" (no UPI, use description)
        "Rs 770.28 sent to 452242@okaxis" → "452242@okaxis" (UPI ID)
    
    Args:
        description: Full transaction string
    
    Returns:
        Extracted merchant name (UPI ID if found, otherwise normalized description)
    """
    # CRITICAL: Extract UPI ID first (for "The Moat" - merchant learning)
    from ml_common.utils.extractors import extract_merchant_identifier
    upi_id = extract_merchant_identifier(description)
    
    if upi_id:
        # For UPI transactions, use UPI ID as merchant identifier
        # This ensures future transactions with same UPI ID (without description) can be matched
        return upi_id.lower()
    
    # For non-UPI transactions, normalize the whole description
    # Later, NER will extract the actual merchant entity
    return normalize_merchant_name(description)

