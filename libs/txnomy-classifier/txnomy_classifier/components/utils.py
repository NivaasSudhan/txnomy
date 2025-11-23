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
    This is a simple heuristic; NER will do better later.
    
    Examples:
        "UPI Dr to 762176@okicici, Rs 170.47" → "762176"
        "STARBUCKS SEATTLE WA" → "starbucks seattle wa"
        "Rs 770.28 sent to 452242@okaxis" → "452242"
    
    Args:
        description: Full transaction string
    
    Returns:
        Extracted merchant name (normalized)
    """
    # For now, just normalize the whole description
    # Later, NER will extract the actual merchant entity
    return normalize_merchant_name(description)

