"""
Merchant Identifier Extraction Utility
Extracts UPI IDs and mobile numbers from transaction strings for "The Moat" lookup.
"""
import re
from typing import Optional


def extract_merchant_identifier(text: str) -> Optional[str]:
    """
    Extract merchant identifier (UPI ID or mobile number) from transaction string.
    
    Priority:
    1. UPI handle (e.g., user@ybl, 762176@okicici) - highest priority
    2. Indian mobile number (10 digits starting with 6-9) - fallback
    
    Returns the first strong identifier found, normalized to lowercase.
    Returns None if no identifier found.
    
    Args:
        text: Transaction string
    
    Returns:
        Merchant identifier (UPI ID or mobile number) in lowercase, or None
    """
    if not text:
        return None
    
    # Pattern 1: UPI handle - more precise pattern
    # Format: identifier@domain where:
    #   - identifier: alphanumeric, dots, underscores (no hyphens to avoid matching across dashes)
    #   - domain: lowercase letters only (ybl, okhdfc, okicici, gpay, paytm, etc.)
    # Examples: rahul@okhdfc, 762176@okicici, user@ybl, test_merchant@ybl
    # This pattern avoids matching across dashes in strings like "UPI-PAYTM-Q34958-test@ybl-HYD"
    # We look for patterns like: word_chars@domain (where domain is lowercase letters)
    upi_pattern = re.compile(r'\b([\w\._]+)@([a-z]{2,})\b', re.IGNORECASE)
    upi_match = upi_pattern.search(text)
    
    if upi_match:
        # Return the full UPI ID in lowercase
        identifier = upi_match.group(1)
        domain = upi_match.group(2).lower()
        upi_id = f"{identifier}@{domain}"
        return upi_id.lower()
    
    # Pattern 2: Indian mobile number - 10 digits starting with 6-9
    # Pattern: \b[6-9]\d{9}\b (word boundary, starts with 6-9, followed by 9 digits)
    mobile_pattern = re.compile(r'\b[6-9]\d{9}\b')
    mobile_match = mobile_pattern.search(text)
    
    if mobile_match:
        return mobile_match.group(0)
    
    return None

