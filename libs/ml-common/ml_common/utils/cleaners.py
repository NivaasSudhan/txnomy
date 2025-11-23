"""
UPI Transaction Cleaning Utility
Removes noise from Indian UPI transaction strings to improve ML classification accuracy.
"""
import re
from typing import Optional


def clean_upi_transaction(text: str, remove_ids: bool = True) -> str:
    """
    Clean UPI transaction string by removing noise, prefixes, and normalizing separators.
    
    Logic:
    1. Remove UPI handles (e.g., rahul@okhdfc, 762176@okicici)
    2. Remove junk prefixes (UPI-, Txn to, MBK/, etc.)
    3. Remove IDs (Ref numbers, TXN IDs, etc.)
    4. Replace separators (-, /, _) with whitespace
    5. Replace dots (.) with space
    6. Strip extra whitespace
    7. Fallback: If result is empty or only numbers/symbols, return original
    
    Args:
        text: Raw transaction string
        remove_ids: If True, remove UPI handles and mobile numbers (default: True)
    
    Returns:
        Cleaned transaction string
    """
    if not text:
        return text
    
    original_text = text
    cleaned = text
    
    # Step 1: Remove UPI handles and mobile numbers (if remove_ids=True)
    # Do this BEFORE prefix removal to preserve meaningful prefixes
    if remove_ids:
        # Pattern: word chars, dots, dashes @ word chars, dots, dashes
        # Examples: rahul@okhdfc, 762176@okicici, user@ybl
        upi_handle_pattern = re.compile(r'[\w\.-]+@[\w\.-]+', re.IGNORECASE)
        cleaned = upi_handle_pattern.sub('', cleaned)
        
        # Remove Indian mobile numbers (10 digits starting with 6-9)
        # Pattern: \b[6-9]\d{9}\b (word boundary, starts with 6-9, followed by 9 digits)
        mobile_pattern = re.compile(r'\b[6-9]\d{9}\b')
        cleaned = mobile_pattern.sub('', cleaned)
    
    # Step 2: Remove junk prefixes and gateway names
    # Remove common UPI prefixes at the start
    prefix_patterns = [
        r'^UPI[-/]',           # UPI- or UPI/
        r'^UPI\s+Dr\s+to\s+',  # UPI Dr to
        r'^Txn\s+to\s+',       # Txn to
        r'^MBK/',              # MBK/
        r'^MBK\s+',            # MBK (space)
        r'^POS/',              # POS/
        r'^POS\s+',            # POS (space)
        r'^Paid\s+to\s+',      # Paid to
        r'^Payment\s+to\s+',   # Payment to (keep this, remove standalone Payment below)
        r'^Debited\s+',        # Debited
        r'^Payment\s+(?!to)',  # Payment (but not "Payment to")
    ]
    
    for pattern in prefix_patterns:
        cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
    
    # Remove gateway names (PAYTM, RAZORPAY, PAYU, BILLDESK) - anywhere in string
    gateway_pattern = re.compile(r'\b(PAYTM|RAZORPAY|PAYU|BILLDESK)\b', re.IGNORECASE)
    cleaned = gateway_pattern.sub('', cleaned)
    
    # Step 3: Remove IDs and reference numbers
    # Remove "Ref" or "Ref no" followed by digits
    ref_pattern = re.compile(r'\bRef\s*(?:no|No)?\s*\d{6,}', re.IGNORECASE)
    cleaned = ref_pattern.sub('', cleaned)
    
    # Remove "TXN ID" or "TXN" followed by digits
    txn_pattern = re.compile(r'\bTXN\s*(?:ID|id)?\s*\d{6,}', re.IGNORECASE)
    cleaned = txn_pattern.sub('', cleaned)
    
    # Remove "UTR" followed by digits
    utr_pattern = re.compile(r'\bUTR\s+\d{6,}', re.IGNORECASE)
    cleaned = utr_pattern.sub('', cleaned)
    
    # Remove mixed alphanumeric IDs (e.g., Q34958, ABC123)
    mixed_id_pattern = re.compile(r'\b[A-Z]\d{4,}|\b[A-Z]{2,}\d{3,}', re.IGNORECASE)
    cleaned = mixed_id_pattern.sub('', cleaned)
    
    # Remove sequences of >6 digits (transaction IDs, but keep amounts which are usually <6 digits or have Rs prefix)
    # Be careful: Don't remove amounts like "Rs 170.47"
    # Pattern: digits >6 in length, not preceded by "Rs" or currency symbols
    long_digit_pattern = re.compile(r'(?<!Rs\s)(?<!₹\s)(?<!\$)\b\d{7,}\b')
    cleaned = long_digit_pattern.sub('', cleaned)
    
    # Remove amounts (Rs 300, Rs. 300, ₹300) - optional, can be kept for context
    # For now, we'll keep amounts as they might be useful
    # amount_pattern = re.compile(r'\b(?:Rs|₹|\$)\s*[\d,]+\.?\d*', re.IGNORECASE)
    # cleaned = amount_pattern.sub('', cleaned)
    
    # Step 4: Remove "via UPI" and similar suffixes/connectors
    # Remove "of" before currency (e.g., "of Rs 109.12" -> "Rs 109.12")
    # Use word boundary to ensure "of" is a separate word
    cleaned = re.sub(r'\bof\s+(?=Rs|₹|\$)', '', cleaned, flags=re.IGNORECASE)
    
    suffix_patterns = [
        r'\s+via\s+UPI\b',
    ]
    
    for pattern in suffix_patterns:
        cleaned = re.sub(pattern, ' ', cleaned, flags=re.IGNORECASE)
    
    # Remove commas before amounts or at word boundaries
    cleaned = re.sub(r',\s*(?=Rs|₹|\$)', ' ', cleaned)  # Comma before currency
    cleaned = re.sub(r',\s+', ' ', cleaned)  # Other commas
    
    # Step 5: Replace separators with whitespace
    # Replace dashes, slashes, underscores with space
    cleaned = re.sub(r'[-/_]', ' ', cleaned)
    
    # Step 6: Replace dots with space, but preserve dots in amounts (Rs 109.12)
    # First, protect amount patterns
    amount_pattern = re.compile(r'\b(?:Rs|₹|\$)\s*[\d,]+\.\d+', re.IGNORECASE)
    amounts = amount_pattern.findall(cleaned)
    # Replace dots temporarily with placeholder
    cleaned = amount_pattern.sub(lambda m: m.group(0).replace('.', '__DOT__'), cleaned)
    # Replace remaining dots with space
    cleaned = re.sub(r'\.', ' ', cleaned)
    # Restore dots in amounts
    for amount in amounts:
        cleaned = cleaned.replace(amount.replace('.', '__DOT__'), amount)
    
    # Step 7: Normalize whitespace
    # Replace multiple spaces with single space
    cleaned = re.sub(r'\s+', ' ', cleaned)
    # Strip leading/trailing whitespace
    cleaned = cleaned.strip()
    
    # Step 8: Fallback - if result is empty or only numbers/symbols, return original
    if not cleaned:
        # Empty result - always return original as fallback
        return original_text
    
    # Check if cleaned text has any alphabetic characters
    has_alpha = bool(re.search(r'[A-Za-z]', cleaned))
    if not has_alpha:
        # Only numbers/symbols - return original as fallback
        return original_text
    
    return cleaned

