"""
Seed known merchant profiles for tail categories.
This demonstrates the "crowd moat" - once a merchant is known, 
classification is near-100% accurate.

Run via: python manage.py shell < core/seed_known_merchants.py
Or: python manage.py shell
>>> exec(open('core/seed_known_merchants.py').read())
"""

from api.models import MerchantProfile
from core.utils import normalize_merchant_name

# Known merchants for tail categories with high confidence
KNOWN_MERCHANTS = [
    # Personal Care
    {'name': 'Lakme Salon', 'category': 'Personal Care', 'confidence': 0.98, 'votes': 50},
    {'name': 'Nykaa', 'category': 'Personal Care', 'confidence': 0.98, 'votes': 100},
    {'name': 'Purplle', 'category': 'Personal Care', 'confidence': 0.97, 'votes': 75},
    
    # Health
    {'name': 'Apollo Pharmacy', 'category': 'Health', 'confidence': 0.98, 'votes': 150},
    {'name': 'Apollo Hospitals', 'category': 'Health', 'confidence': 0.99, 'votes': 200},
    {'name': 'Fortis Hospitals', 'category': 'Health', 'confidence': 0.98, 'votes': 100},
    {'name': 'Max Hospital', 'category': 'Health', 'confidence': 0.98, 'votes': 80},
    {'name': 'Medplus', 'category': 'Health', 'confidence': 0.97, 'votes': 60},
    {'name': 'Netmeds', 'category': 'Health', 'confidence': 0.97, 'votes': 70},
    {'name': '1mg', 'category': 'Health', 'confidence': 0.97, 'votes': 80},
    {'name': 'Pharmeasy', 'category': 'Health', 'confidence': 0.97, 'votes': 65},
    {'name': 'Practo', 'category': 'Health', 'confidence': 0.96, 'votes': 50},
    
    # Travel
    {'name': 'Oyo Rooms', 'category': 'Travel', 'confidence': 0.98, 'votes': 120},
    {'name': 'Oyo', 'category': 'Travel', 'confidence': 0.98, 'votes': 100},
    {'name': 'Booking.com', 'category': 'Travel', 'confidence': 0.99, 'votes': 200},
    {'name': 'MakeMyTrip', 'category': 'Travel', 'confidence': 0.98, 'votes': 150},
    {'name': 'Goibibo', 'category': 'Travel', 'confidence': 0.98, 'votes': 100},
    {'name': 'IndiGo', 'category': 'Travel', 'confidence': 0.99, 'votes': 180},
    {'name': 'SpiceJet', 'category': 'Travel', 'confidence': 0.98, 'votes': 120},
    {'name': 'Vistara', 'category': 'Travel', 'confidence': 0.98, 'votes': 100},
    {'name': 'Air India', 'category': 'Travel', 'confidence': 0.98, 'votes': 90},
    {'name': 'IRCTC', 'category': 'Travel', 'confidence': 0.99, 'votes': 250},
    {'name': 'RedBus', 'category': 'Travel', 'confidence': 0.97, 'votes': 80},
    
    # Education
    {'name': 'Unacademy', 'category': 'Education', 'confidence': 0.98, 'votes': 100},
    {'name': 'Byju\'s', 'category': 'Education', 'confidence': 0.98, 'votes': 90},
    {'name': 'Vedantu', 'category': 'Education', 'confidence': 0.97, 'votes': 70},
    
    # Emerging
    {'name': 'WazirX', 'category': 'Emerging', 'confidence': 0.98, 'votes': 80},
    {'name': 'CoinDCX', 'category': 'Emerging', 'confidence': 0.98, 'votes': 70},
    {'name': 'Binance', 'category': 'Emerging', 'confidence': 0.99, 'votes': 150},
    {'name': 'Coinbase', 'category': 'Emerging', 'confidence': 0.98, 'votes': 100},
    
    # Housing (known rental platforms)
    {'name': 'Nobroker', 'category': 'Housing', 'confidence': 0.97, 'votes': 60},
    {'name': '99acres', 'category': 'Housing', 'confidence': 0.96, 'votes': 50},
    {'name': 'Magicbricks', 'category': 'Housing', 'confidence': 0.96, 'votes': 50},
]

def seed_known_merchants():
    """Seed known merchant profiles."""
    created_count = 0
    updated_count = 0
    
    for merchant_data in KNOWN_MERCHANTS:
        normalized = normalize_merchant_name(merchant_data['name'])
        
        merchant, created = MerchantProfile.objects.update_or_create(
            normalized_name=normalized,
            defaults={
                'merchant_name': merchant_data['name'],
                'consensus_category': merchant_data['category'],
                'confidence': merchant_data['confidence'],
                'vote_count': merchant_data['votes'],
            }
        )
        
        if created:
            created_count += 1
            print(f"✅ Created: {merchant_data['name']} → {merchant_data['category']}")
        else:
            updated_count += 1
            print(f"🔄 Updated: {merchant_data['name']} → {merchant_data['category']}")
    
    print(f"\n📊 Summary:")
    print(f"  Created: {created_count}")
    print(f"  Updated: {updated_count}")
    print(f"  Total known merchants: {MerchantProfile.objects.count()}")

if __name__ == '__main__':
    # This will be run via Django shell
    seed_known_merchants()

