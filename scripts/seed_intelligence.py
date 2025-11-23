#!/usr/bin/env python3
"""
Intelligence Seeding Script

Populates MerchantCategory table with mined intelligence to simulate a mature database.
This enables fast-path lookups (KNOWN_ID, CROWD_TEXT) for transactions.

Usage:
    python scripts/seed_intelligence.py
"""
import sys
import os
import json
from pathlib import Path
from datetime import datetime, timezone
import django

# Setup Django
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'apps' / 'svc-classifier'))
sys.path.insert(0, str(project_root / 'libs'))

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'classifier.settings')
django.setup()

from api.models import MerchantCategory, MerchantProfile


def seed_upi_mappings(upi_mappings):
    """
    Seed MerchantCategory records for UPI ID mappings.
    
    Args:
        upi_mappings: Dict mapping UPI ID to category info
    
    Returns:
        Tuple of (created_count, updated_count)
    """
    created_count = 0
    updated_count = 0
    
    for upi_id, info in upi_mappings.items():
        category = info['category']
        confidence = info['confidence']
        count = info['count']
        
        # Create or update MerchantCategory
        merchant_category, created = MerchantCategory.objects.get_or_create(
            merchant_identifier=upi_id,
            category=category,
            defaults={
                'displayed_confidence': confidence,
                'verified_confidence': confidence,
                'aggregate_score': confidence * 10,  # Simulate high consensus
                'status': 'verified',
                'is_primary': True,
                'is_secondary': False,
                'transaction_count': count,
                'last_seen': datetime.now(timezone.utc),
            }
        )
        
        if created:
            created_count += 1
        else:
            # Update existing record if new confidence is higher
            if confidence > merchant_category.displayed_confidence:
                merchant_category.displayed_confidence = confidence
                merchant_category.verified_confidence = confidence
                merchant_category.aggregate_score = confidence * 10
                merchant_category.transaction_count = count
                merchant_category.last_seen = datetime.now(timezone.utc)
                merchant_category.save()
                updated_count += 1
    
    return created_count, updated_count


def seed_merchant_mappings(merchant_mappings):
    """
    Seed MerchantCategory records for merchant name mappings.
    
    Args:
        merchant_mappings: Dict mapping merchant name to category info
    
    Returns:
        Tuple of (created_count, updated_count)
    """
    created_count = 0
    updated_count = 0
    
    for merchant_name, info in merchant_mappings.items():
        category = info['category']
        confidence = info['confidence']
        count = info['count']
        
        # Use normalized merchant name as identifier
        merchant_identifier = merchant_name  # Already normalized in mining script
        
        # Skip if this looks like a UPI ID (contains @)
        if '@' in merchant_identifier:
            continue
        
        # Create or update MerchantCategory
        merchant_category, created = MerchantCategory.objects.get_or_create(
            merchant_identifier=merchant_identifier,
            category=category,
            defaults={
                'displayed_confidence': confidence,
                'verified_confidence': confidence,
                'aggregate_score': confidence * 10,  # Simulate high consensus
                'status': 'verified',
                'is_primary': True,
                'is_secondary': False,
                'transaction_count': count,
                'last_seen': datetime.now(timezone.utc),
            }
        )
        
        if created:
            created_count += 1
        else:
            # Update existing record if new confidence is higher
            if confidence > merchant_category.displayed_confidence:
                merchant_category.displayed_confidence = confidence
                merchant_category.verified_confidence = confidence
                merchant_category.aggregate_score = confidence * 10
                merchant_category.transaction_count = count
                merchant_category.last_seen = datetime.now(timezone.utc)
                merchant_category.save()
                updated_count += 1
    
    return created_count, updated_count


def main():
    """Main seeding workflow."""
    print("="*80)
    print("Intelligence Seeding (Populating The Moat)")
    print("="*80)
    
    # Load intelligence data
    intelligence_file = project_root / 'out' / 'intelligence_seed.json'
    print(f"\nLoading intelligence data: {intelligence_file}")
    
    if not intelligence_file.exists():
        print(f"❌ Intelligence file not found: {intelligence_file}")
        print("   Run scripts/mine_dataset_intelligence.py first")
        return
    
    with open(intelligence_file, 'r') as f:
        intelligence_data = json.load(f)
    
    upi_mappings = intelligence_data.get('upi_mappings', {})
    merchant_mappings = intelligence_data.get('merchant_mappings', {})
    
    print(f"✓ Loaded {len(upi_mappings)} UPI ID mappings")
    print(f"✓ Loaded {len(merchant_mappings)} merchant name mappings")
    
    # Seed UPI ID mappings
    print("\n" + "-"*80)
    print("Seeding UPI ID Mappings")
    print("-"*80)
    upi_created, upi_updated = seed_upi_mappings(upi_mappings)
    print(f"✓ Created: {upi_created} records")
    print(f"✓ Updated: {upi_updated} records")
    
    # Seed merchant name mappings
    print("\n" + "-"*80)
    print("Seeding Merchant Name Mappings")
    print("-"*80)
    merchant_created, merchant_updated = seed_merchant_mappings(merchant_mappings)
    print(f"✓ Created: {merchant_created} records")
    print(f"✓ Updated: {merchant_updated} records")
    
    # Calculate summary
    total_created = upi_created + merchant_created
    total_updated = upi_updated + merchant_updated
    total_records = MerchantCategory.objects.filter(status='verified').count()
    
    # Save summary
    summary = {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'upi_mappings': {
            'total': len(upi_mappings),
            'created': upi_created,
            'updated': upi_updated
        },
        'merchant_mappings': {
            'total': len(merchant_mappings),
            'created': merchant_created,
            'updated': merchant_updated
        },
        'total_records': total_records,
        'source': 'SEED_HISTORY'
    }
    
    summary_file = project_root / 'out' / 'seeding_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print("\n" + "="*80)
    print("Seeding Complete!")
    print("="*80)
    print(f"\nSummary:")
    print(f"  - Total UPI IDs seeded: {len(upi_mappings)}")
    print(f"  - Total merchants seeded: {len(merchant_mappings)}")
    print(f"  - New records created: {total_created}")
    print(f"  - Existing records updated: {total_updated}")
    print(f"  - Total verified records in DB: {total_records}")
    print(f"\n✓ Summary saved: {summary_file}")
    print("\nThe Moat is now populated! Fast-path lookups (KNOWN_ID, CROWD_TEXT) will now trigger.")


if __name__ == '__main__':
    main()


