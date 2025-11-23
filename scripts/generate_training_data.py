#!/usr/bin/env python3
"""
Generate synthetic training data for underrepresented categories.
Focuses on HIGH priority categories: Personal, Travel, Education, Personal Care.
"""
import os
import sys
import pandas as pd
import random
from pathlib import Path

# Category-specific transaction templates
TEMPLATES = {
    'Personal': [
        'Money sent to {name}',
        'Payment to {name}',
        'UPI payment to {name}',
        'Transfer to {name}',
        'Paid Rs {amount} to {name}',
        'Payment Rs {amount} to {name}',
        'Money sent to {phone}',
        'Payment to {phone}',
        'UPI Dr to {upi_id}',
        'Txn to {upi_id}',
    ],
    'Travel': [
        'IRCTC train ticket booking',
        'Flight booking to {city}',
        'Hotel booking via {hotel}',
        'Bus ticket from {city1} to {city2}',
        'Travel booking {destination}',
        'Flight {airline} to {city}',
        'Train ticket {train_name}',
        'Hotel {hotel_name} booking',
        'Travel package {destination}',
        'Cab booking {city}',
    ],
    'Education': [
        'Tuition fee payment',
        'Course fee {institute}',
        'School fee payment',
        'College fee {college}',
        'Online course {platform}',
        'Coaching fee {institute}',
        'Education fee payment',
        'Training fee {institute}',
        'Book purchase {store}',
        'Education material {store}',
    ],
    'Personal Care': [
        'Salon payment {salon}',
        'Spa booking {spa}',
        'Beauty products {store}',
        'Haircut {salon}',
        'Facial {salon}',
        'Grooming services {salon}',
        'Personal care products',
        'Beauty treatment {salon}',
        'Wellness services {spa}',
        'Cosmetics purchase {store}',
    ],
}

# Sample data for placeholders
NAMES = ['Rahul', 'Priya', 'Amit', 'Sneha', 'Vikram', 'Anjali', 'Rohit', 'Kavya']
PHONES = ['9876543210', '9876543211', '9876543212', '9876543213', '9876543214']
UPI_IDS = ['rahul@paytm', 'priya@ybl', 'amit@okicici', 'sneha@paytm', 'vikram@ybl']
CITIES = ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Kolkata', 'Hyderabad', 'Pune']
HOTELS = ['OYO', 'Treebo', 'FabHotels', 'Goibibo', 'MakeMyTrip']
AIRLINES = ['Indigo', 'SpiceJet', 'Air India', 'Vistara', 'GoAir']
TRAINS = ['Rajdhani', 'Shatabdi', 'Duronto', 'Garib Rath', 'Tejas']
INSTITUTES = ['Unacademy', "BYJU'S", 'Coursera', 'Udemy', 'Khan Academy']
COLLEGES = ['IIT', 'IIM', 'NIT', 'DU', 'JNU']
SALONS = ['Lakme', 'BBlunt', 'Green Trends', 'Looks', 'Hair Masters']
SPAS = ['O2 Spa', 'Lakme Salon', 'Kaya', 'BBlunt', 'Green Trends']
STORES = ['Nykaa', 'Purplle', 'MyGlamm', 'Sephora', 'MAC']

def generate_transactions(category, count):
    """Generate synthetic transactions for a category."""
    transactions = []
    templates = TEMPLATES.get(category, [])
    
    if not templates:
        return transactions
    
    for i in range(count):
        template = random.choice(templates)
        
        # Fill placeholders
        transaction = template.format(
            name=random.choice(NAMES),
            phone=random.choice(PHONES),
            upi_id=random.choice(UPI_IDS),
            amount=random.randint(100, 5000),
            city=random.choice(CITIES),
            city1=random.choice(CITIES),
            city2=random.choice(CITIES),
            destination=random.choice(CITIES),
            hotel=random.choice(HOTELS),
            hotel_name=random.choice(HOTELS),
            airline=random.choice(AIRLINES),
            train_name=random.choice(TRAINS),
            institute=random.choice(INSTITUTES),
            college=random.choice(COLLEGES),
            salon=random.choice(SALONS),
            spa=random.choice(SPAS),
            store=random.choice(STORES),
            platform=random.choice(INSTITUTES),
        )
        
        transactions.append({
            'transaction_string': transaction,
            'category': category,
            'category_l1': category,
            'amount': random.randint(100, 10000),
        })
    
    return transactions

def generate_training_data():
    """Generate training data for underrepresented categories."""
    print("=" * 80)
    print("GENERATING TRAINING DATA FOR UNDERREPRESENTED CATEGORIES")
    print("=" * 80)
    
    # Target counts (from analysis)
    targets = {
        'Personal': 4563,
        'Travel': 4508,
        'Education': 2983,
        'Personal Care': 2743,
    }
    
    all_transactions = []
    
    for category, count in targets.items():
        print(f"\nGenerating {count} transactions for {category}...")
        transactions = generate_transactions(category, count)
        all_transactions.extend(transactions)
        print(f"  ✓ Generated {len(transactions)} transactions")
    
    # Create DataFrame
    df = pd.DataFrame(all_transactions)
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Save
    output_path = Path(__file__).parent.parent / 'datasets' / 'generated' / 'underrepresented_categories.csv'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_path, index=False)
    
    print("\n" + "=" * 80)
    print(f"✓ Generated {len(df)} transactions")
    print(f"✓ Saved to: {output_path}")
    print("\nCategory Distribution:")
    print("-" * 80)
    for category, count in df['category'].value_counts().items():
        print(f"  {category:<20} {count:>6} samples")
    print("=" * 80)
    
    return output_path

if __name__ == '__main__':
    generate_training_data()


