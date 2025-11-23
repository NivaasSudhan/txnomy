#!/usr/bin/env python3
"""
TXNomy Realistic Dataset Generator

Generates realistic crowd-sourced learning test data:
- Ambiguous transactions (NO categories in input)
- Merchant clustering (multiple txns to same UPI ID)
- User feedback simulation (10% provide labels)
- Zipf distribution (popular merchants get more txns)
- Temporal patterns (rent monthly, groceries weekly)

Usage:
    python3 scripts/gen_realistic_txnomy.py \
      --transactions 5000 \
      --users 500 \
      --feedback-rate 0.10 \
      --output-dir datasets/realistic_txnomy/
"""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np


# Merchant type definitions
NATIONAL_BRANDS = [
    {"name": "Swiggy", "category_l1": "Food", "category_l2": "Delivery", "upi_suffix": "ybl"},
    {"name": "Zomato", "category_l1": "Food", "category_l2": "Delivery", "upi_suffix": "paytm"},
    {"name": "Airtel", "category_l1": "Utilities", "category_l2": "Mobile", "upi_suffix": "airtelpaymentsbank"},
    {"name": "Jio", "category_l1": "Utilities", "category_l2": "Mobile", "upi_suffix": "jio"},
    {"name": "DMart", "category_l1": "Shopping", "category_l2": "Groceries", "upi_suffix": "okicici"},
    {"name": "Amazon India", "category_l1": "Shopping", "category_l2": "Online Shopping", "upi_suffix": "axl"},
    {"name": "Flipkart", "category_l1": "Shopping", "category_l2": "Online Shopping", "upi_suffix": "phonepe"},
    {"name": "Netflix", "category_l1": "Entertainment", "category_l2": "Streaming", "upi_suffix": "okaxis"},
    {"name": "Uber", "category_l1": "Transport", "category_l2": "Ride Share", "upi_suffix": "paytm"},
    {"name": "Ola", "category_l1": "Transport", "category_l2": "Ride Share", "upi_suffix": "okhdfcbank"},
]

RECURRING_PERSONAL = [
    {"name": "Landlord", "category_l1": "Housing", "category_l2": "Rent", "frequency": "monthly", "day": 1},
    {"name": "Maid", "category_l1": "Personal Care", "category_l2": "Services", "frequency": "monthly", "day": 1},
    {"name": "Newspaper", "category_l1": "Shopping", "category_l2": "Subscriptions", "frequency": "monthly", "day": 5},
    {"name": "Milk Vendor", "category_l1": "Food", "category_l2": "Groceries", "frequency": "weekly", "day": None},
    {"name": "Gym", "category_l1": "Health", "category_l2": "Fitness", "frequency": "monthly", "day": 1},
]

LOCAL_SHOP_TYPES = [
    {"type": "Tea Stall", "category_l1": "Food", "category_l2": "Cafe"},
    {"type": "Kirana", "category_l1": "Food", "category_l2": "Groceries"},
    {"type": "Bakery", "category_l1": "Food", "category_l2": "Bakery"},
    {"type": "Restaurant", "category_l1": "Food", "category_l2": "Restaurant"},
    {"type": "Auto Driver", "category_l1": "Transport", "category_l2": "Auto"},
    {"type": "Petrol Pump", "category_l1": "Transport", "category_l2": "Fuel"},
    {"type": "Medicals", "category_l1": "Health", "category_l2": "Pharmacy"},
    {"type": "Saloon", "category_l1": "Personal Care", "category_l2": "Salon"},
    {"type": "Electronics", "category_l1": "Shopping", "category_l2": "Electronics"},
    {"type": "Vegetables", "category_l1": "Food", "category_l2": "Groceries"},
]

LOCALITIES = [
    "Indiranagar", "Koramangala", "Whitefield", "HSR Layout", "Marathahalli",
    "Bandra", "Andheri", "Powai", "Goregaon", "Malad",
    "Connaught Place", "Dwarka", "Rohini", "Saket", "Hauz Khas",
    "TNagar", "Velachery", "Adyar", "Anna Nagar",
    "Gachibowli", "Madhapur", "Banjara Hills", "Jubilee Hills",
]

P2P_CONTEXTS = [
    {"description": "Birthday gift", "category_l1": "Personal", "category_l2": "Gifts"},
    {"description": "Dinner split", "category_l1": "Food", "category_l2": "Restaurant"},
    {"description": "Movie tickets", "category_l1": "Entertainment", "category_l2": "Movies"},
    {"description": "Trip expenses", "category_l1": "Travel", "category_l2": "Vacation"},
    {"description": "Loan repayment", "category_l1": "Financial", "category_l2": "Loan Payment"},
    {"description": "Shared cab", "category_l1": "Transport", "category_l2": "Ride Share"},
]

UPI_HANDLES = ["ybl", "paytm", "okicici", "okhdfcbank", "okaxis", "oksbi", "phonepe", "gpay", "axl", "ibl"]


class RealisticTransactionGenerator:
    """Generates realistic crowd-sourced learning test data."""
    
    def __init__(self, num_transactions: int, num_users: int, 
                 feedback_rate: float, seed: int = 42):
        self.num_transactions = num_transactions
        self.num_users = num_users
        self.feedback_rate = feedback_rate
        self.rng = np.random.default_rng(seed)
        self.random_gen = random.Random(seed)
        
        self.merchants = []
        self.transactions = []
        self.feedbacks = []
        self.merchant_clusters = defaultdict(list)
        
    def generate(self) -> Dict[str, Any]:
        """Generate complete realistic dataset."""
        print("🏪 Generating realistic merchant universe...")
        self._generate_merchants()
        
        print("💳 Generating realistic transactions...")
        self._generate_transactions()
        
        print("👥 Simulating user feedback (crowd-sourcing)...")
        self._generate_user_feedback()
        
        print("📊 Creating merchant clusters...")
        self._create_clusters()
        
        print("✅ Generation complete!")
        
        return {
            "transactions": self.transactions,
            "feedbacks": self.feedbacks,
            "merchants": self.merchants,
            "clusters": self.merchant_clusters
        }
    
    def _generate_merchants(self):
        """Generate merchant universe with realistic distribution."""
        merchant_id = 1
        
        # 1. National brands (10 merchants, high volume)
        for brand in NATIONAL_BRANDS:
            upi_id = f"{self.rng.integers(100000, 999999)}@{brand['upi_suffix']}"
            self.merchants.append({
                "merchant_id": f"M{merchant_id:05d}",
                "upi_id": upi_id,
                "merchant_name": brand["name"],
                "category_l1": brand["category_l1"],
                "category_l2": brand["category_l2"],
                "merchant_type": "national_brand",
                "expected_txn_count": self.rng.integers(100, 200),
                "users_per_merchant": self.rng.integers(50, 100)
            })
            merchant_id += 1
        
        # 2. Recurring personal (50 merchants, medium volume, same user)
        for i in range(50):
            template = self.random_gen.choice(RECURRING_PERSONAL)
            upi_id = f"{self.rng.integers(100000, 999999)}@{self.random_gen.choice(UPI_HANDLES)}"
            self.merchants.append({
                "merchant_id": f"M{merchant_id:05d}",
                "upi_id": upi_id,
                "merchant_name": template["name"],
                "category_l1": template["category_l1"],
                "category_l2": template["category_l2"],
                "merchant_type": "recurring_personal",
                "expected_txn_count": self.rng.integers(10, 20),
                "users_per_merchant": self.rng.integers(1, 3),
                "frequency": template.get("frequency"),
                "payment_day": template.get("day")
            })
            merchant_id += 1
        
        # 3. Local shops (100 merchants, low-medium volume)
        for i in range(100):
            shop = self.random_gen.choice(LOCAL_SHOP_TYPES)
            locality = self.random_gen.choice(LOCALITIES)
            name = f"{locality} {shop['type']}"
            upi_id = f"{self.rng.integers(100000, 999999)}@{self.random_gen.choice(UPI_HANDLES)}"
            
            self.merchants.append({
                "merchant_id": f"M{merchant_id:05d}",
                "upi_id": upi_id,
                "merchant_name": name,
                "category_l1": shop["category_l1"],
                "category_l2": shop["category_l2"],
                "merchant_type": "local_shop",
                "locality": locality,
                "expected_txn_count": self.rng.integers(5, 15),
                "users_per_merchant": self.rng.integers(2, 8)
            })
            merchant_id += 1
        
        # 4. P2P transfers (500 merchants, very low volume)
        for i in range(500):
            context = self.random_gen.choice(P2P_CONTEXTS)
            upi_id = f"{self.rng.integers(900000000, 999999999)}@{self.random_gen.choice(UPI_HANDLES)}"
            
            self.merchants.append({
                "merchant_id": f"M{merchant_id:05d}",
                "upi_id": upi_id,
                "merchant_name": f"Person {i+1}",
                "category_l1": context["category_l1"],
                "category_l2": context["category_l2"],
                "merchant_type": "p2p",
                "context": context["description"],
                "expected_txn_count": self.rng.integers(2, 5),
                "users_per_merchant": self.rng.integers(1, 2)
            })
            merchant_id += 1
        
        print(f"  ✓ Generated {len(self.merchants)} merchants")
        print(f"    - National brands: 10")
        print(f"    - Recurring personal: 50")
        print(f"    - Local shops: 100")
        print(f"    - P2P: 500")
    
    def _generate_transactions(self):
        """Generate transactions with realistic distribution."""
        txn_id = 1
        start_date = datetime(2024, 1, 1)
        end_date = datetime(2025, 12, 31)
        
        # Distribute transactions across merchants using Zipf distribution
        # Sort by expected_txn_count (higher = more popular)
        sorted_merchants = sorted(self.merchants, 
                                 key=lambda m: m["expected_txn_count"], 
                                 reverse=True)
        
        # Zipf distribution: popular merchants get exponentially more txns
        total_expected = sum(m["expected_txn_count"] for m in self.merchants)
        
        for merchant in sorted_merchants:
            # Calculate number of transactions for this merchant
            txn_count = int((merchant["expected_txn_count"] / total_expected) * self.num_transactions)
            txn_count = max(1, txn_count)  # At least 1 transaction
            
            # Simulate different users
            num_users = min(merchant["users_per_merchant"], self.num_users)
            user_ids = [f"user_{self.rng.integers(1, self.num_users+1):04d}" for _ in range(txn_count)]
            
            for i in range(txn_count):
                # Generate timestamp based on merchant type
                timestamp = self._generate_timestamp(start_date, end_date, merchant)
                
                # Generate amount
                amount = self._generate_amount(merchant)
                
                # Generate ambiguous description (NO merchant name)
                description = self._generate_ambiguous_description(
                    merchant["upi_id"], amount
                )
                
                # Select channel
                channel = self.random_gen.choice(["UPI", "GPay", "PhonePe", "Paytm"])
                
                txn = {
                    "id": f"TXN{txn_id:08d}",
                    "ts": timestamp.isoformat(),
                    "amount": amount,
                    "currency": "INR",
                    "channel": channel,
                    "upi_id_masked": merchant["upi_id"],
                    "description": description,
                    "user_id": user_ids[i % len(user_ids)],
                    "merchant_id": merchant["merchant_id"],
                    # Ground truth (for evaluation only, NOT in raw input)
                    "_ground_truth_l1": merchant["category_l1"],
                    "_ground_truth_l2": merchant["category_l2"],
                    "_merchant_name": merchant["merchant_name"],
                    "_merchant_type": merchant["merchant_type"]
                }
                
                self.transactions.append(txn)
                self.merchant_clusters[merchant["upi_id"]].append(txn["id"])
                txn_id += 1
                
                if txn_id % 1000 == 0:
                    print(f"  Generated {txn_id}/{self.num_transactions} transactions...")
        
        # Shuffle to mix temporal patterns
        self.random_gen.shuffle(self.transactions)
        
        print(f"  ✓ Generated {len(self.transactions)} transactions")
    
    def _generate_timestamp(self, start_date: datetime, end_date: datetime,
                           merchant: Dict) -> datetime:
        """Generate realistic timestamp based on merchant type."""
        # Random date in range
        time_delta = end_date - start_date
        
        # Recurring personal: specific days
        if merchant["merchant_type"] == "recurring_personal":
            # Pick random month
            random_days = int(self.rng.integers(0, time_delta.days))
            date = start_date + timedelta(days=random_days)
            
            # Adjust to payment day if specified
            if merchant.get("payment_day"):
                date = date.replace(day=merchant["payment_day"])
            
            # Business hours
            hour = int(self.rng.integers(9, 18))
        else:
            # Random date
            random_days = int(self.rng.integers(0, time_delta.days))
            date = start_date + timedelta(days=random_days)
            
            # Time based on category
            if merchant["category_l1"] == "Food":
                # Meal times
                hour_choices = list(range(8, 11)) + list(range(12, 15)) + list(range(19, 23))
                hour = int(self.random_gen.choice(hour_choices))
            elif merchant["category_l1"] == "Entertainment":
                hour = int(self.rng.integers(18, 24))
            else:
                hour = int(self.rng.integers(6, 23))
        
        minute = int(self.rng.integers(0, 60))
        second = int(self.rng.integers(0, 60))
        
        return date.replace(hour=hour, minute=minute, second=second)
    
    def _generate_amount(self, merchant: Dict) -> float:
        """Generate realistic amount based on merchant type."""
        # Amount ranges by category
        amount_params = {
            "Housing": (9.5, 0.5),      # ~13k
            "Utilities": (5.5, 0.8),    # ~300
            "Food": (4.5, 1.0),         # ~100
            "Transport": (5.0, 1.0),    # ~150
            "Shopping": (6.5, 1.5),     # ~700
            "Financial": (8.0, 1.0),    # ~3k
            "Health": (6.0, 1.0),       # ~400
            "Entertainment": (5.5, 1.0), # ~250
            "Personal": (5.0, 0.8),     # ~150
        }
        
        mu, sigma = amount_params.get(merchant["category_l1"], (5.0, 1.0))
        amount = self.rng.lognormal(mu, sigma)
        amount = max(10.0, min(amount, 100000.0))
        
        return round(amount, 2)
    
    def _generate_ambiguous_description(self, upi_id: str, amount: float) -> str:
        """Generate ambiguous transaction description (NO merchant name)."""
        templates = [
            f"UPI Dr to {upi_id}, Rs {amount:.2f}. Ref {self.rng.integers(100000000000, 999999999999)}.",
            f"Paid Rs {amount:.2f} to {upi_id}. UTR {self.rng.integers(100000000000, 999999999999)}.",
            f"Money sent to {upi_id}. Rs {amount:.2f}. Ref {self.rng.integers(100000000000, 999999999999)}.",
            f"Txn to {upi_id} of Rs {amount:.2f}. Ref {self.rng.integers(100000000000, 999999999999)}.",
            f"Debited Rs {amount:.2f} to {upi_id}. Ref:{self.rng.integers(100000000000, 999999999999)}",
            f"Payment Rs {amount:.2f} to {upi_id}. TXN {self.rng.integers(100000000000, 999999999999)}",
        ]
        
        return self.random_gen.choice(templates)
    
    def _generate_user_feedback(self):
        """Simulate user feedback for crowd-sourced learning."""
        # Group transactions by merchant
        merchant_txns = defaultdict(list)
        for txn in self.transactions:
            merchant_txns[txn["merchant_id"]].append(txn)
        
        feedback_id = 1
        
        for merchant_id, txns in merchant_txns.items():
            # Determine number of feedbacks for this merchant
            # More popular merchants get more feedbacks
            num_feedbacks = int(len(txns) * self.feedback_rate)
            num_feedbacks = max(1, min(num_feedbacks, len(txns)))
            
            # Select random transactions for feedback
            feedback_txns = self.random_gen.sample(txns, num_feedbacks)
            
            for txn in feedback_txns:
                # Generate realistic user feedback
                feedback_text = self._generate_feedback_text(txn)
                
                # Feedback timestamp (shortly after transaction)
                txn_time = datetime.fromisoformat(txn["ts"])
                feedback_time = txn_time + timedelta(minutes=int(self.rng.integers(5, 60)))
                
                feedback = {
                    "feedback_id": f"FB{feedback_id:06d}",
                    "txn_id": txn["id"],
                    "user_id": txn["user_id"],
                    "merchant_id": txn["merchant_id"],
                    "upi_id": txn["upi_id_masked"],
                    "feedback_text": feedback_text,
                    "ts_feedback": feedback_time.isoformat(),
                    # Extracted labels (what TXNomy should extract)
                    "_extracted_l1": txn["_ground_truth_l1"],
                    "_extracted_l2": txn["_ground_truth_l2"]
                }
                
                self.feedbacks.append(feedback)
                feedback_id += 1
        
        print(f"  ✓ Generated {len(self.feedbacks)} user feedbacks ({self.feedback_rate*100:.0f}%)")
    
    def _generate_feedback_text(self, txn: Dict) -> str:
        """Generate realistic user feedback text."""
        merchant_name = txn["_merchant_name"]
        merchant_type = txn["_merchant_type"]
        category = txn["_ground_truth_l2"]
        
        if merchant_type == "national_brand":
            templates = [
                f"{merchant_name} order",
                f"Payment to {merchant_name}",
                f"{merchant_name} - {category.lower()}",
                f"Paid for {category.lower()} from {merchant_name}",
            ]
        elif merchant_type == "recurring_personal":
            templates = [
                f"Monthly {merchant_name.lower()} payment",
                f"{merchant_name} - recurring",
                f"Paid {merchant_name.lower()}",
                f"{category} payment",
            ]
        elif merchant_type == "local_shop":
            templates = [
                f"{merchant_name}",
                f"Bought from {merchant_name}",
                f"{category} at {merchant_name}",
                f"Payment to local {merchant_name.lower()}",
            ]
        else:  # P2P
            context = txn.get("_merchant_name", "friend")
            templates = [
                f"Paid {context}",
                f"Split for {txn.get('context', 'expense')}",
                f"Transferred to {context}",
                context,
            ]
        
        return self.random_gen.choice(templates)
    
    def _create_clusters(self):
        """Create merchant cluster information."""
        # Already built in _generate_transactions
        print(f"  ✓ Created {len(self.merchant_clusters)} merchant clusters")


def save_dataset(data: Dict[str, Any], output_dir: Path):
    """Save all dataset files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Raw transactions (NO categories - real-world input)
    print("\n💾 Saving raw transactions (NO categories)...")
    with open(output_dir / "transactions_raw.csv", 'w', newline='', encoding='utf-8') as f:
        fieldnames = ["id", "ts", "amount", "currency", "channel", "upi_id_masked", 
                     "description", "user_id"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for txn in data["transactions"]:
            row = {k: txn[k] for k in fieldnames}
            writer.writerow(row)
    
    print(f"  ✓ Saved {len(data['transactions'])} transactions")
    
    # 2. User feedback
    print("\n💾 Saving user feedback...")
    with open(output_dir / "user_feedback.csv", 'w', newline='', encoding='utf-8') as f:
        fieldnames = ["feedback_id", "txn_id", "user_id", "merchant_id", "upi_id",
                     "feedback_text", "ts_feedback"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for fb in data["feedbacks"]:
            row = {k: fb[k] for k in fieldnames}
            writer.writerow(row)
    
    print(f"  ✓ Saved {len(data['feedbacks'])} feedbacks")
    
    # 3. Merchant ground truth (for evaluation only)
    print("\n💾 Saving merchant ground truth...")
    with open(output_dir / "merchant_ground_truth.csv", 'w', newline='', encoding='utf-8') as f:
        fieldnames = ["merchant_id", "upi_id", "merchant_name", "category_l1", 
                     "category_l2", "merchant_type", "txn_count"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for merchant in data["merchants"]:
            upi_id = merchant["upi_id"]
            txn_count = len(data["clusters"].get(upi_id, []))
            
            writer.writerow({
                "merchant_id": merchant["merchant_id"],
                "upi_id": upi_id,
                "merchant_name": merchant["merchant_name"],
                "category_l1": merchant["category_l1"],
                "category_l2": merchant["category_l2"],
                "merchant_type": merchant["merchant_type"],
                "txn_count": txn_count
            })
    
    print(f"  ✓ Saved {len(data['merchants'])} merchants")
    
    # 4. Merchant clusters
    print("\n💾 Saving merchant clusters...")
    clusters_data = {
        upi_id: {
            "upi_id": upi_id,
            "txn_ids": txn_ids,
            "txn_count": len(txn_ids)
        }
        for upi_id, txn_ids in data["clusters"].items()
    }
    
    with open(output_dir / "merchant_clusters.json", 'w') as f:
        json.dump(clusters_data, f, indent=2)
    
    print(f"  ✓ Saved {len(clusters_data)} clusters")
    
    # 5. Complete dataset with ground truth (for ML training)
    print("\n💾 Saving complete dataset (with ground truth)...")
    with open(output_dir / "transactions_complete.csv", 'w', newline='', encoding='utf-8') as f:
        fieldnames = ["id", "ts", "amount", "currency", "channel", "upi_id_masked",
                     "description", "user_id", "category_l1", "category_l2", 
                     "merchant_name", "merchant_type"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for txn in data["transactions"]:
            writer.writerow({
                "id": txn["id"],
                "ts": txn["ts"],
                "amount": txn["amount"],
                "currency": txn["currency"],
                "channel": txn["channel"],
                "upi_id_masked": txn["upi_id_masked"],
                "description": txn["description"],
                "user_id": txn["user_id"],
                "category_l1": txn["_ground_truth_l1"],
                "category_l2": txn["_ground_truth_l2"],
                "merchant_name": txn["_merchant_name"],
                "merchant_type": txn["_merchant_type"]
            })
    
    print(f"  ✓ Saved complete dataset")
    
    # 6. Summary statistics
    print("\n📊 Generating summary...")
    summary = {
        "total_transactions": len(data["transactions"]),
        "total_merchants": len(data["merchants"]),
        "total_users": len(set(txn["user_id"] for txn in data["transactions"])),
        "total_feedbacks": len(data["feedbacks"]),
        "feedback_rate": len(data["feedbacks"]) / len(data["transactions"]),
        "merchant_types": {
            "national_brands": sum(1 for m in data["merchants"] if m["merchant_type"] == "national_brand"),
            "recurring_personal": sum(1 for m in data["merchants"] if m["merchant_type"] == "recurring_personal"),
            "local_shops": sum(1 for m in data["merchants"] if m["merchant_type"] == "local_shop"),
            "p2p": sum(1 for m in data["merchants"] if m["merchant_type"] == "p2p")
        },
        "avg_txns_per_merchant": len(data["transactions"]) / len(data["merchants"]),
        "clusters_with_multiple_txns": sum(1 for txns in data["clusters"].values() if len(txns) > 1)
    }
    
    with open(output_dir / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n✅ Dataset generation complete!")
    print(f"📁 Output directory: {output_dir}")
    print(f"\n📊 Summary:")
    print(f"  Transactions: {summary['total_transactions']}")
    print(f"  Merchants: {summary['total_merchants']}")
    print(f"  Users: {summary['total_users']}")
    print(f"  Feedbacks: {summary['total_feedbacks']} ({summary['feedback_rate']*100:.1f}%)")
    print(f"  Clusters with 2+ txns: {summary['clusters_with_multiple_txns']}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate realistic TXNomy crowd-sourced learning dataset'
    )
    parser.add_argument('--transactions', type=int, default=5000,
                       help='Number of transactions (default: 5000)')
    parser.add_argument('--users', type=int, default=500,
                       help='Number of unique users (default: 500)')
    parser.add_argument('--feedback-rate', type=float, default=0.10,
                       help='User feedback rate (default: 0.10 = 10%%)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed (default: 42)')
    parser.add_argument('--output-dir', type=str, default='datasets/realistic_txnomy',
                       help='Output directory (default: datasets/realistic_txnomy)')
    
    args = parser.parse_args()
    
    print("="*60)
    print("TXNomy Realistic Dataset Generator")
    print("="*60)
    print(f"Configuration:")
    print(f"  Transactions: {args.transactions}")
    print(f"  Users: {args.users}")
    print(f"  Feedback Rate: {args.feedback_rate*100:.0f}%")
    print(f"  Seed: {args.seed}")
    print(f"  Output: {args.output_dir}")
    print("="*60 + "\n")
    
    # Generate dataset
    generator = RealisticTransactionGenerator(
        num_transactions=args.transactions,
        num_users=args.users,
        feedback_rate=args.feedback_rate,
        seed=args.seed
    )
    
    data = generator.generate()
    
    # Save dataset
    output_dir = Path(args.output_dir)
    save_dataset(data, output_dir)


if __name__ == '__main__':
    main()

