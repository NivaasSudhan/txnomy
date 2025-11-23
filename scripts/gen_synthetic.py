#!/usr/bin/env python3
"""
TXNomy Synthetic Indian Transaction Data Generator

Generates realistic Indian bank/UPI transaction data with:
- 7k-8k merchant universe with popularity-based sampling
- 10-12 bank/UPI description templates with realistic noise
- 75k transactions with ground truth labels
- Explainability artifacts (evidence tokens, confidence hints)
- Quality validation with baseline classifier

Usage:
    python scripts/gen_synthetic.py --rows 75000 --output-dir datasets/generated/
"""

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np

# Constants
INDIAN_CITIES = [
    "Bangalore", "Mumbai", "Delhi", "Chennai", "Hyderabad", "Kolkata", "Pune", 
    "Ahmedabad", "Jaipur", "Lucknow", "Kochi", "Indore", "Bhopal", "Chandigarh",
    "Indiranagar", "Koramangala", "Whitefield", "HSR Layout", "Marathahalli",
    "Bandra", "Andheri", "Powai", "Goregaon", "Malad",
    "Connaught Place", "Dwarka", "Rohini", "Saket", "Hauz Khas",
    "TNagar", "Velachery", "Adyar", "Anna Nagar", "Mylapore",
    "Gachibowli", "Madhapur", "Banjara Hills", "Jubilee Hills", "Ameerpet",
    "Salt Lake", "Park Street", "Howrah", "Ballygunge",
    "Koregaon Park", "Hinjewadi", "Viman Nagar", "Kothrud",
    "Satellite", "Vastrapur", "Maninagar", "Naroda"
]

SHOP_TYPES = {
    "Food": ["Kirana", "Supermarket", "Restaurant", "Cafe", "Bakery", "Sweet Shop", 
             "Tea Stall", "Mess", "Canteen", "Tiffin Center", "Juice Shop"],
    "Health": ["Medicals", "Pharmacy", "Clinic", "Diagnostics", "Hospital"],
    "Shopping": ["Electronics", "Mobiles", "Footwear", "Garments", "Gift Shop", 
                 "Stationery", "Book Store"],
    "Transport": ["Petrol Pump", "Service Station", "Bike Service", "Car Wash"],
    "Personal Care": ["Saloon", "Spa", "Beauty Parlour", "Gym"],
    "Utilities": ["Xerox Center", "Internet Cafe", "STD Booth"],
    "Education": ["Coaching Classes", "Tuition Center", "Library"],
}

UPI_HANDLES = [
    "okicici", "okhdfcbank", "okaxis", "oksbi", "ybl", "paytm", 
    "gpay", "phonepe", "ibl", "axl", "postbank", "airtelpaymentsbank"
]

HINDI_WORDS = {
    "rent": "kiraya",
    "electricity": "bijli",
    "water": "paani",
    "food": "khana",
    "medicine": "dawa",
    "shop": "dukaan",
    "milk": "doodh",
    "vegetables": "sabzi"
}


class TaxonomyLoader:
    """Loads and provides access to the category taxonomy."""
    
    def __init__(self, taxonomy_path: str):
        self.taxonomy_path = Path(taxonomy_path)
        with open(self.taxonomy_path) as f:
            self.data = json.load(f)
        
        self.categories = {}
        self.l1_to_l2 = defaultdict(list)
        self.keywords_map = {}
        
        for cat in self.data["categories"]:
            name = cat["name"]
            self.categories[name] = cat
            
            # Build L1 -> L2 mapping
            for subcat in cat.get("subcategories", []):
                self.l1_to_l2[name].append(subcat)
            
            # Build keyword map
            keywords = cat.get("keywords", [])
            for kw in keywords:
                self.keywords_map[kw.lower()] = name
    
    def get_category_names(self) -> List[str]:
        return list(self.categories.keys())
    
    def get_subcategories(self, l1: str) -> List[str]:
        return self.l1_to_l2.get(l1, [])
    
    def get_examples(self, l1: str) -> List[str]:
        return self.categories.get(l1, {}).get("examples", [])
    
    def get_keywords(self, l1: str) -> List[str]:
        return self.categories.get(l1, {}).get("keywords", [])
    
    def get_target_distribution(self) -> Dict[str, float]:
        return self.data.get("metadata", {}).get("target_distribution", {})


class MerchantDatabase:
    """Generates and manages a universe of merchants with metadata."""
    
    def __init__(self, taxonomy: TaxonomyLoader, seed: int = 42):
        self.taxonomy = taxonomy
        self.rng = np.random.default_rng(seed)
        self.merchants = []
        
    def generate(self, target_count: int = 8000) -> List[Dict]:
        """Generate merchant universe."""
        print(f"🏪 Generating {target_count} merchants...")
        
        merchants = []
        categories = self.taxonomy.get_category_names()
        target_dist = self.taxonomy.get_target_distribution()
        
        for category in categories:
            # Calculate number of merchants for this category
            weight = target_dist.get(category, 1.0 / len(categories))
            num_merchants = int(target_count * weight)
            
            # Get real brand examples
            examples = self.taxonomy.get_examples(category)
            num_real = min(num_merchants // 2, len(examples))
            
            # Add real brands
            for i in range(num_real):
                merchant = self._create_branded_merchant(
                    examples[i % len(examples)], category
                )
                merchants.append(merchant)
            
            # Generate long-tail local merchants
            num_local = num_merchants - num_real
            for i in range(num_local):
                merchant = self._create_local_merchant(category)
                merchants.append(merchant)
        
        # Assign popularity scores (Zipf distribution)
        popularity_scores = self.rng.pareto(a=1.5, size=len(merchants))
        popularity_scores = popularity_scores / popularity_scores.max()
        
        for merchant, score in zip(merchants, popularity_scores):
            merchant["popularity_score"] = float(score)
        
        self.merchants = merchants
        print(f"✅ Generated {len(merchants)} merchants across {len(categories)} categories")
        return merchants
    
    def _create_branded_merchant(self, brand_name: str, category: str) -> Dict:
        """Create a branded merchant entry."""
        subcats = self.taxonomy.get_subcategories(category)
        subcat = self.rng.choice(subcats) if subcats else category
        
        # Generate alias variants
        aliases = [brand_name]
        # Abbreviations
        if len(brand_name.split()) > 1:
            abbrev = "".join([w[0] for w in brand_name.split()]).upper()
            aliases.append(abbrev)
        # Uppercase
        aliases.append(brand_name.upper())
        # Remove spaces
        aliases.append(brand_name.replace(" ", ""))
        
        # Amount range based on category
        mean_amt, std_amt = self._get_amount_params(category)
        
        return {
            "name": brand_name,
            "category_l1": category,
            "category_l2": subcat,
            "city_state": self.rng.choice(INDIAN_CITIES),
            "alias_variants": list(set(aliases)),
            "upi_id_masked": f"{int(self.rng.integers(100000, 999999))}@{self.rng.choice(UPI_HANDLES)}",
            "typical_amount_mean": mean_amt,
            "typical_amount_std": std_amt,
            "is_branded": True
        }
    
    def _create_local_merchant(self, category: str) -> Dict:
        """Create a long-tail local merchant."""
        subcats = self.taxonomy.get_subcategories(category)
        subcat = self.rng.choice(subcats) if subcats else category
        
        # Generate name using patterns
        locality = self.rng.choice(INDIAN_CITIES)
        
        # Get shop type for category
        shop_types = []
        for cat_key, types in SHOP_TYPES.items():
            if cat_key in category or category in cat_key:
                shop_types = types
                break
        
        if not shop_types:
            shop_types = ["Store", "Services", "Center"]
        
        shop_type = self.rng.choice(shop_types)
        
        # Pattern: "{Locality} {ShopType}"
        name = f"{locality} {shop_type}"
        
        # Sometimes add owner name
        if self.rng.random() < 0.3:
            owner_names = ["Kumar", "Singh", "Sharma", "Patel", "Reddy", "Rao", 
                          "Gupta", "Mehta", "Khan", "Ali"]
            name = f"{self.rng.choice(owner_names)}'s {shop_type}"
        
        aliases = [name, name.upper(), name.replace("'s", "")]
        
        mean_amt, std_amt = self._get_amount_params(category)
        
        return {
            "name": name,
            "category_l1": category,
            "category_l2": subcat,
            "city_state": locality,
            "alias_variants": list(set(aliases)),
            "upi_id_masked": f"{int(self.rng.integers(100000, 999999))}@{self.rng.choice(UPI_HANDLES)}",
            "typical_amount_mean": mean_amt,
            "typical_amount_std": std_amt,
            "is_branded": False
        }
    
    def _get_amount_params(self, category: str) -> Tuple[float, float]:
        """Get log-normal parameters for transaction amounts by category."""
        # Mean and std for log-normal distribution
        amount_params = {
            "Housing": (9.5, 0.5),      # ~13k, high value
            "Utilities": (5.5, 0.8),    # ~250-500
            "Food": (4.5, 1.0),         # ~50-200
            "Transport": (5.0, 1.2),    # ~100-300
            "Shopping": (6.5, 1.5),     # ~500-2000
            "Financial": (8.0, 1.0),    # ~3k-5k (EMI)
            "Income": (10.0, 0.8),      # ~20k+ (salary)
            "Health": (6.0, 1.3),       # ~300-1000
            "Entertainment": (5.5, 1.0), # ~200-400
            "Education": (7.5, 1.2),    # ~1.5k-3k
            "Personal Care": (5.0, 0.8), # ~150-300
            "Emerging": (7.0, 1.5),     # ~500-5000 (crypto)
        }
        return amount_params.get(category, (5.0, 1.0))
    
    def get_merchant_by_category(self, category: str) -> Optional[Dict]:
        """Get a random merchant from a category, weighted by popularity."""
        candidates = [m for m in self.merchants if m["category_l1"] == category]
        if not candidates:
            return None
        
        weights = np.array([m["popularity_score"] for m in candidates])
        weights = weights / weights.sum()
        idx = self.rng.choice(len(candidates), p=weights)
        return candidates[idx]
    
    def save_to_csv(self, output_path: Path):
        """Save merchants database to CSV."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = [
                "name", "category_l1", "category_l2", "city_state", 
                "alias_variants", "upi_id_masked", "typical_amount_mean",
                "typical_amount_std", "popularity_score", "is_branded"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            
            for merchant in self.merchants:
                row = merchant.copy()
                row["alias_variants"] = json.dumps(row["alias_variants"])
                writer.writerow(row)
        
        print(f"💾 Saved {len(self.merchants)} merchants to {output_path}")


class DescriptionTemplateEngine:
    """Generates bank/UPI-style transaction descriptions."""
    
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.templates = self._load_templates()
    
    def _load_templates(self) -> Dict[str, List[str]]:
        """Load issuer-specific templates."""
        return {
            "upi": [
                "UPI txn to {upi_id} of Rs {amt} on {ts}. Ref {ref}.",
                "UPI/{name} Rs {amt}. Ref:{ref}",
                "UPI Dr Rs {amt} {upi_id} Ref {ref}",
            ],
            "gpay": [
                "Money sent to {name} via UPI {upi_id}. UTR {ref}. Rs {amt}.",
                "You sent Rs {amt} to {name}. UPI ID {upi_id}",
                "Paid {name} Rs {amt}. Google Pay Ref {ref}",
            ],
            "phonepe": [
                "Paid Rs {amt} to {name} ({upi_id}). UPI Ref no {ref}.",
                "PhonePe payment of Rs {amt} to {name}. TXN {ref}",
                "Rs {amt} sent to {upi_id}. Ref {ref}",
            ],
            "paytm": [
                "Debited Rs {amt} from a/c XX{last4} to {name}. UPI:{ref}.",
                "Paytm payment Rs {amt} to {name}. Order {ref}",
                "Paid Rs {amt} via Paytm to {upi_id}",
            ],
            "icici": [
                "A/c XX{last4} debited Rs {amt} on {ts} to {name} {upi_id}. Info: {ref}",
                "ICICI Bank: Rs {amt} debited for UPI/{name}. Ref {ref}",
                "Debit Alert Rs {amt} to {upi_id}. ICICI Ref {ref}",
            ],
            "hdfc": [
                "Thank you for using HDFC Bank. Rs {amt} sent to {upi_id}. Ref {ref}",
                "HDFC Bank: A/c XX{last4} debited Rs {amt}. UPI/{name} Ref {ref}",
                "Rs {amt} debited from HDFC a/c for {name}. Info:{ref}",
            ],
            "axis": [
                "Rs {amt} debited from A/c XX{last4}. UPI/{name}. Ref:{ref}",
                "Axis Bank: Debit of Rs {amt} to {upi_id}. TXN {ref}",
                "UPI debit Rs {amt} {name}. Axis Ref {ref}",
            ],
            "sbi": [
                "SBI UPI Dr Rs {amt} to {name} A/c {masked}. TXN {ref}.",
                "SBI: Debited Rs {amt} UPI/{upi_id} Ref {ref}",
                "Rs {amt} debited for UPI txn to {name}. SBI Ref {ref}",
            ],
            "razorpay": [
                "Payment of Rs {amt} to {name}. Transaction ID {ref}",
                "Razorpay: Rs {amt} paid to {name}. Order {ref}",
            ],
            "reversal": [
                "REVERSAL: Credited Rs {amt} from {upi_id}. Ref {ref}.",
                "REFUND: Rs {amt} credited. Originally paid to {name}. Ref {ref}",
                "Chargeback Rs {amt} from {name}. Ref {ref}",
            ]
        }
    
    def generate(self, merchant: Dict, amount: float, timestamp: datetime,
                 channel: str, is_refund: bool = False) -> Dict[str, Any]:
        """Generate a transaction description."""
        
        # Select template based on channel
        if is_refund:
            template_list = self.templates["reversal"]
        else:
            template_list = self.templates.get(channel.lower(), self.templates["upi"])
        
        template = self.rng.choice(template_list)
        
        # Select merchant alias
        alias = self.rng.choice(merchant["alias_variants"])
        
        # Generate reference number
        ref = self._generate_ref()
        
        # Format timestamp
        ts_str = timestamp.strftime("%d-%b")
        
        # Last 4 digits of account
        last4 = str(int(self.rng.randint(1000, 9999)))
        
        # Fill template
        description = template.format(
            name=alias,
            upi_id=merchant["upi_id_masked"],
            amt=f"{amount:.2f}",
            ts=ts_str,
            ref=ref,
            last4=last4,
            masked=f"XX{last4}"
        )
        
        return {
            "description": description,
            "merchant_alias": alias,
            "reference": ref,
            "template_type": channel
        }
    
    def _generate_ref(self) -> str:
        """Generate a random reference number."""
        return f"{int(self.rng.randint(100000000000, 999999999999))}"


class NoiseGenerator:
    """Injects realistic noise into transaction descriptions."""
    
    def __init__(self, noise_level: str = "medium", seed: int = 42):
        self.noise_level = noise_level
        self.rng = random.Random(seed)
        
        # Noise probabilities by level
        self.noise_probs = {
            "low": 0.2,
            "medium": 0.4,
            "high": 0.6
        }
        self.base_prob = self.noise_probs.get(noise_level, 0.4)
    
    def apply_noise(self, description: str, merchant_name: str, 
                    category: str, amount: float) -> Tuple[str, List[str]]:
        """Apply various noise transformations."""
        noise_applied = []
        
        # Abbreviations
        if self.rng.random() < self.base_prob * 0.8:
            description = self._apply_abbreviations(description)
            noise_applied.append("abbreviations")
        
        # Truncations
        if self.rng.random() < self.base_prob * 0.6:
            description = self._apply_truncation(description, merchant_name)
            noise_applied.append("truncation")
        
        # Punctuation variance
        if self.rng.random() < self.base_prob * 0.5:
            description = self._apply_punctuation_noise(description)
            noise_applied.append("punctuation")
        
        # Case randomization
        if self.rng.random() < self.base_prob * 0.4:
            description = self._apply_case_noise(description)
            noise_applied.append("case")
        
        # Language mix (Hindi words)
        if self.rng.random() < 0.1:  # 10% regardless of noise level
            description = self._apply_language_mix(description, category)
            noise_applied.append("hindi")
        
        # Spelling drift
        if self.rng.random() < self.base_prob * 0.3:
            description = self._apply_spelling_drift(description)
            noise_applied.append("spelling")
        
        # GST add-on for Food/Shopping
        if category in ["Food", "Shopping"] and self.rng.random() < 0.2:
            description, amount = self._add_gst(description, amount)
            noise_applied.append("gst")
        
        return description, noise_applied
    
    def _apply_abbreviations(self, text: str) -> str:
        """Apply abbreviations."""
        abbrevs = {
            "transaction": self.rng.choice(["txn", "TXN", "Txn"]),
            "Transaction": self.rng.choice(["Txn", "TXN"]),
            "reference": self.rng.choice(["ref", "Ref", "REF"]),
            "Reference": self.rng.choice(["Ref", "REF"]),
            "account": self.rng.choice(["a/c", "A/c", "acc"]),
            "Account": self.rng.choice(["A/c", "Acc"]),
        }
        for word, abbrev in abbrevs.items():
            text = text.replace(word, abbrev)
        return text
    
    def _apply_truncation(self, text: str, merchant_name: str) -> str:
        """Truncate merchant names."""
        if len(merchant_name) > 15:
            truncated = merchant_name[:self.rng.randint(12, 18)]
            text = text.replace(merchant_name, truncated)
        return text
    
    def _apply_punctuation_noise(self, text: str) -> str:
        """Add or remove punctuation randomly."""
        if self.rng.random() < 0.5:
            # Remove some punctuation
            text = text.replace(".", " ")
            text = text.replace(",", "")
        else:
            # Add extra spaces
            text = re.sub(r'([.:])', r'\1 ', text)
        return text
    
    def _apply_case_noise(self, text: str) -> str:
        """Randomize casing."""
        if self.rng.random() < 0.5:
            return text.upper()
        return text
    
    def _apply_language_mix(self, text: str, category: str) -> str:
        """Mix in Hindi words."""
        for eng, hindi in HINDI_WORDS.items():
            if eng in text.lower() and self.rng.random() < 0.3:
                # Replace English word with Hindi transliteration
                text = re.sub(eng, hindi, text, flags=re.IGNORECASE)
        return text
    
    def _apply_spelling_drift(self, text: str) -> str:
        """Introduce common misspellings."""
        misspellings = {
            "restaurant": "restaurent",
            "Restaurant": "Restaurent",
            "medical": "medikal",
            "Medical": "Medikal",
            "canteen": "cantin",
        }
        for correct, wrong in misspellings.items():
            if correct in text:
                text = text.replace(correct, wrong)
        return text
    
    def _add_gst(self, text: str, amount: float) -> Tuple[str, float]:
        """Add GST information to text."""
        gst_rate = 0.18  # 18% GST
        base_amt = amount / (1 + gst_rate)
        gst_amt = amount - base_amt
        
        gst_text = f" (Base: Rs {base_amt:.2f} + GST Rs {gst_amt:.2f})"
        return text + gst_text, amount


class TransactionGenerator:
    """Main engine to generate synthetic transactions."""
    
    def __init__(self, merchant_db: MerchantDatabase, taxonomy: TaxonomyLoader,
                 template_engine: DescriptionTemplateEngine,
                 noise_generator: NoiseGenerator, seed: int = 42,
                 ambiguous_ratio: float = 0.05):
        self.merchant_db = merchant_db
        self.taxonomy = taxonomy
        self.template_engine = template_engine
        self.noise_generator = noise_generator
        self.rng = np.random.default_rng(seed)
        self.random_gen = random.Random(seed)
        self.ambiguous_ratio = ambiguous_ratio
    
    def generate(self, num_transactions: int, start_date: datetime,
                 end_date: datetime) -> List[Dict]:
        """Generate synthetic transactions."""
        print(f"💳 Generating {num_transactions} transactions...")
        
        transactions = []
        target_dist = self.taxonomy.get_target_distribution()
        categories = list(target_dist.keys())
        
        # Calculate transactions per category
        category_counts = {}
        for cat, weight in target_dist.items():
            category_counts[cat] = int(num_transactions * weight)
        
        # Adjust for rounding
        total = sum(category_counts.values())
        if total < num_transactions:
            # Add remaining to largest category
            largest_cat = max(target_dist, key=target_dist.get)
            category_counts[largest_cat] += (num_transactions - total)
        
        txn_id = 1
        for category, count in category_counts.items():
            for i in range(count):
                # Determine if this is an edge case
                edge_case_type = self._determine_edge_case()
                
                # Generate transaction
                txn = self._generate_transaction(
                    txn_id, category, start_date, end_date, edge_case_type
                )
                transactions.append(txn)
                txn_id += 1
                
                if txn_id % 10000 == 0:
                    print(f"  Generated {txn_id}/{num_transactions} transactions...")
        
        # Shuffle transactions
        self.random_gen.shuffle(transactions)
        
        print(f"✅ Generated {len(transactions)} transactions")
        return transactions
    
    def _determine_edge_case(self) -> Optional[str]:
        """Determine if this transaction should be an edge case."""
        rand = self.rng.random()
        
        # Use configured ambiguous ratio instead of fixed 5%
        if rand < self.ambiguous_ratio:
            return "ambiguous"
        elif rand < self.ambiguous_ratio + 0.03:  # 3% multi-intent
            return "multi_intent"
        elif rand < self.ambiguous_ratio + 0.08:  # 5% refunds
            return "refund"
        elif rand < self.ambiguous_ratio + 0.10:  # 2% fraud proxies
            return "fraud_proxy"
        else:
            return None
    
    def _generate_transaction(self, txn_id: int, category: str,
                             start_date: datetime, end_date: datetime,
                             edge_case_type: Optional[str]) -> Dict:
        """Generate a single transaction."""
        
        # Select merchant
        merchant = self.merchant_db.get_merchant_by_category(category)
        if not merchant:
            # Fallback to any merchant
            merchant = self.random_gen.choice(self.merchant_db.merchants)
        
        # Generate timestamp
        timestamp = self._generate_timestamp(start_date, end_date, category)
        
        # Generate amount
        if edge_case_type == "refund":
            amount = -self._generate_amount(merchant)
        else:
            amount = self._generate_amount(merchant)
        
        # Select channel
        channel = self._select_channel()
        
        # Generate description
        is_refund = (edge_case_type == "refund")
        desc_data = self.template_engine.generate(
            merchant, abs(amount), timestamp, channel, is_refund
        )
        
        description = desc_data["description"]
        
        # Apply noise (if not refund - refunds are typically cleaner)
        if not is_refund and edge_case_type != "fraud_proxy":
            description, noise_types = self.noise_generator.apply_noise(
                description, merchant["name"], category, abs(amount)
            )
        else:
            noise_types = []
        
        # Handle edge cases
        if edge_case_type == "ambiguous":
            # Remove merchant name, keep only UPI ID - generate variations
            ambiguous_templates = [
                f"UPI Dr to {merchant['upi_id_masked']}, Rs {abs(amount):.2f}. Ref {desc_data['reference']}.",
                f"Paid Rs {abs(amount):.2f} to {merchant['upi_id_masked']}. UTR {desc_data['reference']}.",
                f"Money sent to {merchant['upi_id_masked']}. Rs {abs(amount):.2f}. Ref {desc_data['reference']}.",
                f"Txn to {merchant['upi_id_masked']} of Rs {abs(amount):.2f}. Ref {desc_data['reference']}.",
                f"Debited Rs {abs(amount):.2f} to {merchant['upi_id_masked']}. Ref:{desc_data['reference']}",
                f"Payment Rs {abs(amount):.2f} to {merchant['upi_id_masked']}. TXN {desc_data['reference']}",
            ]
            description = self.random_gen.choice(ambiguous_templates)
        
        # Generate merchant hash
        merchant_hash = hashlib.sha256(
            f"{merchant['name']}{merchant['upi_id_masked']}".encode()
        ).hexdigest()[:16]
        
        # Prepare transaction record
        txn = {
            "id": f"TXN{txn_id:08d}",
            "ts": timestamp.isoformat(),
            "amount": amount,
            "currency": "INR",
            "channel": channel,
            "upi_id_masked": merchant["upi_id_masked"],
            "merchant_hash": merchant_hash,
            "description": description,
            "category_l1": category if not is_refund else "Income",
            "category_l2": merchant["category_l2"] if not is_refund else "Refunds",
            "city_state": merchant["city_state"],
            "notes": edge_case_type or "",
            "merchant_name": merchant["name"],  # For internal use
            "reference": desc_data["reference"]
        }
        
        return txn
    
    def _generate_timestamp(self, start_date: datetime, end_date: datetime,
                           category: str) -> datetime:
        """Generate realistic timestamp."""
        # Random date in range
        time_delta = end_date - start_date
        random_days = int(self.rng.integers(0, time_delta.days))
        date = start_date + timedelta(days=random_days)
        
        # Weekday bias (60% weekdays)
        if date.weekday() >= 5 and self.rng.random() < 0.4:
            # Weekend, re-roll to weekday
            date = date - timedelta(days=2)
        
        # Time of day based on category
        if category in ["Food"]:
            # Meal times: 8-10am, 12-2pm, 7-10pm
            hour_choices = list(range(8, 11)) + list(range(12, 15)) + list(range(19, 23))
            hour = int(self.rng.choice(hour_choices))
        elif category in ["Entertainment"]:
            # Evening/night
            hour = int(self.rng.integers(18, 24))
        elif category in ["Utilities", "Financial"]:
            # Business hours
            hour = int(self.rng.integers(9, 18))
        else:
            # Any time
            hour = int(self.rng.integers(6, 23))
        
        minute = int(self.rng.integers(0, 60))
        second = int(self.rng.integers(0, 60))
        
        return date.replace(hour=hour, minute=minute, second=second)
    
    def _generate_amount(self, merchant: Dict) -> float:
        """Generate transaction amount."""
        mu = merchant["typical_amount_mean"]
        sigma = merchant["typical_amount_std"]
        
        # Log-normal distribution
        amount = self.rng.lognormal(mu, sigma)
        
        # Round to 2 decimal places
        amount = round(amount, 2)
        
        # Clamp to reasonable range
        amount = max(10.0, min(amount, 500000.0))
        
        return amount
    
    def _select_channel(self) -> str:
        """Select transaction channel."""
        channels = ["UPI", "GPay", "PhonePe", "Paytm", "ICICI", "HDFC", "Axis", "SBI"]
        weights = [0.25, 0.20, 0.20, 0.15, 0.05, 0.05, 0.05, 0.05]
        
        return self.rng.choice(channels, p=weights)


class ExplainabilityAnnotator:
    """Adds explainability artifacts to transactions."""
    
    def __init__(self, taxonomy: TaxonomyLoader):
        self.taxonomy = taxonomy
    
    def annotate(self, transactions: List[Dict]) -> List[Dict]:
        """Add explainability fields to transactions."""
        print(f"🔍 Adding explainability annotations...")
        
        for txn in transactions:
            evidence_tokens = self._extract_evidence_tokens(txn)
            reason_hints = self._generate_reason_hints(txn, evidence_tokens)
            confidence_hint = self._calculate_confidence_hint(txn, evidence_tokens)
            
            txn["evidence_tokens"] = json.dumps(evidence_tokens)
            txn["reason_hints"] = reason_hints
            txn["confidence_hint"] = confidence_hint
        
        print(f"✅ Annotated {len(transactions)} transactions")
        return transactions
    
    def _extract_evidence_tokens(self, txn: Dict) -> List[str]:
        """Extract tokens that provide evidence for classification."""
        description = txn["description"].lower()
        category = txn["category_l1"]
        
        evidence = []
        
        # Keywords from taxonomy
        keywords = self.taxonomy.get_keywords(category)
        for kw in keywords:
            if kw in description:
                evidence.append(kw)
        
        # Merchant name
        if "merchant_name" in txn:
            merchant_words = txn["merchant_name"].lower().split()
            for word in merchant_words:
                if len(word) > 3 and word in description:
                    evidence.append(word)
        
        # Amount-based evidence
        if abs(txn["amount"]) > 10000:
            evidence.append("high_value")
        
        # Channel
        evidence.append(f"channel_{txn['channel'].lower()}")
        
        return list(set(evidence))
    
    def _generate_reason_hints(self, txn: Dict, evidence_tokens: List[str]) -> str:
        """Generate human-readable reason hints."""
        category = txn["category_l1"]
        
        hints = []
        
        # Merchant-based hint
        if "merchant_name" in txn:
            hints.append(f"Merchant: {txn['merchant_name']}")
        
        # Keyword hint
        cat_keywords = [t for t in evidence_tokens if t in self.taxonomy.get_keywords(category)]
        if cat_keywords:
            hints.append(f"Keywords: {', '.join(cat_keywords[:3])}")
        
        # Amount hint
        if abs(txn["amount"]) > 10000:
            hints.append("High-value transaction")
        
        return "; ".join(hints)
    
    def _calculate_confidence_hint(self, txn: Dict, evidence_tokens: List[str]) -> float:
        """Calculate rule-based confidence score."""
        confidence = 0.5  # Base confidence
        
        # Boost for branded merchants
        if "merchant_name" in txn:
            merchant = txn["merchant_name"]
            examples = self.taxonomy.get_examples(txn["category_l1"])
            if any(ex.lower() in merchant.lower() for ex in examples):
                confidence += 0.3
        
        # Boost for keyword matches
        cat_keywords = self.taxonomy.get_keywords(txn["category_l1"])
        keyword_matches = len([t for t in evidence_tokens if t in cat_keywords])
        confidence += min(0.2, keyword_matches * 0.05)
        
        # Reduce for edge cases
        if txn.get("notes") in ["ambiguous", "fraud_proxy"]:
            confidence -= 0.3
        
        # Reduce for high noise
        if len(txn.get("description", "")) > 200:  # Long, noisy descriptions
            confidence -= 0.1
        
        return max(0.1, min(0.99, confidence))


class BatchCurator:
    """Curates demo batches with specific characteristics."""
    
    def __init__(self, transactions: List[Dict], seed: int = 42):
        self.all_transactions = transactions
        self.rng = random.Random(seed)
    
    def create_batches(self, output_dir: Path) -> List[str]:
        """Create curated demo batches."""
        print(f"📦 Creating demo batches...")
        
        batch_dir = output_dir / "batches"
        batch_dir.mkdir(parents=True, exist_ok=True)
        
        batch_configs = [
            {
                "name": "office_weekday",
                "size": 300,
                "filters": {"categories": ["Food", "Transport", "Utilities"], "weekday": True},
                "description": "Typical office weekday spending"
            },
            {
                "name": "weekend_family",
                "size": 250,
                "filters": {"categories": ["Shopping", "Entertainment", "Food"], "weekend": True},
                "description": "Weekend family activities"
            },
            {
                "name": "new_month_bills",
                "size": 200,
                "filters": {"categories": ["Utilities", "Financial", "Housing"]},
                "description": "Monthly bills and EMIs"
            },
            {
                "name": "travel_week",
                "size": 350,
                "filters": {"categories": ["Transport", "Food", "Shopping"]},
                "description": "Travel and vacation spending"
            },
            {
                "name": "student_budget",
                "size": 200,
                "filters": {"categories": ["Food", "Education", "Transport"]},
                "description": "Student budget transactions"
            },
            {
                "name": "freelancer_irregular",
                "size": 400,
                "filters": {"categories": ["Income", "Food", "Utilities", "Shopping"]},
                "description": "Freelancer with irregular income"
            },
            {
                "name": "retiree_fixed",
                "size": 250,
                "filters": {"categories": ["Utilities", "Financial", "Health", "Food"]},
                "description": "Retiree with fixed expenses"
            },
            {
                "name": "high_value_txns",
                "size": 150,
                "filters": {"min_amount": 10000},
                "description": "High-value transactions"
            },
            {
                "name": "mixed_ambiguous",
                "size": 200,
                "filters": {"edge_cases": ["ambiguous", "multi_intent"]},
                "description": "Ambiguous transactions for HITL"
            },
            {
                "name": "refunds_returns",
                "size": 100,
                "filters": {"categories": ["Income"], "subcategory": "Refunds"},
                "description": "Refunds and chargebacks"
            },
            {
                "name": "crypto_emerging",
                "size": 150,
                "filters": {"categories": ["Emerging"]},
                "description": "Cryptocurrency and emerging tech"
            },
            {
                "name": "daily_routine",
                "size": 500,
                "filters": {"categories": ["Food", "Transport", "Personal Care"]},
                "description": "Daily routine expenses"
            },
        ]
        
        batch_files = []
        for config in batch_configs:
            batch_txns = self._select_transactions(config)
            batch_file = batch_dir / f"batch_{config['name']}.csv"
            meta_file = batch_dir / f"batch_{config['name']}_meta.json"
            
            self._save_batch(batch_txns, batch_file, meta_file, config)
            batch_files.append(str(batch_file))
        
        print(f"✅ Created {len(batch_configs)} demo batches in {batch_dir}")
        return batch_files
    
    def _select_transactions(self, config: Dict) -> List[Dict]:
        """Select transactions based on filters."""
        filters = config["filters"]
        candidates = self.all_transactions.copy()
        
        # Filter by categories
        if "categories" in filters:
            candidates = [t for t in candidates if t["category_l1"] in filters["categories"]]
        
        # Filter by amount
        if "min_amount" in filters:
            candidates = [t for t in candidates if abs(t["amount"]) >= filters["min_amount"]]
        
        # Filter by edge cases
        if "edge_cases" in filters:
            candidates = [t for t in candidates if t.get("notes") in filters["edge_cases"]]
        
        # Filter by subcategory
        if "subcategory" in filters:
            candidates = [t for t in candidates if t.get("category_l2") == filters["subcategory"]]
        
        # Filter by weekday/weekend
        if "weekday" in filters:
            candidates = [t for t in candidates 
                         if datetime.fromisoformat(t["ts"]).weekday() < 5]
        elif "weekend" in filters:
            candidates = [t for t in candidates 
                         if datetime.fromisoformat(t["ts"]).weekday() >= 5]
        
        # Sample desired size
        size = min(config["size"], len(candidates))
        return self.rng.sample(candidates, size)
    
    def _save_batch(self, transactions: List[Dict], batch_file: Path,
                   meta_file: Path, config: Dict):
        """Save batch to CSV with metadata."""
        # Save transactions
        if transactions:
            fieldnames = list(transactions[0].keys())
            # Remove internal fields
            fieldnames = [f for f in fieldnames if f not in ["merchant_name", "reference"]]
            
            with open(batch_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for txn in transactions:
                    row = {k: v for k, v in txn.items() if k in fieldnames}
                    writer.writerow(row)
        
        # Calculate metadata
        meta = {
            "name": config["name"],
            "description": config["description"],
            "transaction_count": len(transactions),
            "date_range": {
                "start": min(t["ts"] for t in transactions) if transactions else None,
                "end": max(t["ts"] for t in transactions) if transactions else None,
            },
            "category_distribution": dict(Counter(t["category_l1"] for t in transactions)),
            "total_amount": sum(t["amount"] for t in transactions),
            "avg_amount": np.mean([t["amount"] for t in transactions]) if transactions else 0,
            "filters": config["filters"]
        }
        
        with open(meta_file, 'w') as f:
            json.dump(meta, f, indent=2)


class QualityChecker:
    """Validates data quality and runs baseline classifier."""
    
    def __init__(self, transactions: List[Dict], taxonomy: TaxonomyLoader):
        self.transactions = transactions
        self.taxonomy = taxonomy
    
    def run_checks(self, output_path: Path) -> bool:
        """Run all quality checks."""
        print(f"✅ Running quality checks...")
        
        report = []
        all_passed = True
        
        # Check 1: Label distribution
        passed, msg = self._check_label_distribution()
        report.append(f"Label Distribution: {'✅ PASS' if passed else '❌ FAIL'}")
        report.append(msg)
        all_passed = all_passed and passed
        
        # Check 2: Spot check samples
        report.append("\n" + "="*60)
        report.append("Sample Transactions (Random 10):")
        report.append("="*60)
        samples = random.sample(self.transactions, min(10, len(self.transactions)))
        for i, txn in enumerate(samples, 1):
            report.append(f"\n{i}. {txn['description'][:100]}")
            report.append(f"   Category: {txn['category_l1']} > {txn['category_l2']}")
            report.append(f"   Amount: Rs {txn['amount']:.2f}, Confidence: {txn.get('confidence_hint', 0):.2f}")
        
        # Check 3: Baseline classifier
        try:
            passed, msg, metrics = self._run_baseline_classifier()
            report.append("\n" + "="*60)
            report.append(f"Baseline Classifier: {'✅ PASS' if passed else '❌ FAIL'}")
            report.append(msg)
            report.append(f"Metrics: {metrics}")
            all_passed = all_passed and passed
        except Exception as e:
            report.append(f"\n⚠️  Baseline classifier failed: {e}")
            report.append("This is optional - may be due to missing scikit-learn")
        
        # Save report
        report_text = "\n".join(report)
        with open(output_path, 'w') as f:
            f.write(report_text)
        
        print(report_text)
        print(f"\n💾 Quality report saved to {output_path}")
        
        return all_passed
    
    def _check_label_distribution(self) -> Tuple[bool, str]:
        """Check if label distribution is balanced."""
        category_counts = Counter(t["category_l1"] for t in self.transactions)
        total = len(self.transactions)
        
        report_lines = []
        passed = True
        
        target_dist = self.taxonomy.get_target_distribution()
        
        for cat, count in category_counts.most_common():
            pct = (count / total) * 100
            target_pct = target_dist.get(cat, 0) * 100
            diff = abs(pct - target_pct)
            
            # Check if within 3% of target
            status = "✓" if diff < 3.0 else "✗"
            if diff >= 3.0:
                passed = False
            
            report_lines.append(
                f"  {status} {cat:20s}: {count:5d} ({pct:5.2f}%) | Target: {target_pct:5.2f}%"
            )
        
        msg = "\n".join(report_lines)
        return passed, msg
    
    def _run_baseline_classifier(self) -> Tuple[bool, str, Dict]:
        """Run a simple baseline classifier to check separability."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import f1_score, classification_report
            from sklearn.model_selection import train_test_split
        except ImportError:
            return False, "scikit-learn not available", {}
        
        # Prepare data
        X = [t["description"] for t in self.transactions]
        y = [t["category_l1"] for t in self.transactions]
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train TF-IDF + LogisticRegression
        vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)
        
        clf = LogisticRegression(max_iter=500, random_state=42)
        clf.fit(X_train_vec, y_train)
        
        # Evaluate
        y_pred = clf.predict(X_test_vec)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        
        # Check if meets target
        target_f1 = 0.65
        passed = macro_f1 >= target_f1
        
        msg = f"  Macro F1: {macro_f1:.4f} (target: {target_f1:.2f})"
        
        metrics = {
            "macro_f1": macro_f1,
            "test_size": len(y_test)
        }
        
        return passed, msg, metrics


def main():
    parser = argparse.ArgumentParser(
        description='Generate synthetic Indian transaction data'
    )
    parser.add_argument('--rows', type=int, default=75000,
                       help='Number of transactions to generate')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--banks', type=str,
                       default='upi,gpay,phonepe,icici,hdfc,axis,sbi,paytm,razorpay',
                       help='Comma-separated list of banks/channels')
    parser.add_argument('--noise', type=str, default='medium',
                       choices=['low', 'medium', 'high'],
                       help='Noise level')
    parser.add_argument('--train-split', type=float, default=0.7,
                       help='Training set proportion')
    parser.add_argument('--val-split', type=float, default=0.15,
                       help='Validation set proportion')
    parser.add_argument('--output-dir', type=str, default='datasets/generated',
                       help='Output directory')
    parser.add_argument('--generate-batches', action='store_true',
                       help='Generate demo batches')
    parser.add_argument('--run-quality-checks', action='store_true',
                       help='Run quality validation checks')
    parser.add_argument('--taxonomy-path', type=str,
                       default='libs/ml-common/ml_common/taxonomy.json',
                       help='Path to taxonomy JSON file')
    parser.add_argument('--ambiguous-ratio', type=float, default=0.05,
                       help='Ratio of ambiguous transactions (0.0-1.0, default: 0.05)')
    
    args = parser.parse_args()
    
    # Setup
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*60)
    print("TXNomy Synthetic Indian Transaction Generator")
    print("="*60)
    print(f"Configuration:")
    print(f"  Transactions: {args.rows}")
    print(f"  Seed: {args.seed}")
    print(f"  Noise Level: {args.noise}")
    print(f"  Ambiguous Ratio: {args.ambiguous_ratio*100:.1f}%")
    print(f"  Output: {output_dir}")
    print("="*60 + "\n")
    
    # Load taxonomy
    print("📚 Loading taxonomy...")
    taxonomy = TaxonomyLoader(args.taxonomy_path)
    print(f"✅ Loaded {len(taxonomy.get_category_names())} categories\n")
    
    # Generate merchant database
    merchant_db = MerchantDatabase(taxonomy, seed=args.seed)
    merchants = merchant_db.generate(target_count=8000)
    merchant_db.save_to_csv(output_dir / "merchants.csv")
    print()
    
    # Initialize generators
    template_engine = DescriptionTemplateEngine(seed=args.seed)
    noise_generator = NoiseGenerator(noise_level=args.noise, seed=args.seed)
    
    # Generate transactions
    txn_generator = TransactionGenerator(
        merchant_db, taxonomy, template_engine, noise_generator, 
        seed=args.seed, ambiguous_ratio=args.ambiguous_ratio
    )
    
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2025, 12, 31)
    
    transactions = txn_generator.generate(args.rows, start_date, end_date)
    print()
    
    # Add explainability annotations
    explainability = ExplainabilityAnnotator(taxonomy)
    transactions = explainability.annotate(transactions)
    print()
    
    # Split into train/val/test
    random.Random(args.seed).shuffle(transactions)
    
    train_size = int(len(transactions) * args.train_split)
    val_size = int(len(transactions) * args.val_split)
    
    train_txns = transactions[:train_size]
    val_txns = transactions[train_size:train_size + val_size]
    test_txns = transactions[train_size + val_size:]
    
    print(f"📊 Splitting data:")
    print(f"  Train: {len(train_txns)} ({args.train_split*100:.0f}%)")
    print(f"  Val:   {len(val_txns)} ({args.val_split*100:.0f}%)")
    print(f"  Test:  {len(test_txns)} ({(1-args.train_split-args.val_split)*100:.0f}%)")
    print()
    
    # Save splits
    def save_transactions(txns: List[Dict], filepath: Path):
        if txns:
            fieldnames = [
                "id", "ts", "amount", "currency", "channel", "upi_id_masked",
                "merchant_hash", "description", "category_l1", "category_l2",
                "city_state", "notes", "evidence_tokens", "reason_hints",
                "confidence_hint"
            ]
            
            with open(filepath, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for txn in txns:
                    row = {k: txn.get(k, '') for k in fieldnames}
                    writer.writerow(row)
            print(f"💾 Saved {len(txns)} transactions to {filepath}")
    
    save_transactions(train_txns, output_dir / "transactions_train.csv")
    save_transactions(val_txns, output_dir / "transactions_val.csv")
    save_transactions(test_txns, output_dir / "transactions_test.csv")
    print()
    
    # Generate demo batches
    if args.generate_batches:
        batch_curator = BatchCurator(transactions, seed=args.seed)
        batch_curator.create_batches(output_dir)
        print()
    
    # Run quality checks
    if args.run_quality_checks:
        quality_checker = QualityChecker(transactions, taxonomy)
        quality_checker.run_checks(output_dir / "quality_report.txt")
        print()
    
    print("="*60)
    print("✅ Generation complete!")
    print(f"📁 Output directory: {output_dir}")
    print("="*60)


if __name__ == '__main__':
    main()
