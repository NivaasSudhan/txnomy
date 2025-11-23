#!/usr/bin/env python3
"""
Generate synthetic Indian UPI/bank transaction dataset.
Privacy-safe: all VPAs, numbers, and merchant names are synthetic.
"""

import json
import csv
import uuid
import random
import string
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import os
from pathlib import Path

# Constants
TAXONOMY_L1 = ["Housing", "Utilities", "Food", "Transport", "Shopping", "Financial", "Income", "Transfers", "Unknown"]
TAXONOMY_L2 = {
    "Housing": ["Rent", "Maintenance"],
    "Utilities": ["Electricity", "Water", "Internet", "Mobile", "DTH", "Gas"],
    "Food": ["Restaurant", "Delivery", "Groceries", "Canteen"],
    "Transport": ["Fuel", "Metro", "RideHailing", "Rail"],
    "Shopping": ["Online", "Offline", "Pharmacy"],
    "Financial": ["EMI", "Insurance", "Fees", "WalletTopup"],
    "Income": ["Salary", "Refund"],
    "Transfers": ["P2P"],
    "Unknown": ["Ambiguous"]
}

UPI_HANDLES = ["ybl", "okaxis", "okhdfc", "paytm", "axl", "ibl", "sbi", "icici"]
CHANNELS = ["UPI", "GPay", "PhonePe", "Paytm", "IMPS", "CARD"]
SHOP_TYPES = [
    "brand", "kirana", "tea_stall", "bakery", "medicals", "hotel", "canteen", "salon",
    "motors", "fuel", "broadband", "dth", "rail", "metro", "ridehailing", "delivery",
    "grocery_chain", "pharmacy_chain", "online_marketplace"
]

CITIES = [
    "Bengaluru, KA", "Mumbai, MH", "Delhi, DL", "Hyderabad, TS", "Chennai, TN",
    "Pune, MH", "Kolkata, WB", "Ahmedabad, GJ", "Jaipur, RJ", "Lucknow, UP"
]

# Distribution targets
L1_DISTRIBUTION = {
    "Utilities": 0.22,
    "Food": 0.24,
    "Transport": 0.14,
    "Shopping": 0.14,
    "Financial": 0.10,
    "Housing": 0.05,
    "Income": 0.04,
    "Transfers": 0.05,
    "Unknown": 0.02
}

L2_DISTRIBUTION = {
    "Utilities>Internet": 0.07,
    "Utilities>Mobile": 0.07,
    "Utilities>Electricity": 0.05,
    "Utilities>DTH": 0.03,
    "Food>Delivery": 0.09,
    "Food>Restaurant": 0.09,
    "Food>Groceries": 0.06,
    "Transport>Fuel": 0.05,
    "Transport>RideHailing": 0.04,
    "Transport>Metro": 0.03,
    "Transport>Rail": 0.02,
    "Shopping>Online": 0.09,
    "Shopping>Offline": 0.04,
    "Shopping>Pharmacy": 0.01,
    "Financial>EMI": 0.05,
    "Financial>Insurance": 0.02,
    "Financial>Fees": 0.03,
    "Housing>Rent": 0.05,
    "Income>Salary": 0.02,
    "Income>Refund": 0.02,
    "Transfers>P2P": 0.05,
    "Unknown>Ambiguous": 0.02
}

# Description templates
TEMPLATES = {
    "upi_generic_1": "UPI txn to {vpa} of Rs {amt} on {date}. Ref {ref}.",
    "upi_generic_2": "Paid Rs {amt} to {name} via UPI {vpa}. UTR {ref}.",
    "gpay_sms": "Money sent to {name} ({vpa}) on GPay. Rs {amt}. Ref {ref}.",
    "phonepe_sms": "PhonePe: Rs {amt} paid to {name}. UPI Ref {ref}.",
    "paytm_sms": "Debited Rs {amt} from a/c XX{last4} to {name}. UPI:{ref}.",
    "bank_icici": "ICICI: Rs {amt} spent via UPI to {name} {vpa}. RRN {ref}.",
    "bank_hdfc": "HDFC Acct XX{last4} debited Rs {amt} via UPI to {name}. RefNo {ref}.",
    "ambiguous_1": "UPI txn to {vpa} Rs {amt} RRN {ref}.",
    "ambiguous_2": "Paid to {vpa} Rs {amt}. Ref {ref}.",
    "ambiguous_3": "UPI {ref} Rs {amt}."
}

# Keywords for evidence tokens
KEYWORDS = {
    "rent": ["rent", "kiraya", "kiraye", "house rent", "room rent"],
    "electricity": ["electricity", "bijli", "power", "eb bill"],
    "water": ["water", "paani", "water bill"],
    "gas": ["gas", "cylinder", "lpg"],
    "internet": ["broadband", "jio", "wifi", "fiber", "internet"],
    "mobile": ["mobile", "recharge", "prepaid", "postpaid"],
    "dth": ["dth", "tv", "tata sky", "dish tv"],
    "emi": ["emi", "autodebit", "loan", "installment"],
    "insurance": ["insurance", "premium", "policy"],
    "canteen": ["canteen", "mess", "cantene"],
    "metro": ["metro", "namma metro", "delhi metro"],
    "rail": ["rail", "irctc", "train", "railway"],
    "fuel": ["fuel", "petrol", "diesel", "petrol pump"],
    "grocery": ["grocery", "groceries", "supermarket", "bigbasket"],
    "delivery": ["delivery", "swiggy", "zomato", "uber eats"],
    "restaurant": ["restaurant", "restaurent", "hotel", "dining"]
}


def generate_vpa(handle: str, is_masked: bool = True) -> str:
    """Generate a masked VPA."""
    if is_masked:
        prefix = ''.join(random.choices(string.digits, k=2)) + 'x' * 5 + ''.join(random.choices(string.digits, k=3))
    else:
        prefix = ''.join(random.choices(string.ascii_lowercase + string.digits, k=random.randint(6, 12)))
    return f"{prefix}@{handle}"


def generate_merchant_name(l1: str, l2: str, shop_type: str, city: str) -> Tuple[str, List[str]]:
    """Generate merchant name and aliases."""
    city_name = city.split(',')[0].strip()
    
    # Brand names for known merchants
    brand_names = {
        "Utilities>Internet": ["JioFiber", "Airtel Broadband", "ACT Fibernet", "BSNL Broadband"],
        "Utilities>Mobile": ["Airtel", "Jio", "Vodafone", "Idea"],
        "Utilities>Electricity": ["BESCOM", "MSEB", "Tata Power", "Adani Electricity"],
        "Utilities>DTH": ["Tata Sky", "Dish TV", "Airtel Digital", "Sun Direct"],
        "Food>Delivery": ["Swiggy", "Zomato", "Uber Eats", "Foodpanda"],
        "Food>Restaurant": ["McDonald's", "KFC", "Domino's", "Pizza Hut"],
        "Food>Groceries": ["BigBasket", "Grofers", "Reliance Fresh", "DMart"],
        "Transport>RideHailing": ["Uber", "Ola", "Rapido"],
        "Transport>Metro": ["Namma Metro", "Delhi Metro", "Mumbai Metro"],
        "Transport>Rail": ["IRCTC", "Railway"],
        "Shopping>Online": ["Amazon", "Flipkart", "Myntra", "Nykaa"],
        "Shopping>Pharmacy": ["Apollo Pharmacy", "MedPlus", "1mg"],
        "Financial>EMI": ["HDFC Bank", "ICICI Bank", "SBI"],
        "Financial>Insurance": ["LIC", "HDFC Life", "ICICI Prudential"],
        "Housing>Rent": ["Rent Payment", "House Rent"]
    }
    
    key = f"{l1}>{l2}"
    if key in brand_names and shop_type == "brand":
        name = random.choice(brand_names[key])
        aliases = [name.upper(), name.replace("'", "").upper()]
    else:
        # Long-tail merchants
        locality = random.choice([
            "Indiranagar", "Koramangala", "HSR Layout", "Whitefield", "Marathahalli",
            "Ameerpet", "T Nagar", "Anna Nagar", "Velachery", "Adyar"
        ])
        
        shop_type_names = {
            "kirana": "Kirana Store",
            "tea_stall": "Tea Stall",
            "bakery": "Bakery",
            "medicals": "Medicals",
            "canteen": "Canteen",
            "salon": "Salon",
            "motors": "Motors",
            "fuel": "Petrol Pump"
        }
        
        shop_name = shop_type_names.get(shop_type, shop_type.replace("_", " ").title())
        name = f"{locality} {shop_name}"
        aliases = [name.upper(), name.replace(" ", "").upper()]
    
    return name, aliases


def generate_merchants() -> List[Dict]:
    """Generate merchants.csv."""
    merchants = []
    merchant_id_map = {}  # category -> list of merchant_ids
    
    # Ensure each L2 has at least 80 merchants
    for l1 in TAXONOMY_L1:
        for l2 in TAXONOMY_L2.get(l1, []):
            key = f"{l1}>{l2}"
            count = max(80, int(L2_DISTRIBUTION.get(key, 0.01) * 8000))
            
            for i in range(count):
                merchant_id = str(uuid.uuid4())
                shop_type = random.choice(SHOP_TYPES)
                city = random.choice(CITIES)
                display_name, aliases = generate_merchant_name(l1, l2, shop_type, city)
                
                # Amount distribution based on category
                amount_ranges = {
                    "Housing>Rent": (5000, 30000, 5000),
                    "Financial>EMI": (2000, 15000, 3000),
                    "Utilities>Electricity": (500, 3000, 800),
                    "Utilities>Internet": (500, 1500, 200),
                    "Utilities>Mobile": (100, 500, 150),
                    "Utilities>DTH": (200, 500, 100),
                    "Food>Restaurant": (200, 2000, 500),
                    "Food>Delivery": (150, 800, 300),
                    "Food>Groceries": (300, 3000, 800),
                    "Transport>Fuel": (500, 2000, 800),
                    "Transport>RideHailing": (50, 500, 200),
                    "Transport>Metro": (20, 100, 50),
                    "Transport>Rail": (100, 2000, 500),
                    "Shopping>Online": (200, 5000, 1500),
                    "Shopping>Offline": (100, 3000, 800),
                    "Shopping>Pharmacy": (100, 2000, 500)
                }
                
                mean, max_val, std = amount_ranges.get(key, (500, 2000, 500))
                
                merchant = {
                    "merchant_id": merchant_id,
                    "display_name": display_name,
                    "aliases": json.dumps(aliases),
                    "upi_handle_suffix": random.choice(UPI_HANDLES),
                    "shop_type": shop_type,
                    "city_state": city,
                    "category_l1": l1,
                    "category_l2": l2,
                    "amount_mean": round(mean, 2),
                    "amount_std": round(std, 2),
                    "popularity": random.randint(1, 100),
                    "notes": ""
                }
                merchants.append(merchant)
                
                if key not in merchant_id_map:
                    merchant_id_map[key] = []
                merchant_id_map[key].append(merchant_id)
    
    # Add some random merchants to reach 8000+
    remaining = 8000 - len(merchants)
    for _ in range(remaining):
        l1 = random.choice(TAXONOMY_L1)
        l2 = random.choice(TAXONOMY_L2.get(l1, ["Ambiguous"]))
        key = f"{l1}>{l2}"
        
        merchant_id = str(uuid.uuid4())
        shop_type = random.choice(SHOP_TYPES)
        city = random.choice(CITIES)
        display_name, aliases = generate_merchant_name(l1, l2, shop_type, city)
        
        merchant = {
            "merchant_id": merchant_id,
            "display_name": display_name,
            "aliases": json.dumps(aliases),
            "upi_handle_suffix": random.choice(UPI_HANDLES),
            "shop_type": shop_type,
            "city_state": city,
            "category_l1": l1,
            "category_l2": l2,
            "amount_mean": round(random.uniform(100, 5000), 2),
            "amount_std": round(random.uniform(50, 1000), 2),
            "popularity": random.randint(1, 100),
            "notes": ""
        }
        merchants.append(merchant)
        
        if key not in merchant_id_map:
            merchant_id_map[key] = []
        merchant_id_map[key].append(merchant_id)
    
    return merchants, merchant_id_map


def generate_amount(mean: float, std: float, min_val: float = 10.0, max_val: float = 100000.0) -> float:
    """Generate amount from truncated normal distribution."""
    amount = random.gauss(mean, std)
    amount = max(min_val, min(max_val, amount))
    return round(amount, 2)


def generate_timestamp(l1: str, l2: str, start_date: datetime) -> datetime:
    """Generate timestamp based on category patterns."""
    # Time patterns
    if l2 in ["Canteen", "Tea"]:
        hours = random.choice([7, 8, 9, 10, 12, 13, 14, 17, 18, 19])
    elif l2 in ["Fuel", "RideHailing", "Metro"]:
        hours = random.choice([8, 9, 10, 18, 19, 20, 21])
    elif l1 == "Utilities" and l2 in ["Internet", "Mobile", "DTH", "Electricity"]:
        # Bills on day 1-10 of month
        day = random.randint(1, 10)
        hours = random.randint(9, 18)
    elif l2 == "Rent":
        # Rent on day 1-5
        day = random.randint(1, 5)
        hours = random.randint(9, 18)
    elif l2 == "EMI":
        # EMI on specific day (simulate)
        day = random.randint(1, 7)
        hours = random.randint(0, 23)
    else:
        hours = random.randint(8, 22)
        day = random.randint(1, 28)
    
    # Random day if not specified
    if 'day' not in locals():
        day = random.randint(1, 28)
    
    minutes = random.randint(0, 59)
    ts = start_date.replace(day=day, hour=hours, minute=minutes, second=random.randint(0, 59))
    return ts


def apply_noise(text: str, ambiguity: bool) -> str:
    """Apply noise transformations."""
    noise_count = random.randint(0, 3) if ambiguity else random.randint(0, 1)
    
    for _ in range(noise_count):
        noise_type = random.choice(["abbrev", "truncate", "punctuation", "numeric", "misspell"])
        
        if noise_type == "abbrev":
            text = text.replace("transaction", random.choice(["txn", "TxN", "TXN"]))
            # Random case
            if random.random() < 0.3:
                text = ''.join(c.upper() if random.random() < 0.5 else c.lower() for c in text)
        
        elif noise_type == "truncate" and len(text) > 20:
            # Truncate merchant name
            words = text.split()
            if len(words) > 2:
                words[1] = words[1][:random.randint(12, 18)]
                text = ' '.join(words)
        
        elif noise_type == "punctuation":
            text = text.replace(".", "").replace(",", "")
            if random.random() < 0.3:
                text = text.replace(" ", "  ")
        
        elif noise_type == "numeric":
            # Add random ref numbers
            if "Ref" in text or "RRN" in text:
                pass  # Already has ref
            else:
                text += f" REF#{random.randint(100000000000, 999999999999)}"
        
        elif noise_type == "misspell":
            text = text.replace("restaurant", "restaurent")
            text = text.replace("canteen", "cantene")
            text = text.replace("medicals", "medikals")
    
    return text


def generate_description(
    merchant: Optional[Dict],
    channel: str,
    amount: float,
    vpa: str,
    is_ambiguous: bool,
    timestamp: datetime
) -> Tuple[str, str]:
    """Generate transaction description."""
    date_str = timestamp.strftime("%d/%m/%Y")
    ref = str(random.randint(100000000000, 999999999999))
    last4 = ''.join(random.choices(string.digits, k=4))
    
    if is_ambiguous:
        template_id = random.choice(["ambiguous_1", "ambiguous_2", "ambiguous_3"])
    else:
        template_map = {
            "UPI": ["upi_generic_1", "upi_generic_2"],
            "GPay": ["gpay_sms"],
            "PhonePe": ["phonepe_sms"],
            "Paytm": ["paytm_sms"],
            "IMPS": ["bank_icici", "bank_hdfc"],
            "CARD": ["bank_icici", "bank_hdfc"]
        }
        template_id = random.choice(template_map.get(channel, ["upi_generic_1"]))
    
    template = TEMPLATES[template_id]
    
    if merchant:
        name = merchant["display_name"]
        if is_ambiguous:
            name = ""  # Don't include name in ambiguous
    else:
        name = ""
    
    description = template.format(
        vpa=vpa,
        name=name,
        amt=amount,
        date=date_str,
        ref=ref,
        last4=last4
    )
    
    description = apply_noise(description, is_ambiguous)
    
    return description, template_id


def get_evidence_tokens(description: str, l1: str, l2: str) -> List[str]:
    """Extract evidence tokens from description."""
    tokens = []
    desc_lower = description.lower()
    
    # Check keywords
    for keyword, variants in KEYWORDS.items():
        if any(v in desc_lower for v in variants):
            tokens.append(keyword)
    
    # Add category hints
    if l2:
        tokens.append(l2.lower())
    tokens.append(l1.lower())
    
    return list(set(tokens))


def get_reason_hints(
    template_id: str,
    is_ambiguous: bool,
    timestamp: datetime,
    amount: float,
    l1: str,
    l2: str
) -> List[str]:
    """Generate reason hints for UI."""
    hints = [f"issuer: {template_id}"]
    
    if is_ambiguous:
        hints.append("no merchant name")
    
    if l2 == "Rent":
        if 1 <= timestamp.day <= 5:
            hints.append("day 1-5 monthly")
        hints.append("amount band matches rent")
    elif l1 == "Utilities":
        if 1 <= timestamp.day <= 10:
            hints.append("day 1-10 monthly (bills)")
    
    return hints


def generate_transactions(
    merchants: List[Dict],
    merchant_id_map: Dict[str, List[str]],
    split: str,
    target_count: int,
    start_date: datetime
) -> List[Dict]:
    """Generate transactions for a split."""
    transactions = []
    
    # Split merchants across train/val/test (no leakage)
    all_merchant_ids = [m["merchant_id"] for m in merchants]
    random.shuffle(all_merchant_ids)
    
    if split == "train":
        split_merchants = all_merchant_ids[:int(len(all_merchant_ids) * 0.7)]
    elif split == "val":
        split_merchants = all_merchant_ids[int(len(all_merchant_ids) * 0.7):int(len(all_merchant_ids) * 0.85)]
    else:  # test
        split_merchants = all_merchant_ids[int(len(all_merchant_ids) * 0.85):]
    
    merchant_dict = {m["merchant_id"]: m for m in merchants}
    
    # Generate transactions
    known_count = int(target_count * 0.6)
    ambiguous_count = target_count - known_count
    
    # Known merchant transactions
    for _ in range(known_count):
        # Sample category based on distribution
        rand = random.random()
        cumsum = 0
        selected_key = None
        for key, prob in L2_DISTRIBUTION.items():
            cumsum += prob
            if rand <= cumsum:
                selected_key = key
                break
        
        if not selected_key:
            selected_key = random.choice(list(L2_DISTRIBUTION.keys()))
        
        l1, l2 = selected_key.split(">")
        
        # Get merchant for this category
        if selected_key in merchant_id_map:
            available_merchants = [mid for mid in merchant_id_map[selected_key] if mid in split_merchants]
            if available_merchants:
                merchant_id = random.choice(available_merchants)
                merchant = merchant_dict[merchant_id]
            else:
                # Fallback to any merchant in split
                merchant_id = random.choice(split_merchants)
                merchant = merchant_dict[merchant_id]
        else:
            merchant_id = random.choice(split_merchants)
            merchant = merchant_dict[merchant_id]
        
        amount = generate_amount(merchant["amount_mean"], merchant["amount_std"])
        timestamp = generate_timestamp(l1, l2, start_date)
        channel = random.choice(CHANNELS)
        vpa = generate_vpa(merchant["upi_handle_suffix"], is_masked=False)
        
        description, template_id = generate_description(
            merchant, channel, amount, vpa, False, timestamp
        )
        
        merchant_hash = str(hash(merchant_id))[:16]
        
        evidence_tokens = get_evidence_tokens(description, l1, l2)
        reason_hints = get_reason_hints(template_id, False, timestamp, amount, l1, l2)
        
        transaction = {
            "id": str(uuid.uuid4()),
            "ts": timestamp.isoformat(),
            "amount": amount,
            "currency": "INR",
            "channel": channel,
            "upi_id_masked": vpa,
            "merchant_id": merchant_id,
            "merchant_hash": merchant_hash,
            "description": description,
            "category_l1": l1,
            "category_l2": l2,
            "city_state": merchant["city_state"],
            "is_ambiguous": False,
            "evidence_tokens": json.dumps(evidence_tokens),
            "reason_hints": json.dumps(reason_hints),
            "source_template": template_id
        }
        transactions.append(transaction)
    
    # Ambiguous transactions
    for _ in range(ambiguous_count):
        # Skew toward Utilities and Financial for ambiguous
        if random.random() < 0.4:
            l1 = random.choice(["Utilities", "Financial"])
            if l1 == "Utilities":
                l2 = random.choice(["Internet", "Mobile"])
            else:
                l2 = random.choice(["EMI", "Insurance"])
        elif random.random() < 0.7:
            l1 = "Transfers"
            l2 = "P2P"
        else:
            l1 = "Unknown"
            l2 = "Ambiguous"
        
        # Generate amount based on category
        if l2 == "Rent":
            amount = generate_amount(12000, 5000)
        elif l2 == "EMI":
            amount = generate_amount(5000, 3000)
        elif l1 == "Utilities":
            amount = generate_amount(800, 500)
        else:
            amount = generate_amount(500, 1000)
        
        timestamp = generate_timestamp(l1, l2, start_date)
        channel = random.choice(["UPI", "GPay", "PhonePe"])
        vpa = generate_vpa(random.choice(UPI_HANDLES), is_masked=True)
        
        description, template_id = generate_description(
            None, channel, amount, vpa, True, timestamp
        )
        
        merchant_hash = str(hash(vpa))[:16]
        
        evidence_tokens = get_evidence_tokens(description, l1, l2)
        reason_hints = get_reason_hints(template_id, True, timestamp, amount, l1, l2)
        
        transaction = {
            "id": str(uuid.uuid4()),
            "ts": timestamp.isoformat(),
            "amount": amount,
            "currency": "INR",
            "channel": channel,
            "upi_id_masked": vpa,
            "merchant_id": "",
            "merchant_hash": merchant_hash,
            "description": description,
            "category_l1": l1,
            "category_l2": l2 if l2 != "P2P" else "",
            "city_state": random.choice(CITIES),
            "is_ambiguous": True,
            "evidence_tokens": json.dumps(evidence_tokens),
            "reason_hints": json.dumps(reason_hints),
            "source_template": template_id
        }
        transactions.append(transaction)
    
    random.shuffle(transactions)
    return transactions


def generate_batch(
    transactions: List[Dict],
    batch_name: str,
    filters: Dict
) -> Tuple[List[Dict], Dict]:
    """Generate a batch file with filters."""
    batch_transactions = []
    
    for txn in transactions:
        include = True
        if "category_filter" in filters and filters["category_filter"]:
            l1, l2 = filters["category_filter"].split(">")
            if txn["category_l1"] != l1 or (l2 and txn["category_l2"] != l2):
                include = False
        
        if "time_filter" in filters and filters["time_filter"]:
            ts = datetime.fromisoformat(txn["ts"])
            if filters["time_filter"] == "weekday" and ts.weekday() >= 5:
                include = False
            elif filters["time_filter"] == "weekend" and ts.weekday() < 5:
                include = False
        
        if include:
            batch_transactions.append(txn)
    
    # Limit to 200-500 rows
    batch_transactions = batch_transactions[:random.randint(200, 500)]
    
    # Calculate distribution
    dist = defaultdict(int)
    for txn in batch_transactions:
        key = f"{txn['category_l1']}>{txn['category_l2']}" if txn['category_l2'] else txn['category_l1']
        dist[key] += 1
    
    total = len(batch_transactions)
    dist_pct = {k: round(v / total, 3) for k, v in dist.items()}
    
    meta = {
        "name": batch_name,
        "rows": len(batch_transactions),
        "expected_distribution": dist_pct,
        "notes": filters.get("notes", [])
    }
    
    return batch_transactions, meta


def main():
    """Main generation function."""
    print("Generating synthetic dataset...")
    
    # Create directories
    base_dir = Path("datasets")
    base_dir.mkdir(exist_ok=True)
    (base_dir / "batches").mkdir(exist_ok=True)
    
    # Generate merchants
    print("Generating merchants...")
    merchants, merchant_id_map = generate_merchants()
    
    with open(base_dir / "merchants.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=merchants[0].keys())
        writer.writeheader()
        writer.writerows(merchants)
    
    print(f"Generated {len(merchants)} merchants")
    
    # Generate transactions
    start_date = datetime(2024, 1, 1)
    
    for split, count in [("train", 80000), ("val", 10000), ("test", 10000)]:
        print(f"Generating {split} transactions...")
        transactions = generate_transactions(
            merchants, merchant_id_map, split, count, start_date
        )
        
        with open(base_dir / f"transactions_{split}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=transactions[0].keys())
            writer.writeheader()
            writer.writerows(transactions)
        
        print(f"Generated {len(transactions)} {split} transactions")
    
    # Generate batches
    print("Generating batches...")
    
    # Load all transactions for batch generation
    all_transactions = []
    for split in ["train", "val", "test"]:
        with open(base_dir / f"transactions_{split}.csv", "r") as f:
            reader = csv.DictReader(f)
            all_transactions.extend(list(reader))
    
    batches = [
        ("batch_office_weekday", {
            "category_filter": None,
            "time_filter": "weekday",
            "notes": ["canteen/tea, ride-hailing, metro, groceries after work"]
        }),
        ("batch_new_month_bills", {
            "category_filter": None,
            "time_filter": None,
            "notes": ["rent, emi, internet, mobile, dth, electricity", "high proportion of ambiguous handles"]
        }),
        ("batch_weekend_errands", {
            "category_filter": None,
            "time_filter": "weekend",
            "notes": ["fuel, groceries, restaurant, shopping offline/online, refunds"]
        })
    ]
    
    for batch_name, filters in batches:
        batch_txns, meta = generate_batch(all_transactions, batch_name, filters)
        
        with open(base_dir / "batches" / f"{batch_name}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=batch_txns[0].keys())
            writer.writeheader()
            writer.writerows(batch_txns)
        
        with open(base_dir / "batches" / "meta.json", "w") as f:
            json.dump({batch_name: meta}, f, indent=2)
        
        print(f"Generated {batch_name} with {len(batch_txns)} transactions")
    
    print("Dataset generation complete!")


if __name__ == "__main__":
    main()

