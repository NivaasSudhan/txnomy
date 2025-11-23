# TXNomy Datasets

## Overview

This directory contains datasets for training, validation, and testing the transaction classification system. We provide a comprehensive **synthetic Indian transaction dataset generator** that creates 75,000 realistic transaction descriptions from Indian banks and UPI platforms.

## Quick Start

### Generate Full Dataset (75k transactions)

```bash
python scripts/gen_synthetic.py \
  --rows 75000 \
  --output-dir datasets/generated/ \
  --generate-batches \
  --run-quality-checks
```

This will create:
- **Training set:** 52,500 transactions (70%)
- **Validation set:** 11,250 transactions (15%)
- **Test set:** 11,250 transactions (15%)
- **Merchant database:** 8,000 merchants
- **Demo batches:** 12 curated persona-based batches
- **Quality report:** Distribution analysis & baseline F1 score

### Output Files

```
datasets/generated/
├── merchants.csv                 # 8k merchant database with metadata
├── transactions_train.csv        # Training data
├── transactions_val.csv          # Validation data
├── transactions_test.csv         # Test data
├── quality_report.txt            # Quality metrics & validation
├── DATASET_CARD.md               # Comprehensive dataset documentation
└── batches/                      # Demo batches (12 persona sets)
    ├── batch_office_weekday.csv
    ├── batch_weekend_family.csv
    └── ... (10 more batches)
```

## Dataset Features

### 🇮🇳 Indian Context

- **10+ Banks/UPI:** UPI, GPay, PhonePe, Paytm, ICICI, HDFC, Axis, SBI, Razorpay
- **12 Categories:** Housing, Utilities, Food, Transport, Shopping, Financial, Income, Health, Entertainment, Education, Personal Care, Emerging (Crypto)
- **8,000 Merchants:** 50% real Indian brands (Swiggy, DMart, Airtel) + 50% long-tail local (Indiranagar Tea Stall, Bandra Kirana)
- **Regional Coverage:** 50+ Indian cities and localities

### 🎯 ML-Ready Features

- **Ground Truth Labels:** L1 and L2 category labels for all transactions
- **Explainability Artifacts:** Evidence tokens, reason hints, confidence scores
- **Edge Cases:** 15% ambiguous, multi-intent, refunds, fraud proxies
- **Realistic Noise:** Abbreviations, truncations, Hindi words, spelling errors, GST

### 📊 Quality Validation

- **Balanced Distribution:** 8-12% per L1 category (target)
- **Baseline Classifier:** TF-IDF + LogisticRegression, target macro-F1 ≥ 0.65
- **Spot Checks:** 100 random samples logged for manual review

## Dataset Schema

### Core Columns

| Column | Type | Description |
|--------|------|-------------|
| `id` | string | Unique transaction ID |
| `ts` | ISO datetime | Transaction timestamp |
| `amount` | float | Amount in INR (negative for refunds) |
| `currency` | string | Always "INR" |
| `channel` | string | Payment channel (UPI, GPay, PhonePe, etc.) |
| `upi_id_masked` | string | Masked UPI ID (e.g., "123456@okicici") |
| `merchant_hash` | string | SHA256 hash of merchant+UPI |
| `description` | string | **Raw transaction string (ML input)** |
| `category_l1` | string | **Top-level category (ground truth)** |
| `category_l2` | string | **Subcategory (ground truth)** |
| `city_state` | string | Merchant location |
| `notes` | string | Edge case flags (ambiguous, refund, etc.) |

### Explainability Columns

| Column | Type | Description |
|--------|------|-------------|
| `evidence_tokens` | JSON array | Keywords for classification |
| `reason_hints` | string | Human-readable explanation |
| `confidence_hint` | float | Rule-based confidence (0-1) |

## Categories & Distribution

| L1 Category | Target % | Examples |
|-------------|----------|----------|
| Housing | 8% | Rent, maintenance, home loans |
| Utilities | 10% | Electricity (BESCOM), water, internet (Airtel, Jio), DTH |
| Food | 18% | Swiggy, Zomato, DMart, local kirana |
| Transport | 12% | Petrol, Uber, Ola, metro, parking |
| Shopping | 15% | Amazon, Flipkart, Myntra, Croma |
| Financial | 10% | EMI, LIC, mutual funds, Zerodha |
| Income | 8% | Salary, refunds, UPI transfers received |
| Health | 7% | Apollo Pharmacy, Practo, 1mg |
| Entertainment | 6% | Netflix, BookMyShow, Spotify |
| Education | 3% | Unacademy, school fees, coaching |
| Personal Care | 3% | Salons, Nykaa, spa |
| Emerging | 5% | WazirX, CoinDCX (crypto) |

## Generation Options

### Custom Configuration

```bash
python scripts/gen_synthetic.py \
  --rows 100000 \
  --seed 42 \
  --noise high \
  --train-split 0.8 \
  --val-split 0.1 \
  --banks upi,gpay,phonepe,icici,hdfc \
  --output-dir datasets/custom/
```

### Noise Levels

- **Low (20%):** Near-perfect descriptions, good for initial training
- **Medium (40%):** Realistic balance (default)
- **High (60%):** Stress-test robustness

### CLI Arguments

```
--rows INT              Number of transactions (default: 75000)
--seed INT              Random seed (default: 42)
--noise {low,med,high}  Noise level (default: medium)
--train-split FLOAT     Training proportion (default: 0.7)
--val-split FLOAT       Validation proportion (default: 0.15)
--output-dir PATH       Output directory
--generate-batches      Create demo batches
--run-quality-checks    Validate & run baseline classifier
--taxonomy-path PATH    Custom taxonomy file
```

## Demo Batches

12 curated persona-based batches (200-500 txns each):

1. **office_weekday** - Office worker daily expenses
2. **weekend_family** - Family weekend activities
3. **new_month_bills** - Monthly bills & EMIs
4. **travel_week** - Vacation spending
5. **student_budget** - Student transactions
6. **freelancer_irregular** - Irregular income patterns
7. **retiree_fixed** - Fixed expenses
8. **high_value_txns** - Transactions >₹10k
9. **mixed_ambiguous** - For HITL testing
10. **refunds_returns** - Refunds & chargebacks
11. **crypto_emerging** - Cryptocurrency
12. **daily_routine** - Routine daily expenses

Each batch includes `meta.json` with summary stats and category distribution.

## Sample Data

### Example Transactions

**GPay - Food Delivery:**
```
Money sent to Swiggy via UPI swiggy@ybl. UTR 329847562901. Rs 342.50.
→ Category: Food > Delivery (Confidence: 0.95)
```

**PhonePe - Utilities:**
```
Paid Rs 450 to BESCOM (bescom@okaxis). UPI Ref no 839274652910.
→ Category: Utilities > Electricity (Confidence: 0.92)
```

**ICICI Bank - Shopping:**
```
A/c XX4521 debited Rs 1250 on 12-Nov to DMart dmart@okicici. Info: 584927364758
→ Category: Shopping > Groceries (Confidence: 0.89)
```

**Ambiguous (Low Confidence):**
```
UPI Dr to 98xxxxx34@paytm, Rs 450. Ref 192837465829.
→ Category: Other (Confidence: 0.38, Flag for HITL)
```

## Documentation

- **[DATASET_CARD.md](generated/DATASET_CARD.md)** - Comprehensive dataset documentation (motivation, composition, biases, ethical considerations)
- **[docs/SYNTHETIC_DATA.md](../docs/SYNTHETIC_DATA.md)** - Generation guide, API payloads, customization

## Alternative Data Sources

### 1. Public Datasets

- Kaggle: Banking transaction datasets
- UCI ML Repository: Financial data
- ⚠️ **Note:** Most public datasets are US/EU-focused, lacking Indian context

### 2. Manual Curation

- Anonymize your own bank SMS (remove all PII)
- Focus on diverse merchant types and categories
- Minimum recommended: 1,000 labeled examples

## Privacy & Ethics

- **No Real Data**: Never use actual personal financial data
- **Anonymization**: If using real examples, fully anonymize
- **Consent**: Ensure proper consent if sourcing from any platform
- **Bias Mitigation**: Ensure diverse representation across:
  - Merchant types (local, chain, online)
  - Geographic locations
  - Transaction amounts
  - Category distribution

## Data Quality

- **Balance**: Roughly balanced category distribution
- **Noise**: Include realistic variations in transaction strings
- **Edge Cases**: Include ambiguous transactions
- **Coverage**: Cover all taxonomy categories

## Evaluation Split

Recommended split:
- Training: 70%
- Validation: 15%
- Test: 15%

## Customization

### Adding New Categories

1. Edit `libs/ml-common/ml_common/taxonomy.json`
2. Add category with subcategories, examples, keywords
3. Update `target_distribution`
4. Regenerate: `python scripts/gen_synthetic.py`

### Adjusting Merchant Mix

- Edit `MerchantDatabase` class in `scripts/gen_synthetic.py`
- Modify `SHOP_TYPES` dict for category-specific shops
- Add custom branded merchants

## Quality Assurance

✅ **Generated:** 75k transactions, 8k merchants  
✅ **Validated:** Baseline F1 ≥ 0.65, balanced distribution  
✅ **Documented:** Dataset card, generation guide, API samples  
✅ **Privacy:** 100% synthetic, DPDP Act compliant  

## License

**MIT License** - Synthetic data for research and educational purposes only.

⚠️ **Not for Production:** Validate with real anonymized data before deployment.

