# TXNomy Synthetic Indian Transaction Dataset Card

## Dataset Summary

This dataset contains **75,000 synthetic Indian financial transaction descriptions** designed to train and evaluate transaction categorization models for Indian banking and UPI ecosystems. The data simulates realistic transaction strings from 10+ Indian banks and payment platforms (UPI, GPay, PhonePe, Paytm, ICICI, HDFC, Axis, SBI, Razorpay) with ground-truth category labels.

**Version:** 2.0  
**Generated:** 2025  
**Language:** English (with Hindi transliterations)  
**License:** MIT (Synthetic data for research/ML training only)

## Motivation

Modern fintech applications require robust transaction categorization systems for budgeting, analytics, and financial management. While third-party APIs exist, they are expensive, inflexible, and often lack Indian context. This synthetic dataset enables:

- **Cost-effective ML development** without expensive API dependencies
- **Indian-specific patterns** including UPI, regional merchants, and local payment habits
- **Privacy-compliant training** with no real customer data
- **Explainable AI research** with evidence tokens and confidence hints
- **Hackathon/demo purposes** with curated batches representing user personas

## Dataset Composition

### Size & Splits

- **Total Transactions:** 75,000
- **Train:** 52,500 (70%)
- **Validation:** 11,250 (15%)
- **Test:** 11,250 (15%)
- **Merchants:** ~8,000 unique merchants (50% branded, 50% long-tail local)

### Categories (L1)

12 top-level categories with target distributions:

| Category | Target % | Description |
|----------|----------|-------------|
| Housing | 8% | Rent, maintenance, home loans, property tax |
| Utilities | 10% | Electricity, water, internet, DTH, mobile, gas |
| Food | 18% | Restaurants, delivery, groceries, cafes |
| Transport | 12% | Fuel, ride-sharing, metro, auto, parking |
| Shopping | 15% | Online/offline retail, clothing, electronics |
| Financial | 10% | EMI, insurance, investments, bank fees |
| Income | 8% | Salary, refunds, UPI transfers received |
| Health | 7% | Pharmacy, hospitals, telemedicine, fitness |
| Entertainment | 6% | Streaming, movies, gaming, events |
| Education | 3% | Tuition, courses, books, school fees |
| Personal Care | 3% | Salon, spa, beauty products |
| Emerging | 5% | Cryptocurrency, NFTs, Web3 |

### Subcategories (L2)

Each L1 category has 3-6 subcategories (e.g., Utilities > Electricity, Water, Internet, DTH, Mobile, Gas).

### Merchant Universe

**Branded Merchants (50%):**
- Real Indian brands: Swiggy, Zomato, DMart, Reliance Fresh, Big Bazaar, BESCOM, Airtel, Jio, ICICI, HDFC, etc.
- Variations include abbreviations and alias forms (e.g., "RILFRESH", "RELNCE FRESH")

**Long-tail Local Merchants (50%):**
- Generated using patterns: `"{Locality} {ShopType}"` (e.g., "Indiranagar Tea Stall", "Bandra Kirana")
- 50+ Indian cities/localities (Bangalore, Mumbai, Delhi, Chennai, etc.)
- 30+ shop types (kirana, medicals, bakery, mess, canteen, saloon, etc.)

## Collection Process

**Method:** Programmatic synthetic generation (NOT real data)

### Generation Pipeline

1. **Taxonomy Loading:** Config-driven category definitions from `taxonomy.json`
2. **Merchant Database:** Generate 8k merchants with metadata (category, location, UPI IDs, popularity scores)
3. **Transaction Sampling:** Zipf distribution for realistic merchant popularity
4. **Description Templates:** 10+ bank/UPI-specific templates (GPay, PhonePe, ICICI, HDFC, etc.)
5. **Noise Injection:** Abbreviations, truncations, Hindi words, spelling errors, GST add-ons
6. **Edge Cases:** Ambiguous (5%), multi-intent (3%), refunds (5%), fraud proxies (2%)
7. **Explainability:** Evidence tokens, reason hints, confidence scores
8. **Quality Validation:** Baseline TF-IDF + LogisticRegression (target macro-F1 ≥ 0.65)

### Data Quality Controls

- **Balanced distribution:** No category <2%, target 8-12% per L1
- **Temporal realism:** 2023-2025 date range, weekday/weekend priors, time-of-day patterns
- **Amount realism:** Log-normal distribution per category (INR 10 - 500,000)
- **Channel distribution:** UPI 70%, GPay 20%, PhonePe 20%, others 10%

## Schema

### CSV Columns

| Column | Type | Description |
|--------|------|-------------|
| `id` | string | Unique transaction ID (TXN00000001, etc.) |
| `ts` | ISO datetime | Transaction timestamp |
| `amount` | float | Amount in INR (negative for refunds) |
| `currency` | string | Always "INR" |
| `channel` | string | Payment channel (UPI, GPay, PhonePe, ICICI, etc.) |
| `upi_id_masked` | string | Masked UPI ID (e.g., "123456@okicici") |
| `merchant_hash` | string | SHA256 hash of merchant+UPI (16 chars) |
| `description` | string | Raw transaction string (ML input) |
| `category_l1` | string | Top-level category (ground truth) |
| `category_l2` | string | Subcategory (ground truth) |
| `city_state` | string | Merchant location |
| `notes` | string | Edge case flag (ambiguous, refund, fraud_proxy) |
| `evidence_tokens` | JSON array | Keywords/tokens for explainability |
| `reason_hints` | string | Human-readable classification hints |
| `confidence_hint` | float | Rule-based confidence score (0-1) |

## Preprocessing & Labeling

**Preprocessing:** None required - data is clean and ready for ML training

**Labeling:** Ground-truth labels assigned deterministically based on merchant category mapping

**Confidence Hints:**
- **High (0.9+):** Branded merchant + keyword match
- **Medium (0.7-0.9):** Periodic bills, recognizable patterns
- **Low (<0.5):** Ambiguous, high noise, edge cases

## Uses

### Primary Use Cases

✅ **Training transaction categorization models** (NER, classification, LLMs)  
✅ **Evaluating ML pipelines** with ground-truth labels  
✅ **Benchmarking explainability** using evidence tokens  
✅ **Demos and hackathons** with curated persona batches  
✅ **Testing HITL (Human-in-the-Loop)** workflows with ambiguous cases  
✅ **Research on robustness** to noise and regional variations  

### Out of Scope

❌ **Production fraud detection** (synthetic, not real fraud patterns)  
❌ **Real customer profiling** (no actual user behavior)  
❌ **Regulatory compliance training** (consult legal experts)  
❌ **Credit scoring** (no real financial risk indicators)  

## Limitations

### Known Biases

1. **Urban bias:** Merchants concentrated in metro cities (Bangalore, Mumbai, Delhi)
2. **Tech-savvy bias:** High UPI/digital payment representation (70%+)
3. **English bias:** Descriptions primarily in English with limited Hindi
4. **Synthetic patterns:** May not capture all real-world edge cases
5. **Brand representation:** Oversampling of well-known brands vs. true long-tail

### Mitigation Strategies

- Balanced category sampling (target 8-12% per L1)
- Noise injection at low/medium/high levels
- Oversampled rare categories (Emerging/Crypto to 5%)
- Edge case injection (15% ambiguous/refunds/fraud proxies)
- Quality validation with baseline classifier

### Realism Limitations

- **Synthetic merchants:** 50% fictional, may not match real brand naming conventions
- **No PII:** Masked UPI IDs, no real phone numbers or addresses
- **Simplified patterns:** Real bank SMS may have more variability
- **No multi-currency:** Only INR transactions
- **No cross-border:** Domestic Indian transactions only

## Ethical Considerations

### Privacy & Consent

✅ **Zero real data:** All transactions, merchants, and UPI IDs are synthetic  
✅ **DPDP Act compliant:** No personal data, consent not applicable  
✅ **Safe for research:** Can be shared publicly without privacy concerns  

### Fairness & Representation

⚠️ **Regional representation:** Merchants from 50+ cities but metro-heavy  
⚠️ **Language diversity:** Limited to English + Hindi transliterations  
⚠️ **Socioeconomic diversity:** Amount distributions may skew middle-class  

**Recommendation:** Augment with real anonymized data for production systems; validate against diverse user segments.

### Transparency

✅ **Fully documented:** Generation process, filters, noise levels disclosed  
✅ **Reproducible:** Fixed seeds for deterministic regeneration  
✅ **Open methodology:** Code and taxonomy available in repository  

## Maintenance & Updates

**Versioning:** Dataset follows semantic versioning (current: 2.0)

**Update Triggers:**
- Taxonomy changes (new categories, subcategories)
- New bank/UPI templates
- Quality improvements (noise, edge cases)
- User feedback from hackathon/demos

**Regeneration:** Run `python scripts/gen_synthetic.py` with same seed for reproducibility

## Citation

If using this dataset in research or publications, please cite:

```
TXNomy Synthetic Indian Transaction Dataset (v2.0)
Generated for GHCI 2025 Hackathon - Automated AI-Based Financial Transaction Categorisation
Available at: https://github.com/[your-org]/txnomy
License: MIT
```

## Contact & Feedback

For issues, improvements, or questions:
- Open an issue on GitHub: [repository URL]
- Email: [your contact]
- Hackathon Slack: #txnomy

---

**Last Updated:** November 2025  
**Dataset Version:** 2.0  
**Generator Version:** 1.0  

