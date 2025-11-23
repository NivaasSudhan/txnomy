# Algorithm Optimization Analysis

## Current Implementation Analysis

### 1. Keyword Matching (`keyword_classifier.py`)

**Current Approach:**
- Linear search through all categories
- For each category, check all keywords against text
- Uses regex `re.findall(r'\b\w+\b', text_lower)` to extract words
- Set intersection for word matching
- Complexity: O(C * K * W) where:
  - C = number of categories (~12)
  - K = average keywords per category (~20-50)
  - W = words in transaction text (~5-20)

**Issues:**
1. Regex compilation on every call
2. No caching of compiled patterns
3. Linear search through all keywords
4. No early exit optimization
5. Word extraction happens multiple times

**Optimization Opportunities:**
1. **Aho-Corasick Algorithm**: Multi-pattern string matching in O(n + m + z) where n=text length, m=total pattern length, z=matches
2. **Trie Data Structure**: Fast prefix matching for partial keywords
3. **Pre-compiled Regex**: Cache compiled patterns
4. **Bloom Filter**: Fast negative lookups (keyword not present)
5. **Early Exit**: Stop searching once high-confidence match found

**Pros/Cons:**

| Approach | Pros | Cons | Complexity | Best For |
|----------|------|------|------------|----------|
| Current (Linear) | Simple, easy to debug | Slow for large keyword sets | O(C*K*W) | Small datasets |
| Aho-Corasick | Fast multi-pattern matching | Memory overhead, setup cost | O(n+m+z) | Large keyword sets |
| Trie | Fast prefix matching | Memory overhead | O(n*m) | Prefix matching |
| Bloom Filter | Very fast negatives | False positives possible | O(1) | Negative lookups |

**Recommendation:** Use **Aho-Corasick** for keyword matching (best balance of speed and accuracy).

### 2. Pattern Rules (`rules.py`)

**Current Approach:**
- Linear iteration through rules (ordered by specificity)
- For each rule, check all patterns with regex
- Early exit on first match
- Complexity: O(R * P * T) where:
  - R = number of rules (~30-50)
  - P = patterns per rule (~2-10)
  - T = text length (~50-200 chars)

**Issues:**
1. Regex compilation on every pattern check
2. No pattern caching
3. Substring matching for multi-word patterns (inefficient)
4. Word boundary regex for single words (repeated compilation)

**Optimization Opportunities:**
1. **Pre-compiled Regex Patterns**: Cache all regex patterns
2. **Aho-Corasick for Patterns**: Match all patterns in one pass
3. **Rule Indexing**: Index rules by first pattern word for faster lookup
4. **Early Exit Optimization**: Already implemented, but can be improved

**Pros/Cons:**

| Approach | Pros | Cons | Complexity | Best For |
|----------|------|------|------------|----------|
| Current (Linear) | Simple, ordered by specificity | Regex compilation overhead | O(R*P*T) | Small rule sets |
| Pre-compiled Regex | Fast pattern matching | Memory overhead | O(R*P*T) | Medium rule sets |
| Aho-Corasick | Single pass matching | Setup cost, memory | O(n+m+z) | Large rule sets |
| Rule Indexing | Fast lookup | Maintenance overhead | O(log R + P*T) | Many rules |

**Recommendation:** Use **Pre-compiled Regex** + **Early Exit** (good balance, easy to implement).

### 3. Ensemble Fusion (`ensemble_helpers.py`)

**Current Approach:**
- Simple weighted sum: `final = α*pattern + β*keyword + γ*semantic + δ*ner + ε*crowd`
- Conditional logic for different signal strength scenarios
- No uncertainty quantification
- Fixed weights regardless of signal quality

**Issues:**
1. No uncertainty quantification (all signals treated equally)
2. Fixed weights don't adapt to signal quality
3. No calibration of confidence scores
4. Simple weighted sum may not be optimal

**Optimization Opportunities:**
1. **Bayesian Fusion**: Combine probabilities using Bayes' rule
2. **Dempster-Shafer Theory**: Handle uncertainty and conflicting evidence
3. **Calibrated Confidence**: Use Platt scaling or isotonic regression
4. **Adaptive Weighting**: Adjust weights based on signal quality/uncertainty
5. **Ensemble Methods**: Use voting, stacking, or boosting

**Pros/Cons:**

| Approach | Pros | Cons | Complexity | Best For |
|----------|------|------|------------|----------|
| Weighted Sum | Simple, interpretable | No uncertainty handling | O(1) | Simple cases |
| Bayesian Fusion | Probabilistic, principled | Requires prior distributions | O(1) | Probabilistic models |
| Dempster-Shafer | Handles uncertainty well | Complex, computational cost | O(2^n) | High uncertainty |
| Adaptive Weighting | Adapts to signal quality | Requires quality metrics | O(1) | Variable quality signals |
| Calibrated Confidence | Better confidence estimates | Requires calibration data | O(n) | Better calibration |

**Recommendation:** Use **Bayesian Fusion** with **Adaptive Weighting** (good balance of accuracy and interpretability).

## Implementation Plan

1. **Keyword Matching**: Implement Aho-Corasick algorithm
2. **Pattern Rules**: Pre-compile regex patterns and optimize matching
3. **Ensemble Fusion**: Implement Bayesian fusion with adaptive weighting

