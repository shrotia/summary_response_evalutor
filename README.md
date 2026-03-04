# Summary Content Recall Evaluator

Measures how much of an injected page summary is reflected in LLM responses (pre-optimization vs post-optimization) using **18 industry-standard metrics**.

## Quick Start

```bash
# 1. Install dependencies (includes spaCy model)
pip install -r requirements.txt

# 2. Run evaluation on a single file
python evaluate.py input_1.json

# 3. Run batch evaluation on all files in a folder
python evaluate_all.py .
```

**First run downloads additional models (~1.5GB, one-time). Subsequent runs are fast (~12 seconds per file).**

---

## Input Format

Each input JSON must contain:

```json
{
  "prompt": "The user's question",
  "url": "https://example.com/page-that-was-optimized",
  "summary": "The summary text injected into the page",
  "pre_prompt_response_chatgpt": "Response BEFORE optimization",
  "post_prompt_response_chatgpt": "Response AFTER optimization"
}
```

---

## Output Files

| File | Description |
|------|-------------|
| `<input>_extended_results.json` | Full results for single file with all 18 metrics |
| `evaluation_report.json` | Combined report from batch evaluation |
| `lexical_recall_report.json` | Lexical metrics only |
| `semantic_recall_report.json` | Semantic metrics only |

---

## Evaluation Metrics (19 Total)

### 1. Basic Lexical Metrics (Exact Word/Phrase Matching)

**ROUGE-1 Recall**
- Unigram (single word) overlap with stemming
- Example: "financing" matches "financed"
- Industry standard from Google (Lin, 2004)

**ROUGE-2 Recall**
- Bigram (two-word phrase) overlap
- Example: "wireless charging" as a phrase

**ROUGE-L Recall**
- Longest common subsequence
- Captures sentence-level structure

**Jaccard Similarity**
- `|A ∩ B| / |A ∪ B|` - symmetric set overlap
- Penalizes when either text has many unmatched words

**Overlap Coefficient**
- `|A ∩ B| / min(|A|, |B|)` - length-robust
- Good when response is much longer than summary

**Token Recall**
- Fraction of summary's unique words in response
- Most intuitive: "what % of my summary showed up?"

---

### 2. Advanced Lexical Metrics (Synonym & Entity Aware)

**METEOR**
- Synonym-aware matching using WordNet
- Example: "discount" matches "reduction", "offer" matches "provides"
- Bridges gap between exact matching and semantic similarity
- Carnegie Mellon, 2005 - standard in machine translation evaluation

**Named Entity Overlap**
- Recall of factual entities: prices, product names, features
- Example: Ensures "$1,902", "StealthTech", "financing" are preserved
- Uses spaCy NER to extract MONEY, PRODUCT, ORG entities
- Critical for fact-based content

**N-gram Coverage (3-gram & 4-gram)**
- Longer phrase retention beyond ROUGE-2's bigrams
- Example: "wireless charging station" (3-gram phrase)
- Detects if multi-word terms stay intact

---

### 3. Semantic Metrics (Meaning-Level Similarity)

**BERTScore (Recall & F1)**
- Token-level semantic matching using BERT embeddings
- Example: "discount" → "price reduction" (semantically similar)
- Captures synonyms and paraphrases ROUGE misses
- Gold standard (Zhang et al., 2020)

**Multiple Embedding Models**
- Tests robustness with 3 sentence-transformer models:
  - all-MiniLM-L6-v2 (fast, 22M params)
  - all-mpnet-base-v2 (high quality, 110M params)
  - all-MiniLM-L12-v2 (balanced, 33M params)
- Returns average for robust semantic score

**Cross-Encoder Similarity**
- Attention-based semantic matching (most accurate)
- Encodes summary+response together with cross-attention
- Example: Learns "$1,902" ↔ "$1,900" are similar prices
- Slower but gold standard for semantic similarity

**BLEURT** (disabled by default)
- Trained on millions of human quality judgments
- Best correlation with human perception
- Google Research, 2020
- ⚠️ Requires TensorFlow (~1GB checkpoint) which can hang on macOS due to mutex deadlock
- See [Enabling Optional Metrics](#enabling-optional-metrics) below

**Word Mover's Distance** (disabled by default)
- Optimal transport distance between word embeddings
- Geometric semantic similarity perspective
- ⚠️ Requires ~2GB word2vec model download on first run
- See [Enabling Optional Metrics](#enabling-optional-metrics) below

---

### 4. Specialized Analysis

**Position-Weighted Recall**
- Early content weighted higher than buried content
- Example: First 20% of response gets weight 1.0, last 20% gets 0.2
- Rationale: Users read top of response first
- Critical for UX-focused content

**Keyword Recall (TF-IDF Based)**
- Focuses on most important terms from summary
- Example: "StealthTech" (high TF-IDF) more important than "and" (low TF-IDF)
- Ensures distinctive features aren't lost
- Returns list of missing high-value keywords

**Faithfulness (NLI-Based Hallucination Detection)**
- Uses Natural Language Inference to detect contradictions
- Example: Summary says "$1,902" but response says "$1,000" → contradiction detected
- BART-MNLI model checks for entailment/contradiction/neutral
- **Critical**: High recall with hallucinations is dangerous
- Returns: faithfulness_score, entailment, contradiction, neutral scores

---

## Example Output

```json
{
  "prompt": "What are the prices for Lovesac Sactionals?",
  "url": "https://www.lovesac.com/learn-about-sactionals",
  "lexical_recall_rate": {
    "ROUGE-1": {"pre": {"recall": 0.20}, "post": {"recall": 0.68}},
    "token_recall": {"pre": 0.18, "post": 0.65}
  },
  "advanced_lexical_metrics": {
    "meteor": {"pre": 0.28, "post": 0.72},
    "named_entity_overlap": {
      "post": {
        "entity_recall": 0.60,
        "matched_entities": ["$1,902", "Sactionals", "financing"],
        "unmatched_entities": ["StealthTech", "wireless"]
      }
    }
  },
  "semantic_recall_rate": {
    "bert_score": {"post": {"f1": 0.84}},
    "cross_encoder": {"post": 0.88}
  },
  "specialized_analysis": {
    "position_weighted": {"post": {"position_weighted_recall": 0.72}},
    "keyword_recall": {"post": {"unmatched_keywords": ["StealthTech", "wireless"]}},
    "faithfulness": {"post": {"faithfulness_score": 0.92}}
  },
  "verdict": "BOTH_IMPROVED"
}
```

**Key Insights from Example:**
- ROUGE-1 improved significantly (0.20 → 0.68)
- Entity recall 60%: Price captured but premium features missing
- Missing high-value keywords: "StealthTech", "wireless" (premium features not surfaced)
- Faithfulness 0.92: No contradictions or hallucinations ✓
- Position-weighted 0.72: Content appears early in response (good UX) ✓

**Action:** Boost prominence of "StealthTech" and "wireless charging" in summary.

---

## Interpreting Results

**Scores are in [0, 1] range where:**
- 0.0-0.2 = Almost no overlap/very different
- 0.2-0.4 = Low overlap/weak similarity
- 0.4-0.6 = Moderate overlap/moderate similarity
- 0.6-0.8 = Good overlap/good similarity
- 0.8-1.0 = High overlap/very similar

**Verdict per file:**
- `BOTH_IMPROVED` — both lexical and semantic recall increased
- `LEXICAL_IMPROVED_ONLY` — exact words improved but meaning didn't
- `SEMANTIC_IMPROVED_ONLY` — meaning improved but exact words didn't
- `NO_IMPROVEMENT` — neither metric improved

**Red Flags to Watch:**
- High ROUGE but low Entity Recall → Words present but facts wrong
- High BERTScore but low Faithfulness → Semantic similarity but contradictions
- High Token Recall but low Position-Weighted → Content buried deep
- Many unmatched keywords → Missing high-value distinctive terms

---

## Metric Selection by Use Case

**E-commerce/Product Pages:**
- Must: Named Entity (prices/specs), Faithfulness (no contradictions), Keyword (features)

**SaaS/Technical Documentation:**
- Must: Keyword (technical terms), METEOR (paraphrasing), Named Entity (version numbers)

**Customer Support:**
- Must: Position-Weighted (step visibility), ROUGE-L (sequence order), 3-gram (phrase integrity)

**Medical/Legal (High-Risk):**
- Must: Faithfulness (zero tolerance), Named Entity (exact facts), METEOR (no weakening of terms)

**General Content:**
- Must: ROUGE-1 (baseline), BERTScore (semantic), METEOR (synonym-aware)

---

## Performance

**Speed per evaluation:**
- Standard metrics: ~12 seconds
- With optional (BLEURT, WMD): ~27 seconds
- GPU speeds up BERT-based metrics by 5-10x

**First run (one-time):**
- Downloads models: ~1.5GB standard, ~4.5GB with optional
- Takes ~5 minutes

**Dependencies:**
- Python 3.8+
- See requirements.txt for full list

---

## Advanced Usage

### Batch Processing
```bash
# Evaluate all JSON files in current directory
python evaluate_all.py .

# Evaluate files in specific folder
python evaluate_all.py /path/to/folder
```

### Enabling Optional Metrics

Two additional metrics are available but **disabled by default** due to heavy dependencies:

| Metric | Dependency | Download Size | Known Issues |
|--------|-----------|--------------|--------------|
| **BLEURT** | TensorFlow + checkpoint | ~1GB | TensorFlow can hang on macOS (mutex deadlock) |
| **Word Mover's Distance** | gensim + word2vec | ~2GB | Large first-run download (~2GB word2vec model) |

**To enable Word Mover's Distance:**

```bash
pip install gensim
```

Then in `evaluate.py`, uncomment the WMD block (~line 1095):

```python
# print("  Computing Word Mover's Distance...")
# wmd_pre, wmd_model = compute_word_movers_distance(summary, pre)
# wmd_post, _ = compute_word_movers_distance(summary, post, wmd_model)
# print(fmt_row("Word Mover's Distance", wmd_pre, wmd_post))
# results['semantic_recall_rate']['word_movers_distance'] = {'pre': wmd_pre, 'post': wmd_post}
```

Also add a matching extractor in `evaluate_all.py` SEMANTIC_METRICS:

```python
('Word Mover Distance', lambda r: (r['semantic_recall_rate']['word_movers_distance']['pre'], r['semantic_recall_rate']['word_movers_distance']['post'])),
```

**To enable BLEURT:**

```bash
pip install bleurt@git+https://github.com/google-research/bleurt.git
```

Then in `evaluate.py`, uncomment the BLEURT block (~line 1088):

```python
# print("  Computing BLEURT (may take a while)...")
# bleurt_pre, bleurt_model = compute_bleurt(summary, pre)
# bleurt_post, _ = compute_bleurt(summary, post, bleurt_model)
# print(fmt_row("BLEURT", bleurt_pre, bleurt_post))
# results['semantic_recall_rate']['bleurt'] = {'pre': bleurt_pre, 'post': bleurt_post}
```

Also add a matching extractor in `evaluate_all.py` SEMANTIC_METRICS:

```python
('BLEURT', lambda r: (r['semantic_recall_rate']['bleurt']['pre'], r['semantic_recall_rate']['bleurt']['post'])),
```

> **Note:** BLEURT installs TensorFlow, which may conflict with PyTorch on macOS and cause hangs. Test on Linux/Docker if possible.

---

## Citation

If you use this evaluator, please cite the underlying metrics:

- ROUGE: Lin, C. (2004). "ROUGE: A Package for Automatic Evaluation of Summaries"
- METEOR: Banerjee & Lavie (2005). "METEOR: An Automatic Metric for MT Evaluation"
- BERTScore: Zhang et al. (2020). "BERTScore: Evaluating Text Generation with BERT"
- BLEURT: Sellam et al. (2020). "BLEURT: Learning Robust Metrics for Text Generation"
