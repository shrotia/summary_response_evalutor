# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A Python evaluation tool that measures **summary content recall** in LLM responses. Compares how much of an injected page summary appears in ChatGPT's output before and after optimization, using both lexical (exact word matching) and semantic (meaning-level) metrics.

## Development Commands

### Setup
```bash
# Install all dependencies (includes spaCy model automatically)
pip install -r requirements.txt
```

### Running Evaluations
```bash
# Evaluate a single file (all 18 metrics)
python evaluate.py input_1.json

# Batch evaluate all input JSONs in a folder
python evaluate_all.py .
python evaluate_all.py /path/to/folder  # custom folder
```

## Input Format Requirements

Each input JSON must contain exactly these fields:
- `prompt`: The user's question sent to ChatGPT
- `url`: The webpage URL that was optimized
- `summary`: The summary text injected into the page as optimization
- `pre_prompt_response_chatgpt`: ChatGPT response BEFORE optimization
- `post_prompt_response_chatgpt`: ChatGPT response AFTER optimization

Missing any field will cause the input to be skipped during batch evaluation.

## Architecture: Two-Phase Evaluation

### 1. Lexical Recall Rate (Exact Matching)
Measures what fraction of the summary's exact words and phrases appear verbatim in the response.

**Metrics computed:**
- **ROUGE-1/2/L** (with stemming) - Industry standard for n-gram overlap
- **Jaccard Similarity** - Symmetric set overlap
- **Overlap Coefficient** - Robust to length differences
- **Token Recall** - Direct fraction of summary tokens found in response
- **Token Analysis** - Lists matched/unmatched/newly-matched/newly-lost tokens

### 2. Semantic Recall Rate (Meaning Matching)
Measures how much of the summary's meaning is captured, even with different words (paraphrasing, synonyms).

**Metrics computed:**
- **BERTScore** (Recall + F1) - Neural language model embeddings for token-level semantic matching
- **Cosine Similarity** - Sentence-level meaning similarity using `all-MiniLM-L6-v2` model

### Text Preprocessing Pipeline
All texts go through:
1. Markdown formatting removal (bold markers, citation brackets)
2. Emoji and non-ASCII character stripping
3. Whitespace normalization
4. Tokenization: lowercase, split, strip punctuation, filter short tokens (<= 1 char)

## Output Files

**Single evaluation (`evaluate.py`):**
- `<input>_results.json` - Full results with all metrics

**Batch evaluation (`evaluate_all.py`):**
- `<input>_results.json` - One per input file
- `lexical_recall_report.json` - Consolidated report with exact word overlap methods only
- `semantic_recall_report.json` - Consolidated report with semantic matching methods only
- `evaluation_report.json` - Combined report (lexical + semantic + verdict distribution + timestamp)

## Model Loading & Efficiency

**Important for development:**
- `evaluate_all.py` reuses loaded models across files for efficiency
- First run downloads BERT and sentence-transformer models (can be slow)
- Subsequent runs use cached models
- The `SentenceTransformer` model is explicitly passed between evaluations to avoid reloading

## Verdict System

Each input receives one of four verdicts based on primary metrics:
- **Primary Lexical**: ROUGE-1 Recall
- **Primary Semantic**: BERTScore F1

Verdicts:
- `BOTH_IMPROVED` - Both lexical and semantic recall increased
- `LEXICAL_IMPROVED_ONLY` - Exact words improved but meaning similarity did not
- `SEMANTIC_IMPROVED_ONLY` - Meaning similarity improved but exact words did not
- `NO_IMPROVEMENT` - Neither metric improved

## Score Interpretation

All metrics output values in [0, 1] range.

**"Recall"** measures what fraction of the **reference** (summary) appears in the **candidate** (LLM response).
- `recall = 1.0` means all summary content is reflected in the response
- `recall = 0.0` means none of the summary content appears

**Delta** (post - pre) indicates improvement:
- Positive delta = optimization improved content recall
- Negative delta = regression (less content recalled after optimization)
- Zero delta = no change

## Evaluation Metrics

The evaluator includes 18 industry-standard metrics organized into 4 categories:

### 1. Advanced Lexical Metrics (Synonym & Entity Aware)
- **METEOR**: Synonym-aware matching using WordNet. Bridges ROUGE and BERTScore.
  - Example: "discount" matches "reduction", "offer" matches "provides"
  - Industry standard for MT evaluation (Carnegie Mellon, 2005)
- **Named Entity Overlap**: Factual entity recall (prices, product names, features)
  - Example: Ensures "$1,902", "StealthTech", "financing" are preserved
  - Critical for fact-based content
- **N-gram Coverage (3-gram, 4-gram)**: Longer phrase retention beyond ROUGE-2
  - Example: "wireless charging station" (3-gram preservation)

### 2. Enhanced Semantic Metrics
- **Multiple Embedding Models**: Robustness check with 3 sentence-transformer models
  - all-MiniLM-L6-v2 (fast baseline)
  - all-mpnet-base-v2 (higher quality)
  - all-MiniLM-L12-v2 (balanced)
- **Cross-Encoder Similarity**: Attention-based semantic matching (gold standard)
  - More accurate than bi-encoder cosine similarity
  - Attends to text interactions during encoding
- **BLEURT** (optional): Trained on human quality judgments
  - Best correlation with human perception (Google Research, 2020)
  - ~1GB download, very slow
- **Word Mover's Distance** (optional): Optimal transport-based similarity
  - Requires word2vec embeddings (~2GB download)
  - Geometric semantic distance perspective

### 3. Specialized Analysis
- **Position-Weighted Recall**: Early mentions weighted higher than buried content
  - Example: Content in first 20% of response scores 1.0, last 20% scores 0.2
  - Rationale: Users read top of response first
- **Keyword Recall (TF-IDF)**: Focus on most important terms from summary
  - Example: "StealthTech" (high TF-IDF) more important than "and" (low TF-IDF)
  - Ensures distinctive features are recalled
- **Faithfulness (NLI-based)**: Hallucination and contradiction detection
  - Uses BART-MNLI to detect entailment, contradiction, neutral
  - Example: Response says "$1,000" when summary says "$1,902" → contradiction detected
  - **Critical**: High recall with hallucinations is dangerous!

### Metric Selection by Use Case

**Product Descriptions** (like Lovesac input):
1. Named Entity Overlap - verify prices, features preserved
2. METEOR - handle paraphrasing ("financing" → "payment plans")
3. Keyword Recall - ensure key features mentioned
4. Faithfulness - detect price contradictions

**General Content**:
1. ROUGE-1 (baseline)
2. BERTScore (semantic)
3. METEOR (synonym-aware)
4. Position-Weighted (prominence)

**Quality Assurance**:
1. Faithfulness (no hallucinations)
2. Named Entity (facts)
3. Cross-Encoder (gold standard)

See README.md for detailed descriptions with examples for all metrics.

## Key Dependencies

- `rouge-score` - Google's ROUGE implementation with Porter stemming
- `bert-score` - Contextual embeddings for semantic token matching (Zhang et al., 2020)
- `sentence-transformers` - Dense sentence embeddings for cosine similarity
- `torch` - Required by BERT and transformer models
- `numpy` - Numerical operations
- `nltk` - METEOR, WordNet for synonyms
- `spacy` + `en_core_web_sm` - Named Entity Recognition (auto-installed)
- `transformers` - Cross-encoder, NLI models for faithfulness
- `scikit-learn` - TF-IDF for keyword extraction
- `gensim` - Word Mover's Distance (optional, ~2GB word2vec)
- `bleurt` - Human-judgment-trained metric (optional, ~1GB)

**First run downloads**: ~1.5GB required models, ~4.5GB with optional (WMD, BLEURT)
