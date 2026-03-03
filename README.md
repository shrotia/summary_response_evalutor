# Summary Content Recall Evaluator

Measures how much of an injected page summary is reflected in LLM (ChatGPT) responses, comparing **pre-optimization** vs **post-optimization** outputs.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Evaluate a single input file
python evaluate.py input_1.json

# Evaluate all input files in the folder and generate reports
python evaluate_all.py .
```

## Input Format

Each input JSON file must contain:

```json
{
  "prompt": "The prompt sent to ChatGPT",
  "url": "https://example.com/page-that-was-optimized",
  "summary": "The summary text injected into the page as optimization",
  "pre_prompt_response_chatgpt": "ChatGPT response BEFORE the page was optimized",
  "post_prompt_response_chatgpt": "ChatGPT response AFTER the summary was added to the page"
}
```

## Output Files

| File | Description |
|---|---|
| `<input>_results.json` | Full results for a single input file |
| `lexical_recall_report.json` | Consolidated report with exact word overlap methods only |
| `semantic_recall_report.json` | Consolidated report with semantic matching methods only |
| `evaluation_report.json` | Combined report (both lexical + semantic + full details) |

## Success Metrics

### 1. Lexical Recall Rate (Exact Word / Phrase Overlap)

Measures what fraction of the summary's exact words and phrases appear verbatim in the ChatGPT response.

| Method | What It Measures | How It Works |
|---|---|---|
| **ROUGE-1 Recall** | Unigram (single word) overlap | Fraction of individual summary words found in the response. Uses stemming so "running" matches "runs". Industry standard from Google (Lin, 2004). |
| **ROUGE-2 Recall** | Bigram (two-word phrase) overlap | Fraction of consecutive two-word pairs from the summary found in the response. Captures phrase-level matching beyond individual words. |
| **ROUGE-L Recall** | Longest common subsequence | Based on the longest sequence of words appearing in the same order in both texts. Captures sentence-level structure without requiring consecutive matches. |
| **Jaccard Similarity** | Set overlap (symmetric) | `\|A ∩ B\| / \|A ∪ B\|` — the intersection of unique words divided by the union. Penalizes when either text has many unmatched words. |
| **Overlap Coefficient** | Set overlap (length-robust) | `\|A ∩ B\| / min(\|A\|, \|B\|)` — intersection divided by the smaller set. Robust when the response is much longer than the summary. |
| **Token Recall** | Direct word recall | Fraction of the summary's unique tokens that appear anywhere in the response. The most intuitive "what percentage of my summary words showed up?" metric. |

### 2. Semantic Recall Rate (Meaning-Level Overlap)

Measures how much of the summary's meaning is captured in the response, even when different words are used (paraphrasing, synonyms).

| Method | What It Measures | How It Works |
|---|---|---|
| **BERTScore Recall** | Contextual semantic token matching | Uses BERT neural language model embeddings to softly match each summary token to its best-matching token in the response. Captures synonyms and paraphrases. Gold standard for semantic text evaluation (Zhang et al., 2020). |
| **BERTScore F1** | Balanced semantic similarity | Harmonic mean of BERTScore Precision and Recall. Balances "how much of the summary meaning is in the response" with "how much of the response is relevant to the summary." |
| **Cosine Similarity** | Sentence-level meaning similarity | Encodes both texts as dense vectors using a sentence-transformer model (all-MiniLM-L6-v2), then computes the cosine of the angle between them. Captures overall topical and semantic alignment. |

## How Scores Are Computed

The **summary** is always the reference (what we want the LLM to absorb). The **ChatGPT response** is the candidate. "Recall" measures what fraction of the reference content appears in the candidate.

For each input file, scores are computed for both the pre-optimization and post-optimization responses. The **delta** (post - pre) indicates whether the optimization improved content recall.

## Interpreting Results

- **Positive delta** = the optimization caused the LLM to include more of the summary content
- **Negative delta** = the LLM included less after optimization (regression)
- **Zero delta** = no change

Verdicts per file:
- `BOTH_IMPROVED` — both lexical and semantic recall increased
- `LEXICAL_IMPROVED_ONLY` — exact words improved but meaning similarity did not
- `SEMANTIC_IMPROVED_ONLY` — meaning similarity improved but exact words did not
- `NO_IMPROVEMENT` — neither metric improved

## Scripts

### `evaluate.py`

Evaluates a single input JSON file. Prints detailed results to console and saves `<input>_results.json`.

```bash
python evaluate.py input_1.json
```

### `evaluate_all.py`

Batch evaluates all valid input JSONs in a folder. Generates per-file results, separate lexical and semantic reports, and a combined report with execution timestamp.

```bash
python evaluate_all.py [folder_path]   # defaults to current directory
```
