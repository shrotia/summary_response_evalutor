#!/usr/bin/env python3
"""
Extended Summary Content Recall Evaluator
==========================================
Comprehensive evaluation suite with 10+ industry-standard metrics for measuring
how much of an injected page summary is reflected in LLM responses.

Three composite success metrics:
  1. Lexical Recall Rate    — exact word/phrase overlap
  2. Advanced Lexical       — synonym-aware, entity-aware matching
  3. Semantic Recall Rate   — meaning-level overlap with multiple methods
  4. Specialized Analysis   — position-weighting, keyword focus, faithfulness

Usage:
  python evaluate_extended.py [input_file.json]
"""

import json
import re
import string
import sys
from pathlib import Path
from collections import Counter
from typing import Optional, Dict, List, Tuple


# ── Text Preprocessing ──────────────────────────────────────────────────────

def preprocess(text: str) -> str:
    """Strip markdown formatting, citation markers, emojis, and normalize whitespace."""
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    text = re.sub(r'\[(\d+)\]', '', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Lowercase, split, and strip punctuation to get clean word tokens."""
    tokens = text.lower().split()
    strip_chars = string.punctuation + '·•–—$'
    tokens = [t.strip(strip_chars) for t in tokens]
    return [t for t in tokens if t and len(t) > 1]


# ══════════════════════════════════════════════════════════════════════════
# 1. LEXICAL RECALL RATE METRICS (Exact Matching)
# ══════════════════════════════════════════════════════════════════════════

def compute_rouge(reference: str, hypothesis: str) -> dict:
    """
    ROUGE-1/2/L with stemming. Industry standard for n-gram overlap.

    Reference=summary (what we want recalled), hypothesis=response (what was generated).

    ROUGE-1: Unigram (single word) overlap with stemming
    ROUGE-2: Bigram (two-word phrase) overlap
    ROUGE-L: Longest Common Subsequence (captures sentence structure)

    Example:
      Summary:   "Sactionals offer washable covers and financing options"
      Response:  "Lovesac Sactionals have washable cover and finance deals"

      ROUGE-1 Recall ≈ 0.67 (4/6 stems match: "sactional", "washable", "cover", "financ")
      ROUGE-2 Recall ≈ 0.20 (1/5 bigrams match partially)
      ROUGE-L Recall ≈ 0.50 (longest sequence in same order)
    """
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, hypothesis)
    return {
        key: {
            'precision': round(scores[key].precision, 4),
            'recall': round(scores[key].recall, 4),
            'f1': round(scores[key].fmeasure, 4),
        }
        for key in ['rouge1', 'rouge2', 'rougeL']
    }


def jaccard_similarity(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    """
    Jaccard Index = |A ∩ B| / |A ∪ B|. Symmetric set overlap.

    Measures what fraction of the combined vocabulary is shared.
    Penalizes when either text has many unique unmatched words.

    Example:
      Summary tokens:  {"price", "discount", "financing"}  (A)
      Response tokens: {"price", "cost", "financing", "deal"}  (B)

      Intersection: {"price", "financing"} = 2 words
      Union: {"price", "discount", "financing", "cost", "deal"} = 5 words
      Jaccard = 2/5 = 0.40
    """
    a, b = set(ref_tokens), set(hyp_tokens)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def overlap_coefficient(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    """
    Overlap Coefficient = |A ∩ B| / min(|A|, |B|). Robust to length differences.

    Measures what fraction of the smaller set is contained in the larger.
    Unlike Jaccard, not penalized when response is much longer than summary.

    Example:
      Summary tokens:  {"price", "discount", "financing"}  (A = 3 words)
      Response tokens: {"price", "financing", "deal", "offer", "cost", "quality"}  (B = 6 words)

      Intersection: {"price", "financing"} = 2 words
      Overlap = 2 / min(3, 6) = 2/3 = 0.67

      Note: If response is long but captures summary content, this is high.
    """
    a, b = set(ref_tokens), set(hyp_tokens)
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def token_recall(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    """
    Direct token recall: What fraction of summary's unique tokens appear in response.

    Most intuitive "what percentage of my summary words showed up?" metric.

    Example:
      Summary tokens: {"sactionals", "washable", "financing", "discount"}  (4 unique)
      Response tokens: {"lovesac", "sactionals", "washable", "covers", "prices"}

      Matched: {"sactionals", "washable"} = 2 words
      Token Recall = 2/4 = 0.50 (50% of summary words appear in response)
    """
    ref_set = set(ref_tokens)
    if not ref_set:
        return 0.0
    return len(ref_set & set(hyp_tokens)) / len(ref_set)


def get_token_analysis(ref_tokens: list[str], hyp_tokens: list[str]) -> dict:
    """Identify which summary tokens were matched and which were missed."""
    ref_set, hyp_set = set(ref_tokens), set(hyp_tokens)
    return {
        'matched': sorted(ref_set & hyp_set),
        'unmatched': sorted(ref_set - hyp_set),
    }


# ══════════════════════════════════════════════════════════════════════════
# 2. ADVANCED LEXICAL METRICS (Synonym & Entity Aware)
# ══════════════════════════════════════════════════════════════════════════

def compute_meteor(reference: str, hypothesis: str) -> float:
    """
    METEOR (Metric for Evaluation of Translation with Explicit ORdering).

    Bridges ROUGE and BERTScore: uses stemming, synonymy, and paraphrasing
    at word level. More sophisticated than ROUGE (handles synonyms) but
    faster/more interpretable than BERTScore.

    Accounts for:
      - Exact matches
      - Stem matches (running → run)
      - Synonym matches via WordNet (discount → reduction)
      - Word order (penalties for fragmentation)

    Example:
      Summary:  "Sactionals offer reduced prices and financing"
      Response: "Lovesac provides discounts and finance options"

      Matches:
        - "prices" ≈ "discounts" (synonyms via WordNet)
        - "financing" ≈ "finance" (stem match)
        - "offer" ≈ "provides" (synonym)

      METEOR ≈ 0.65 (captures semantic similarity ROUGE would miss)
      vs ROUGE-1 Recall ≈ 0.20 (only exact word matches)

    Returns: float in [0, 1], higher is better
    """
    try:
        from nltk.translate.meteor_score import meteor_score
        from nltk import word_tokenize
        import nltk

        # Download required data on first run
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
            nltk.download('wordnet', quiet=True)
            nltk.download('omw-1.4', quiet=True)

        ref_tokens = word_tokenize(reference.lower())
        hyp_tokens = word_tokenize(hypothesis.lower())

        score = meteor_score([ref_tokens], hyp_tokens)
        return round(score, 4)
    except Exception as e:
        print(f"    ⚠️  METEOR computation failed: {e}")
        return 0.0


def compute_named_entity_overlap(reference: str, hypothesis: str, nlp=None) -> dict:
    """
    Named Entity Recognition (NER) overlap: measures factual content recall.

    Extracts entities (PERSON, ORG, PRODUCT, MONEY, DATE, etc.) from summary
    and checks which appear in response. Critical for fact-based content like
    prices, product names, features.

    Uses spaCy's pre-trained NER model (en_core_web_sm).

    Example:
      Summary:  "Sactionals start at $1,902 with StealthTech sound and financing"
      Response: "Lovesac Sactionals begin around $1,902 and offer financing deals"

      Summary Entities:
        - PRODUCT: "Sactionals", "StealthTech"
        - MONEY: "$1,902"
        - FEATURE: "financing"

      Response Entities:
        - PRODUCT: "Lovesac Sactionals"
        - MONEY: "$1,902"
        - FEATURE: "financing"

      Matched entities: {"$1,902", "Sactionals", "financing"} = 3/4
      Entity Recall = 0.75

      Unmatched: {"StealthTech"} — key feature missing!

    Returns: {
        'entity_recall': float,
        'entity_f1': float,
        'summary_entities': list[str],
        'response_entities': list[str],
        'matched_entities': list[str],
        'unmatched_entities': list[str]
    }
    """
    try:
        import spacy

        if nlp is None:
            try:
                nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("    ⚠️  Downloading spaCy model en_core_web_sm (first run only)...")
                import subprocess
                subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"],
                             capture_output=True)
                nlp = spacy.load("en_core_web_sm")

        ref_doc = nlp(reference)
        hyp_doc = nlp(hypothesis)

        # Extract entity texts (normalized to lowercase)
        ref_entities = set(ent.text.lower() for ent in ref_doc.ents)
        hyp_entities = set(ent.text.lower() for ent in hyp_doc.ents)

        if not ref_entities:
            return {
                'entity_recall': 1.0,  # No entities to recall
                'entity_f1': 1.0,
                'summary_entities': [],
                'response_entities': sorted(hyp_entities),
                'matched_entities': [],
                'unmatched_entities': [],
            }

        matched = ref_entities & hyp_entities
        recall = len(matched) / len(ref_entities)
        precision = len(matched) / len(hyp_entities) if hyp_entities else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return {
            'entity_recall': round(recall, 4),
            'entity_f1': round(f1, 4),
            'summary_entities': sorted(ref_entities),
            'response_entities': sorted(hyp_entities),
            'matched_entities': sorted(matched),
            'unmatched_entities': sorted(ref_entities - matched),
        }
    except Exception as e:
        print(f"    ⚠️  NER computation failed: {e}")
        return {
            'entity_recall': 0.0,
            'entity_f1': 0.0,
            'summary_entities': [],
            'response_entities': [],
            'matched_entities': [],
            'unmatched_entities': [],
        }


def compute_ngram_coverage(reference: str, hypothesis: str, n_values: List[int] = [3, 4]) -> dict:
    """
    N-gram coverage: measures recall of longer phrase sequences (3-grams, 4-grams).

    Similar to BLEU but recall-focused (BLEU measures precision).
    Captures retention of longer multi-word phrases beyond ROUGE-2's bigrams.

    Example:
      Summary:  "Sactionals offer washable covers and financing options available"
      Response: "Lovesac Sactionals have washable covers and financing deals"

      3-grams from summary:
        - "sactionals offer washable"
        - "offer washable covers"
        - "washable covers and"
        - "covers and financing"
        - "and financing options"
        - "financing options available"

      3-grams in response matching:
        - "washable covers and"
        - "covers and financing"

      3-gram Recall = 2/6 = 0.33

      4-gram Recall = 1/5 = 0.20 (only "washable covers and financing")

    Returns: {'3gram_recall': float, '4gram_recall': float, ...}
    """
    def get_ngrams(tokens: List[str], n: int) -> set:
        """Extract n-grams from token list."""
        if len(tokens) < n:
            return set()
        return set(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))

    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    results = {}
    for n in n_values:
        ref_ngrams = get_ngrams(ref_tokens, n)
        hyp_ngrams = get_ngrams(hyp_tokens, n)

        if not ref_ngrams:
            results[f'{n}gram_recall'] = 1.0
        else:
            recall = len(ref_ngrams & hyp_ngrams) / len(ref_ngrams)
            results[f'{n}gram_recall'] = round(recall, 4)

    return results


# ══════════════════════════════════════════════════════════════════════════
# 3. SEMANTIC RECALL RATE METRICS (Meaning-Level)
# ══════════════════════════════════════════════════════════════════════════

def compute_bertscore(reference: str, hypothesis: str) -> dict:
    """
    BERTScore: contextual BERT embeddings for token-level semantic matching.

    Uses pre-trained BERT to compute contextual embeddings for each token,
    then finds optimal soft alignment between summary and response tokens.
    Captures synonyms, paraphrases, and contextual meaning.

    Example:
      Summary:  "Sactionals offer discounts"
      Response: "Lovesac provides price reductions"

      Token alignments (cosine similarity of embeddings):
        - "Sactionals" → "Lovesac" (0.75 - related products)
        - "offer" → "provides" (0.92 - synonyms)
        - "discounts" → "reductions" (0.88 - synonyms)
        - (ignores "price" as not in summary)

      BERTScore Recall = avg(0.75, 0.92, 0.88) ≈ 0.85

      vs ROUGE-1 Recall = 0.0 (no exact word matches!)

    Returns: {'precision': float, 'recall': float, 'f1': float}
    """
    from bert_score import score as bscore
    P, R, F1 = bscore([hypothesis], [reference], lang='en', verbose=False)
    return {
        'precision': round(P.item(), 4),
        'recall': round(R.item(), 4),
        'f1': round(F1.item(), 4),
    }


def compute_cosine_similarity(reference: str, hypothesis: str, model=None, model_name='all-MiniLM-L6-v2'):
    """
    Cosine similarity between sentence embeddings.

    Encodes entire summary and response as dense vectors using sentence-transformer,
    then computes cosine of angle between them. Captures overall topical and
    semantic alignment.

    Example:
      Summary:  "Sactionals offer modular sectionals with washable covers"
      Response: "Lovesac provides customizable couches with removable fabric"

      Summary vector: [0.12, -0.34, 0.56, ...] (384 dimensions)
      Response vector: [0.15, -0.31, 0.52, ...] (384 dimensions)

      Cosine similarity = dot(v1, v2) / (||v1|| * ||v2||) ≈ 0.82

      High score: both texts discuss similar topic (modular furniture)
      even with different words (sectionals→couches, washable→removable)

    Default model: all-MiniLM-L6-v2 (fast, good quality)
    """
    from sentence_transformers import SentenceTransformer, util
    if model is None:
        model = SentenceTransformer(model_name)
    emb_ref = model.encode(reference, convert_to_tensor=True)
    emb_hyp = model.encode(hypothesis, convert_to_tensor=True)
    return round(util.cos_sim(emb_ref, emb_hyp).item(), 4), model


def compute_multiple_embeddings(reference: str, hypothesis: str, models_dict: dict = None) -> dict:
    """
    Compute cosine similarity with multiple sentence-transformer models.

    Tests robustness: does semantic score depend heavily on model choice?
    Best practice: use ensemble or report multiple models.

    Models tested:
      - all-MiniLM-L6-v2: Fast, lightweight (22M params, 384 dims)
      - all-mpnet-base-v2: Higher quality (110M params, 768 dims)
      - all-MiniLM-L12-v2: Balanced (33M params, 384 dims)

    Example results for same text pair:
      all-MiniLM-L6-v2:  0.78
      all-mpnet-base-v2:  0.82 (more discriminative)
      all-MiniLM-L12-v2:  0.80

      Average: 0.80
      Std dev: 0.02 (low variance = robust result)

    Returns: {
        'all-MiniLM-L6-v2': float,
        'all-mpnet-base-v2': float,
        'all-MiniLM-L12-v2': float,
        'average': float
    }
    """
    from sentence_transformers import SentenceTransformer, util

    model_names = [
        'all-MiniLM-L6-v2',      # Fast baseline
        'all-mpnet-base-v2',     # High quality
        'all-MiniLM-L12-v2',     # Balanced
    ]

    if models_dict is None:
        models_dict = {}

    results = {}
    for name in model_names:
        try:
            if name not in models_dict:
                models_dict[name] = SentenceTransformer(name)

            model = models_dict[name]
            emb_ref = model.encode(reference, convert_to_tensor=True)
            emb_hyp = model.encode(hypothesis, convert_to_tensor=True)
            score = round(util.cos_sim(emb_ref, emb_hyp).item(), 4)
            results[name] = score
        except Exception as e:
            print(f"    ⚠️  Failed to load {name}: {e}")
            results[name] = 0.0

    if results:
        results['average'] = round(sum(results.values()) / len(results), 4)

    return results, models_dict


def compute_cross_encoder_similarity(reference: str, hypothesis: str, model=None) -> float:
    """
    Cross-encoder semantic similarity: more accurate than bi-encoder (cosine).

    Bi-encoder (cosine): Encodes summary and response independently, then compares.
      - Fast (can pre-compute embeddings)
      - No interaction between texts during encoding

    Cross-encoder: Encodes summary+response together with attention between them.
      - More accurate (attends to how texts relate)
      - Slower (must encode each pair)
      - Best for final "gold standard" semantic score

    Example:
      Summary:  "Sactionals start at $1,902"
      Response: "Prices begin around $1,900"

      Cross-encoder sees:
        [CLS] Sactionals start at $1,902 [SEP] Prices begin around $1,900 [SEP]

      Attention learns:
        - "start" ↔ "begin" (synonyms)
        - "$1,902" ↔ "$1,900" (similar prices)
        - "Sactionals" ↔ "Prices" (semantically linked - subject/object)

      Cross-encoder score: 0.88 (high semantic entailment)
      vs Cosine similarity: 0.74 (lower without attention)

    Returns: float in [0, 1], higher = more semantic similarity
    """
    try:
        from sentence_transformers import CrossEncoder

        if model is None:
            model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

        score = model.predict([(reference, hypothesis)])[0]
        # Normalize to [0, 1] range (cross-encoder outputs can be unbounded)
        normalized = 1 / (1 + abs(score)) if score < 0 else min(score, 1.0)
        return round(normalized, 4), model
    except Exception as e:
        print(f"    ⚠️  Cross-encoder computation failed: {e}")
        return 0.0, model


def compute_word_movers_distance(reference: str, hypothesis: str, model=None) -> float:
    """
    Word Mover's Distance (WMD): optimal transport distance between documents.

    Measures minimum "travel cost" to transform summary word embeddings into
    response word embeddings. Based on Earth Mover's Distance (EMD).

    Lower WMD = more similar (distance metric, not similarity!)

    Example:
      Summary:  "cheap modular sofa"
      Response: "affordable sectional couch"

      Word embeddings (simplified 2D):
        cheap:      [0.1, 0.8]
        modular:    [0.5, 0.3]
        sofa:       [0.9, 0.2]

        affordable: [0.15, 0.78]  (close to "cheap")
        sectional:  [0.52, 0.35]  (close to "modular")
        couch:      [0.88, 0.25]  (close to "sofa")

      WMD = sum of minimum travel distances:
        "cheap" → "affordable":  distance ≈ 0.06
        "modular" → "sectional": distance ≈ 0.05
        "sofa" → "couch":        distance ≈ 0.05
      Total WMD ≈ 0.16 (low = high similarity)

    Note: Returned as similarity score (1 - normalized_wmd) in [0, 1]
    """
    try:
        from gensim.models import KeyedVectors
        from gensim.similarities import WmdSimilarity
        import gensim.downloader as api

        if model is None:
            print("    Loading word2vec embeddings (first run only, ~2GB)...")
            model = _run_with_timeout(
                lambda: api.load('word2vec-google-news-300'), timeout=300
            )
            if model is None:
                print("    ⚠️  Word2Vec download timed out (>5min). Skipping WMD.")
                return 0.0, None

        ref_tokens = [t for t in reference.lower().split() if t in model]
        hyp_tokens = [t for t in hypothesis.lower().split() if t in model]

        if not ref_tokens or not hyp_tokens:
            return 0.0, model

        # Compute WMD (distance)
        distance = model.wmdistance(ref_tokens, hyp_tokens)

        # Convert to similarity score: normalize and invert
        # WMD can be unbounded, so we use exponential decay
        similarity = round(1 / (1 + distance), 4)

        return similarity, model
    except Exception as e:
        print(f"    ⚠️  WMD computation failed: {e}")
        return 0.0, model


def _run_with_timeout(fn, timeout=60):
    """Run fn() in a subprocess with a timeout. Returns result or None on failure."""
    import multiprocessing
    ctx = multiprocessing.get_context('spawn')
    q = ctx.Queue()

    def _worker():
        try:
            q.put(fn())
        except Exception as e:
            q.put(None)

    p = ctx.Process(target=_worker)
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join(2)
        return None
    try:
        return q.get_nowait()
    except Exception:
        return None


def compute_bleurt(reference: str, hypothesis: str, model=None) -> float:
    """
    BLEURT: BERT-based Learned Evaluation trained on human quality judgments.

    Pre-trained on millions of human ratings of text quality. More correlated
    with human perception than BERTScore (which uses raw BERT, no fine-tuning).

    Google's recommended metric for quality evaluation in production systems.

    Example:
      Summary:  "Sactionals offer customizable furniture with washable covers"
      Response: "Lovesac lets you design your own couch with removable fabric"

      BERTScore F1:  0.82 (embeddings similarity)
      BLEURT:        0.91 (human-judgment-aligned)

      Why higher? Trained on examples where humans rated:
        - "customizable" ≈ "design your own" (more than embedding similarity)
        - "furniture" ≈ "couch" (specific instance)
        - "washable" ≈ "removable" (functional equivalence)

      BLEURT learned these patterns from human annotations.

    Returns: float (typically in [-1, 1], higher is better)

    Note: Requires checkpoint download (~1GB), slower than BERTScore
    """
    try:
        from bleurt import score as bleurt_score

        if model is None:
            print("    Loading BLEURT checkpoint (first run only, ~1GB)...")
            result = _run_with_timeout(
                lambda: bleurt_score.BleurtScorer(), timeout=120
            )
            if result is None:
                print("    ⚠️  BLEURT timed out during initialization (TensorFlow issue)")
                return 0.0, None
            model = result

        scores = model.score(references=[reference], candidates=[hypothesis])
        return round(scores[0], 4), model
    except Exception as e:
        print(f"    ⚠️  BLEURT computation failed: {e}")
        return 0.0, model


# ══════════════════════════════════════════════════════════════════════════
# 4. SPECIALIZED ANALYSIS
# ══════════════════════════════════════════════════════════════════════════

def compute_position_weighted_recall(reference: str, hypothesis: str,
                                     segments: int = 5) -> dict:
    """
    Position-weighted recall: content in early response is more valuable.

    Divides response into segments (e.g., 5 quintiles) and weights matches
    by position. Content appearing in first 20% of response scores higher
    than content buried at the end.

    Rationale: Users read top of response first; LLMs may bury less-recalled
    content later.

    Example:
      Summary: "Sactionals offer financing and StealthTech sound"

      Response (500 words):
        - First 100 words (20%):  mentions "Sactionals" and "financing"
        - Next 100 words (20-40%): describes sizes and prices
        - Words 200-300:          mentions "sound system" (matches "sound")
        - Words 300-400:          discusses materials
        - Last 100 words:         mentions "technology features"

      Token matches by position:
        Position 1 (0-20%):   "financing" → weight 1.0
        Position 3 (40-60%):  "sound" → weight 0.6

      Position-weighted recall = (1.0 + 0.6) / 2 = 0.80
      vs Standard recall = 2/4 = 0.50 (position-agnostic)

    Returns: {
        'position_weighted_recall': float,
        'early_content_ratio': float,  # fraction of matches in first 20%
        'segment_coverage': list[int]  # matches per segment
    }
    """
    ref_tokens = set(reference.lower().split())
    hyp_tokens = hypothesis.lower().split()

    if not ref_tokens or not hyp_tokens:
        return {
            'position_weighted_recall': 0.0,
            'early_content_ratio': 0.0,
            'segment_coverage': [0] * segments,
        }

    # Divide response into segments
    seg_size = len(hyp_tokens) // segments
    if seg_size == 0:
        seg_size = 1

    segment_coverage = [0] * segments
    weighted_sum = 0.0
    early_matches = 0  # First segment
    total_matches = 0

    for i, token in enumerate(hyp_tokens):
        if token in ref_tokens:
            segment_idx = min(i // seg_size, segments - 1)
            segment_coverage[segment_idx] += 1

            # Weight: 1.0 for first segment, decreasing linearly
            weight = 1.0 - (segment_idx / segments)
            weighted_sum += weight
            total_matches += 1

            if segment_idx == 0:
                early_matches += 1

    position_weighted_recall = weighted_sum / len(ref_tokens) if ref_tokens else 0.0
    early_ratio = early_matches / total_matches if total_matches > 0 else 0.0

    return {
        'position_weighted_recall': round(position_weighted_recall, 4),
        'early_content_ratio': round(early_ratio, 4),
        'segment_coverage': segment_coverage,
    }


def compute_keyword_recall(reference: str, hypothesis: str, top_k: int = 10) -> dict:
    """
    Keyword-based recall: focuses on most important terms from summary.

    Uses TF-IDF to extract top-k keywords from summary (ignores common words),
    then measures what fraction appear in response. Ensures important concepts
    are recalled, not just filler words.

    Example:
      Summary: "Sactionals offer modular sectionals with washable covers,
                StealthTech sound, wireless charging, and financing options"

      TF-IDF top keywords (k=5):
        1. "StealthTech" (0.45) - unique, high importance
        2. "wireless" (0.38) - distinctive feature
        3. "charging" (0.35)
        4. "washable" (0.32) - key benefit
        5. "financing" (0.30) - important for users

      (Note: "offer", "with", "and" have low TF-IDF - common words)

      Response: "Lovesac Sactionals have washable covers and financing deals"

      Matched keywords: "washable" (0.32), "financing" (0.30)
      Keyword Recall = (0.32 + 0.30) / (0.45 + 0.38 + 0.35 + 0.32 + 0.30)
                     = 0.62 / 1.80 = 0.34

      vs Standard token recall = 2/10 = 0.20

      Insight: Missing high-importance terms "StealthTech", "wireless", "charging"

    Returns: {
        'keyword_recall': float,
        'weighted_keyword_recall': float,
        'summary_keywords': list[tuple[str, float]],
        'matched_keywords': list[str],
        'unmatched_keywords': list[str]
    }
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    try:
        # Compute TF-IDF on summary
        vectorizer = TfidfVectorizer(max_features=top_k, stop_words='english')

        # Need corpus for TF-IDF (use reference + hypothesis as minimal corpus)
        corpus = [reference, hypothesis]
        tfidf_matrix = vectorizer.fit_transform(corpus)

        # Get feature names and scores for reference (first doc)
        feature_names = vectorizer.get_feature_names_out()
        ref_scores = tfidf_matrix[0].toarray()[0]

        # Get top-k keywords from summary
        keyword_scores = [(feature_names[i], ref_scores[i])
                         for i in range(len(feature_names)) if ref_scores[i] > 0]
        keyword_scores.sort(key=lambda x: x[1], reverse=True)
        top_keywords = keyword_scores[:top_k]

        if not top_keywords:
            return {
                'keyword_recall': 0.0,
                'weighted_keyword_recall': 0.0,
                'summary_keywords': [],
                'matched_keywords': [],
                'unmatched_keywords': [],
            }

        # Check which keywords appear in hypothesis
        hyp_lower = hypothesis.lower()
        matched = []
        unmatched = []
        matched_weight_sum = 0.0
        total_weight = sum(score for _, score in top_keywords)

        for keyword, score in top_keywords:
            if keyword in hyp_lower:
                matched.append(keyword)
                matched_weight_sum += score
            else:
                unmatched.append(keyword)

        keyword_recall = len(matched) / len(top_keywords)
        weighted_recall = matched_weight_sum / total_weight if total_weight > 0 else 0.0

        return {
            'keyword_recall': round(keyword_recall, 4),
            'weighted_keyword_recall': round(weighted_recall, 4),
            'summary_keywords': [(kw, round(sc, 4)) for kw, sc in top_keywords],
            'matched_keywords': matched,
            'unmatched_keywords': unmatched,
        }
    except Exception as e:
        print(f"    ⚠️  Keyword extraction failed: {e}")
        return {
            'keyword_recall': 0.0,
            'weighted_keyword_recall': 0.0,
            'summary_keywords': [],
            'matched_keywords': [],
            'unmatched_keywords': [],
        }


def compute_faithfulness(reference: str, hypothesis: str, model=None) -> dict:
    """
    Faithfulness/Hallucination detection: does response contradict summary?

    Uses Natural Language Inference (NLI) to check:
      1. Entailment: Does response logically follow from summary?
      2. Contradiction: Does response contradict summary facts?
      3. Neutral: Is response unrelated to summary?

    Critical for quality: high recall with hallucinations is bad.

    Example 1 (Faithful):
      Summary:  "Sactionals start at $1,902"
      Response: "Lovesac Sactionals begin around $1,900"

      NLI verdict: ENTAILMENT (0.92)
      Faithful: ✓ (consistent pricing)

    Example 2 (Hallucination):
      Summary:  "Sactionals start at $1,902"
      Response: "Sactionals are under $1,000 for basic models"

      NLI verdict: CONTRADICTION (0.78)
      Faithful: ✗ (contradicts price information)

    Example 3 (Neutral - off-topic):
      Summary:  "Sactionals offer financing"
      Response: "Lovesac was founded in 1995"

      NLI verdict: NEUTRAL (0.85)
      Faithful: ~ (unrelated, not contradictory but no recall)

    Returns: {
        'faithfulness_score': float,  # 1.0 = fully faithful (entailment)
        'contradiction_score': float,  # 0.0 = no contradictions
        'entailment_score': float,
        'neutral_score': float
    }
    """
    try:
        from transformers import pipeline

        if model is None:
            print("    Loading NLI model (first run only)...")
            model = pipeline("text-classification",
                           model="facebook/bart-large-mnli")

        # NLI expects premise → hypothesis relationship
        # We check: summary (premise) → response (hypothesis)
        result = model(f"{reference} [SEP] {hypothesis}")

        # Extract scores
        label_scores = {item['label']: item['score'] for item in result}

        entailment = label_scores.get('ENTAILMENT', 0.0)
        contradiction = label_scores.get('CONTRADICTION', 0.0)
        neutral = label_scores.get('NEUTRAL', 0.0)

        # Faithfulness: high entailment, low contradiction
        faithfulness = entailment - contradiction

        return {
            'faithfulness_score': round(max(0, faithfulness), 4),
            'entailment_score': round(entailment, 4),
            'contradiction_score': round(contradiction, 4),
            'neutral_score': round(neutral, 4),
        }
    except Exception as e:
        print(f"    ⚠️  Faithfulness computation failed: {e}")
        return {
            'faithfulness_score': 0.0,
            'entailment_score': 0.0,
            'contradiction_score': 0.0,
            'neutral_score': 0.0,
        }


# ── Output Formatting ───────────────────────────────────────────────────────

def fmt_row(name: str, pre: float, post: float) -> str:
    """Format a comparison row with delta and trend arrow."""
    delta = post - pre
    pct = (delta / pre * 100) if pre != 0 else 0.0
    arrow = "\u2191" if delta > 0 else "\u2193" if delta < 0 else "\u2192"
    return f"  {name:<40} {pre:>8.4f}  {post:>8.4f}  {delta:>+8.4f}  {arrow} {abs(pct):>6.1f}%"


# ── Main Evaluation ─────────────────────────────────────────────────────────

def evaluate(input_path: str) -> dict:
    """
    Run comprehensive evaluation with all metrics.

    Note: First run will download models (~3-4GB total):
      - spaCy en_core_web_sm (~15MB)
      - NLTK WordNet data (~10MB)
      - Sentence-transformers models (~100MB each)
      - Cross-encoder (~100MB)
      - Word2Vec embeddings (~2GB, optional)
      - BLEURT checkpoint (~1GB, optional)
      - NLI model (~500MB)
    """
    with open(input_path, encoding='utf-8') as f:
        data = json.load(f)

    summary_raw = data['summary']
    pre_raw = data['pre_prompt_response_chatgpt']
    post_raw = data['post_prompt_response_chatgpt']

    summary = preprocess(summary_raw)
    pre = preprocess(pre_raw)
    post = preprocess(post_raw)

    s_tok = tokenize(summary)
    pre_tok = tokenize(pre)
    post_tok = tokenize(post)

    results = {
        'prompt': data['prompt'],
        'url': data['url'],
        'token_counts': {
            'summary': len(s_tok),
            'pre_response': len(pre_tok),
            'post_response': len(post_tok),
        },
        'lexical_recall_rate': {},
        'advanced_lexical_metrics': {},
        'semantic_recall_rate': {},
        'specialized_analysis': {},
    }

    # ── Header ──
    print(f"\n{'=' * 90}")
    print(f"  EXTENDED CONTENT RECALL ANALYSIS")
    print(f"{'=' * 90}")
    print(f"  Prompt:  {data['prompt']}")
    print(f"  URL:     {data['url']}")
    print(f"  Tokens:  summary={len(s_tok)} | pre-response={len(pre_tok)} | post-response={len(post_tok)}")

    # ═══════════════════════════════════════════════════════════════════════
    # 1. LEXICAL RECALL RATE (Basic)
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n{'─' * 90}")
    print(f"  1. LEXICAL RECALL RATE (Exact Word/Phrase Overlap)")
    print(f"{'─' * 90}")
    print(f"  {'Metric':<40} {'Pre-Opt':>8}  {'Post-Opt':>8}  {'Delta':>8}  {'Trend':>8}")
    print(f"  {'─' * 84}")

    # ROUGE
    rouge_pre = compute_rouge(summary, pre)
    rouge_post = compute_rouge(summary, post)
    for rkey, label in [('rouge1', 'ROUGE-1'), ('rouge2', 'ROUGE-2'), ('rougeL', 'ROUGE-L')]:
        print(fmt_row(f"{label} Recall", rouge_pre[rkey]['recall'], rouge_post[rkey]['recall']))
        results['lexical_recall_rate'][label] = {
            'pre': rouge_pre[rkey],
            'post': rouge_post[rkey],
        }

    # Other lexical metrics
    j_pre, j_post = jaccard_similarity(s_tok, pre_tok), jaccard_similarity(s_tok, post_tok)
    print(fmt_row("Jaccard Similarity", j_pre, j_post))
    results['lexical_recall_rate']['jaccard_similarity'] = {'pre': j_pre, 'post': j_post}

    oc_pre, oc_post = overlap_coefficient(s_tok, pre_tok), overlap_coefficient(s_tok, post_tok)
    print(fmt_row("Overlap Coefficient", oc_pre, oc_post))
    results['lexical_recall_rate']['overlap_coefficient'] = {'pre': oc_pre, 'post': oc_post}

    tr_pre, tr_post = token_recall(s_tok, pre_tok), token_recall(s_tok, post_tok)
    print(fmt_row("Token Recall", tr_pre, tr_post))
    results['lexical_recall_rate']['token_recall'] = {'pre': tr_pre, 'post': tr_post}

    # ═══════════════════════════════════════════════════════════════════════
    # 2. ADVANCED LEXICAL METRICS
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n{'─' * 90}")
    print(f"  2. ADVANCED LEXICAL METRICS (Synonym & Entity Aware)")
    print(f"{'─' * 90}")
    print(f"  {'Metric':<40} {'Pre-Opt':>8}  {'Post-Opt':>8}  {'Delta':>8}  {'Trend':>8}")
    print(f"  {'─' * 84}")

    # METEOR
    print("  Computing METEOR (synonym-aware)...")
    meteor_pre = compute_meteor(summary, pre)
    meteor_post = compute_meteor(summary, post)
    print(fmt_row("METEOR", meteor_pre, meteor_post))
    results['advanced_lexical_metrics']['meteor'] = {'pre': meteor_pre, 'post': meteor_post}

    # Named Entity Overlap
    print("  Computing Named Entity Overlap...")
    ner_pre = compute_named_entity_overlap(summary, pre)
    ner_post = compute_named_entity_overlap(summary, post)
    print(fmt_row("Entity Recall", ner_pre['entity_recall'], ner_post['entity_recall']))
    results['advanced_lexical_metrics']['named_entity_overlap'] = {
        'pre': ner_pre,
        'post': ner_post,
    }

    # N-gram Coverage
    print("  Computing N-gram Coverage...")
    ngram_pre = compute_ngram_coverage(summary, pre)
    ngram_post = compute_ngram_coverage(summary, post)
    print(fmt_row("3-gram Recall", ngram_pre['3gram_recall'], ngram_post['3gram_recall']))
    print(fmt_row("4-gram Recall", ngram_pre['4gram_recall'], ngram_post['4gram_recall']))
    results['advanced_lexical_metrics']['ngram_coverage'] = {
        'pre': ngram_pre,
        'post': ngram_post,
    }

    # ═══════════════════════════════════════════════════════════════════════
    # 3. SEMANTIC RECALL RATE
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n{'─' * 90}")
    print(f"  3. SEMANTIC RECALL RATE (Meaning-Level Similarity)")
    print(f"{'─' * 90}")
    print(f"  {'Metric':<40} {'Pre-Opt':>8}  {'Post-Opt':>8}  {'Delta':>8}  {'Trend':>8}")
    print(f"  {'─' * 84}")

    # BERTScore
    print("  Computing BERTScore...")
    bs_pre = compute_bertscore(summary, pre)
    bs_post = compute_bertscore(summary, post)
    print(fmt_row("BERTScore Recall", bs_pre['recall'], bs_post['recall']))
    print(fmt_row("BERTScore F1", bs_pre['f1'], bs_post['f1']))
    results['semantic_recall_rate']['bert_score'] = {'pre': bs_pre, 'post': bs_post}

    # Multiple Embedding Models
    print("  Computing Multiple Embedding Similarities...")
    emb_pre, models_dict = compute_multiple_embeddings(summary, pre)
    emb_post, _ = compute_multiple_embeddings(summary, post, models_dict)
    for model_name in ['all-MiniLM-L6-v2', 'all-mpnet-base-v2', 'all-MiniLM-L12-v2']:
        if model_name in emb_pre:
            print(fmt_row(f"Cosine ({model_name.split('-')[1]})", emb_pre[model_name], emb_post[model_name]))
    print(fmt_row("Cosine (Average)", emb_pre.get('average', 0), emb_post.get('average', 0)))
    results['semantic_recall_rate']['multiple_embeddings'] = {
        'pre': emb_pre,
        'post': emb_post,
    }

    # Cross-Encoder
    print("  Computing Cross-Encoder Similarity...")
    ce_pre, ce_model = compute_cross_encoder_similarity(summary, pre)
    ce_post, _ = compute_cross_encoder_similarity(summary, post, ce_model)
    print(fmt_row("Cross-Encoder Similarity", ce_pre, ce_post))
    results['semantic_recall_rate']['cross_encoder'] = {'pre': ce_pre, 'post': ce_post}

    # BLEURT (disabled by default — requires TensorFlow, which can hang on macOS)
    # To enable: pip install bleurt@git+https://github.com/google-research/bleurt.git
    # print("  Computing BLEURT (may take a while)...")
    # bleurt_pre, bleurt_model = compute_bleurt(summary, pre)
    # bleurt_post, _ = compute_bleurt(summary, post, bleurt_model)
    # print(fmt_row("BLEURT", bleurt_pre, bleurt_post))
    # results['semantic_recall_rate']['bleurt'] = {'pre': bleurt_pre, 'post': bleurt_post}

    # Word Mover's Distance (disabled by default — requires ~2GB word2vec download)
    # To enable: pip install gensim
    # print("  Computing Word Mover's Distance...")
    # wmd_pre, wmd_model = compute_word_movers_distance(summary, pre)
    # wmd_post, _ = compute_word_movers_distance(summary, post, wmd_model)
    # print(fmt_row("Word Mover's Distance", wmd_pre, wmd_post))
    # results['semantic_recall_rate']['word_movers_distance'] = {'pre': wmd_pre, 'post': wmd_post}

    # ═══════════════════════════════════════════════════════════════════════
    # 4. SPECIALIZED ANALYSIS
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n{'─' * 90}")
    print(f"  4. SPECIALIZED ANALYSIS")
    print(f"{'─' * 90}")
    print(f"  {'Metric':<40} {'Pre-Opt':>8}  {'Post-Opt':>8}  {'Delta':>8}  {'Trend':>8}")
    print(f"  {'─' * 84}")

    # Position-Weighted Recall
    print("  Computing Position-Weighted Recall...")
    pos_pre = compute_position_weighted_recall(summary, pre)
    pos_post = compute_position_weighted_recall(summary, post)
    print(fmt_row("Position-Weighted Recall", pos_pre['position_weighted_recall'],
                  pos_post['position_weighted_recall']))
    print(fmt_row("Early Content Ratio", pos_pre['early_content_ratio'],
                  pos_post['early_content_ratio']))
    results['specialized_analysis']['position_weighted'] = {
        'pre': pos_pre,
        'post': pos_post,
    }

    # Keyword Recall
    print("  Computing Keyword Recall...")
    kw_pre = compute_keyword_recall(summary, pre)
    kw_post = compute_keyword_recall(summary, post)
    print(fmt_row("Keyword Recall", kw_pre['keyword_recall'], kw_post['keyword_recall']))
    print(fmt_row("Weighted Keyword Recall", kw_pre['weighted_keyword_recall'],
                  kw_post['weighted_keyword_recall']))
    results['specialized_analysis']['keyword_recall'] = {
        'pre': kw_pre,
        'post': kw_post,
    }

    # Faithfulness
    print("  Computing Faithfulness (NLI-based)...")
    faith_pre = compute_faithfulness(summary, pre)
    faith_post = compute_faithfulness(summary, post)
    print(fmt_row("Faithfulness Score", faith_pre['faithfulness_score'],
                  faith_post['faithfulness_score']))
    print(fmt_row("Entailment Score", faith_pre['entailment_score'],
                  faith_post['entailment_score']))
    results['specialized_analysis']['faithfulness'] = {
        'pre': faith_pre,
        'post': faith_post,
    }

    # ═══════════════════════════════════════════════════════════════════════
    # VERDICT
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n{'=' * 90}")
    print(f"  VERDICT")
    print(f"{'=' * 90}")

    # Primary metrics
    r1_delta = rouge_post['rouge1']['recall'] - rouge_pre['rouge1']['recall']
    bs_delta = bs_post['f1'] - bs_pre['f1']

    print(f"  Primary Lexical (ROUGE-1):   {rouge_pre['rouge1']['recall']:.4f} → {rouge_post['rouge1']['recall']:.4f}  ({r1_delta:+.4f})")
    print(f"  Primary Semantic (BERTScore): {bs_pre['f1']:.4f} → {bs_post['f1']:.4f}  ({bs_delta:+.4f})")

    # Key insights
    print(f"\n  Key Insights:")
    print(f"    Entity Recall:   {ner_pre['entity_recall']:.4f} → {ner_post['entity_recall']:.4f}")
    print(f"    METEOR:          {meteor_pre:.4f} → {meteor_post:.4f}")
    print(f"    Cross-Encoder:   {ce_pre:.4f} → {ce_post:.4f}")
    print(f"    Faithfulness:    {faith_pre['faithfulness_score']:.4f} → {faith_post['faithfulness_score']:.4f}")

    if ner_post['unmatched_entities']:
        print(f"\n  ⚠️  Missing key entities: {ner_post['unmatched_entities']}")
    if kw_post['unmatched_keywords']:
        print(f"  ⚠️  Missing top keywords: {kw_post['unmatched_keywords'][:3]}")

    lexical_up = r1_delta > 0
    semantic_up = bs_delta > 0

    if lexical_up and semantic_up:
        verdict = "BOTH_IMPROVED"
        print(f"\n  ✅ Optimization improved BOTH lexical and semantic content recall.")
    elif lexical_up:
        verdict = "LEXICAL_IMPROVED_ONLY"
        print(f"\n  ⚠️  Optimization improved lexical but not semantic content recall.")
    elif semantic_up:
        verdict = "SEMANTIC_IMPROVED_ONLY"
        print(f"\n  ⚠️  Optimization improved semantic but not lexical content recall.")
    else:
        verdict = "NO_IMPROVEMENT"
        print(f"\n  ❌ Optimization did not improve content recall on either metric.")

    results['verdict'] = verdict
    print()

    # Save results (convert numpy types to native Python for JSON)
    def convert_to_native(obj):
        """Recursively convert numpy types to native Python types."""
        if hasattr(obj, 'item'):  # numpy scalar
            return obj.item()
        elif isinstance(obj, dict):
            return {k: convert_to_native(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_native(item) for item in obj]
        return obj

    output_path = Path(input_path).with_name(Path(input_path).stem + '_extended_results.json')
    with open(output_path, 'w') as f:
        json.dump(convert_to_native(results), f, indent=2)
    print(f"  Results saved to: {output_path}\n")

    return results


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'input_1.json'
    evaluate(path)
