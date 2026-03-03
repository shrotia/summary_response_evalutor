#!/usr/bin/env python3
"""
Summary Content Recall Evaluator
=================================
Measures how much of an injected page summary is reflected in LLM responses,
comparing pre-optimization vs post-optimization.

Two composite success metrics:
  1. Lexical Recall Rate  — exact word/phrase overlap (ROUGE-1/2/L, Jaccard, Overlap Coefficient)
  2. Semantic Recall Rate — meaning-level overlap (BERTScore, Cosine Similarity)

The "reference" is always the summary (what we want the LLM to absorb).
The "candidate" is the LLM response (pre or post optimization).
"Recall" measures what fraction of the summary appears in the response.

Usage:
  python evaluate.py [input_file.json]
"""

import json
import re
import string
import sys
from pathlib import Path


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


# ── Lexical Recall Rate Metrics ─────────────────────────────────────────────

def compute_rouge(reference: str, hypothesis: str) -> dict:
    """ROUGE-1/2/L with stemming. Reference=summary, hypothesis=response."""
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
    """Jaccard Index = |A ∩ B| / |A ∪ B|. Symmetric set overlap."""
    a, b = set(ref_tokens), set(hyp_tokens)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def overlap_coefficient(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    """Overlap Coefficient = |A ∩ B| / min(|A|, |B|). Robust to length differences."""
    a, b = set(ref_tokens), set(hyp_tokens)
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def token_recall(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    """What fraction of summary's unique tokens appear in the response."""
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


# ── Semantic Recall Rate Metrics ────────────────────────────────────────────

def compute_bertscore(reference: str, hypothesis: str) -> dict:
    """BERTScore uses contextual BERT embeddings for token-level semantic matching."""
    from bert_score import score as bscore
    P, R, F1 = bscore([hypothesis], [reference], lang='en', verbose=False)
    return {
        'precision': round(P.item(), 4),
        'recall': round(R.item(), 4),
        'f1': round(F1.item(), 4),
    }


def compute_cosine_similarity(reference: str, hypothesis: str, model=None):
    """Cosine similarity between sentence embeddings (all-MiniLM-L6-v2)."""
    from sentence_transformers import SentenceTransformer, util
    if model is None:
        model = SentenceTransformer('all-MiniLM-L6-v2')
    emb_ref = model.encode(reference, convert_to_tensor=True)
    emb_hyp = model.encode(hypothesis, convert_to_tensor=True)
    return round(util.cos_sim(emb_ref, emb_hyp).item(), 4), model


# ── Output Formatting ───────────────────────────────────────────────────────

def fmt_row(name: str, pre: float, post: float) -> str:
    """Format a comparison row with delta and trend arrow."""
    delta = post - pre
    pct = (delta / pre * 100) if pre != 0 else 0.0
    arrow = "\u2191" if delta > 0 else "\u2193" if delta < 0 else "\u2192"
    return f"  {name:<32} {pre:>8.4f}  {post:>8.4f}  {delta:>+8.4f}  {arrow} {abs(pct):>6.1f}%"


# ── Main Evaluation ─────────────────────────────────────────────────────────

def evaluate(input_path: str) -> dict:
    with open(input_path) as f:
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
        'semantic_recall_rate': {},
    }

    # ── Header ──
    print(f"\n{'=' * 78}")
    print(f"  CONTENT RECALL ANALYSIS")
    print(f"{'=' * 78}")
    print(f"  Prompt:  {data['prompt']}")
    print(f"  URL:     {data['url']}")
    print(f"  Tokens:  summary={len(s_tok)} | pre-response={len(pre_tok)} | post-response={len(post_tok)}")

    # ═══════════════════════════════════════════════════════════════════════
    # 1. LEXICAL RECALL RATE
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n{'─' * 78}")
    print(f"  1. LEXICAL RECALL RATE")
    print(f"     Exact word and phrase overlap between summary and LLM response.")
    print(f"     Reference = summary | Candidate = LLM response")
    print(f"{'─' * 78}")
    print(f"  {'Metric':<32} {'Pre-Opt':>8}  {'Post-Opt':>8}  {'Delta':>8}  {'Trend':>8}")
    print(f"  {'─' * 72}")

    # ROUGE-1/2/L
    rouge_pre = compute_rouge(summary, pre)
    rouge_post = compute_rouge(summary, post)

    rouge_display = [
        ('rouge1', 'ROUGE-1'),
        ('rouge2', 'ROUGE-2'),
        ('rougeL', 'ROUGE-L'),
    ]
    for rkey, label in rouge_display:
        for comp in ['recall', 'precision', 'f1']:
            print(fmt_row(f"{label} {comp.capitalize()}", rouge_pre[rkey][comp], rouge_post[rkey][comp]))
        results['lexical_recall_rate'][label] = {
            'pre': rouge_pre[rkey],
            'post': rouge_post[rkey],
        }

    print(f"  {'─' * 72}")

    # Jaccard Similarity
    j_pre = round(jaccard_similarity(s_tok, pre_tok), 4)
    j_post = round(jaccard_similarity(s_tok, post_tok), 4)
    print(fmt_row("Jaccard Similarity", j_pre, j_post))
    results['lexical_recall_rate']['jaccard_similarity'] = {'pre': j_pre, 'post': j_post}

    # Overlap Coefficient
    oc_pre = round(overlap_coefficient(s_tok, pre_tok), 4)
    oc_post = round(overlap_coefficient(s_tok, post_tok), 4)
    print(fmt_row("Overlap Coefficient", oc_pre, oc_post))
    results['lexical_recall_rate']['overlap_coefficient'] = {'pre': oc_pre, 'post': oc_post}

    # Token Recall
    tr_pre = round(token_recall(s_tok, pre_tok), 4)
    tr_post = round(token_recall(s_tok, post_tok), 4)
    print(fmt_row("Token Recall", tr_pre, tr_post))
    results['lexical_recall_rate']['token_recall'] = {'pre': tr_pre, 'post': tr_post}

    # Token-level analysis
    pre_analysis = get_token_analysis(s_tok, pre_tok)
    post_analysis = get_token_analysis(s_tok, post_tok)
    newly_matched = sorted(set(post_analysis['matched']) - set(pre_analysis['matched']))
    newly_lost = sorted(set(pre_analysis['matched']) - set(post_analysis['matched']))

    print(f"\n  Token-Level Detail:")
    print(f"    Summary tokens ({len(set(s_tok))} unique): {sorted(set(s_tok))}")
    print(f"    Pre-opt  matched ({len(pre_analysis['matched'])}):  {pre_analysis['matched']}")
    print(f"    Pre-opt  missed  ({len(pre_analysis['unmatched'])}):  {pre_analysis['unmatched']}")
    print(f"    Post-opt matched ({len(post_analysis['matched'])}): {post_analysis['matched']}")
    print(f"    Post-opt missed  ({len(post_analysis['unmatched'])}): {post_analysis['unmatched']}")
    if newly_matched:
        print(f"    \u2705 Newly matched after optimization: {newly_matched}")
    if newly_lost:
        print(f"    \u274c Lost after optimization: {newly_lost}")

    results['lexical_recall_rate']['token_analysis'] = {
        'pre_matched': pre_analysis['matched'],
        'pre_unmatched': pre_analysis['unmatched'],
        'post_matched': post_analysis['matched'],
        'post_unmatched': post_analysis['unmatched'],
        'newly_matched': newly_matched,
        'newly_lost': newly_lost,
    }

    # ═══════════════════════════════════════════════════════════════════════
    # 2. SEMANTIC RECALL RATE
    # ═══════════════════════════════════════════════════════════════════════
    print(f"\n{'─' * 78}")
    print(f"  2. SEMANTIC RECALL RATE")
    print(f"     Meaning-level similarity using neural language model embeddings.")
    print(f"     Captures paraphrasing, synonyms, and contextual meaning.")
    print(f"{'─' * 78}")
    print(f"  {'Metric':<32} {'Pre-Opt':>8}  {'Post-Opt':>8}  {'Delta':>8}  {'Trend':>8}")
    print(f"  {'─' * 72}")

    # BERTScore
    print("  Computing BERTScore (this may take a moment on first run)...")
    bs_pre = compute_bertscore(summary, pre)
    bs_post = compute_bertscore(summary, post)
    for comp in ['recall', 'precision', 'f1']:
        print(fmt_row(f"BERTScore {comp.capitalize()}", bs_pre[comp], bs_post[comp]))
    results['semantic_recall_rate']['bert_score'] = {'pre': bs_pre, 'post': bs_post}

    print(f"  {'─' * 72}")

    # Cosine Similarity
    print("  Computing Cosine Similarity (sentence-transformers)...")
    cs_pre, model = compute_cosine_similarity(summary, pre)
    cs_post, _ = compute_cosine_similarity(summary, post, model)
    print(fmt_row("Cosine Similarity", cs_pre, cs_post))
    results['semantic_recall_rate']['cosine_similarity'] = {'pre': cs_pre, 'post': cs_post}

    # ═══════════════════════════════════════════════════════════════════════
    # VERDICT
    # ═══════════════════════════════════════════════════════════════════════
    r1_pre = rouge_pre['rouge1']['recall']
    r1_post = rouge_post['rouge1']['recall']
    bs_f1_pre = bs_pre['f1']
    bs_f1_post = bs_post['f1']

    print(f"\n{'=' * 78}")
    print(f"  VERDICT")
    print(f"{'=' * 78}")
    print(f"  Primary Lexical Recall Rate  (ROUGE-1 Recall): {r1_pre:.4f} \u2192 {r1_post:.4f}  ({r1_post - r1_pre:+.4f})")
    print(f"  Primary Semantic Recall Rate (BERTScore F1):   {bs_f1_pre:.4f} \u2192 {bs_f1_post:.4f}  ({bs_f1_post - bs_f1_pre:+.4f})")

    lexical_up = r1_post > r1_pre
    semantic_up = bs_f1_post > bs_f1_pre

    if lexical_up and semantic_up:
        verdict = "Optimization improved BOTH lexical and semantic content recall."
        print(f"\n  \u2705 {verdict}")
    elif lexical_up:
        verdict = "Optimization improved lexical but not semantic content recall."
        print(f"\n  \u26a0\ufe0f  {verdict}")
    elif semantic_up:
        verdict = "Optimization improved semantic but not lexical content recall."
        print(f"\n  \u26a0\ufe0f  {verdict}")
    else:
        verdict = "Optimization did not improve content recall on either metric."
        print(f"\n  \u274c {verdict}")

    results['verdict'] = verdict
    print()

    # Save results JSON
    output_path = Path(input_path).with_name(Path(input_path).stem + '_results.json')
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Results saved to: {output_path}\n")

    return results


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'input_1.json'
    evaluate(path)
