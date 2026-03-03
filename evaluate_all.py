#!/usr/bin/env python3
"""
Batch Summary Content Recall Evaluator
========================================
Discovers all input JSON files in a folder, computes Lexical and Semantic
Recall Rate metrics for each, and generates a consolidated summary report
with execution timestamp.

Reuses loaded models across files for efficiency.

Usage:
  python evaluate_all.py [folder_path]   # defaults to current directory
"""

import json
import sys
from datetime import datetime
from pathlib import Path

from evaluate import (
    preprocess, tokenize,
    compute_rouge, jaccard_similarity, overlap_coefficient, token_recall,
    get_token_analysis, compute_bertscore, compute_cosine_similarity,
    fmt_row,
)

REQUIRED_FIELDS = {'prompt', 'summary', 'pre_prompt_response_chatgpt', 'post_prompt_response_chatgpt'}
SKIP_SUFFIXES = ('_results.json',)
SKIP_NAMES = ('evaluation_report.json', 'lexical_recall_report.json', 'semantic_recall_report.json')


def discover_inputs(folder: Path) -> list[Path]:
    """Find all valid input JSONs, skipping generated output files."""
    candidates = sorted(folder.glob('*.json'))
    inputs = []
    for f in candidates:
        if f.name in SKIP_NAMES or any(f.name.endswith(s) for s in SKIP_SUFFIXES):
            continue
        try:
            data = json.loads(f.read_text())
            if REQUIRED_FIELDS.issubset(data.keys()):
                inputs.append(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return inputs


def evaluate_single(path: Path, st_model=None) -> tuple[dict, object]:
    """Compute all metrics for one input file. Returns (results_dict, sentence_transformer_model)."""
    data = json.loads(path.read_text())

    summary = preprocess(data['summary'])
    pre = preprocess(data['pre_prompt_response_chatgpt'])
    post = preprocess(data['post_prompt_response_chatgpt'])

    s_tok = tokenize(summary)
    pre_tok = tokenize(pre)
    post_tok = tokenize(post)

    # ── Lexical ──
    rouge_pre = compute_rouge(summary, pre)
    rouge_post = compute_rouge(summary, post)

    j_pre = round(jaccard_similarity(s_tok, pre_tok), 4)
    j_post = round(jaccard_similarity(s_tok, post_tok), 4)

    oc_pre = round(overlap_coefficient(s_tok, pre_tok), 4)
    oc_post = round(overlap_coefficient(s_tok, post_tok), 4)

    tr_pre = round(token_recall(s_tok, pre_tok), 4)
    tr_post = round(token_recall(s_tok, post_tok), 4)

    pre_analysis = get_token_analysis(s_tok, pre_tok)
    post_analysis = get_token_analysis(s_tok, post_tok)
    newly_matched = sorted(set(post_analysis['matched']) - set(pre_analysis['matched']))
    newly_lost = sorted(set(pre_analysis['matched']) - set(post_analysis['matched']))

    # ── Semantic ──
    bs_pre = compute_bertscore(summary, pre)
    bs_post = compute_bertscore(summary, post)

    cs_pre, st_model = compute_cosine_similarity(summary, pre, st_model)
    cs_post, st_model = compute_cosine_similarity(summary, post, st_model)

    # ── Verdict ──
    lexical_up = rouge_post['rouge1']['recall'] > rouge_pre['rouge1']['recall']
    semantic_up = bs_post['f1'] > bs_pre['f1']

    if lexical_up and semantic_up:
        verdict = 'BOTH_IMPROVED'
    elif lexical_up:
        verdict = 'LEXICAL_IMPROVED_ONLY'
    elif semantic_up:
        verdict = 'SEMANTIC_IMPROVED_ONLY'
    else:
        verdict = 'NO_IMPROVEMENT'

    results = {
        'file': path.name,
        'prompt': data['prompt'],
        'url': data['url'],
        'token_counts': {
            'summary': len(s_tok),
            'pre_response': len(pre_tok),
            'post_response': len(post_tok),
        },
        'lexical_recall_rate': {
            'ROUGE-1': {'pre': rouge_pre['rouge1'], 'post': rouge_post['rouge1']},
            'ROUGE-2': {'pre': rouge_pre['rouge2'], 'post': rouge_post['rouge2']},
            'ROUGE-L': {'pre': rouge_pre['rougeL'], 'post': rouge_post['rougeL']},
            'jaccard_similarity': {'pre': j_pre, 'post': j_post},
            'overlap_coefficient': {'pre': oc_pre, 'post': oc_post},
            'token_recall': {'pre': tr_pre, 'post': tr_post},
            'token_analysis': {
                'pre_matched': pre_analysis['matched'],
                'pre_unmatched': pre_analysis['unmatched'],
                'post_matched': post_analysis['matched'],
                'post_unmatched': post_analysis['unmatched'],
                'newly_matched': newly_matched,
                'newly_lost': newly_lost,
            },
        },
        'semantic_recall_rate': {
            'bert_score': {'pre': bs_pre, 'post': bs_post},
            'cosine_similarity': {'pre': cs_pre, 'post': cs_post},
        },
        'verdict': verdict,
    }

    return results, st_model


LEXICAL_COLUMNS = [
    ('ROUGE-1 Recall',     'R1-Rec',  lambda r: (r['lexical_recall_rate']['ROUGE-1']['pre']['recall'],     r['lexical_recall_rate']['ROUGE-1']['post']['recall'])),
    ('ROUGE-2 Recall',     'R2-Rec',  lambda r: (r['lexical_recall_rate']['ROUGE-2']['pre']['recall'],     r['lexical_recall_rate']['ROUGE-2']['post']['recall'])),
    ('ROUGE-L Recall',     'RL-Rec',  lambda r: (r['lexical_recall_rate']['ROUGE-L']['pre']['recall'],     r['lexical_recall_rate']['ROUGE-L']['post']['recall'])),
    ('Jaccard Similarity', 'Jaccard', lambda r: (r['lexical_recall_rate']['jaccard_similarity']['pre'],     r['lexical_recall_rate']['jaccard_similarity']['post'])),
    ('Overlap Coefficient','Overlap', lambda r: (r['lexical_recall_rate']['overlap_coefficient']['pre'],    r['lexical_recall_rate']['overlap_coefficient']['post'])),
    ('Token Recall',       'TokRec',  lambda r: (r['lexical_recall_rate']['token_recall']['pre'],           r['lexical_recall_rate']['token_recall']['post'])),
]

SEMANTIC_COLUMNS = [
    ('BERTScore Recall',   'BS-Rec',  lambda r: (r['semantic_recall_rate']['bert_score']['pre']['recall'],  r['semantic_recall_rate']['bert_score']['post']['recall'])),
    ('BERTScore F1',       'BS-F1',   lambda r: (r['semantic_recall_rate']['bert_score']['pre']['f1'],      r['semantic_recall_rate']['bert_score']['post']['f1'])),
    ('Cosine Similarity',  'CosSim',  lambda r: (r['semantic_recall_rate']['cosine_similarity']['pre'],     r['semantic_recall_rate']['cosine_similarity']['post'])),
]

ALL_COLUMNS = LEXICAL_COLUMNS + SEMANTIC_COLUMNS


def extract_scores(result: dict, columns: list) -> dict:
    """Extract a flat {metric_name: {pre, post, delta}} dict from a result for given columns."""
    flat = {}
    for name, _short, extractor in columns:
        pre, post = extractor(result)
        flat[name] = {'pre': pre, 'post': post, 'delta': round(post - pre, 4)}
    return flat


def compute_averages(all_results: list[dict], columns: list) -> dict:
    """Compute mean scores across all evaluated files for given columns."""
    n = len(all_results)
    if n == 0:
        return {}

    all_flat = [extract_scores(r, columns) for r in all_results]
    averages = {}
    for name, _short, _ in columns:
        avg_pre = sum(f[name]['pre'] for f in all_flat) / n
        avg_post = sum(f[name]['post'] for f in all_flat) / n
        averages[name] = {
            'avg_pre': round(avg_pre, 4),
            'avg_post': round(avg_post, 4),
            'avg_delta': round(avg_post - avg_pre, 4),
        }
    return averages


def build_report(all_results: list[dict], columns: list, title: str,
                 timestamp: str, folder: Path) -> dict:
    """Build a report dict and print console output for a set of metric columns."""
    total = len(all_results)
    score_names = [name for name, _, _ in columns]
    short_names = [short for _, short, _ in columns]
    averages = compute_averages(all_results, columns)

    print(f"\n  {'=' * 100}")
    print(f"  {title}")
    print(f"  Executed: {timestamp} | Files: {total}")
    print(f"  {'=' * 100}")

    # Per-file detail
    for r in all_results:
        flat = extract_scores(r, columns)
        fname = Path(r['file']).stem
        print(f"\n  {fname}  |  {r['prompt']}")
        print(f"  {'Metric':<22} {'Pre':>8}  {'Post':>8}  {'Delta':>8}  {'Trend':>8}")
        print(f"  {'─' * 60}")
        for name in score_names:
            s = flat[name]
            print(fmt_row(name, s['pre'], s['post']))

    # Flat comparison — post-optimization values
    hdr = f"  {'File':<22}" + ''.join(f" {s:>8}" for s in short_names)
    sep = f"  {'─' * (22 + 9 * len(short_names))}"

    print(f"\n  {'─' * 100}")
    print(f"  POST-OPTIMIZATION VALUES")
    print(sep)
    print(hdr)
    print(sep)
    for r in all_results:
        flat = extract_scores(r, columns)
        fname = Path(r['file']).stem[:20]
        vals = ''.join(f" {flat[name]['post']:>8.4f}" for name in score_names)
        print(f"  {fname:<22}{vals}")

    # Delta table
    print(f"\n  DELTA (Post - Pre)")
    print(sep)
    print(hdr)
    print(sep)
    for r in all_results:
        flat = extract_scores(r, columns)
        fname = Path(r['file']).stem[:20]
        vals = ''.join(f" {flat[name]['delta']:>+8.4f}" for name in score_names)
        print(f"  {fname:<22}{vals}")
    print(sep)
    avg_vals = ''.join(f" {averages[name]['avg_delta']:>+8.4f}" for name in score_names)
    print(f"  {'AVERAGE':<22}{avg_vals}")
    print()

    # Build JSON report
    per_file_scores = []
    for r in all_results:
        flat = extract_scores(r, columns)
        per_file_scores.append({
            'file': r['file'],
            'prompt': r['prompt'],
            'url': r['url'],
            'scores': {name: flat[name] for name in score_names},
        })

    return {
        'execution_timestamp': timestamp,
        'folder': str(folder.resolve()),
        'total_files': total,
        'score_columns': score_names,
        'per_file_scores': per_file_scores,
        'averages': {name: averages[name] for name in score_names},
    }


def print_file_results(r: dict):
    """Print a compact per-file results block."""
    lex = r['lexical_recall_rate']
    sem = r['semantic_recall_rate']

    print(f"\n  Prompt: {r['prompt']}")
    print(f"  URL:    {r['url']}")
    tc = r['token_counts']
    print(f"  Tokens: summary={tc['summary']} | pre={tc['pre_response']} | post={tc['post_response']}")

    print(f"\n  {'Metric':<32} {'Pre-Opt':>8}  {'Post-Opt':>8}  {'Delta':>8}  {'Trend':>8}")
    print(f"  {'─' * 72}")

    for rkey in ['ROUGE-1', 'ROUGE-2', 'ROUGE-L']:
        print(fmt_row(f"{rkey} Recall", lex[rkey]['pre']['recall'], lex[rkey]['post']['recall']))

    print(fmt_row("Jaccard Similarity", lex['jaccard_similarity']['pre'], lex['jaccard_similarity']['post']))
    print(fmt_row("Overlap Coefficient", lex['overlap_coefficient']['pre'], lex['overlap_coefficient']['post']))
    print(fmt_row("Token Recall", lex['token_recall']['pre'], lex['token_recall']['post']))

    print(f"  {'─' * 72}")

    print(fmt_row("BERTScore Recall", sem['bert_score']['pre']['recall'], sem['bert_score']['post']['recall']))
    print(fmt_row("BERTScore F1", sem['bert_score']['pre']['f1'], sem['bert_score']['post']['f1']))
    print(fmt_row("Cosine Similarity", sem['cosine_similarity']['pre'], sem['cosine_similarity']['post']))

    ta = lex['token_analysis']
    if ta['newly_matched']:
        print(f"\n  \u2705 Newly matched: {ta['newly_matched']}")
    if ta['newly_lost']:
        print(f"  \u274c Lost: {ta['newly_lost']}")

    print(f"\n  Verdict: {r['verdict']}")


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    inputs = discover_inputs(folder)
    if not inputs:
        print(f"  No valid input JSON files found in {folder.resolve()}")
        print(f"  Each JSON must contain: {', '.join(sorted(REQUIRED_FIELDS))}")
        sys.exit(1)

    # ── Banner ──
    print(f"\n{'=' * 80}")
    print(f"  BATCH CONTENT RECALL EVALUATION")
    print(f"  Executed: {timestamp}")
    print(f"  Folder:   {folder.resolve()}")
    print(f"  Files:    {len(inputs)} input(s) discovered")
    print(f"{'=' * 80}")

    all_results = []
    st_model = None

    for i, path in enumerate(inputs, 1):
        print(f"\n{'━' * 80}")
        print(f"  [{i}/{len(inputs)}] {path.name}")
        print(f"{'━' * 80}")

        result, st_model = evaluate_single(path, st_model)
        all_results.append(result)
        print_file_results(result)

    # ── Save individual result files ──
    for r in all_results:
        result_path = folder / f"{Path(r['file']).stem}_results.json"
        with open(result_path, 'w') as f:
            json.dump(r, f, indent=2)

    total = len(all_results)

    # ── Report 1: Lexical Recall Rate ──
    lexical_report = build_report(
        all_results, LEXICAL_COLUMNS,
        "LEXICAL RECALL RATE REPORT (Exact Word / Phrase Overlap)",
        timestamp, folder,
    )
    # Add token analysis to lexical report
    for entry, r in zip(lexical_report['per_file_scores'], all_results):
        entry['token_analysis'] = r['lexical_recall_rate']['token_analysis']

    lex_path = folder / 'lexical_recall_report.json'
    with open(lex_path, 'w') as f:
        json.dump(lexical_report, f, indent=2)
    print(f"  Saved: {lex_path}")

    # ── Report 2: Semantic Recall Rate ──
    semantic_report = build_report(
        all_results, SEMANTIC_COLUMNS,
        "SEMANTIC RECALL RATE REPORT (Meaning-Level Overlap)",
        timestamp, folder,
    )

    sem_path = folder / 'semantic_recall_report.json'
    with open(sem_path, 'w') as f:
        json.dump(semantic_report, f, indent=2)
    print(f"  Saved: {sem_path}")

    # ── Combined verdict summary ──
    verdicts = [r['verdict'] for r in all_results]
    counts = {
        'both_improved': verdicts.count('BOTH_IMPROVED'),
        'lexical_improved_only': verdicts.count('LEXICAL_IMPROVED_ONLY'),
        'semantic_improved_only': verdicts.count('SEMANTIC_IMPROVED_ONLY'),
        'no_improvement': verdicts.count('NO_IMPROVEMENT'),
    }

    print(f"\n  {'=' * 80}")
    print(f"  OVERALL VERDICT")
    print(f"  {'=' * 80}")
    print(f"    \u2705 Both improved:          {counts['both_improved']}/{total}")
    print(f"    \u26a0\ufe0f  Lexical improved only:  {counts['lexical_improved_only']}/{total}")
    print(f"    \u26a0\ufe0f  Semantic improved only: {counts['semantic_improved_only']}/{total}")
    print(f"    \u274c No improvement:         {counts['no_improvement']}/{total}")

    # ── Combined evaluation_report.json with both ──
    combined = {
        'execution_timestamp': timestamp,
        'folder': str(folder.resolve()),
        'total_files': total,
        'verdict_distribution': counts,
        'lexical_recall_rate': lexical_report,
        'semantic_recall_rate': semantic_report,
        'per_file_full_results': all_results,
    }

    combined_path = folder / 'evaluation_report.json'
    with open(combined_path, 'w') as f:
        json.dump(combined, f, indent=2)

    print(f"\n  Reports generated:")
    print(f"    {lex_path.name:<35} Lexical methods only")
    print(f"    {sem_path.name:<35} Semantic methods only")
    print(f"    {combined_path.name:<35} Combined (both)")
    print(f"    + {total} individual result file(s)\n")


if __name__ == '__main__':
    main()
