#!/usr/bin/env python3
"""
Batch Summary Content Recall Evaluator
========================================
Discovers all input JSON files in a folder, computes ALL 18 metrics for each,
and prints a clean per-file scorecard with pre & post values.

Usage:
  python evaluate_all.py [folder_path]   # defaults to current directory
"""

import json
import sys
import io
from datetime import datetime
from pathlib import Path
from contextlib import redirect_stdout

import numpy as np
from evaluate import evaluate


def _json_default(obj):
    """Convert numpy types to native Python for JSON serialization."""
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f'Object of type {type(obj).__name__} is not JSON serializable')

REQUIRED_FIELDS = {'prompt', 'summary', 'pre_prompt_response_chatgpt', 'post_prompt_response_chatgpt'}
SKIP_SUFFIXES = ('_results.json', '_extended_results.json')
SKIP_NAMES = ('evaluation_report.json', 'lexical_recall_report.json',
              'semantic_recall_report.json', 'specialized_analysis_report.json')


def discover_inputs(folder: Path) -> list[Path]:
    candidates = sorted(folder.glob('*.json'))
    inputs = []
    for f in candidates:
        if f.name in SKIP_NAMES or any(f.name.endswith(s) for s in SKIP_SUFFIXES):
            continue
        try:
            data = json.loads(f.read_text(encoding='utf-8'))
            if REQUIRED_FIELDS.issubset(data.keys()):
                inputs.append(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
    return inputs


def evaluate_single(path: Path) -> dict:
    """Run all 18 metrics silently and return results."""
    f = io.StringIO()
    with redirect_stdout(f):
        results = evaluate(str(path))
    results['file'] = path.name
    return results


# ── Score extraction definitions ────────────────────────────────────────────

LEXICAL_METRICS = [
    ('ROUGE-1 Recall',      lambda r: (r['lexical_recall_rate']['ROUGE-1']['pre']['recall'],     r['lexical_recall_rate']['ROUGE-1']['post']['recall'])),
    ('ROUGE-2 Recall',      lambda r: (r['lexical_recall_rate']['ROUGE-2']['pre']['recall'],     r['lexical_recall_rate']['ROUGE-2']['post']['recall'])),
    ('ROUGE-L Recall',      lambda r: (r['lexical_recall_rate']['ROUGE-L']['pre']['recall'],     r['lexical_recall_rate']['ROUGE-L']['post']['recall'])),
    ('Jaccard Similarity',  lambda r: (r['lexical_recall_rate']['jaccard_similarity']['pre'],     r['lexical_recall_rate']['jaccard_similarity']['post'])),
    ('Overlap Coefficient', lambda r: (r['lexical_recall_rate']['overlap_coefficient']['pre'],    r['lexical_recall_rate']['overlap_coefficient']['post'])),
    ('Token Recall',        lambda r: (r['lexical_recall_rate']['token_recall']['pre'],           r['lexical_recall_rate']['token_recall']['post'])),
]

ADVANCED_LEXICAL_METRICS = [
    ('METEOR',              lambda r: (r['advanced_lexical_metrics']['meteor']['pre'],                r['advanced_lexical_metrics']['meteor']['post'])),
    ('Entity Recall',       lambda r: (r['advanced_lexical_metrics']['named_entity_overlap']['pre']['entity_recall'], r['advanced_lexical_metrics']['named_entity_overlap']['post']['entity_recall'])),
    ('3-gram Recall',       lambda r: (r['advanced_lexical_metrics']['ngram_coverage']['pre']['3gram_recall'], r['advanced_lexical_metrics']['ngram_coverage']['post']['3gram_recall'])),
    ('4-gram Recall',       lambda r: (r['advanced_lexical_metrics']['ngram_coverage']['pre']['4gram_recall'], r['advanced_lexical_metrics']['ngram_coverage']['post']['4gram_recall'])),
]

SEMANTIC_METRICS = [
    ('BERTScore Recall',    lambda r: (r['semantic_recall_rate']['bert_score']['pre']['recall'],  r['semantic_recall_rate']['bert_score']['post']['recall'])),
    ('BERTScore F1',        lambda r: (r['semantic_recall_rate']['bert_score']['pre']['f1'],      r['semantic_recall_rate']['bert_score']['post']['f1'])),
    ('Cosine (Average)',    lambda r: (r['semantic_recall_rate']['multiple_embeddings']['pre'].get('average', 0), r['semantic_recall_rate']['multiple_embeddings']['post'].get('average', 0))),
    ('Cross-Encoder',       lambda r: (r['semantic_recall_rate']['cross_encoder']['pre'],         r['semantic_recall_rate']['cross_encoder']['post'])),
]

SPECIALIZED_METRICS = [
    ('Position-Weighted',   lambda r: (r['specialized_analysis']['position_weighted']['pre']['position_weighted_recall'], r['specialized_analysis']['position_weighted']['post']['position_weighted_recall'])),
    ('Keyword Recall',      lambda r: (r['specialized_analysis']['keyword_recall']['pre']['keyword_recall'], r['specialized_analysis']['keyword_recall']['post']['keyword_recall'])),
    ('Faithfulness',        lambda r: (r['specialized_analysis']['faithfulness']['pre']['faithfulness_score'], r['specialized_analysis']['faithfulness']['post']['faithfulness_score'])),
]

METRIC_GROUPS = [
    ('LEXICAL (Exact Word Overlap)',            LEXICAL_METRICS),
    ('ADVANCED LEXICAL (Synonym & Entity Aware)', ADVANCED_LEXICAL_METRICS),
    ('SEMANTIC (Meaning Overlap)',              SEMANTIC_METRICS),
    ('SPECIALIZED ANALYSIS',                    SPECIALIZED_METRICS),
]

ALL_METRICS = LEXICAL_METRICS + ADVANCED_LEXICAL_METRICS + SEMANTIC_METRICS + SPECIALIZED_METRICS


def extract_flat(result: dict) -> dict:
    flat = {}
    for name, extractor in ALL_METRICS:
        try:
            pre, post = extractor(result)
            flat[name] = {
                'pre': round(pre * 100, 2),
                'post': round(post * 100, 2),
                'deviation': round((post - pre) * 100, 2),
            }
        except (KeyError, TypeError):
            flat[name] = {'pre': 0.0, 'post': 0.0, 'deviation': 0.0}
    return flat


def save_json(path: Path, data: dict):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=_json_default)


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    inputs = discover_inputs(folder)
    if not inputs:
        print(f"  No valid input JSON files found in {folder.resolve()}")
        print(f"  Each JSON must contain: {', '.join(sorted(REQUIRED_FIELDS))}")
        sys.exit(1)

    print(f"\n{'=' * 52}")
    print(f"  CONTENT RECALL EVALUATION ({len(ALL_METRICS)} Metrics)")
    print(f"  Executed: {timestamp}")
    print(f"  Files:    {len(inputs)} input(s)")
    print(f"{'=' * 52}")

    # ── Evaluate all files silently ──
    all_results = []
    for i, path in enumerate(inputs, 1):
        print(f"  [{i}/{len(inputs)}] Evaluating {path.name}...")
        result = evaluate_single(path)
        all_results.append(result)

    # ── Print one consolidated table (metrics in rows, files as columns) ──
    all_score_names = [name for name, _ in ALL_METRICS]
    n = len(all_results)
    file_stems = [Path(r['file']).stem for r in all_results]

    col_w = 10
    total_w = 30 + (3 * col_w + 3) * n
    print(f"\n{'=' * total_w}")

    header = f"  {'Metric':<28}"
    for stem in file_stems:
        header += f" {stem + ' Pre':>{col_w}} {stem + ' Post':>{col_w}} {stem + ' Dev':>{col_w}}"
    print(header)
    print(f"  {'─' * (total_w - 2)}")

    def fmt_pct(val):
        return f"{val * 100:.2f}%"

    for group_name, metrics in METRIC_GROUPS:
        print(f"  {group_name}")
        for name, extractor in metrics:
            row = f"    {name:<26}"
            for r in all_results:
                try:
                    pre, post = extractor(r)
                except (KeyError, TypeError):
                    pre, post = 0.0, 0.0
                dev = post - pre
                sign = '+' if dev >= 0 else ''
                row += f" {fmt_pct(pre):>{col_w}} {fmt_pct(post):>{col_w}} {sign + fmt_pct(dev):>{col_w}}"
            print(row)

    print(f"  {'─' * (total_w - 2)}")
    print()

    # ── Build single consolidated report ──
    per_file_scores = []
    for r in all_results:
        flat = extract_flat(r)
        per_file_scores.append({
            'file': r['file'],
            'prompt': r['prompt'],
            'url': r['url'],
            'scores': {name: flat[name] for name in all_score_names},
        })

    averages = {}
    for name in all_score_names:
        vals_pre = [extract_flat(r).get(name, {}).get('pre', 0) for r in all_results]
        vals_post = [extract_flat(r).get(name, {}).get('post', 0) for r in all_results]
        avg_pre = sum(vals_pre) / n
        avg_post = sum(vals_post) / n
        averages[name] = {
            'avg_pre': round(avg_pre, 2),
            'avg_post': round(avg_post, 2),
            'avg_deviation': round(avg_post - avg_pre, 2),
        }

    report = {
        'execution_timestamp': timestamp,
        'folder': str(folder.resolve()),
        'total_files': n,
        'total_metrics': len(ALL_METRICS),
        'score_columns': all_score_names,
        'per_file_scores': per_file_scores,
        'averages': averages,
    }

    save_json(folder / 'evaluation_report.json', report)
    print(f"  Report saved: evaluation_report.json\n")


if __name__ == '__main__':
    main()
