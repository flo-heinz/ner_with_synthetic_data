#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compare sentence lengths, entity lengths and annotation densities.

Usage: python analyze_data_statistics.py --silver data.json --synthetic synthesized_data.json
"""
import argparse
import json
from pathlib import Path
from collections import Counter


def analyze(path):
    full, positive = Counter(), Counter()
    with path.open(encoding='utf-8') as f:
        records = json.load(f)
    for record in records:
        if 'tokenized_text' in record:
            tokens = record['tokenized_text']
            spans = [(s, e + 1) for s, e, _ in record['ner']]
        else:
            tokens = record['tokens']
            spans = [(e['start_token'], e['end_token'])
                     for e in record['entities']]
        covered = set()
        for start, end in spans:
            if not 0 <= start < end <= len(tokens):
                raise ValueError(f'Invalid span in {path}: {start}, {end}')
            covered.update(range(start, end))
        stats = Counter(sentences=1, tokens=len(tokens),
                        positive_sentences=int(bool(spans)),
                        negative_sentences=int(not spans),
                        annotations=len(spans),
                        entity_token_occurrences=sum(e-s for s,e in spans),
                        covered_tokens=len(covered))
        full.update(stats)
        if spans:
            positive.update(stats)
    return full, positive


def ratio(a, b):
    return a / b if b else float('nan')


def report(name, s):
    print(f'\n{name}')
    print('-' * len(name))
    for key in ('sentences', 'tokens', 'annotations',
                'entity_token_occurrences', 'covered_tokens'):
        print(f'{key}: {s[key]:,}')
    for key in ('positive_sentences', 'negative_sentences'):
        print(f'{key}: {s[key]:,} ({100*ratio(s[key], s["sentences"]):.2f}%)')
    print(f'Mean sentence length: {ratio(s["tokens"], s["sentences"]):.2f}')
    print(f'Mean entities per sentence: {ratio(s["annotations"], s["sentences"]):.2f}')
    print(f'Mean entity length: {ratio(s["entity_token_occurrences"], s["annotations"]):.2f}')
    print(f'Annotations per 100 tokens: {100*ratio(s["annotations"], s["tokens"]):.2f}')
    print(f'Annotated token coverage: {100*ratio(s["covered_tokens"], s["tokens"]):.2f}%')
    print(f'Uncovered token percentage: {100*ratio(s["tokens"]-s["covered_tokens"], s["tokens"]):.2f}%')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--silver', type=Path, required=True)
    parser.add_argument('--synthetic', type=Path, required=True)
    args = parser.parse_args()
    full, positive = analyze(args.silver)
    synthetic, synthetic_positive = analyze(args.synthetic)
    report('Full silver-annotated subset', full)
    report('Positive-only silver-annotated subset', positive)
    report('Synthetic data', synthetic)
    if synthetic['negative_sentences']:
        report('Positive-only synthetic data', synthetic_positive)


if __name__ == '__main__':
    main()
