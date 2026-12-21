#!/usr/bin/env python3
"""Read-only replay of independent pre-compaction snapshots. No provider calls.

Run with a sessions directory and optionally --csv PATH for per-snapshot data.
Token estimates follow src/history.rs. Each proposed replacement costs 200
tokens for metadata and excerpts. Savings assume durable archival on demand.
"""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median


def tokens(value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return (len(value.encode()) + 3) // 4


def measure(block):
    kind, value = next(iter(block.items()))
    if kind == 'ToolResult':
        return tokens(value['content']) + 10
    if kind == 'ToolUse':
        return tokens(value['input']) + 10
    if kind == 'Image':
        return 1000
    if kind not in ('Text', 'Thinking'):
        raise ValueError(kind)
    return tokens(value)


def inspect(path):
    size = 0
    candidates = []
    for msg in reversed(json.loads(path.read_bytes())['items']):
        for block in msg['blocks']:
            result = block.get('ToolResult')
            if not result or result['is_error']:
                continue
            if not re.search(r'\[exit 0, [^\]\n]+\]\s*$', result['content']):
                continue
            output = path.parent / 'output' / f"{result['n']:03}.txt"
            candidates.append((size, tokens(result['content']), output.is_file()))
        # Protect the entire message crossing the tail boundary.
        size += sum(map(measure, msg['blocks']))
    return path, size, candidates


def simulate(sample, tail, minimum):
    path, before, candidates = sample
    eligible = [(n - 200, exists) for age, n, exists in candidates
                if age >= tail and n >= minimum]
    saved = sum(n for n, _ in eligible)
    return dict(session=path.parent.name, snapshot=path.name, tail=tail,
                minimum=minimum, before=before, after=before-saved,
                saved=saved, fraction=saved/max(before, 1), results=len(eligible),
                missing=sum(not exists for _, exists in eligible))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    samples = [inspect(p) for p in sorted(args.sessions.glob('*/compaction-*.json'))]
    if not samples:
        parser.error('no compaction snapshots')
    print(len(samples), 'snapshots in', len({p.parent for p, _, _ in samples}),
          'sessions. Median before:', median(s for _, s, _ in samples))
    print('tail minimum median_saved median_after median_pct >=30% >=50% results missing')
    rows = []
    for tail in (20000, 40000, 60000):
        for minimum in (500, 1000, 2000, 4000, 8000):
            batch = [simulate(s, tail, minimum) for s in samples]
            rows.extend(batch)
            print(tail, minimum, median(r['saved'] for r in batch),
                  median(r['after'] for r in batch),
                  round(100 * median(r['fraction'] for r in batch), 1),
                  *(sum(r['fraction'] >= f for r in batch) for f in (.3, .5)),
                  *(sum(r[k] for r in batch) for k in ('results', 'missing')))
    if args.csv:
        with args.csv.open('x', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
