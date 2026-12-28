"""Is a retrieval difference bigger than chance? Paired comparison of saved dev runs, no models needed.

usage: uv run python scripts/significance.py
For each pair of runs (same 100 dev questions): hit rates, questions gained and lost, a two-sided exact sign test
on the questions where the runs disagree (p), and a bootstrap 95% interval for the hit-rate difference.
"""

import json
import random
from math import comb
from pathlib import Path

R = Path("data/processed/runs")


def load(name):
    hits = {}
    for line in (R / name).read_text().splitlines():
        row = json.loads(line)
        if "id" in row and "scores" in row:
            hits[row["id"]] = row["scores"]["hit_any"]
    return hits


def sign_test(a, b):  # two-sided exact binomial on discordant pairs
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    p = sum(comb(n, i) for i in range(k + 1)) / 2**n * 2
    return min(1.0, p)


def boot(base, new, ids, n=10000, seed=0):
    rnd = random.Random(seed)
    diffs = []
    for _ in range(n):
        s = [rnd.choice(ids) for _ in ids]
        diffs.append(sum(new[i] - base[i] for i in s) / len(s))
    diffs.sort()
    return diffs[int(0.025 * n)], diffs[int(0.975 * n)]


pairs = [
    (
        "Dense baseline (pypdf, 1000/200)",
        "sweep-1000-200-dev.jsonl",
        [
            ("BM25", "20261125-152025-dev-bm25.jsonl"),
            ("Hybrid RRF 1:1", "20261125-152027-dev-hybrid.jsonl"),
            ("Rerank dense top30", "20261127-182952-dev-rerank30.jsonl"),
            ("Rerank hybrid 3:1 top30", "20261127-183140-dev-hybrid-w3-1-rerank30.jsonl"),
            ("Rerank merged with dense", "20261127-184446-dev-rerank30-merge.jsonl"),
            ("Chunks 500/100", "sweep-500-100-dev.jsonl"),
            ("Chunks 1500/300", "sweep-1500-300-dev.jsonl"),
            ("Chunks 2000/400", "sweep-2000-400-dev.jsonl"),
            ("PyMuPDF layout text", "extract-layout-dev.jsonl"),
        ],
    ),
    (
        "Layout text, fixed chunks",
        "extract-layout-dev.jsonl",
        [
            ("Table-aware v1", "table-chunks-dev.jsonl"),
            ("Table-aware v2", "table-chunks-v2-dev.jsonl"),
        ],
    ),
    (
        "Corpus-wide, company+year",
        "corpus-company_year-dev.jsonl",
        [
            ("Corpus-wide, no filter", "corpus-corpus-dev.jsonl"),
            ("Corpus-wide, latest default", "corpus-latest_default-dev.jsonl"),
            ("Cues, 10-K default, hard", "corpus-cues_10k_hard-dev.jsonl"),
        ],
    ),
]
print(f"{'comparison':32s} {'base':>5s} {'new':>5s} {'diff':>6s} {'gain':>4s} {'lose':>4s} {'p':>7s}   95% CI of diff")
for base_name, base_file, others in pairs:
    base = load(base_file)
    print(f"--- vs {base_name} ({base_file})")
    for name, f in others:
        new = load(f)
        ids = sorted(set(base) & set(new))
        assert len(ids) == 100, (f, len(ids))
        g = sum(new[i] and not base[i] for i in ids)
        l = sum(base[i] and not new[i] for i in ids)
        hb = sum(base[i] for i in ids) / 100
        hn = sum(new[i] for i in ids) / 100
        lo, hi = boot(base, new, ids)
        print(
            f"{name:32s} {hb:5.2f} {hn:5.2f} {hn - hb:+6.2f} {g:4d} {l:4d} {sign_test(g, l):7.3f}   [{lo:+.2f}, {hi:+.2f}]"
        )
# uncertainty of the baseline itself
b = load("sweep-1000-200-dev.jsonl")
ids = sorted(b)
rnd = random.Random(1)
v = sorted(sum(b[rnd.choice(ids)] for _ in ids) / 100 for _ in range(10000))
print(f"\nBaseline hit rate {sum(b.values()) / 100:.2f}, bootstrap 95% CI [{v[250]:.2f}, {v[9750]:.2f}]")
