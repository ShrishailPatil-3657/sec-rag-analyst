"""Was BM25 weak because of our tokenizer? Diagnostics only: no pipeline uses these variants.

usage: uv run --with nltk python scripts/bm25_check.py   (nltk is not a project dependency)
Dev split, inside the known filing, pypdf 1,000 / 200 chunks, top 5.
1) BM25 with our tokenizer, + Porter stemming, + numbers kept whole ("1,577" one token).
2) Vocabulary gap: share of a question's content words (stemmed, company name and digits removed) found on its
   gold page(s).
3) Hybrid RRF (1:1 and 3:1) with the stemmed, numbers-whole BM25, against the dense baseline run.
"""

import json
import re
from pathlib import Path

import numpy as np
from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi

from sec_rag_analyst.hybrid import STOPWORDS, dense_ranking, rrf, tokenize
from sec_rag_analyst.metrics import gold_pages, retrieval_scores, summarize
from sec_rag_analyst.retrieval import load_index

stem = PorterStemmer().stem


def tok_stem(t):
    return [stem(w) for w in tokenize(t)]


def tok_stem_num(t):
    words = re.findall(r"\d[\d,.]*\d|[a-z0-9]+", t.lower())
    return [stem(w.replace(",", "")) for w in words if w not in STOPWORDS]


split = json.loads(Path("data/eval/split.json").read_text())["dev"]
qs = {
    q["financebench_id"]: q
    for q in map(json.loads, Path("data/financebench/data/financebench_open_source.jsonl").read_text().splitlines())
}
P = Path("data/processed")
variants = {
    "ours (lowercase, stopwords)": tokenize,
    "+ Porter stemming": tok_stem,
    "+ stemming, numbers whole": tok_stem_num,
}
indexes, cover = {}, []
scores = {v: [] for v in variants}
for qid in split:
    q = qs[qid]
    doc = q["doc_name"]
    if doc not in indexes:
        chunks = json.loads((P / f"{doc}.chunks.json").read_text())
        indexes[doc] = (chunks, {v: BM25Okapi([f(c["text"]) for c in chunks]) for v, f in variants.items()})
    chunks, bms = indexes[doc]
    gold = gold_pages(q)
    for v, f in variants.items():
        order = np.argsort(bms[v].get_scores(f(q["question"])))[::-1][:5]
        scores[v].append(retrieval_scores(gold, [chunks[i]["page_index"] for i in order], k=5))
    # vocabulary gap, stemmed, on the gold pages' text
    gold_text = " ".join(c["text"] for c in chunks if c["page_index"] in gold)
    page_words = set(tok_stem(gold_text))
    q_words = set(tok_stem(q["question"])) - set(tok_stem(q["company"] + " " + doc.replace("_", " ")))
    q_words = {w for w in q_words if not w.isdigit()}
    if q_words:
        cover.append(len(q_words & page_words) / len(q_words))
for v in variants:
    s = summarize(scores[v])
    print(f"BM25 {v:30s} hit={s['hit_rate']:.2f} full_recall={s['full_recall']:.2f} mrr={s['mrr']:.2f}")
cover = np.array(cover)
print("\nquestion content words (stemmed, company name and digits removed) found on the gold page(s):")
print(
    f"  median {np.median(cover):.0%}, mean {cover.mean():.0%}; questions with under half found: {(cover < 0.5).mean():.0%}"
)

# 3) hybrid with the improved BM25
baseline = {
    r["id"]: r["scores"]["hit_any"]
    for r in map(json.loads, (P / "runs" / "sweep-1000-200-dev.jsonl").read_text().splitlines())
}
best = variants["+ stemming, numbers whole"]
print()
for name, weights in (("dense", None), ("hybrid 1:1", [1, 1]), ("hybrid 3:1", [3, 1])):
    out = []
    for qid in split:
        q = qs[qid]
        chunks, bms = indexes[q["doc_name"]]
        _, vectors = load_index(q["doc_name"])
        dense = dense_ranking(q["question"], vectors)
        if weights is None:
            order = dense
        else:
            bm25 = list(np.argsort(bms["+ stemming, numbers whole"].get_scores(best(q["question"])))[::-1][:50])
            order = rrf([dense, bm25], weights=weights)
        out.append((qid, retrieval_scores(gold_pages(q), [chunks[i]["page_index"] for i in order[:5]], k=5)))
    gained = sum(s["hit_any"] and not baseline[i] for i, s in out)
    lost = sum(baseline[i] and not s["hit_any"] for i, s in out)
    s = summarize([s for _, s in out])
    print(
        f"{name:12s} hit={s['hit_rate']:.2f} full_recall={s['full_recall']:.2f} mrr={s['mrr']:.2f}  vs dense baseline run: gained {gained}, lost {lost}"
    )
