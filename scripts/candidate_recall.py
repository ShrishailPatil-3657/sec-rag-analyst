"""How deep in each retriever's ranking is the gold page? Retrieval only, no LLM.

usage: uv run python scripts/candidate_recall.py [dev|held_out|quick]
For each retriever and each depth N, prints the share of questions where at least one gold page is among the top N
chunks. A reranker works on a wider list than the final top 5, so the numbers at 20 to 50 matter as much as at 5.
Depth counts chunks, not distinct pages (two chunks of one page count as two).
"""

import json
import sys
from pathlib import Path

from sec_rag_analyst.hybrid import CANDIDATES, bm25_ranking, build_bm25, dense_ranking, rrf
from sec_rag_analyst.metrics import gold_pages, retrieval_scores
from sec_rag_analyst.retrieval import load_index

split_name = sys.argv[1] if len(sys.argv) > 1 else "dev"
DEPTHS = [5, 10, 20, 30, 50]
# name -> function(question, vectors, bm25) giving a ranking (chunk positions, best first)
RETRIEVERS = {
    "dense": lambda q, v, b: dense_ranking(q, v),
    "bm25": lambda q, v, b: bm25_ranking(q, b),
    "hybrid 1:1": lambda q, v, b: rrf([dense_ranking(q, v), bm25_ranking(q, b)]),
}

split = json.loads(Path("data/eval/split.json").read_text())
questions = {
    q["financebench_id"]: q
    for q in map(json.loads, Path("data/financebench/data/financebench_open_source.jsonl").read_text().splitlines())
}
for w in (2, 3):  # dense counts w times as much as bm25
    RETRIEVERS[f"hybrid {w}:1"] = lambda q, v, b, w=w: rrf([dense_ranking(q, v), bm25_ranking(q, b)], weights=[w, 1])

hits = {name: {d: 0 for d in DEPTHS} for name in RETRIEVERS}
cache = {}
ids = split[split_name]
for qid in ids:
    q = questions[qid]
    doc = q["doc_name"]
    if doc not in cache:
        chunks, vectors = load_index(doc)
        cache[doc] = (chunks, vectors, build_bm25(chunks))
    chunks, vectors, bm25 = cache[doc]
    gold = gold_pages(q)
    for name, ranker in RETRIEVERS.items():
        order = ranker(q["question"], vectors, bm25)
        pages = [chunks[i]["page_index"] for i in order]
        for d in DEPTHS:
            hits[name][d] += retrieval_scores(gold, pages, k=d)["hit_any"]

print(
    f"gold page in the top N chunks, {split_name} ({len(ids)} questions); each list looks {CANDIDATES} deep before fusing\n"
)
print(f"{'retriever':14s}" + "".join(f"{'top ' + str(d):>8s}" for d in DEPTHS))
for name in RETRIEVERS:
    print(f"{name:14s}" + "".join(f"{hits[name][d] / len(ids):8.2f}" for d in DEPTHS))
