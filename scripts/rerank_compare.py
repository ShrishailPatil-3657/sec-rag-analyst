"""Old vs new cross-encoder reranker, on plain dense candidates and on HyDE candidates.

usage: uv run python scripts/rerank_compare.py dev
Inside the known filing, pypdf 1,000 / 200 chunks, the top 30 candidates reranked, top 5 kept.
Candidates: dense (the baseline search) or HyDE (8 cached passages + question; run scripts/hyde_eval.py first,
so no LLM is needed here). Rerankers: bge-reranker-base (2023, the one tried in November) and
bge-reranker-v2-m3 (2024). Each cell is compared with its own first-stage search (paired sign test).
"""

import json
import sys
from functools import partial
from math import comb
from pathlib import Path

from sec_rag_analyst.hybrid import dense_ranking
from sec_rag_analyst.hyde import hyde_ranking, hyde_vector
from sec_rag_analyst.metrics import gold_pages, retrieval_scores, summarize
from sec_rag_analyst.rerank import DEPTH, NEW_RERANKER_NAME, RERANKER_NAME, cross_encoder_scores, rerank
from sec_rag_analyst.retrieval import load_index

TOP_K = 5
if len(sys.argv) < 2 or sys.argv[1] not in ("dev", "held_out"):
    sys.exit(__doc__)
split_name = sys.argv[1]
split = json.loads(Path("data/eval/split.json").read_text())[split_name]
rows = Path("data/financebench/data/financebench_open_source.jsonl").read_text().splitlines()
questions = {q["financebench_id"]: q for q in map(json.loads, rows)}
passage_rows = Path(f"data/processed/hyde/passages-{split_name}.jsonl").read_text().splitlines()
passages = {r["id"]: r["passages"] for r in map(json.loads, passage_rows)}


def sign_test(a: int, b: int) -> float:
    if a + b == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b))


# first-stage candidates for every question
candidates = {"dense": {}, "HyDE": {}}
indexes = {}
for qid in split:
    q = questions[qid]
    if q["doc_name"] not in indexes:
        indexes[q["doc_name"]] = load_index(q["doc_name"])
    _, vectors = indexes[q["doc_name"]]
    candidates["dense"][qid] = dense_ranking(q["question"], vectors, n=DEPTH)
    candidates["HyDE"][qid] = hyde_ranking(hyde_vector(q["question"], passages[qid]), vectors, n=DEPTH)


def score_run(orders: dict[str, list[int]]) -> dict[str, dict]:
    out = {}
    for qid in split:
        chunks, _ = indexes[questions[qid]["doc_name"]]
        out[qid] = retrieval_scores(gold_pages(questions[qid]), [chunks[i]["page_index"] for i in orders[qid]], k=TOP_K)
    return out


results = []
for source, cands in candidates.items():
    first = score_run({qid: c[:TOP_K] for qid, c in cands.items()})
    s = summarize(list(first.values()))
    pool = summarize(
        [
            retrieval_scores(
                gold_pages(questions[q]),
                [indexes[questions[q]["doc_name"]][0][i]["page_index"] for i in cands[q]],
                k=DEPTH,
            )
            for q in split
        ]
    )
    print(
        f"{source:5s} top 5, no rerank: hit={s['hit_rate']:.2f} mrr={s['mrr']:.2f}   (gold page in the top 30: {pool['hit_rate']:.2f})"
    )
    for name in (RERANKER_NAME, NEW_RERANKER_NAME):
        score_fn = partial(cross_encoder_scores, name=name)
        orders = {}
        for qid in split:
            chunks, _ = indexes[questions[qid]["doc_name"]]
            orders[qid] = rerank(questions[qid]["question"], cands[qid], chunks, score_fn=score_fn, top_k=TOP_K)
        reranked = score_run(orders)
        gained = sum(reranked[q]["hit_any"] and not first[q]["hit_any"] for q in split)
        lost = sum(first[q]["hit_any"] and not reranked[q]["hit_any"] for q in split)
        t = summarize(list(reranked.values()))
        print(
            f"      + {name:24s} hit={t['hit_rate']:.2f} full_recall={t['full_recall']:.2f} mrr={t['mrr']:.2f}  "
            f"vs {source} alone: gained {gained}, lost {lost}, p={sign_test(gained, lost):.3f}",
            flush=True,
        )
        results.append({"candidates": source, "reranker": name, "summary": t, "gained": gained, "lost": lost})

out = Path(f"data/processed/runs/rerank-compare-{split_name}.json")
out.write_text(json.dumps(results, indent=1))
print(f"saved {out}")
