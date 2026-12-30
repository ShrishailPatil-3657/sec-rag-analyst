"""HyDE retrieval experiment on a question split, inside the known filing (pypdf 1,000 / 200 chunks, top 5).

usage: uv run python scripts/hyde_eval.py dev|held_out
1) Writes N_PASSAGES hypothetical passages per question with the local model and caches them in
   data/processed/hyde/passages-<split>.jsonl (rerunning skips questions already cached).
2) Scores the paper's setup (8 passages + the question, declared in advance as the main config) and cheaper
   variants from the same cache, against the dense baseline run, with a paired sign test.
The main config's per-question rows are saved to data/processed/runs/hyde-<split>.jsonl.
"""

import json
import sys
from math import comb
from pathlib import Path

from sec_rag_analyst.hyde import MAX_TOKENS, N_PASSAGES, PROMPT, TEMPERATURE, hyde_ranking, hyde_vector, write_passages
from sec_rag_analyst.metrics import gold_pages, retrieval_scores, summarize
from sec_rag_analyst.retrieval import load_index

TOP_K = 5
BASELINES = {  # the dense baseline run for each split
    "dev": "sweep-1000-200-dev.jsonl",
    "held_out": "20261124-224241-held_out.jsonl",
}
if len(sys.argv) < 2 or sys.argv[1] not in BASELINES:
    sys.exit(__doc__)
split_name = sys.argv[1]

split = json.loads(Path("data/eval/split.json").read_text())[split_name]
rows = Path("data/financebench/data/financebench_open_source.jsonl").read_text().splitlines()
questions = {q["financebench_id"]: q for q in map(json.loads, rows)}

# 1) passages, cached
cache_path = Path(f"data/processed/hyde/passages-{split_name}.jsonl")
cache_path.parent.mkdir(parents=True, exist_ok=True)
cache = {}
if cache_path.exists():
    cache = {r["id"]: r["passages"] for r in map(json.loads, cache_path.read_text().splitlines())}
with cache_path.open("a") as f:
    for n, qid in enumerate(split, start=1):
        if qid in cache:
            continue
        cache[qid] = write_passages(questions[qid]["question"])
        f.write(json.dumps({"id": qid, "passages": cache[qid]}) + "\n")
        f.flush()
        print(f"[{n}/{len(split)}] {qid} passages written", flush=True)


# 2) scoring
def sign_test(a: int, b: int) -> float:
    """Two-sided exact sign test on the questions where two runs disagree (a gained, b lost)."""
    if a + b == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b))


baseline_rows = Path("data/processed/runs", BASELINES[split_name]).read_text().splitlines()
baseline = {r["id"]: r["scores"]["hit_any"] for r in map(json.loads, baseline_rows) if "id" in r}
variants = {  # name: (number of passages used, include the question)
    "HyDE, 8 passages + question (paper, main)": (8, True),
    "HyDE, 8 passages only": (8, False),
    "HyDE, 4 passages + question": (4, True),
    "HyDE, 1 passage + question": (1, True),
    "HyDE, 1 passage only": (1, False),
}
indexes = {}
main_rows = []
for name, (n_used, with_question) in variants.items():
    scores = []
    for qid in split:
        q = questions[qid]
        if q["doc_name"] not in indexes:
            indexes[q["doc_name"]] = load_index(q["doc_name"])
        chunks, vectors = indexes[q["doc_name"]]
        order = hyde_ranking(hyde_vector(q["question"], cache[qid][:n_used], with_question), vectors)[:TOP_K]
        hits = [chunks[i] for i in order]
        s = retrieval_scores(gold_pages(q), [c["page_index"] for c in hits], k=TOP_K)
        scores.append((qid, s))
        if n_used == 8 and with_question:
            main_rows.append({"id": qid, "pages": [c["page_index"] for c in hits], "scores": s})
    gained = sum(s["hit_any"] and not baseline[i] for i, s in scores)
    lost = sum(baseline[i] and not s["hit_any"] for i, s in scores)
    t = summarize([s for _, s in scores])
    print(
        f"{name:42s} hit={t['hit_rate']:.2f} full_recall={t['full_recall']:.2f} mrr={t['mrr']:.2f}  "
        f"vs dense: gained {gained}, lost {lost}, p={sign_test(gained, lost):.3f}"
    )

config = {
    "run_id": f"hyde-{split_name}",
    "split": split_name,
    "top_k": TOP_K,
    "retriever": "hyde",
    "hyde": {
        "passages": N_PASSAGES,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "with_question": True,
        "prompt": PROMPT,
    },
}
out = Path(f"data/processed/runs/hyde-{split_name}.jsonl")
out.write_text("\n".join(json.dumps(r) for r in [config, *main_rows]) + "\n")
print(f"saved {out}")
