"""Compare chunk sizes on retrieval only (dense search inside the known filing, top 5, no LLM).

usage: uv run python scripts/chunk_sweep.py SIZE,OVERLAP [SIZE,OVERLAP ...]
1000,200 is the baseline and reuses data/processed/. Other settings write chunks and embeddings to
data/processed/chunks_SIZE_OVERLAP/ (reused if already there). Also reports how many chunks are longer than the
embedding model's 512-token limit, because the model silently ignores the rest.
Results per question go to data/processed/runs/sweep-SIZE-OVERLAP-dev.jsonl.
"""

import json
import sys
from pathlib import Path

from sec_rag_analyst.metrics import gold_pages, retrieval_scores, summarize
from sec_rag_analyst.prep import CHUNK_SIZE, OVERLAP, make_chunks
from sec_rag_analyst.retrieval import PROCESSED_DIR, get_model, load_index, search

split = json.loads(Path("data/eval/split.json").read_text())["dev"]
rows = Path("data/financebench/data/financebench_open_source.jsonl").read_text().splitlines()
questions = {q["financebench_id"]: q for q in map(json.loads, rows)}
docs = sorted({questions[i]["doc_name"] for i in split})
summary = []

for setting in sys.argv[1:]:
    size, overlap = (int(x) for x in setting.split(","))
    baseline = (size, overlap) == (CHUNK_SIZE, OVERLAP)
    directory = PROCESSED_DIR if baseline else PROCESSED_DIR / f"chunks_{size}_{overlap}"
    directory.mkdir(parents=True, exist_ok=True)

    index = {}
    total = too_long = 0
    for n, doc in enumerate(docs, start=1):
        path = directory / f"{doc}.chunks.json"
        if not path.exists():  # same page text as the baseline, only the cutting differs
            pages = json.loads((PROCESSED_DIR / f"{doc}.pages.json").read_text(encoding="utf-8"))
            path.write_text(json.dumps(make_chunks(doc, pages, size, overlap)), encoding="utf-8")
        index[doc] = load_index(doc, directory)
        tokenizer = get_model().tokenizer
        lengths = [len(ids) for ids in tokenizer([c["text"] for c in index[doc][0]], verbose=False)["input_ids"]]
        total += len(lengths)
        too_long += sum(x > 512 for x in lengths)
        print(f"[{setting}] prepared {n}/{len(docs)} {doc}", flush=True)

    scores = []
    out = PROCESSED_DIR / "runs" / f"sweep-{size}-{overlap}-dev.jsonl"
    with out.open("w") as f:
        for qid in split:
            q = questions[qid]
            chunks, vectors = index[q["doc_name"]]
            hits = search(q["question"], chunks, vectors, top_k=5)
            scores.append(retrieval_scores(gold_pages(q), [h["page_index"] for h in hits], k=5))
            f.write(
                json.dumps({"id": qid, "retrieved_pages": [h["page_index"] for h in hits], "scores": scores[-1]}) + "\n"
            )
    s = summarize(scores)
    line = (
        f"RESULT size={size} overlap={overlap} chunks={total} over_512_tokens={too_long} ({too_long / total:.1%}) "
        f"hit={s['hit_rate']:.2f} full_recall={s['full_recall']:.2f} mrr={s['mrr']:.2f}"
    )
    summary.append(line)
    print(line, flush=True)

print("\n".join(summary))
