"""Phase C, table-aware step 1: compare pypdf text with PyMuPDF layout text on retrieval only.

usage: uv run python scripts/extraction_compare.py
Only the page text changes. Chunking stays at 1,000 / 200, dense bge-small search inside the known filing, top 5,
dev set, no LLM. Layout pages, chunks and embeddings go to data/processed/layout/ (reused if already there, so an
interrupted run picks up where it stopped). Embedding all dev filings takes a while: run it in the background.
Results per question go to data/processed/runs/extract-layout-dev.jsonl, compared with the pypdf baseline run
data/processed/runs/sweep-1000-200-dev.jsonl.
"""

import json
from pathlib import Path

from sec_rag_analyst.metrics import gold_pages, retrieval_scores, summarize
from sec_rag_analyst.prep import extract_pages_layout, make_chunks
from sec_rag_analyst.retrieval import PROCESSED_DIR, load_index, search

LAYOUT_DIR = PROCESSED_DIR / "layout"
BASELINE_RUN = PROCESSED_DIR / "runs" / "sweep-1000-200-dev.jsonl"
OUT = PROCESSED_DIR / "runs" / "extract-layout-dev.jsonl"

split = json.loads(Path("data/eval/split.json").read_text())["dev"]
rows = Path("data/financebench/data/financebench_open_source.jsonl").read_text().splitlines()
questions = {q["financebench_id"]: q for q in map(json.loads, rows)}
docs = sorted({questions[i]["doc_name"] for i in split})
LAYOUT_DIR.mkdir(parents=True, exist_ok=True)

index = {}
for n, doc in enumerate(docs, start=1):
    pages_path, chunks_path = LAYOUT_DIR / f"{doc}.pages.json", LAYOUT_DIR / f"{doc}.chunks.json"
    if not chunks_path.exists():
        pages = extract_pages_layout(doc)
        pages_path.write_text(json.dumps(pages), encoding="utf-8")
        chunks_path.write_text(json.dumps(make_chunks(doc, pages)), encoding="utf-8")
    index[doc] = load_index(doc, LAYOUT_DIR)  # embeds on first use, then reuses the saved vectors
    print(f"prepared {n}/{len(docs)} {doc} ({len(index[doc][0])} chunks)", flush=True)

scores = []
with OUT.open("w") as f:
    for qid in split:
        q = questions[qid]
        chunks, vectors = index[q["doc_name"]]
        hits = search(q["question"], chunks, vectors, top_k=5)
        pages = [h["page_index"] for h in hits]
        scores.append(retrieval_scores(gold_pages(q), pages, k=5))
        f.write(json.dumps({"id": qid, "retrieved_pages": pages, "scores": scores[-1]}) + "\n")

baseline = {r["id"]: r["scores"] for r in map(json.loads, BASELINE_RUN.read_text().splitlines())}
new = {qid: s for qid, s in zip(split, scores, strict=True)}
gained = [q for q in split if new[q]["hit_any"] and not baseline[q]["hit_any"]]
lost = [q for q in split if baseline[q]["hit_any"] and not new[q]["hit_any"]]

for name, s in (("pypdf (baseline)", summarize(list(baseline.values()))), ("pymupdf layout", summarize(scores))):
    print(f"RESULT {name:17s} hit={s['hit_rate']:.2f} full_recall={s['full_recall']:.2f} mrr={s['mrr']:.2f}")
print(f"per question vs baseline: gained {len(gained)}, lost {len(lost)}")
print("gained:", " ".join(q.removeprefix("financebench_id_") for q in gained))
print("lost:  ", " ".join(q.removeprefix("financebench_id_") for q in lost))
