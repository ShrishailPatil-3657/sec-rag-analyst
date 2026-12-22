"""Compare fixed-size chunks with table-aware chunks, both on PyMuPDF layout text. Retrieval only.

usage: uv run python scripts/table_chunk_compare.py [v1|v2]
v1 (default): a table chunk starts with the last prose line before the table plus the table's first row.
v2: it starts with up to 300 characters of the prose before the table (title, intro sentence) plus the first row.
Only the chunking changes. Same layout pages as extraction_compare.py (data/processed/layout/), dense bge-small
search inside the known filing, top 5, dev set, no LLM. Table-aware chunks and embeddings go to
data/processed/table/ (v1) or table_v2/ (v2), reused if already there. Results per question go to
data/processed/runs/table-chunks-dev.jsonl (v1) or table-chunks-v2-dev.jsonl (v2), compared with the layout run extract-layout-dev.jsonl.
"""

import json
import sys
from pathlib import Path

from sec_rag_analyst.metrics import gold_pages, retrieval_scores, summarize
from sec_rag_analyst.prep import make_table_chunks
from sec_rag_analyst.retrieval import PROCESSED_DIR, load_index, search

LAYOUT_DIR = PROCESSED_DIR / "layout"
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1"
if VERSION not in ("v1", "v2"):
    sys.exit(__doc__)
CONTEXT_CHARS = 300 if VERSION == "v2" else 0
TABLE_DIR = PROCESSED_DIR / ("table_v2" if VERSION == "v2" else "table")
BASELINE_RUN = PROCESSED_DIR / "runs" / "extract-layout-dev.jsonl"
OUT = PROCESSED_DIR / "runs" / ("table-chunks-v2-dev.jsonl" if VERSION == "v2" else "table-chunks-dev.jsonl")

split = json.loads(Path("data/eval/split.json").read_text())["dev"]
rows = Path("data/financebench/data/financebench_open_source.jsonl").read_text().splitlines()
questions = {q["financebench_id"]: q for q in map(json.loads, rows)}
docs = sorted({questions[i]["doc_name"] for i in split})
TABLE_DIR.mkdir(parents=True, exist_ok=True)

index = {}
for n, doc in enumerate(docs, start=1):
    chunks_path = TABLE_DIR / f"{doc}.chunks.json"
    if not chunks_path.exists():
        pages = json.loads((LAYOUT_DIR / f"{doc}.pages.json").read_text(encoding="utf-8"))
        chunks_path.write_text(json.dumps(make_table_chunks(doc, pages, context_chars=CONTEXT_CHARS)), encoding="utf-8")
    index[doc] = load_index(doc, TABLE_DIR)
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

for name, s in (("layout fixed", summarize(list(baseline.values()))), (f"layout + table {VERSION}", summarize(scores))):
    print(f"RESULT {name:18s} hit={s['hit_rate']:.2f} full_recall={s['full_recall']:.2f} mrr={s['mrr']:.2f}")
print(f"per question vs layout fixed: gained {len(gained)}, lost {len(lost)}")
print("gained:", " ".join(q.removeprefix("financebench_id_") for q in gained))
print("lost:  ", " ".join(q.removeprefix("financebench_id_") for q in lost))
