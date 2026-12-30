"""Run a question set through the pipeline and save one line per question.

usage: uv run python scripts/run_eval.py quick [--no-llm] [--retriever dense|bm25|hybrid|hyde] [--weights 2,1] [--rerank DEPTH] [--merge] [--corpus [--label-filings]] [--self-check] [--resume RUN_FILE]
--retriever picks the search method (default dense, the baseline). hyde uses 8 passages + the question
  (hyde.py), read from data/processed/hyde/passages-<split>.jsonl; missing ones are written and added there.
--weights DENSE,BM25 sets the hybrid fusion weights (default 1,1).
--rerank DEPTH reranks the top DEPTH candidates (dense or hybrid only) with the cross-encoder and keeps the top 5.
--merge (with --rerank) fuses the first-stage order with the reranker order instead of using the reranker order alone.
--corpus searches all 84 filings with the company + year filter (pick_filings, default switches) instead of
  the question's own filing. Dense only. A chunk counts for retrieval only if it is from the question's filing.
--label-filings (with --corpus) labels each excerpt in the prompt with its filing, e.g.
  [3M 10-K, fiscal 2022, page 42], and tells the model the excerpts may come from several filings (option B).
--self-check compares each answer with the pages it cites (a second LLM call); if that fails, the answer becomes
  "not found". The first answer is kept as draft_answer. Final setup: --retriever hyde --self-check.
--no-llm scores retrieval only (fast); without it each question also gets a local-model answer.
--resume continues an interrupted run: questions already in RUN_FILE are skipped, new rows are appended.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

from sec_rag_analyst.agent import checked_answer, make_chats
from sec_rag_analyst.corpus import load_corpus, load_filings, pick_filings, search_corpus
from sec_rag_analyst.generation import MODEL, ask_ollama, build_prompt, filing_label
from sec_rag_analyst.hybrid import TOKENIZER, build_bm25, retrieve
from sec_rag_analyst.hyde import hyde_ranking, hyde_vector, write_passages
from sec_rag_analyst.metrics import gold_pages, retrieval_scores, summarize
from sec_rag_analyst.prep import CHUNK_SIZE, OVERLAP
from sec_rag_analyst.rerank import RERANKER_NAME, retrieve_reranked
from sec_rag_analyst.retrieval import MODEL_NAME, load_index

TOP_K = 5
if len(sys.argv) < 2 or sys.argv[1] not in ("dev", "held_out", "quick"):
    sys.exit(__doc__)
split_name = sys.argv[1]
use_llm = "--no-llm" not in sys.argv
merge = "--merge" in sys.argv
corpus = "--corpus" in sys.argv
label_filings = "--label-filings" in sys.argv
self_check = "--self-check" in sys.argv
retriever = sys.argv[sys.argv.index("--retriever") + 1] if "--retriever" in sys.argv else "dense"
weights = [float(w) for w in sys.argv[sys.argv.index("--weights") + 1].split(",")] if "--weights" in sys.argv else None
resume_path = Path(sys.argv[sys.argv.index("--resume") + 1]) if "--resume" in sys.argv else None

rerank_depth = int(sys.argv[sys.argv.index("--rerank") + 1]) if "--rerank" in sys.argv else None

split = json.loads(Path("data/eval/split.json").read_text())
rows = Path("data/financebench/data/financebench_open_source.jsonl").read_text().splitlines()
questions = {q["financebench_id"]: q for q in map(json.loads, rows)}
if corpus:
    if retriever != "dense" or rerank_depth:
        sys.exit("--corpus works with dense retrieval only (no --retriever / --rerank)")
    corpus_docs = sorted({q["doc_name"] for q in questions.values()})
    filings = load_filings(corpus_docs)
    corpus_chunks, corpus_vectors = load_corpus(corpus_docs)
if retriever == "hyde" and rerank_depth:
    sys.exit("--rerank does not work with --retriever hyde")
if label_filings and not corpus:
    sys.exit("--label-filings needs --corpus")
if self_check and not use_llm:
    sys.exit("--self-check needs answers (remove --no-llm)")
labels = {f["doc_name"]: filing_label(f) for f in filings} if label_filings else None

if resume_path:
    out_path = resume_path
    done_rows = [json.loads(line) for line in out_path.read_text().splitlines()[1:]]
    done_ids = {r["id"] for r in done_rows}
    all_scores = [r["scores"] for r in done_rows]
    print(f"resuming {out_path.name}: {len(done_ids)} questions already done")
else:
    run_id = (
        time.strftime("%Y%m%d-%H%M%S")
        + f"-{split_name}"
        + ("" if retriever == "dense" else f"-{retriever}")
        + ("" if weights is None else "-w" + "-".join(f"{w:g}" for w in weights))
        + ("" if rerank_depth is None else f"-rerank{rerank_depth}")
        + ("-merge" if merge else "")
        + ("-corpus" if corpus else "")
        + ("-labels" if label_filings else "")
        + ("-selfcheck" if self_check else "")
    )
    out_path = Path("data/processed/runs") / f"{run_id}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": run_id,
        "split": split_name,
        "top_k": TOP_K,
        "retriever": retriever,
        "fusion_weights": weights,
        "rerank_depth": rerank_depth,
        "rerank_merge": merge,
        "corpus": "company_year filter, 84 filings" if corpus else None,
        "label_filings": label_filings,
        "self_check": self_check,
        "reranker": RERANKER_NAME if rerank_depth else None,
        "bm25_tokenizer": TOKENIZER,
        "chunk_size": CHUNK_SIZE,
        "overlap": OVERLAP,
        "embedding_model": MODEL_NAME,
        "generation_model": MODEL if use_llm else None,
        # set on the Ollama server (not here); update this if you start `ollama serve` differently
        "ollama_settings": {"flash_attention": True, "kv_cache_type": "q8_0", "num_ctx": 4096, "keep_alive": "5m"},
        "git_commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip(),
    }
    out_path.write_text(json.dumps({"config": config}) + "\n")
    done_ids, all_scores = set(), []
    print(f"writing to {out_path}  (to resume after Ctrl+C: add --resume {out_path})", flush=True)

bm25_cache = {}
hyde_cache_path = Path(f"data/processed/hyde/passages-{split_name}.jsonl")
hyde_cache = {}
if retriever == "hyde" and hyde_cache_path.exists():
    hyde_cache = {r["id"]: r["passages"] for r in map(json.loads, hyde_cache_path.read_text().splitlines())}


def hyde_passages(q: dict) -> list[str]:
    """The cached HyDE passages for a question; written (and cached) if missing."""
    qid = q["financebench_id"]
    if qid not in hyde_cache:
        hyde_cache[qid] = write_passages(q["question"])
        hyde_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with hyde_cache_path.open("a") as cache_file:
            cache_file.write(json.dumps({"id": qid, "passages": hyde_cache[qid]}) + "\n")
    return hyde_cache[qid]


def retrieve_in_filing(q: dict) -> list[dict]:
    """Search only the question's own filing with the chosen retriever (the in-filing setup)."""
    chunks, vectors = load_index(q["doc_name"])
    if retriever == "hyde":
        order = hyde_ranking(hyde_vector(q["question"], hyde_passages(q)), vectors, n=TOP_K)
        return [{**chunks[i], "rank": r} for r, i in enumerate(order, start=1)]
    if q["doc_name"] not in bm25_cache:  # build the keyword index once per filing
        bm25_cache[q["doc_name"]] = build_bm25(chunks)
    if rerank_depth:
        return retrieve_reranked(
            retriever,
            q["question"],
            chunks,
            vectors,
            bm25_cache[q["doc_name"]],
            top_k=TOP_K,
            depth=rerank_depth,
            weights=weights,
            merge=merge,
        )
    return retrieve(retriever, q["question"], chunks, vectors, bm25_cache[q["doc_name"]], top_k=TOP_K, weights=weights)


chat = make_chats()[1] if self_check else None
todo = [qid for qid in split[split_name] if qid not in done_ids]
with out_path.open("a") as f:  # append, so rows already saved are never lost
    for n, qid in enumerate(todo, start=1):
        q = questions[qid]
        if corpus:
            allowed = set(pick_filings(q["question"], filings))
            hits = search_corpus(q["question"], corpus_chunks, corpus_vectors, allowed, top_k=TOP_K)
        else:
            hits = retrieve_in_filing(q)
        # a chunk from another filing can never be a gold page, even if its page number matches
        pages = [h["page_index"] if h.get("doc_name", q["doc_name"]) == q["doc_name"] else -1 for h in hits]
        scores = retrieval_scores(gold_pages(q), pages, k=TOP_K)
        all_scores.append(scores)
        answer = ask_ollama(build_prompt(q["question"], hits, labels)) if use_llm else None
        checked = {}
        if self_check:
            final, check = checked_answer(q["question"], answer, hits, chat)
            checked = {"draft_answer": answer, "check": check}
            answer = final
        f.write(
            json.dumps(
                {
                    "id": qid,
                    "doc_name": q["doc_name"],
                    "question": q["question"],
                    "gold_answer": q["answer"],
                    "gold_pages": sorted(gold_pages(q)),
                    "retrieved_pages": [h["page_index"] for h in hits],
                    "retrieved_docs": [h.get("doc_name", q["doc_name"]) for h in hits],
                    "chunks": [{"page_number": h["page_number"], "text": h["text"]} for h in hits],
                    "scores": scores,
                    "answer": answer,
                    **checked,
                }
            )
            + "\n"
        )
        f.flush()  # on disk before the next question starts
        print(f"[{n}/{len(todo)}] {qid[-5:]}", flush=True)

print(f"saved to {out_path}")
print(summarize(all_scores))
