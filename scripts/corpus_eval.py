"""Phase C, last step: corpus-wide search with and without a metadata filter. Retrieval only, no LLM.

usage: uv run python scripts/corpus_eval.py [dev|held_out]
The corpus is the 84 filings that have FinanceBench questions (pypdf text, 1,000 / 200 chunks, bge-small),
so it is easier than searching all 368 PDFs. A retrieved chunk counts only if it is from the question's own
filing AND on a gold page. Rows:
  in_filing     search only the question's filing (the earlier setup; should match the Phase B numbers)
  corpus        search all 84 filings, no filter
  company       search the filings of the company named in the question
  company_year  ... and from the latest year named in the question
  latest_default  ... and, when no year is named, only the company's latest filing
Form-type rows, each on top of company_year (latest_default stays off):
  cues_hard       explicit cue (Q1-Q3 / quarter -> 10-Q, 10-K / annual -> 10-K, 8-K) keeps only that type
  cues_soft       same cue, but chunks of that type get +FORM_BONUS instead of the others being dropped
  cues_10k_hard   cues_hard, and with no cue keep only the 10-K
  cues_10k_soft   cues_soft, and with no cue give the 10-K the bonus
Per-question results go to data/processed/runs/corpus-<row>-<split>.jsonl.
"""

import json
import sys
from pathlib import Path

from sec_rag_analyst.corpus import (
    form_bonus,
    form_choice,
    load_corpus,
    load_filings,
    narrow_by_form,
    pick_filings,
    search_corpus,
)
from sec_rag_analyst.metrics import gold_pages, retrieval_scores, summarize
from sec_rag_analyst.retrieval import PROCESSED_DIR

split_name = sys.argv[1] if len(sys.argv) > 1 else "dev"
split = json.loads(Path("data/eval/split.json").read_text())[split_name]
rows = Path("data/financebench/data/financebench_open_source.jsonl").read_text().splitlines()
questions = {q["financebench_id"]: q for q in map(json.loads, rows)}
corpus_docs = sorted({q["doc_name"] for q in questions.values()})
filings = load_filings(corpus_docs)
chunks, vectors = load_corpus(corpus_docs)
print(f"corpus: {len(corpus_docs)} filings, {len(chunks)} chunks")


def company_year(q):
    return pick_filings(q["question"], filings)


ROWS = {
    "in_filing": lambda q: {q["doc_name"]},
    "corpus": lambda q: None,
    "company": lambda q: set(pick_filings(q["question"], filings, use_year=False)),
    "company_year": lambda q: set(pick_filings(q["question"], filings)),
    "latest_default": lambda q: set(pick_filings(q["question"], filings, latest_if_no_year=True)),
    "cues_hard": lambda q: set(narrow_by_form(company_year(q), filings, form_choice(q["question"]))),
    "cues_soft": lambda q: set(company_year(q)),
    "cues_10k_hard": lambda q: set(narrow_by_form(company_year(q), filings, form_choice(q["question"], True))),
    "cues_10k_soft": lambda q: set(company_year(q)),
}
# soft rows keep every filing and add a score bonus instead
BONUS = {
    "cues_soft": lambda q: form_bonus(company_year(q), filings, form_choice(q["question"])),
    "cues_10k_soft": lambda q: form_bonus(company_year(q), filings, form_choice(q["question"], True)),
}

results, per_question = [], {}
for row, allowed_for in ROWS.items():
    scores, right_filing, kept_gold, searched = [], 0, 0, []
    out = PROCESSED_DIR / "runs" / f"corpus-{row}-{split_name}.jsonl"
    with out.open("w") as f:
        for qid in split:
            q = questions[qid]
            allowed = allowed_for(q)
            bonus = BONUS[row](q) if row in BONUS else None
            hits = search_corpus(q["question"], chunks, vectors, allowed, top_k=5, bonus=bonus)
            # a chunk from another filing can never be a gold page, even if its page number matches
            pages = [h["page_index"] if h["doc_name"] == q["doc_name"] else -1 for h in hits]
            scores.append(retrieval_scores(gold_pages(q), pages, k=5))
            right_filing += any(h["doc_name"] == q["doc_name"] for h in hits)
            kept_gold += allowed is None or q["doc_name"] in allowed
            searched.append(len(corpus_docs) if allowed is None else len(allowed))
            record = {"id": qid, "allowed": None if allowed is None else sorted(allowed), "scores": scores[-1]}
            f.write(json.dumps(record | {"retrieved": [[h["doc_name"], h["page_index"]] for h in hits]}) + "\n")
    per_question[row] = {qid: s["hit_any"] for qid, s in zip(split, scores, strict=True)}
    s, n = summarize(scores), len(split)
    results.append(
        f"{row:15s} hit={s['hit_rate']:.2f} full_recall={s['full_recall']:.2f} mrr={s['mrr']:.2f} "
        f"right_filing_in_top5={right_filing / n:.2f} filter_kept_gold={kept_gold / n:.2f} "
        f"median_filings_searched={sorted(searched)[n // 2]}"
    )
    print("RESULT", results[-1], flush=True)

base = per_question["in_filing"]
for row in ROWS:
    if row == "in_filing":
        continue
    gained = sum(per_question[row][q] and not base[q] for q in split)
    lost = sum(base[q] and not per_question[row][q] for q in split)
    print(f"{row} vs in_filing: gained {gained}, lost {lost}")
