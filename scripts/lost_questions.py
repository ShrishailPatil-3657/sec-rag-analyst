"""List the questions that in_filing got right and company_year got wrong, to see why they were lost."""

import json
from pathlib import Path

from sec_rag_analyst.metrics import gold_pages

RUNS = Path("data/processed/runs")
rows = Path("data/financebench/data/financebench_open_source.jsonl").read_text().splitlines()
questions = {q["financebench_id"]: q for q in map(json.loads, rows)}


def load_run(name: str) -> dict:
    """Return {question id: record} for one run file (results saved earlier by corpus_eval.py)."""
    d = {}
    for line in (RUNS / f"corpus-{name}-dev.jsonl").read_text().splitlines():
        run = json.loads(line)
        d[run["id"]] = run
    return d


base = load_run("in_filing")
filtered = load_run("company_year")

# lost = right when given the filing, wrong after the filter
lost = [qid for qid in base if base[qid]["scores"]["hit_any"] and not filtered[qid]["scores"]["hit_any"]]
print(f"lost: {len(lost)}")

for qid in lost:
    q = questions[qid]
    print("-" * 80)
    print(f"{qid}: {q['question']}")
    print(f"gold:         {q['doc_name']} pages {sorted(gold_pages(q))}")
    print(f"filter kept:  {filtered[qid]['allowed']}")
    print(f"company_year: {filtered[qid]['retrieved']}")
    print(f"in_filing:    {base[qid]['retrieved']}")
