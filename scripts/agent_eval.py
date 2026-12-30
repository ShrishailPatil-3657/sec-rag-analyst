"""Run the LangGraph agent on a question split (inside the known filing) and save one row per question.

usage: uv run python scripts/agent_eval.py dev [--search rewrite|hyde] [--limit N] [--resume RUN_FILE]
--search rewrite (default): search_filing embeds the agent's own query.
--search hyde: search_filing runs HyDE (8 passages) on the agent's query.
--limit N: only the first N questions (for a smoke test).
Writes data/processed/runs/<time>-<split>-agent-<search>.jsonl in run_eval.py's format, so judge_run.py can score
it. "answer" is the final answer (after the self-check), "draft_answer" the agent's first answer.
When the run is complete it also writes ...-draft.jsonl with answer = draft_answer, to judge the agent
without the self-check from the same run.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

from sec_rag_analyst.agent import MAX_CHECK_RETRIES, MAX_TOOL_ROUNDS, NUM_CTX, run_agent
from sec_rag_analyst.generation import MODEL, filing_label
from sec_rag_analyst.metrics import gold_pages, retrieval_scores, summarize

if len(sys.argv) < 2 or sys.argv[1] not in ("dev", "held_out", "quick"):
    sys.exit(__doc__)
split_name = sys.argv[1]
search = sys.argv[sys.argv.index("--search") + 1] if "--search" in sys.argv else "rewrite"
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
resume_path = Path(sys.argv[sys.argv.index("--resume") + 1]) if "--resume" in sys.argv else None

data = Path("data/financebench/data")
questions = {
    q["financebench_id"]: q for q in map(json.loads, (data / "financebench_open_source.jsonl").read_text().splitlines())
}
filings = {
    d["doc_name"]: d
    for d in map(json.loads, (data / "financebench_document_information.jsonl").read_text().splitlines())
}
ids = json.loads(Path("data/eval/split.json").read_text())[split_name][:limit]

if resume_path:
    out_path = resume_path
    done = {json.loads(line)["id"] for line in out_path.read_text().splitlines()[1:]}
else:
    run_id = time.strftime("%Y%m%d-%H%M%S") + f"-{split_name}-agent-{search}" + (f"-first{limit}" if limit else "")
    out_path = Path("data/processed/runs") / f"{run_id}.jsonl"
    config = {
        "run_id": run_id,
        "split": split_name,
        "pipeline": "langgraph agent (agent -> tools -> agent ... -> self_check)",
        "search": search,
        "tools": ["search_filing", "read_page", "calculate"],
        "max_tool_rounds": MAX_TOOL_ROUNDS,
        "max_check_retries": MAX_CHECK_RETRIES,
        "num_ctx": NUM_CTX,
        "generation_model": MODEL,
        "chunks": "pypdf 1,000 / 200, bge-small-en-v1.5, top 5 per search",
        "git_commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip(),
    }
    out_path.write_text(json.dumps({"config": config}) + "\n")
    done = set()
print(f"writing to {out_path}  (to resume: --resume {out_path})", flush=True)

todo = [qid for qid in ids if qid not in done]
errors_in_a_row = 0
with out_path.open("a") as f:
    for n, qid in enumerate(todo, start=1):
        q = questions[qid]
        start = time.time()
        error = None
        try:
            result = run_agent(q["question"], q["doc_name"], filing_label(filings[q["doc_name"]]), search)
            errors_in_a_row = 0
        except Exception as e:  # noqa: BLE001 - one bad question must not end a long run; it is saved with its error
            error = f"{type(e).__name__}: {e}"[:300]
            errors_in_a_row += 1
            if errors_in_a_row == 3:
                sys.exit(f"3 questions in a row failed, stopping (use --resume). Last error: {error}")
            result = {"answer": "not found", "draft_answer": "not found", "evidence": [], "check": None}
            result |= {"tool_rounds": 0, "check_retries": 0, "trace": []}
        # every page the agent saw, in the order it saw them (for retrieval scoring and for the judge)
        unique = {}
        for item in result["evidence"]:
            key = (item["page_number"], item["text"][:200])
            unique.setdefault(key, item)
        seen = list(unique.values())
        pages = list(dict.fromkeys(item["page_index"] for item in seen))
        row = {
            "id": qid,
            "doc_name": q["doc_name"],
            "question": q["question"],
            "gold_answer": q["answer"],
            "gold_pages": sorted(gold_pages(q)),
            "retrieved_pages": pages,
            "chunks": [{"page_number": item["page_number"], "text": item["text"]} for item in seen],
            "scores": retrieval_scores(gold_pages(q), pages, k=max(len(pages), 1)),
            "answer": result["answer"],
            "draft_answer": result["draft_answer"],
            "check": result["check"],
            "tool_rounds": result["tool_rounds"],
            "check_retries": result["check_retries"],
            "trace": result["trace"],
            "error": error,
            "seconds": round(time.time() - start, 1),
        }
        f.write(json.dumps(row) + "\n")
        f.flush()
        tools_used = ", ".join(t["tool"] for t in result["trace"]) or "none"
        print(
            f"[{n}/{len(todo)}] {qid[-5:]} {row['seconds']}s tools: {tools_used} | {str(result['answer'])[:90]}",
            flush=True,
        )

rows = [json.loads(line) for line in out_path.read_text().splitlines()]
if len(rows) - 1 == len(ids):
    draft_path = out_path.with_name(out_path.stem + "-draft.jsonl")
    draft_rows = [{"config": {**rows[0]["config"], "answer": "draft_answer (no self-check)"}}]
    draft_rows += [{**r, "answer": r["draft_answer"]} for r in rows[1:]]
    draft_path.write_text("\n".join(json.dumps(r) for r in draft_rows) + "\n")
    print(f"saved {out_path} and {draft_path.name}")
    print("questions that failed with an error (counted as not found):", sum(bool(r.get("error")) for r in rows[1:]))
    print("gold page among the pages the agent saw:", summarize([r["scores"] for r in rows[1:]])["hit_rate"])
