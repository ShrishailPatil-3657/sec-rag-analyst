"""Add the agent's self-check to the saved answers of a judged pipeline run, without generating new answers.

usage: uv run python scripts/self_check_run.py RUN_FILE.judged.jsonl
Each answer is checked once against the pages it cites. If the check fails, the answer becomes "not found"
(there is no retry: this pipeline has no loop). Answers that pass keep their text and their judge verdict, and a
replaced answer is "not_found" by rule, so nothing is judged again and the check is the only difference.
Writes <run>-selfcheck.judged.jsonl next to it. Resumable: questions already in that file are skipped.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

from sec_rag_analyst.agent import NUM_CTX, check_answer, make_chats
from sec_rag_analyst.judge import is_not_found

if len(sys.argv) != 2 or not sys.argv[1].endswith(".judged.jsonl"):
    sys.exit(__doc__)
source = Path(sys.argv[1])
header, *rows = [json.loads(line) for line in source.read_text().splitlines()]
out = source.with_name(source.name.replace(".judged.jsonl", "-selfcheck.judged.jsonl"))
if not out.exists():
    config = {**header["config"], "self_check": {"retries": 0, "num_ctx": NUM_CTX, "source_run": source.name}}
    out.write_text(json.dumps({**header, "config": config}) + "\n")
done = {json.loads(line)["id"] for line in out.read_text().splitlines()[1:]}

_, chat = make_chats()
with out.open("a") as f:
    for n, row in enumerate(rows, start=1):
        if row["id"] in done:
            continue
        start = time.time()
        new = {**row, "draft_answer": row["answer"]}
        if is_not_found(row["answer"]):
            new["check"] = {"supported": True, "reason": "abstained"}
        else:
            new["check"] = check_answer(row["question"], row["answer"], row["chunks"], chat)
            if not new["check"]["supported"]:
                new["answer"] = "not found"
                new["judge"] = {**row["judge"], "verdict": "not_found"}
        f.write(json.dumps(new) + "\n")
        f.flush()
        print(
            f"[{n}/{len(rows)}] {row['id'][-5:]} {time.time() - start:.1f}s "
            f"{row['judge']['verdict']} -> {new['judge']['verdict']}",
            flush=True,
        )

checked = [json.loads(line) for line in out.read_text().splitlines()[1:]]
before = {row["id"]: row["judge"]["verdict"] for row in rows}
print("before:", dict(Counter(before.values())))
print("after: ", dict(Counter(row["judge"]["verdict"] for row in checked)))
print("changes:", dict(Counter(f"{before[r['id']]} -> {r['judge']['verdict']}" for r in checked)))
print("unreadable check replies:", sum(r["check"]["reason"].startswith("unreadable") for r in checked))
print("saved to", out)
