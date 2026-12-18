# Evaluation data

| File | What it is | Produced by |
| --- | --- | --- |
| `split.json` | Fixed split of the 150 FinanceBench questions: `dev` (100), `held_out` (50), `quick` (30, a subset of dev). Stratified by `question_type`, seed 42. Never regenerated. | `scripts/make_split.py` (`src/sec_rag_analyst/split.py`) |
| `hand_grades.csv` | Human grades (`correct`, `supported`: y/n) of 12 quick-set answers from the baseline. Used to tune and calibrate the LLM judge. | The author, by hand |
| `hand_grades_fresh.csv` | Human grades of 10 dev answers the judge prompt was never tuned on (4 judged correct, 4 incorrect, 2 not found; verdicts hidden while grading). The held-out check of the judge. | The author, by hand |
| `llm_assistant_grades.csv` | Machine grades of items 8 to 12 of `hand_grades.csv`, written by an LLM coding assistant as an independent second check. **Not human grades, and not used in any reported number.** | LLM assistant (`grader` column) |

Provenance note: in `hand_grades.csv`, the free-text notes of items 8 to 12 match the notes in
`llm_assistant_grades.csv` almost word for word (item `00070` has an extra sentence). The y/n grades in
`hand_grades.csv` are recorded as the author's; the two files agree on all five items. The judge's held-out
calibration (`hand_grades_fresh.csv`) does not depend on either of these items.

See [docs/judge.md](../../docs/judge.md) for how these files are used.
