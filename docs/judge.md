# LLM judge

Answers are graded by a second local LLM call (`src/sec_rag_analyst/judge.py`): `qwen3:8b` through Ollama,
temperature 0, JSON output. The judge prompt was frozen on 2026-11-11 and has not changed since, so every
reported run uses the same judge.

## What it measures

For each question the judge sees the question, the FinanceBench gold answer, the system's answer, and the five
excerpts the system was given. It returns:

- **verdict**: `correct`, `incorrect` or `not_found`.
  - Numbers match within 1% relative, or after rounding to the gold answer's precision. Units must agree
    (thousands vs millions); brackets mean negative.
  - The answer must state the final quantity asked for. Giving only the parts (two credit facilities without
    their total) is incorrect.
  - Yes/no answers must give the same yes/no.
  - `not_found` is decided **by code** (`is_not_found`), not by the LLM: a short answer containing "not found",
    or an answer whose last two sentences state an abstention ("not possible to determine", "cannot be
    calculated", "the answer is not found"). Only the end is checked, so an answer that mentions a missing detail
    and then gives a number is not an abstention.
- **supported** (true/false): *can the gold answer be derived from the excerpts alone?* The judge first quotes
  the evidence, then decides. For "largest / highest" questions every candidate must be visible.

`supported` is a **context-sufficiency** measure: did retrieval put enough evidence in front of the model to
answer correctly? It does **not** check whether the generated answer is grounded in the excerpts (answer
faithfulness), and it is independent of whether the answer was right. A correct answer can be unsupported (a
lucky yes/no), and a wrong answer can be supported (the evidence was there and the model misread it). The README
reports it as "evidence in context".

## Calibration against human grades

| Check | Items | Agreement on `correct` | Agreement on `supported` |
| --- | --- | --- | --- |
| Tuning set (`data/eval/hand_grades.csv`), prompt changed twice while looking at these items | 12 | 12/12 | 10/12 (first prompt: 8/12) |
| Unseen set (`data/eval/hand_grades_fresh.csv`), 4 judged correct / 4 incorrect / 2 not found, verdicts hidden while grading | 10 | 10/10 | 10/10 |

- The tuning-set numbers are optimistic. Its two disagreements: PepsiCo (judge too strict, would not accept two
  figures that add up to the total) and Amex retention (judge too lenient, accepted loosely related evidence).
- On the unseen set one item was first graded "partially supported" (a table cut at its last line) and then
  counted as supported.
- Ten unseen items is a small sample: the honest reading is "no disagreements found", not "100% accurate".
- Scripts: `scripts/calibrate_judge.py` (tuning set, calls the LLM), `scripts/compare_fresh.py` (unseen set,
  reads saved verdicts).

## Known limitations

- **Rounding miss:** Coca-Cola 0.0146 against a gold of 0.01 is judged incorrect; it should be correct after
  rounding to the gold's precision. Costs at most 1 point. Not fixed, because editing the prompt would
  invalidate the unseen check.
- **Soft abstentions** that never state a conclusion (3M quick ratio "is not explicitly mentioned", then
  unrelated text) are judged on content, as `incorrect`.
- **Same model family** as the generator (`qwen3:8b` grading `qwen3:8b`); a stronger independent judge was not tried.
- **Correct without the gold page** (4 dev, 3 held-out): from the judge's reasons, these seem to come from another
  page with the same figure; not verified by hand. Strict accuracy (correct and gold page retrieved) on dev is 27%.
- **Run-to-run noise in generation**, not in the judge: with identical chunks and temperature 0, 14 of 79 answers
  were worded differently between two runs and 3 verdicts flipped (likely a model re-pull or Ollama update).

## Abstention fix (2026-11-25)

Before `is_not_found` checked the last two sentences, abstentions in other words were judged on content: on dev
1 was marked correct (Amcor gross margin) and 4 incorrect; on held-out 2 incorrect. Saved verdicts were
recomputed with `scripts/rescore_abstentions.py` without calling the LLM, so the frozen prompt and the unseen
check still apply. Before the fix: dev 32 / 36 / 32, held-out 30 / 38 / 32 (correct / incorrect / not found).

## Gold-answer quirks

"Restructuring costs in the income statement, else 0": the AES gold is 0 (no such line), while the PepsiCo gold
is $411M taken from a note, although PepsiCo's income statement has no such line either. Answers are graded
against the gold as given.

## Grading conventions used for the hand grades

- `evidence_page_num` is the 0-based PDF page position; prompts and sheets show `page_number` (index + 1).
  Printed footer numbers differ by filing (Boeing by 2, AES by 3, Adobe 2016 not at all).
- Citation accuracy (did the answer cite the page the value is on) is not scored yet. One observed case cited
  page 53 for a value on page 52.

See [data/eval/README.md](../data/eval/README.md) for the provenance of each grade file.
