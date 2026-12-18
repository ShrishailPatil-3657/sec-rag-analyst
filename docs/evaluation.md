# Evaluation setup

## Question split

The 150 FinanceBench open-source questions are split once with a fixed seed (42) and saved to
`data/eval/split.json`; the file is never regenerated (`scripts/make_split.py` refuses to overwrite it).

- **dev** (100): used for debugging, error analysis and choosing between variants.
- **held_out** (50): run once per stage, after the variant was chosen on dev. Its failures are not read, so it
  stays usable for later comparisons.
- **quick** (30): a subset of dev for fast checks.

The split is stratified by `question_type` (metrics-generated, domain-relevant, novel-generated; 50 each), and
ids are sorted before shuffling so the result does not depend on file order (`src/sec_rag_analyst/split.py`).

## Retrieval metrics (no LLM)

Computed in `src/sec_rag_analyst/metrics.py` by comparing the `page_index` (0-based) of each retrieved chunk with
the gold `evidence_page_num` (also 0-based). Gold pages are a set; 35 questions have more than one.

- **Hit@5**: at least one gold page among the top 5 chunks.
- **Full recall**: every gold page among the top 5.
- **Mean fraction**: gold pages found / gold pages.
- **MRR**: mean of 1 / rank of the first chunk on a gold page (0 if none in the top 5).

A hit is page-level: the chunk on that page holding the needed number can still be missing. In corpus-wide
search a chunk only counts if it also comes from the question's own filing.

## Answer metrics (LLM judge)

`correct`, `incorrect` and `not_found` rates, and the `supported` rate (gold answer derivable from the retrieved
excerpts). See [judge.md](judge.md) for the rules, the calibration against human grades, and the limitations.

`scripts/report.py` labels each question with one failure type:

| Label | Meaning |
| --- | --- |
| `ok` | correct, gold page retrieved |
| `ok_without_gold_page` | correct, gold page not retrieved (another page with the same figure, or a judge error) |
| `retrieval_miss` | gold page not retrieved, answer wrong or not found |
| `abstained` | gold page retrieved, model said not found |
| `wrong_despite_retrieval` | gold page retrieved, answer wrong |

## Runs and reproducibility

`scripts/run_eval.py` writes `data/processed/runs/<run_id>.jsonl`: a config line (split, retriever, chunking,
embedding and generation models, Ollama settings, git commit), then one line per question with the retrieved
pages, the chunk texts given to the model, the retrieval scores and the answer. Runs can be resumed.
`scripts/judge_run.py` adds the verdicts to a `.judged.jsonl` copy. Generated data is not tracked in git.

Note: the `git_commit` recorded in runs made before 2026-12-17 refers to commit ids from before the repository
history was rewritten (commit messages only; file contents are unchanged).

## Noise

On 100 questions one question is 1 point, on 50 it is 2. Answer generation also varies between runs at
temperature 0 (see [judge.md](judge.md)): differences of about ±3 questions on dev are not evidence of anything.
Per-question gained / lost counts are reported next to every comparison for this reason.
