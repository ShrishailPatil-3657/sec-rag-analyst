# SEC RAG Analyst

[![CI](https://github.com/ShrishailPatil-3657/sec-rag-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/ShrishailPatil-3657/sec-rag-analyst/actions/workflows/ci.yml)

A local retrieval-augmented QA system over SEC filings (10-K, 10-Q, 8-K, earnings releases) that answers with
page-level citations or says "not found", plus an evaluation harness that measures each retrieval change on the
150 open-source [FinanceBench](https://github.com/patronus-ai/financebench) questions. Everything runs locally:
`bge-small-en-v1.5` embeddings, `qwen3:8b` through Ollama, and a calibrated LLM judge.

## Key findings

- **Retrieval is the bottleneck.** On held-out questions the baseline retrieves a gold page for 56% of them and
  answers 30% correctly. On dev, answers were correct 47% of the time when the gold page was retrieved and 9%
  when it was not.
- **HyDE helped on dev, but the retrieval gain did not hold on held-out.** Searching with hypothetical passages
  written by the LLM raised dev Hit@5 from 0.57 to 0.82 and dev accuracy from 31% to 45% (gained 20 questions,
  lost 6; p = 0.009). On held-out, Hit@5 went from 0.56 to 0.60, which is within noise. Held-out accuracy with HyDE
  has not been measured yet.
- **The agent did not beat the simpler pipeline.** A LangGraph agent with search, page-reading and calculator tools
  reached 36-37% on dev, against 45% for HyDE without an agent (difference within noise).
- **A self-check makes the system more careful, not more accurate.** Checking each HyDE answer against its cited
  pages cut wrong answers from 35% to 24% on dev and cost 2 points of accuracy (45% to 43%).
- **Most other retrieval changes did not beat dense search.** BM25, hybrid search with Reciprocal Rank Fusion, an
  older cross-encoder reranker and other chunk sizes scored within noise of the dense baseline or below it.
- **Year matters more than company in corpus-wide search.** Searching all 84 filings drops dev Hit@5 from 0.57 to
  0.37; a rule-based company + fiscal-year filter brings it back to 0.55 (held-out: 0.38 to 0.48 against a 0.56
  ceiling). Answer accuracy with the filter matched in-filing accuracy on dev (32% vs 31%).
- **The system abstains more than it guesses.** 36% of held-out answers are "not found"; mixing filings in the
  context increased abstentions rather than wrong answers. Labelling excerpts with their filing made the model
  answer more often without answering correctly more often.

## Architecture

```mermaid
flowchart LR
    subgraph Prepare["Prepare (once per filing)"]
        PDF[FinanceBench PDF] --> Pages["Pages<br/>pypdf, page_index + page_number"]
        Pages --> Chunks["Chunks<br/>1,000 chars, 200 overlap"]
        Chunks --> Emb["Embeddings<br/>bge-small-en-v1.5"]
        Emb --> Index[("In-memory index<br/>NumPy array + metadata")]
    end
    subgraph Answer["Answer (per question)"]
        Q[Question] --> Filter["Metadata filter<br/>company + fiscal year"]
        Filter --> Search["Dense top-5<br/>cosine similarity"]
        Index --> Search
        Search --> Prompt["Prompt: answer only from excerpts,<br/>cite pages, else 'not found'"]
        Prompt --> LLM["qwen3:8b<br/>Ollama, temperature 0"]
        LLM --> Out[Answer + cited pages]
    end
    subgraph Eval["Evaluate"]
        Out --> Metrics["Hit@5, MRR<br/>vs gold page_index"]
        Out --> Judge["LLM judge<br/>correct / incorrect / not found,<br/>evidence in context"]
    end
```

The in-filing setup (used for the baseline and the retrieval ablations) skips the filter and searches only the
question's own filing. BM25, hybrid RRF and reranking are implemented behind flags but not used by default.

## Evaluation results

FinanceBench open-source set: 150 questions, split once into **dev** (100, used to choose variants) and
**held-out** (50, run once per stage). Hit@5 and MRR compare retrieved `page_index` with the gold evidence page.
Answers are graded by a local LLM judge checked against human grades (12/12 and 10/12 agreement on the
12-item tuning set; 10/10 and 10/10 on 10 unseen items, a small sample). **Evidence in context** is the share of
questions where the judge found the gold answer derivable from the retrieved excerpts; it measures context
sufficiency, not whether the generated answer is faithful to them. See [docs/judge.md](docs/judge.md).

### Baseline, known filing (in-filing search)

| Split | Questions | Hit@5 | MRR | Correct | Incorrect | Not found | Evidence in context |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 100 | 0.57 | 0.40 | 31% | 32% | 37% | 33% |
| **held-out** | 50 | **0.56** | **0.42** | **30%** | **34%** | **36%** | **34%** |

### HyDE, the agent and the self-check (dev, known filing)

| Setup | Correct | Incorrect | Not found |
| --- | --- | --- | --- |
| Dense baseline | 31% | 32% | 37% |
| HyDE | **45%** | 35% | 20% |
| **HyDE + self-check (final setup)** | 43% | **24%** | 33% |
| Agent, own search queries (with self-check) | 36% | 33% | 31% |
| Agent, HyDE search (with self-check) | 37% | 44% | 19% |

The self-check is a second LLM call that compares an answer with the pages it cites; a failed check becomes "not
found". The agent (`src/sec_rag_analyst/agent.py`) gets one retry first. The final setup is
HyDE with the self-check and without the agent (`run_eval.py <split> --retriever hyde --self-check`).

### Corpus-wide search (84 filings, filing not given)

| Split | Setup | Hit@5 | MRR | Right filing in top 5 | Correct | Incorrect | Not found |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | no filter | 0.37 | 0.22 | 0.79 | | | |
| dev | company filter | 0.41 | 0.28 | 0.92 | | | |
| dev | company + year filter | 0.55 | 0.37 | 0.99 | 32% | 28% | 40% |
| held-out | no filter | 0.38 | 0.23 | 0.68 | | | |
| held-out | company filter | 0.44 | 0.25 | 0.86 | | | |
| held-out | company + year filter | 0.48 | 0.37 | 0.90 | | | |

Answer accuracy was measured for the dev company + year row only; the held-out corpus-wide rows are retrieval only.
The dev filter rules (short fiscal years such as "FY22", fallback to an earlier named year) were found by reading
dev failures, which partly explains the larger held-out gap to the in-filing ceiling (0.08 vs 0.02).

## Retrieval experiments and ablations

All rows: dev split, top 5, retrieval only unless noted; one change at a time against the baseline. Differences of
a few points on 100 questions are within noise: the baseline's own 95% interval is 0.47 to 0.67, and only
BM25 alone, HyDE, table-aware chunking v1 and the company + year filter differ from their baselines by more than chance
(paired sign test, `scripts/significance.py`). Full entries, commands and per-question gains/losses are in
[docs/experiment-log.md](docs/experiment-log.md).

| Technique | Config | Hit@5 | Full recall | MRR | Outcome |
| --- | --- | --- | --- | --- | --- |
| **Dense (baseline)** | bge-small-en-v1.5, 1,000 / 200 chars | **0.57** | 0.46 | **0.40** | kept |
| BM25 | stopwords removed | 0.32 | 0.30 | 0.23 | much weaker (plain tokens: 0.24) |
| Hybrid RRF | dense + BM25, 1:1 | 0.53 | 0.44 | 0.37 | no gain; 3:1 reaches 0.55 at top 5, ahead only at top 10-20 |
| BM25, better tokenizer | Porter stemming, numbers kept whole | 0.42 | 0.34 | 0.28 | +10 points over the first BM25, still well below dense; now the default BM25 tokenizer |
| Hybrid RRF, better BM25 | dense + stemmed BM25, 1:1 | 0.58 | 0.48 | 0.42 | a tie with dense (gained 13, lost 12), not a loss |
| **HyDE** | 8 qwen3:8b passages + question, averaged (paper setup) | **0.82** | **0.74** | **0.59** | gained 31, lost 6 (p < 0.001); 1 passage + question: 0.74. **Held-out: 0.60 vs 0.56 for dense** (gained 9, lost 7; p = 0.80) |
| Cross-encoder rerank | dense top 30, bge-reranker-base | 0.51 | 0.45 | 0.27 | worse: gained 8, lost 14 questions |
| Newer reranker | dense top 30, bge-reranker-v2-m3 (2024) | 0.64 | 0.57 | 0.43 | +7 over dense, where the 2023 model lost 6 (gained 12, lost 5; p = 0.14, within noise) |
| HyDE + newer reranker | HyDE top 30, bge-reranker-v2-m3 | 0.69 | 0.64 | 0.46 | worse than HyDE alone (gained 5, lost 18; p = 0.01): the reranker reads the raw question again |
| Rerank + dense (RRF) | merged orders | 0.54 | 0.46 | 0.38 | no gain: gained 4, lost 7 |
| Chunk size | 500 / 100 | 0.52 | 0.45 | 0.40 | somewhat worse |
| Chunk size | 1,500 / 300 | 0.57 | 0.47 | 0.38 | no gain |
| Chunk size | 2,000 / 400 | 0.56 | 0.45 | 0.38 | no gain; 4.6% of chunks exceed 512 tokens |
| PDF extraction | PyMuPDF layout text, rows as "label \| value" | 0.59 | 0.49 | 0.43 | +2 questions (gained 5, lost 3), within noise; not adopted yet |
| Table-aware chunking v1 | layout text, whole rows, last prose line + first row repeated per table chunk | 0.48 | 0.38 | 0.32 | worse than fixed chunks (gained 3, lost 14): the table's title and intro sentence were cut off; not adopted |
| Table-aware chunking v2 | same, but 300 characters of prose before the table kept with it | 0.54 | 0.47 | 0.37 | better than v1, still below fixed chunks (gained 3, lost 8); not adopted |
| Form-type cue | 10-Q / 10-K / 8-K words, hard or soft (corpus-wide) | 0.55 | 0.44 | 0.37 | no effect |
| Form-type cue + 10-K default | hard / soft (corpus-wide) | 0.53 / 0.54 | 0.43 / 0.44 | 0.36 / 0.37 | worse |
| Latest filing when no year | corpus-wide | 0.55 | 0.45 | 0.38 | gained 1, lost 1; off by default |

Prompt experiment (corpus-wide, dev, judged): labelling each excerpt with its filing (`[3M 10-K, fiscal 2022,
page 42]`) left accuracy at 32% but moved answers from "not found" (40% to 35%) to wrong (28% to 33%). Not adopted.

## Installation and quick start

Requirements: Python 3.14, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com) running locally
(`qwen3:8b` is about 5 GB). Run commands from the repository root; data paths are relative to it.

```bash
git clone https://github.com/ShrishailPatil-3657/sec-rag-analyst.git
cd sec-rag-analyst
uv sync

# FinanceBench questions and PDFs (not redistributed here)
git clone https://github.com/patronus-ai/financebench.git data/financebench

# local LLM
ollama pull qwen3:8b

# extract, chunk and embed one filing, then ask a question about it
uv run python scripts/extract_pages.py LOCKHEEDMARTIN_2021_10K
uv run python scripts/chunk_pages.py LOCKHEEDMARTIN_2021_10K
uv run python scripts/ask.py "What is Lockheed Martin's FY2021 net working capital?" LOCKHEEDMARTIN_2021_10K --chunks
```

The embedding model (`BAAI/bge-small-en-v1.5`) downloads on first use. `--chunks` prints the retrieved excerpts.

Run the checks:

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

Unit tests need neither the dataset, the models nor Ollama; the two tests that read FinanceBench files are skipped
when `data/financebench` is absent.

## Example

FinanceBench question `financebench_id_03031` (dev split), from the stored baseline run
`20261117-125715-dev` (in-filing search over `LOCKHEEDMARTIN_2021_10K`):

> **Question:** What is Lockheed Martin's FY2021 net working capital? Define net working capital as total current
> assets less total current liabilities. Answer in USD millions. Respond to the question by assuming the
> perspective of an investment analyst who can only use the details shown within the balance sheet.
>
> **Answer:** Lockheed Martin's FY2021 net working capital is calculated as total current assets ($19,815 million)
> less total current liabilities ($13,997 million), resulting in $5,818 million (page 68).
>
> **Pages given to the model:** 68, 77, 69, 40, 67 (PDF page numbers, 1-based). **Gold:** $5,818, page 68.
> **Judge:** correct, evidence in context.

Most answers are not this clean: see [Limitations](#limitations-and-failure-analysis).

## Reproducing the benchmark

```bash
# 1. prepare every filing used by the questions (pages, chunks, embeddings into data/processed/)
uv run python scripts/prep_corpus.py dev
uv run python scripts/prep_corpus.py held_out

# 2. baseline: retrieve, answer and save one line per question (resumable with --resume RUN_FILE)
uv run python scripts/run_eval.py dev
uv run python scripts/judge_run.py data/processed/runs/<run_id>.jsonl
uv run python scripts/report.py data/processed/runs/<run_id>.judged.jsonl

# 3. retrieval ablations (retrieval only, no LLM)
uv run python scripts/run_eval.py dev --no-llm --retriever bm25
uv run python scripts/run_eval.py dev --no-llm --retriever hybrid --weights 3,1
uv run python scripts/run_eval.py dev --no-llm --rerank 30 [--merge]
uv run python scripts/candidate_recall.py dev
uv run python scripts/chunk_sweep.py 500,100 1000,200 1500,300 2000,400
uv run python scripts/extraction_compare.py

# 4. corpus-wide search: filter rows (retrieval only), then answer accuracy
uv run python scripts/corpus_eval.py dev
uv run python scripts/run_eval.py dev --corpus [--label-filings]
```

The split in `data/eval/split.json` is fixed; do not regenerate it. Answers can differ slightly between runs and
Ollama versions even at temperature 0 (about ±3 questions on dev were observed); see
[docs/evaluation.md](docs/evaluation.md).

## Repository structure

```
src/sec_rag_analyst/
  prep.py        PDF -> pages (pypdf or PyMuPDF layout) -> chunks
  retrieval.py   embedding model, per-filing index, dense search
  hybrid.py      BM25, dense ranking, Reciprocal Rank Fusion
  rerank.py      cross-encoder reranking
  corpus.py      corpus-wide index and metadata filter (company, year, form type)
  generation.py  prompt construction and the Ollama call
  judge.py       LLM judge and rule-based abstention detection
  metrics.py     Hit@k, full recall, MRR
  split.py       stratified dev / held-out split
scripts/         command-line entry points: data prep, ask, eval runs, judge, reports
tests/           unit tests (pytest)
data/eval/       fixed split and human grades (see data/eval/README.md)
docs/            experiment log, evaluation setup, judge, error analysis, concepts
```

## Limitations and failure analysis

- **Retrieval misses 4 in 10 gold pages.** Statement tables embed weakly, questions use different words than the
  filing ("capital expenditure" vs "Purchases of property, plant and equipment"), and boilerplate pages crowd
  the top 5.
- **A page hit is not a chunk hit.** Ratio questions often get the right page but not the chunk with one of the
  needed numbers.
- **Fixed-size chunking cuts tables** and separates numbers from their row labels.
- **Generation errors:** wrong column or units (thousands read as millions), components instead of the total,
  and confident answers from fragments that should have been "not found".
- **Judge limits:** a local 8B model judging the same model family, calibrated on 22 human-graded items in total;
  one known rounding miss. Citation correctness is not scored.
- **Small benchmark:** 50 held-out questions, so one question is 2 points. Corpus-wide search covers the 84
  filings that have questions, not all 368 PDFs, and the company aliases were collected from dev questions.
- **Not production code:** a CLI and batch scripts, an in-memory index, no service layer.

Details and per-question cases: [docs/error-analysis.md](docs/error-analysis.md).

## Future work

Not implemented; candidates driven by the failures above:

- Structure-aware chunking that keeps table rows with their labels, built on the PyMuPDF layout text.
- Query rewriting for concept and acronym questions, and multi-step retrieval for ratio questions that need
  numbers from several statements.
- A calculator tool so arithmetic is not left to the 8B model.
- Citation checking (does the cited page contain the stated value) and a stronger, independent judge.
- A final run with a larger hosted model to separate model capacity from retrieval quality.

## References and dataset attribution

- **FinanceBench:** Islam, P., Kannappan, A., Kiela, D., Qian, R., Scherrer, N., Vidgen, B. *FinanceBench: A New
  Benchmark for Financial Question Answering.* arXiv:2311.11944, 2023. Data from
  [patronus-ai/financebench](https://github.com/patronus-ai/financebench), used under its terms and not
  redistributed in this repository.
- **Embeddings and reranker:** [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5),
  [BAAI/bge-reranker-base](https://huggingface.co/BAAI/bge-reranker-base) via sentence-transformers.
- **Generator and judge:** Qwen3 8B served by [Ollama](https://ollama.com).
- **BM25:** [rank-bm25](https://github.com/dorianbrown/rank_bm25). **RRF:** Cormack, Clarke and Büttcher,
  *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR 2009.
- **PDF parsing:** [pypdf](https://github.com/py-pdf/pypdf), [PyMuPDF](https://github.com/pymupdf/PyMuPDF).

## License

The code in this repository is released under the [MIT License](LICENSE). FinanceBench data, the models and the
libraries listed above keep their own licenses. In particular, PyMuPDF is AGPL-3.0, which applies when the
layout-aware extraction path that uses it is redistributed.
