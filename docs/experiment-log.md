# Experiment log

Every experiment in order, including the ones that did not help. One change per entry. The README tables are
built from this log.

Each entry: date, what changed and why, the command, the numbers, what was gained and lost per question,
and what still fails. Unless stated otherwise, numbers are on the **dev** split (100 questions), and the
held-out split (50 questions) is used once per stage. With 100 questions one question is 1 point; with 50 it
is 2 points. Differences of a few points are within noise.

Earlier experiments (baseline, judge fixes, BM25 / hybrid, reranker, chunk size) are in section 1. Section 2
starts at text extraction and corpus-wide search. Hand analysis of the baseline is in
[error-analysis.md](error-analysis.md).

Metrics (retrieval only, top 5): **hit** = share of questions with at least one gold page in the top 5;
**full recall** = all gold pages in the top 5; **MRR** = 1 / rank of the first gold page, averaged.

Answer metrics (LLM judge, see [judge.md](judge.md)): **correct / wrong (incorrect) / not found** add up to
100%. **Supported** (also "evidence in context") = the judge found that the retrieved excerpts contain enough
evidence to derive the *gold* answer. It is a context-sufficiency measure, not a check that the generated answer
is faithful to the excerpts.

---

# 1. In-filing experiments (the question's filing is given)

## 2026-11-17 / 11-24 · Baseline

Fixed 1,000-character chunks with 200 overlap (pypdf text), `BAAI/bge-small-en-v1.5` dense retrieval, top 5,
`qwen3:8b` via Ollama at temperature 0. Judged with the frozen LLM judge (see [judge.md](judge.md)). Runs
`20261117-125715-dev` and `20261124-224241-held_out` (held-out run once).

| Run | Questions | Hit@5 | Full recall | MRR | Correct | Incorrect | Not found | Supported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 100 | 0.57 | 0.46 | 0.40 | 31% | 32% | 37% | 33% |
| held-out | 50 | 0.56 | 0.52 | 0.42 | 30% | 34% | 36% | 34% |

- By question type (accuracy, dev / held-out): domain-relevant 30% / 18%, metrics-generated 24% / 35%,
  novel-generated 38% / 38%. Metrics-generated has the most wrong answers on dev (42% incorrect);
  domain-relevant has the most abstentions (45% on dev) and the lowest hit rate (0.39 on dev).
- Failure types (dev / held-out): gold page missed 39 / 19, correct 27 / 12, right page but wrong answer 20 / 9,
  right page but abstained 10 / 7, correct without the gold page 4 / 3.
- When the gold page was retrieved, the answer was correct 47% of the time on dev (27 of 57). When it was missed,
  9% (4 of 43), and 27 of those 43 were abstentions.

## 2026-11-25 · Judge fix: abstentions in other words

`not_found` used to be detected by the exact phrase only, so answers such as "Therefore, it is not possible to
determine..." were judged on content. `is_not_found` now also checks the last two sentences for conclusion
phrases. Saved verdicts were recomputed with `scripts/rescore_abstentions.py` (no new LLM calls; judge prompt
unchanged). The baseline numbers above are the corrected ones. Before the fix: dev 32 / 36 / 32 and held-out
30 / 38 / 32 (correct / incorrect / not found). Details in [judge.md](judge.md).

## 2026-11-25 / 11-27 · BM25, hybrid (RRF) and cross-encoder reranking

Retrieval only, dev, top 5. `uv run python scripts/run_eval.py dev --no-llm --retriever ...`

| Technique | Config | Hit@5 | Full recall | MRR |
| --- | --- | --- | --- | --- |
| **Dense (baseline)** | bge-small-en-v1.5 | **0.57** | **0.46** | **0.40** |
| BM25 | plain tokens | 0.24 | 0.23 | 0.17 |
| BM25 | stopwords removed | 0.32 | 0.30 | 0.23 |
| Hybrid (RRF) | 1:1, plain tokens | 0.38 | 0.34 | 0.26 |
| Hybrid (RRF) | 1:1, stopwords removed | 0.53 | 0.44 | 0.37 |
| Rerank | dense top 30, bge-reranker-base | 0.51 | 0.45 | 0.27 |
| Rerank | hybrid 3:1 top 30, bge-reranker-base | 0.50 | 0.43 | 0.27 |
| Rerank merged with dense (RRF) | dense top 30, equal weights | 0.54 | 0.46 | 0.38 |

Share of questions with a gold page in the top N chunks (`scripts/candidate_recall.py dev`):

| Retriever | top 5 | top 10 | top 20 | top 30 | top 50 |
| --- | --- | --- | --- | --- | --- |
| dense | 0.57 | 0.64 | 0.74 | 0.81 | 0.86 |
| BM25 | 0.32 | 0.41 | 0.59 | 0.62 | 0.71 |
| hybrid 1:1 | 0.53 | 0.65 | 0.74 | 0.79 | 0.84 |
| hybrid 2:1 (dense:BM25) | 0.54 | 0.68 | 0.78 | 0.82 | 0.86 |
| hybrid 3:1 | 0.55 | 0.70 | 0.79 | 0.82 | 0.86 |

**Findings**
- BM25 alone is much weaker than dense. Removing stopwords helped but did not close the gap.
- Weighted hybrid never beat dense at top 5. It was a few questions ahead at top 10 and 20, level by top 30.
- The reranker moved the first correct result lower (MRR 0.40 to 0.27). Per question against dense it gained 8
  and lost 14; merged with the dense order it gained 4 and lost 7.
- Reranking took about 1 second per question (not benchmarked formally); the other retrievers take a fraction of that.
- Untested hypotheses: BM25 suffers from vocabulary mismatch ("capital expenditure" vs "Purchases of property,
  plant and equipment") and acronyms absent from the filing; the general-purpose reranker may prefer prose about
  a topic over the table holding the number. Checked and ruled out: reversed scores and truncated inputs.

**Decision:** keep dense retrieval.

## 2026-11-27 / 11-28 · Chunk size sweep

Dense, dev, top 5, retrieval only, overlap 20% of size. `uv run python scripts/chunk_sweep.py 500,100 1000,200 1500,300 2000,400`

| Size / overlap (characters) | Chunks (64 filings) | Over 512 tokens | Hit@5 | Full recall | MRR |
| --- | --- | --- | --- | --- | --- |
| 500 / 100 | 84,075 | 0 | 0.52 | 0.45 | 0.40 |
| **1,000 / 200 (baseline)** | 43,240 | 11 | **0.57** | 0.46 | **0.40** |
| 1,500 / 300 | 30,504 | 128 (0.4%) | 0.57 | 0.47 | 0.38 |
| 2,000 / 400 | 23,947 | 1,092 (4.6%) | 0.56 | 0.45 | 0.38 |

- No size beat the baseline. Per question against it: 500 gained 5 / lost 10, 1,500 gained 7 / lost 7,
  2,000 gained 6 / lost 7. Only 500 looks somewhat worse.
- bge-small reads at most 512 tokens and silently truncates the rest (up to 4.6% of chunks at 2,000 characters).
- Answer accuracy was not measured for this sweep.

**Decision:** keep 1,000 / 200.

---

# 2. Text extraction and corpus-wide search

## 2026-12-12 · Text extraction: pypdf vs PyMuPDF layout text (in-filing)

**Change:** page text from PyMuPDF in layout mode, tidied by `clean_layout_text` in `prep.py` so table rows
read "label | value | value". Chunking, model and search unchanged (1,000 / 200, bge-small, in-filing, top 5).
`uv run python scripts/extraction_compare.py`. The run finished earlier on 2026-12-12; the numbers below were
recomputed from `data/processed/runs/extract-layout-dev.jsonl` when this entry was written.

| Extraction | Hit | Full recall | MRR | Gained / lost vs pypdf |
| --- | --- | --- | --- | --- |
| pypdf (baseline) | 0.57 | 0.46 | 0.40 | |
| PyMuPDF layout + cleaning | **0.59** | 0.49 | 0.43 | 5 / 3 |

**Reading:** a small gain on all three metrics, but +2 questions on 100 is within luck. Not yet adopted: the
corpus-wide entries below still use pypdf text. Answer accuracy not measured.

## 2026-12-12 · Corpus-wide search: baseline and company + year filter

**Why:** The experiments above told the retriever which filing to search. A real user does not. This measures how
much is lost when the system must find the filing itself, and how much a rule-based metadata filter
(company name or alias, latest year mentioned) wins back.

**Setup:** 84 filings that have FinanceBench questions, 53,851 chunks (1,000 / 200), bge-small, dense top 5.
Dev split (100 questions). `uv run python scripts/corpus_eval.py dev`

| Row | Searches | Hit | Full recall | MRR | Right filing in top 5 | Filter kept gold | Lost vs in_filing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| in_filing | the question's filing (ceiling) | 0.57 | 0.46 | 0.40 | 1.00 | 1.00 | |
| corpus | all 84 filings | 0.37 | 0.33 | 0.22 | 0.79 | 1.00 | 20 |
| company | filings of the named company | 0.41 | 0.36 | 0.28 | 0.92 | 1.00 | 16 |
| company_year | ... and the latest year named | 0.52 | 0.42 | 0.36 | 0.98 | 1.00 | 5 |

**Findings**
- The year filter adds far more than the company filter (+0.11 vs +0.04). Wrong-year retrieval is the main
  cost of corpus-wide search: filings of one company from different years use nearly the same words.
- The filter never discarded the right filing (kept gold = 1.00). All 5 lost questions came from the filter
  keeping **more than one** filing. Checked by hand with `scripts/lost_questions.py`:

| Question | Cause |
| --- | --- |
| AMD cash flow "FY22" | Year written short; regex only knew `20xx` |
| AMD operating margin "FY22" | Same |
| 3M dividend trend | No year in the question |
| Verizon retirees "as of FY 2021 ... in 2024" | Latest year (2024, a forecast) had no filing, so the year was dropped entirely |
| J&J discontinued segment | Same-year sibling: Q2 earnings release outranked the 8-K |

- The hypothesis before looking ("mostly sibling filings") was wrong: only 1 of 5 was.

## 2026-12-12 · Fix 1: short fiscal years ("FY22" → 2022)

**Change:** in `pick_filings`, also read two digits after "FY" (optional space, any case) as 20xx. A bare two-digit
number is not a year ("18%" stays a percentage). Tests in `tests/test_corpus.py`.
**Why general, not dev-tuned:** 10 of all 150 FinanceBench questions write the year this way.
**Prediction (author, before the run):** AMD questions 1 and 2 come back, hit 0.54. **Result: exactly that.**

| Row | Hit | Full recall | MRR | Right filing in top 5 | Gained / lost vs in_filing |
| --- | --- | --- | --- | --- | --- |
| company_year, before | 0.52 | 0.42 | 0.36 | 0.98 | 0 / 5 |
| company_year, + short years | **0.54** | 0.44 | 0.37 | 0.99 | 0 / 3 |

## 2026-12-12 · Fix 2: fall back to an earlier mentioned year

**Change:** use the latest mentioned year **that has a filing** for that company, instead of dropping the year
filter when the latest year has none.
**Limit:** it does not help when the wrong year also has a filing (for example "as of FY2021 ... in 2022" when a
2022 filing exists). That would need the "as of" phrasing to be understood.

| Row | Hit | Full recall | MRR | Right filing in top 5 | Gained / lost vs in_filing |
| --- | --- | --- | --- | --- | --- |
| company_year, + short years | 0.54 | 0.44 | 0.37 | 0.99 | 0 / 3 |
| company_year, + year fallback | **0.55** | 0.44 | 0.37 | 0.99 | 0 / 2 |

**Still lost (2):** 3M dividend trend (no year; three 3M filings compete) and J&J (same-year 8-K vs earnings
release). Both are about choosing between filings of one company, which form type or document routing might
address. Held-out not run yet.

## 2026-12-12 · Held-out check of the corpus-wide filter (run once)

Same setup, held-out split (50 questions, never used for tuning; one question = 0.02).
`uv run python scripts/corpus_eval.py held_out`. Includes both fixes above.

| Row | Hit | Full recall | MRR | Right filing in top 5 | Filter kept gold | Lost vs in_filing |
| --- | --- | --- | --- | --- | --- | --- |
| in_filing (ceiling) | 0.56 | 0.52 | 0.42 | 1.00 | 1.00 | |
| corpus | 0.38 | 0.28 | 0.23 | 0.68 | 1.00 | 9 |
| company | 0.44 | 0.34 | 0.25 | 0.86 | 1.00 | 6 |
| company_year | **0.48** | 0.44 | 0.37 | 0.90 | **0.98** | 4 |

**Findings**
- The pattern carries over: no filter < company < company + year < ceiling.
- The gap to the ceiling is larger than on dev (0.08 vs 0.02). Part of that is dev tuning: the two fixes were
  found by reading dev failures. Part is the small sample: 4 questions on 50.
- **New failure:** on held-out the filter threw away the right filing once (kept gold 0.98). On dev this never
  happened, so dev hid this failure type.
- Held-out failures were not opened, to keep the split clean for later comparisons.

## 2026-12-12 · Fix 3 (option C): no year named → company's latest filing

**Change:** new switch `latest_if_no_year` in `pick_filings`. When a company is found and the question names no
year, search only that company's filings from its latest `doc_period`. Not applied without a company, and a
named year with no filing is not replaced. New eval row `latest_default`; `company_year` is unchanged.
**Why:** the 3M dividend question names no year, and its answer is in 3M's newest filing. Users who give no
year usually mean "now". (The alternative, asking the user which year, cannot be scored on single-turn
FinanceBench; left for a future agent with query rewriting.)

| Row | Hit | Full recall | MRR | Right filing in top 5 | Filter kept gold | Lost vs in_filing |
| --- | --- | --- | --- | --- | --- | --- |
| company_year | 0.55 | 0.44 | 0.37 | 0.99 | 1.00 | 2 |
| latest_default | 0.55 | 0.45 | 0.38 | 0.97 | 0.98 | 2 |

**Per question** (the 6 dev questions whose filings changed): gained 1, lost 1.
- Gained: 3M dividend trend (the target).
- Lost: Pfizer "three companies acquired ... mentioned in this **10K** report": the latest Pfizer filing is a
  10-Q, so the right filing (2021 10-K) was thrown away. The question named the form type, and the rule ignored it.
- Filter discarded gold but the question was a miss anyway: Best Buy "are gross margins **historically**
  consistent": gold is the 2023 10-K, latest is a 2024 10-Q.
- Unchanged: Amcor, Boeing, Pfizer Q2 2023.

**Reading:** no net gain on dev. "Latest" is a fair guess for current-state questions, but wrong when the
question points elsewhere: a named form type ("10K report") or a history word ("historically"). This is the
form-type problem again, now seen in 3 dev questions (J&J, Pfizer, Best Buy).
**Status:** not adopted; `latest_if_no_year` defaults to off. Held-out not run for this change.

**Noticed, not fixed:** "Q22023" (quarter + year with no space) is not read as 2023, because the full-year
regex requires no digit just before "2023". It happened not to matter here.

## 2026-12-15 · Fix 4: form-type filter (hard vs soft, with and without a 10-K default)

**Change:** `detect_form_type` reads explicit cues: Q1-Q3 or "quarter" → 10-Q, "10-K" / "10K" / "annual" →
10-K, "8-K" / "8K" → 8-K (first match wins; Q4 is not a cue, since no 10-Q is filed for Q4). Two switches on
top of company_year, four rows:
- **hard** (`narrow_by_form`): keep only filings of that type (never empties the list).
- **soft** (`form_bonus`): keep every filing, add +0.05 to the similarity of chunks of that type. The bonus was
  fixed before any run and not tuned.
- **10k** variants: with no cue, prefer the 10-K (76 of 100 dev answers come from a 10-K).

| Row | Hit | Full recall | MRR | Right filing in top 5 | Filter kept gold | Lost vs in_filing |
| --- | --- | --- | --- | --- | --- | --- |
| company_year | 0.55 | 0.44 | 0.37 | 0.99 | 1.00 | 2 |
| cues_hard | 0.55 | 0.44 | 0.37 | 0.99 | 1.00 | 2 |
| cues_soft | 0.55 | 0.44 | 0.37 | 0.99 | 1.00 | 2 |
| cues_10k_hard | 0.53 | 0.43 | 0.36 | 0.92 | 0.93 | 4 |
| cues_10k_soft | 0.54 | 0.44 | 0.37 | 0.95 | 1.00 | 3 |

**Findings**
- **Cues alone: no effect.** 14 dev questions have a cue, but only 4 of them still had more than one filing
  after the company + year filter, and those 4 were already right or still wrong either way. The year usually
  narrows the search to one filing already ("Q2 2023" → the only 2023 filing).
- **The 10-K default hurts**, hard more than soft, as expected. Both losses are fiscal-year questions whose
  answer is in a **Q4 earnings release**, not the 10-K: MGM "worst region in FY2022" (lost in both) and Ulta
  "SG&A reduction in FY2023" (hard only). Hard also threw the right filing away 7 times (kept gold 0.93); soft
  never did.
- Soft loses less than hard when the guess is wrong, which is the expected trade-off, now measured.
- The 2 remaining lost questions (3M: no year; J&J: date only) have no cue, so no form rule can reach them.

**Status:** not adopted; the code is kept with every switch off. On dev, choosing between
filings is nearly solved (0.55 vs a 0.57 ceiling); the larger gaps are the ceiling itself and the answer stage.

## 2026-12-15 · Corpus-wide answer accuracy (option A: prompt unchanged)

**Change:** `run_eval.py --corpus`: retrieval is the company + year filter over 84 filings (form-type and
latest-filing switches off). Prompt, model (qwen3:8b), judge and top 5 unchanged. Checked before the run:
retrieval-only reproduces in-filing 0.57 and corpus-wide 0.55.
**Baseline to compare (in-filing, dev):** 31% correct, 32% wrong, 37% not found (run 20261117-125715-dev,
after the abstention fix). Correction: the comparison numbers quoted before the run were 32 / 36 / 32, which are from *before* the
abstention fix (a stale report.txt). The prediction below was made against those.
**Author's prediction (before the run):** 28-30% correct, 38% wrong, 32-34% not found. Reason given: when the right chunk is
missing, accuracy suffers more than the hit rate shows.

**Result** (run 20261215-153228-dev-corpus, judged with the same frozen judge):

| Setup | Hit | Correct | Wrong | Not found | Supported |
| --- | --- | --- | --- | --- | --- |
| In-filing (right filing given) | 0.57 | 31% | 32% | 37% | 33% |
| Corpus-wide, company + year filter | 0.55 | **32%** | **28%** | **40%** | 33% |
| Author's prediction | | 28-30% | 38% | 32-34% | |

**Per question:** 92 of 100 verdicts unchanged. Of the 8 that changed:
- **3 are noise.** Same 5 chunks in both runs, but the model worded its answer differently and the verdict
  flipped (Kraft Heinz and Amazon wrong → correct, Adobe not found → wrong).
- **5 come from corpus-wide search** (different chunks):
  - correct → not found: PepsiCo (Q1 earnings release crowded the 8-K), J&J 2023 (the known lost question).
  - wrong → not found: Best Buy (chunks from 4 filings), Pfizer (2021 10-K mixed with the Q2 2023 10-Q).
  - wrong → correct: J&J 2022 (Q4 earnings release + 10-K together).

**Findings**
- **Accuracy did not drop: 32% vs 31%, within noise.** Searching all filings with the filter costs nothing
  measurable in correct answers on dev.
- **Mixed filings make the model abstain rather than guess.** Wrong answers fell (32 → 28) and "not found" rose
  (37 → 40). With conflicting excerpts the model said "not found", the behaviour the project prefers to a guess.
  The prediction expected more wrong answers; the model reacted with abstentions instead.
- **Run-to-run noise exists.** With identical chunks and temperature 0, 14 of 79 answers were worded
  differently and 3 verdicts flipped. Likely cause: qwen3:8b was re-pulled on 2026-12-01 (after the baseline run),
  and/or an Ollama update. Differences of about ±3 questions on dev are not evidence of anything.
- **The "Q22023" gap mattered once:** Pfizer's question writes "Q22023", the year was not read, so both Pfizer
  filings were searched (2 of the 5 corpus-caused changes involve unparsed or mixed years).

**Next:** option B (label each excerpt with company, form type and fiscal year), compared against this run,
especially on the 20 dev questions whose top 5 mixes filings.

## 2026-12-15 · Option B: label each excerpt with its filing

**Author's prediction (before the run):** 33% correct (option A: 32 / 28 / 40). Made before the run.

**Change:** `run_eval.py --corpus --label-filings`. Each excerpt is labelled `[3M 10-K, fiscal 2022, page 42]`
(`filing_label` in `generation.py`), and the rules say the excerpts may come from several filings and to use the
one the question asks about. Retrieval identical to option A (hit 0.55). Judge unchanged.
Run 20261215-162312-dev-corpus-labels.

| Prompt | Correct | Wrong | Not found | Supported |
| --- | --- | --- | --- | --- |
| A: page labels only | 32% | 28% | 40% | 33% |
| **B: filing labels** | **32%** | **33%** | **35%** | 34% |
| Author's prediction | 33% | | | |

**On the 20 questions whose top 5 mixes filings** (the target): A 9 correct / 1 wrong / 10 not found;
B 8 / 3 / 9. No help; slightly worse (JPMorgan Q2 2022 and MGM FY2022 became wrong).
**On the other 80** (one filing only, so labels add no information): only 19 of 80 answers were word-for-word
the same, and verdicts moved from "not found" to answers: A 23 / 27 / 30, B 24 / 30 / 26.

**Findings**
- **Correct answers did not change (32%).** The labels did not help the model pick the right filing.
- **The model became more willing to answer, not more accurate.** 5 abstentions turned into answers, and most
  of them were wrong. The project prefers "not found" to a guess, so B is worse on what matters.
- **A prompt change touches every question, not only the targeted ones.** The rules sentence changed
  behaviour on the 80 single-filing questions too. A small model is sensitive to wording, so any prompt
  experiment has to be judged on all questions.
- 12 verdicts changed against about 3 from pure noise, so the shift in behaviour is real; the shift in
  correct answers (0) is not.

**Decision (recommended):** keep option A (no labels) as the default; keep `--label-filings` as a switch.
Filing labels may still be needed for clear citations in the demo, where the judge is not the measure.

## 2026-12-20 · Table-aware chunking on layout text (in-filing)

**Change:** `make_table_chunks` in `prep.py`, on the same PyMuPDF layout pages as the extraction entry above.
A line with " | " is a table row; two or more consecutive rows form a table block, anything else is prose.
Prose uses the 1,000 / 200 window as before. A table block is packed row by row up to 1,000 characters, never
cutting a row, and every table chunk starts with a header: the last prose line before the table (its title)
plus the table's first row (usually the column years). Search, model, top 5 and the dev split are unchanged.
`uv run python scripts/table_chunk_compare.py`, compared with `extract-layout-dev.jsonl` (layout text, fixed
1,000 / 200 chunks).

**First attempt was invalid (kept for the record):** hit 0.26, gained 3, lost 36. A check of coverage found 446
of 4,772 lines of one filing (Lockheed 2021) in no chunk. Cause: a one-row "table" left no rows after its header
row and vanished, and short prose blocks were dropped by the tail rule of `window()`. Both fixed, two tests added
(a one-line table counts as prose; no page line is lost). After the fix, 26 of 17,615 lines in four filings are
not found whole, all very long lines cut at a window boundary, as with fixed chunks.

| Chunking (layout text) | Hit | Full recall | MRR | Chunks / median length |
| --- | --- | --- | --- | --- |
| Fixed 1,000 / 200 | 0.59 | 0.49 | 0.43 | 43,111 / 1,000 chars |
| Table-aware | 0.48 | 0.38 | 0.32 | 63,368 / 624 chars |

Gained 3, lost 14 questions (gained 00494 00724 10136; lost 00566 00684 01482 01488 01936 02024 02049 04103
04171 06655 08286 10285 00299 00591).

**Reading:** clearly worse, by more than noise. Lost cases are mostly statement questions (Verizon balance sheet,
Boeing balance sheet, Amazon income statement): the gold page fell out of the top 5. Two things changed at once:
table boundaries and chunk length (47% more chunks, median 624 characters instead of 1,000), so this run cannot
separate them. Hypotheses, not tested: shorter chunks carry less context, and a repeated title line makes the
chunks of different tables look alike. Wrapped row labels (no " | " on the first line) also split tables.

**Status:** not adopted; code and tests kept, not used by any pipeline. Answer accuracy not measured. A fair
next test would pad chunks to a similar length, or add the header only to the retrieval text.

## 2026-12-22 · Table-aware chunking v2: title and intro sentence kept with the table (in-filing)

**Change:** v1 (above) kept only the last prose line before a table, which cut the title and intro sentence
("Note 7. Debt / Outstanding long-term debt obligations as of December 31, 2022 and 2021 are as follows:") away
from the numbers. v2 starts every table chunk with up to 300 characters of the prose just before the table
(`context_lines`), then the table's first row, then whole rows packed to 1,000 characters. The 300 was fixed before
the run and not tuned. `uv run python scripts/table_chunk_compare.py v2`, same layout pages, same dev split, same
baseline (`extract-layout-dev.jsonl`).

| Chunking (layout text) | Hit | Full recall | MRR | Chunks |
| --- | --- | --- | --- | --- |
| Fixed 1,000 / 200 | **0.59** | 0.49 | 0.43 | 43,111 |
| Table-aware v1 (last prose line) | 0.48 | 0.38 | 0.32 | 63,368 |
| Table-aware v2 (300 chars of prose) | 0.54 | 0.47 | 0.37 | 63,592 |

Gained 3, lost 8 against fixed chunks (gained 00494 04302 10136; lost 00299 01482 01488 02024 02416 02419 04103
06655).

**Reading:** the diagnosis from v1 held for the cases it was based on: Verizon balance-sheet debt (00566), Boeing
balance sheet (10285) and Amazon (08286) are no longer lost. Of the 14 questions v1 lost, v2 recovers 8 and
still loses 6 (00299 01482 01488 02024 04103 06655); it also loses 2 new ones (02416, 02419). Net: 0.48 to 0.54.
It still does not beat plain fixed chunks (0.54 vs 0.59, 8 lost vs 3 gained). The remaining misses include ratio questions that need
several pages (General Mills 04103, Amazon 06655), which no chunking of a single table can fix.

**Status:** not adopted. Fixed 1,000 / 200 chunks stay as the baseline. Code and tests are kept, off by default.
No further tuning: three chunking changes (size sweep, v1, v2) have now each failed to beat the baseline by more
than noise, and the larger gaps are elsewhere (the answer stage, multi-page questions). Answer accuracy was not
measured for either table variant.

## 2026-12-28 · Double-check: significance, BM25 tokenizer, and published results

Why: every retrieval upgrade tied with or lost to plain dense search, so this entry checks whether that is a
mistake in our setup or a property of the benchmark. No pipeline changed.

### 1. Which differences are bigger than chance?

`uv run python scripts/significance.py`. Paired over the same 100 dev questions: exact two-sided sign test on the
questions where the runs disagree, and a bootstrap 95% interval for the hit-rate difference. The dense baseline's
own interval is **0.47 to 0.67**: with 100 questions, one hit rate is only known to about ±10 points.

| Comparison (Hit@5) | Base | New | Gained / lost | p | 95% CI of difference |
| --- | --- | --- | --- | --- | --- |
| BM25 vs dense | 0.57 | 0.32 | 9 / 34 | <0.001 | −0.37 to −0.13 |
| Hybrid RRF 1:1 vs dense | 0.57 | 0.53 | 11 / 15 | 0.56 | −0.14 to +0.06 |
| Rerank (dense top 30) vs dense | 0.57 | 0.51 | 8 / 14 | 0.29 | −0.15 to +0.03 |
| Chunks 500 / 100 vs 1,000 / 200 | 0.57 | 0.52 | 5 / 10 | 0.30 | −0.12 to +0.03 |
| PyMuPDF layout text vs pypdf | 0.57 | 0.59 | 5 / 3 | 0.73 | −0.03 to +0.08 |
| Table-aware v1 vs fixed (layout) | 0.59 | 0.48 | 3 / 14 | 0.013 | −0.19 to −0.03 |
| Table-aware v2 vs fixed (layout) | 0.59 | 0.54 | 3 / 8 | 0.23 | −0.12 to +0.01 |
| Corpus-wide, no filter vs company + year | 0.55 | 0.37 | 0 / 18 | <0.001 | −0.26 to −0.11 |

Only three differences are clearly real: BM25 alone is worse, table-aware v1 is worse, and the company + year
filter is better than no filter. Every other row, including the reranker, hybrid and layout text, is within noise:
"no gain" is the honest reading, not "worse".

### 2. Was BM25 weak because of our tokenizer?

`uv run --with nltk python scripts/bm25_check.py` (nltk only for this diagnostic).

| BM25 variant (in-filing, dev) | Hit@5 | Full recall | MRR |
| --- | --- | --- | --- |
| Ours: lowercase, stopwords removed | 0.32 | 0.30 | 0.23 |
| + Porter stemming ("increased" = "increase") | 0.37 | 0.33 | 0.25 |
| + stemming, numbers kept whole ("1,577" one token) | **0.42** | 0.34 | 0.28 |
| Hybrid RRF 1:1, dense + this BM25 | **0.58** | 0.48 | 0.42 |
| Hybrid RRF 3:1, dense + this BM25 | 0.55 | 0.45 | 0.40 |

- Partly yes: our BM25 was under-built, and a better tokenizer adds 10 points. It is still far below dense.
- With the better BM25, hybrid 1:1 reaches 0.58 against dense 0.57: a tie (gained 13, lost 12), no longer a loss.
  The two retrievers find different questions, but fusing them does not net out ahead.
- Vocabulary gap, measured: of a question's content words (stemmed, company name and digits removed), a median of
  only **32%** appear on its gold page, and for 72% of questions fewer than half do. Questions use analyst words
  ("capital intensive", "DPO"), filings use line-item words. That is why keyword search is weak here and why
  dense search, which matches meaning, holds up.
- Dense reproduced exactly (0.57, gained 0 / lost 0 against the stored run), so the setup is stable.

### 3. What published work found on FinanceBench

Different metrics, models and splits, so these are directions, not numbers to compare one to one.

- **financial-rag-lab** (github.com/ikram4748/financial-rag-lab, 150 FinanceBench questions, 45 configurations,
  bge-small, chosen on 50 dev questions, reported on 100): "Dense beat BM25, hybrid and reranking everywhere";
  hybrid with a bge-reranker-base recovered only part of the loss and stayed below dense. Company + year scope was
  the best scope; structure-aware chunking helped a little on average, but the best test configuration used page
  chunks. HyDE (search with an LLM-written hypothetical answer) was the one large gain: recall@5 44% to 60%,
  accuracy 47% to 61% (95% CI +5 to +23).
- **"RAG Components Are Not Independently Rankable"** (DocInsights 2026, full factorial over 5 benchmarks):
  adding BM25 (RRF) to a neural retriever lowered claim recall on FinanceBench by about 6 points, and no retriever
  improved under any chunker there; it helped on MultiHop-RAG, QMSum and TAT-QA. On FinanceBench, chunker changes
  were within about ±3 points. Rerankers helped everywhere, but these were recent ones (GTE, Qwen3, Nemotron
  rerankers: +4 to +11 points on FinanceBench), not bge-reranker-base.
- **kmuhwati/financebench-rag-retrieval** (GitHub): over all 84 filings, routing to the company's filings and a
  learned reranker with finance features (numeric density was its strongest signal) were what moved recall@5;
  RRF fusion alone did not surface the right page.

### Reading

- Our results match published work on this benchmark: dense beats BM25 and hybrid, chunking changes move little,
  and filtering to the right company and year is the one retrieval change that clearly helps.
- Two things we did were weaker than they could be: the BM25 tokenizer (fixed above: hybrid becomes a tie), and
  the reranker model (bge-reranker-base, 2023). Published gains came from newer rerankers, so our reranker result
  says "this model does not help", not "reranking does not help".
- Not tried yet, and supported by an observed failure (the 32% word overlap): **HyDE**, which targets exactly the
  vocabulary gap. A newer reranker is the second candidate.

**Status:** diagnostics only; no pipeline changed. The README table keeps the original BM25 and hybrid rows and
adds the two tokenizer rows.

## 2026-12-29 · Better BM25 tokenizer adopted as the default

**Change:** `hybrid.tokenize` now does lowercase, stopword removal, Porter stemming (nltk, now a project
dependency) and keeps numbers whole ("1,577" -> "1577"). The first tokenizer is kept as `tokenize_v1` so the older
runs can be reproduced, and `scripts/bm25_check.py` uses it as its "ours" row.

**Check:** the same numbers as the 2026-12-28 diagnostic, this time through the eval script
(`run_eval.py dev --no-llm`, inside the known filing):

| Run | Hit@5 | Full recall | MRR | File |
| --- | --- | --- | --- | --- |
| BM25 | 0.42 | 0.34 | 0.28 | `runs/20261229-182834-dev-bm25.jsonl` |
| Hybrid RRF 1:1 | 0.58 | 0.48 | 0.42 | `runs/20261229-182852-dev-hybrid.jsonl` |

**Decision:** dense stays the baseline retriever. Hybrid ties it (gained 13, lost 12, within noise), so the extra
component is not justified. Every later BM25 or hybrid run uses the new tokenizer. Tests: 96 passed.

## 2026-12-29 · HyDE (hypothetical document embeddings)

**Why:** the 2026-12-28 check found that a median of 32% of a question's content words appear on its gold page.
HyDE targets that gap. The paper was read before implementing (Gao et al., arXiv 2212.10496, sections 3-4).

**Setup (fixed before the run, as in the paper):** qwen3:8b writes 8 passages per question (temperature 0.7,
seeds 1-8, max 512 tokens) with the prompt in `hyde.PROMPT`. Each passage is embedded as a document, the question
as a query, and the search vector is the mean of the 9 vectors (paper eq. 8). Dev split, inside the known filing,
pypdf 1,000 / 200 chunks, bge-small-en-v1.5, top 5. Run: `scripts/hyde_eval.py dev`.

**Run problems:** two passages were aborted by Ollama with "token repeat limit reached" (sampling at 0.7 looped).
A first run had also hung for 5 minutes on what was most likely the same thing. Fix: a 512-token cap (the embedding
model reads no more) and a retry of the aborted passage with seed + 100. Both retries are in the run log.

| Variant | Hit@5 | Full recall | MRR | vs dense: gained / lost | p |
| --- | --- | --- | --- | --- | --- |
| Dense baseline | 0.57 | 0.46 | 0.40 | | |
| **8 passages + question (main)** | **0.82** | **0.74** | **0.59** | 31 / 6 | <0.001 |
| 8 passages only | 0.79 | 0.72 | 0.58 | 29 / 7 | <0.001 |
| 4 passages + question | 0.81 | 0.72 | 0.60 | 29 / 5 | <0.001 |
| 1 passage + question | 0.74 | 0.65 | 0.56 | 18 / 1 | <0.001 |
| 1 passage only | 0.70 | 0.64 | 0.52 | 25 / 12 | 0.047 |

The variants come from the same cached passages (`data/processed/hyde/passages-dev.jsonl`); only the main
config was declared in advance.

By question type (main config): domain-relevant 0.39 -> 0.73, novel-generated 0.56 -> 0.85,
metrics-generated 0.76 -> 0.88. The biggest gains are in the questions written in analyst language rather than
line-item language.

**Checks:**
- With no passages, the HyDE code reproduces the dense baseline exactly (0.57), so the comparison is fair.
- Leakage: of 52 questions whose gold answer holds a number (not a year, not in the question), a passage contained
  that number in only 3. The passages' figures are almost always wrong (Corning working capital: passage $2.2B,
  gold $831M; Best Buy operating cash flow: $10.1B vs $1.8B). The gain comes from wording: "current assets less
  current liabilities", "net cash provided by operating activities".
- Lost (6): 04103, 06655, 03473, 02987, 00585, 01912.

**Cost:** 8 LLM calls per question, about 45-60 seconds locally. The 1-passage version keeps most of the gain
(0.74) at about one-eighth of the cost.

**Comparison:** financial-rag-lab reported HyDE raising FinanceBench recall@5 from 44% to 60%. Our gain is larger
(+25 points). It is the same direction, with a different setup and metric.

**Status:** best retrieval result so far, dev only. Next: confirm on held-out (not yet run) and measure answer
accuracy end to end. Retrieval hits do not guarantee correct answers.

## 2026-12-29 · Newer reranker (bge-reranker-v2-m3), on dense and on HyDE candidates

**Why:** the November reranker (bge-reranker-base, 2023) lowered hit rate. Published FinanceBench gains came from
newer rerankers. Same setup as November: the top 30 candidates reranked, top 5 kept, max_length 512, dev split
inside the known filing. HyDE candidates use the cached passages (no LLM calls). Run:
`scripts/rerank_compare.py dev` -> `runs/rerank-compare-dev.json`.

| First stage (gold page in its top 30) | No rerank | bge-reranker-base | bge-reranker-v2-m3 |
| --- | --- | --- | --- |
| Dense (0.81) | 0.57 | 0.51 (gained 8, lost 14, p = 0.29) | 0.64 (gained 12, lost 5, p = 0.14) |
| HyDE (0.96) | **0.82** | 0.59 (gained 4, lost 27, p < 0.001) | 0.69 (gained 5, lost 18, p = 0.01) |

Full recall / MRR: dense + v2-m3 0.57 / 0.43; HyDE + v2-m3 0.64 / 0.46; HyDE alone 0.74 / 0.59.

**Reading:**
- The dense + bge-reranker-base cell reproduces November's run exactly (0.51, 8 / 14), so the setups match.
- The newer model is clearly better than the old one (0.64 vs 0.51 on the same candidates). Against dense alone
  it is +7 points, but that is not significant on 100 questions.
- On HyDE candidates both rerankers hurt. A likely reason (not separately tested): the reranker scores the
  *original question* against each chunk, so it brings back the question-vs-filing wording gap that HyDE had
  closed. HyDE already puts the gold page in the top 30 for 96% of questions, and its own order is better than
  the reranker's.

**Decision:** no reranker in the pipeline. Retrieval config going forward: HyDE (8 passages + question). The held-out
confirmation of HyDE is still pending.

## 2026-12-30 · HyDE on held-out: the dev gain mostly does not carry over

**Run:** `scripts/hyde_eval.py held_out` -> `runs/hyde-held_out.jsonl` (50 questions, run once, same setup as dev).

| Variant | Hit@5 | Full recall | MRR | vs dense: gained / lost | p |
| --- | --- | --- | --- | --- | --- |
| Dense baseline | 0.56 | | 0.42 | | |
| **8 passages + question (main)** | **0.60** | **0.54** | **0.46** | 9 / 7 | 0.80 |
| 8 passages only | 0.60 | 0.54 | 0.45 | 10 / 8 | 0.82 |
| 4 passages + question | 0.62 | 0.54 | 0.48 | 9 / 6 | 0.61 |
| 1 passage + question | 0.68 | 0.58 | 0.51 | 6 / 0 | 0.03 |
| 1 passage only | 0.58 | 0.54 | 0.40 | 8 / 7 | 1.00 |

**Reading:**
- The main config gains 4 points on held-out against 25 on dev. The held-out gain is within noise, so 0.82 must not
  be quoted without 0.60 next to it. Why the splits differ has not been investigated.
- The 1-passage variant scores highest here, but picking it for that reason would be tuning on the test set (and it
  is one of five comparisons, uncorrected). The config stays as chosen on dev.

## 2026-12-30 · HyDE answers, and the LangGraph agent, on dev

**Setup:** all on dev, inside the known filing, qwen3:8b, same frozen LLM judge. The agent is the hand-built loop in
`src/sec_rag_analyst/agent.py`: tools `search_filing`, `read_page` and `calculate`, at most 6 tool rounds, then a
self-check with one retry; a second failed check gives "not found". Two search modes: the agent's own query, or HyDE
(8 passages) on that query. "No self-check" is the agent's first answer from the same run.

| Setup | Hit rate* | Correct | Incorrect | Not found | Run |
| --- | --- | --- | --- | --- | --- |
| Dense pipeline (baseline) | 0.57 | 31% | 32% | 37% | `20261117-125715-dev` |
| **HyDE pipeline** | **0.82** | **45%** | 35% | 20% | `20261230-030033-dev-hyde` |
| Agent, own queries | 0.50 | 36% | 33% | 31% | `20261230-034149-dev-agent-rewrite` |
| Agent, own queries, no self-check | 0.50 | 38% | 53% | 9% | `...-rewrite-draft` |
| Agent, HyDE search | 0.65 | 37% | 44% | 19% | `20261230-054721-dev-agent-hyde` |
| Agent, HyDE search, no self-check | 0.65 | 41% | 55% | 4% | `...-hyde-draft` |

*Pipelines: gold page in the top 5. Agents: gold page among all the pages the agent saw, which can be more than 5.

Paired comparisons on "correct" (sign test):

| Comparison | Gained / lost | p |
| --- | --- | --- |
| Dense -> HyDE pipeline | 20 / 6 | 0.009 |
| HyDE pipeline -> agent, own queries | 9 / 18 | 0.12 |
| HyDE pipeline -> agent, HyDE search | 12 / 20 | 0.22 |
| Agent, own queries -> agent, HyDE search | 10 / 9 | 1.00 |

**Reading:**
- HyDE improves dev answers as well as dev retrieval. Held-out answers have not been measured.
- The agent does not beat the simpler HyDE pipeline. The gap is within noise, but no result favours the agent.
- HyDE inside the agent finds the gold page less often than in the pipeline (0.65 vs 0.82). A likely reason, not
  tested: it expands the agent's short query instead of the full question.
- The self-check trades answers for caution. Own queries: 21 wrong answers became "not found", 2 correct ones were
  lost. HyDE search: 12 and 4. It does not raise accuracy.
- The agent rarely used its other tools: with HyDE search, 203 searches, 14 calculations and 7 page reads over 100
  questions (own queries: 206, 12 and 2).
- Median time per question: 28 s with its own queries, 157 s with HyDE search.

**Decision:** the final setup is the HyDE pipeline without the agent. The agent stays in the repository as a measured
experiment.

## 2026-12-30 · Self-check on the HyDE pipeline

**Setup:** `scripts/self_check_run.py` on the saved answers of `20261230-030033-dev-hyde`. Same check as the agent
(`agent.check_answer`: a second qwen3:8b call compares the answer with the pages it cites), no retry; a failed check
becomes "not found". Unchanged answers keep their verdict and replaced ones are "not found" by rule, so the check is
the only difference. Output: `runs/20261230-030033-dev-hyde-selfcheck.judged.jsonl`.

| HyDE pipeline, dev | Correct | Incorrect | Not found | Correct among answered |
| --- | --- | --- | --- | --- |
| No self-check | 45% | 35% | 20% | 45 / 80 (56%) |
| **With self-check** | 43% | **24%** | 33% | 43 / 67 (64%) |

11 answers graded wrong and 2 graded correct became "not found". All replies were readable JSON.

**The 13 changed answers, read one by one:**
- 06247 was already an abstention that the judge had graded "incorrect", so 10 real wrong answers were caught.
- 00302 (Pfizer PP&E, graded correct) had the right "yes" for a wrong reason: it used total costs. A fair rejection.
- 01858 (3M dividends, graded correct) was a checker mistake: the "65th consecutive year" is on the cited page.
- 01981 (American Express retention) was also a checker mistake: the statement is on the cited page. The gold answer
  is "Yes" and so was the model's, so the judge's "incorrect" looks wrong too.

**Judge limitation:** long answers that end in a bare "not found" can be graded "incorrect". It also affects the
entry above: 4 of the 21 wrong answers the self-check removed from the own-queries agent (00216, 00669, 02119, 00606)
were such cases, so 17 is the fairer count. The judge stays frozen so that all runs remain comparable.

**Reading:** the check does not raise accuracy, but removes far more wrong answers than right ones, for one extra LLM
call per answer. Dev only.

**Decision:** the self-check is part of the final setup: `run_eval.py <split> --retriever hyde --self-check`. The
option was checked on 4 dev questions (2 that pass, 2 that fail): drafts, checks and final answers match this run.
