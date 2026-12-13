# Experiment log

Every experiment in order, including the ones that did not help. One change per entry. The README tables are
built from this log, and the end-of-project write-up uses it as source material.

Each entry: date, what changed and why, the command, the numbers, what was gained and lost per question,
and what still fails. Phase A to the chunk size sweep are recorded in the README "Phase notes"; this log
starts at corpus-wide search.

Metrics (retrieval only, top 5): **hit** = share of questions with at least one gold page in the top 5;
**full recall** = all gold pages in the top 5; **MRR** = 1 / rank of the first gold page, averaged.

---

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

**Why:** Earlier phases told the retriever which filing to search. A real user does not. This measures how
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

- My hypothesis before looking ("mostly sibling filings") was wrong: only 1 of 5 was.

## 2026-12-12 · Fix 1: short fiscal years ("FY22" → 2022)

**Change:** in `pick_filings`, also read two digits after "FY" (optional space, any case) as 20xx. A bare two-digit
number is not a year ("18%" stays a percentage). Tests in `tests/test_corpus.py`.
**Why general, not dev-tuned:** 10 of all 150 FinanceBench questions write the year this way.
**Prediction (owner):** AMD questions 1 and 2 come back, hit 0.54. **Result: exactly that.**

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
FinanceBench; planned for the Phase D agent as query rewriting.)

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
**Decision:** pending (owner). Held-out not run for this change.

**Noticed, not fixed:** "Q22023" (quarter + year with no space) is not read as 2023, because the full-year
regex requires no digit just before "2023". It happened not to matter here.
