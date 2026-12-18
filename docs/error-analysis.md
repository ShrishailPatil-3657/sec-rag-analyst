# Error analysis of the baseline

Baseline: pypdf text, 1,000 / 200 character chunks, `bge-small-en-v1.5` dense top 5 inside the known filing,
`qwen3:8b` answers. Numbers are in [experiment-log.md](experiment-log.md).

## Where the errors come from

On dev (100 questions):

| Failure type | Count |
| --- | --- |
| Gold page not retrieved (`retrieval_miss`) | 39 |
| Correct, gold page retrieved | 27 |
| Gold page retrieved, answer wrong | 20 |
| Gold page retrieved, model abstained | 10 |
| Correct without the gold page | 4 |

Retrieval is the largest source of error. When the gold page was retrieved the answer was correct 47% of the
time (27 of 57); when it was missed, 9% (4 of 43), and 27 of those 43 answers were abstentions, which is the
intended behaviour.

## Retrieval failures

- **Numbers-heavy statement pages embed weakly.** In `3M_2018_10K` the gold chunks for capex and net PP&E ranked
  273rd and 111th of 816, while prose chunks about "capital spending" filled the top 5.
- **Vocabulary mismatch.** "Capital expenditure" vs "Purchases of property, plant and equipment"; "PPNE" never
  appears in the filing. Concept questions ("working capital", "quick ratio") point at statement tables that
  never use those words.
- **Boilerplate crowds the top 5.** Exhibit-list pages in `AMD_2022_10K` took 9 of 35 slots across 7 questions.
- **Scores are bunched.** The top 5 are often within 0.01 to 0.02 of each other; in one AMD question the answer
  chunk lost by 0.001.
- **Page hit is not chunk hit.** Roughly 13 of the 20 dev questions with the right page and a wrong answer were
  ratio questions where the chunk holding a needed number (COGS, capex, dividends) was not retrieved.
- **Multi-page questions** (20 on dev): hit (any) 0.70 but full recall only 0.15.

## Parsing and chunking failures

- **Tables are cut between chunks.** The 3M capex table was split, leaving a bare "8,738" with no labels.
- **Table layout depends on the PDF.** pypdf wrote the 3M cash-flow table one value per line, losing row and
  column; the AMD share-repurchase table kept each row on one line and both test questions on it were answered
  correctly. PyMuPDF layout extraction (rows as "label | value | value") was tried later: +0.02 hit on dev,
  within noise, not adopted yet.

## Generation failures

- **Answers instead of abstaining** when the excerpts look close to the topic (a bare number under the words
  "capital spending"). The "not found" rule is only a prompt instruction; nothing checks the answer afterwards.
- **Wrong column or units.** Block FY2020: $2,131,050 thousand read as millions.
- **Incomplete answers.** PepsiCo: $4.2B per facility instead of the $8.4B total.
- **Unsupported additions and hedging** ("likely"), pages appended after "not found", and one citation slip
  (a phrase from page 60 cited as page 4).

## Corpus-wide search failures

With the company + year filter, 2 dev questions still lose the gold page compared with in-filing search:
3M dividend trend (no year in the question; three 3M filings compete) and J&J (a same-year 8-K vs an earnings
release). On held-out the filter discarded the right filing once (kept gold 0.98), a failure type dev never
showed. Mixed-filing contexts made the model abstain more rather than guess. Details per question are in the
experiment log.

## Hand-checked sample (initial baseline, 9 questions)

| Filing | Question | Gold page in top 5 | Answer | Verdict |
| --- | --- | --- | --- | --- |
| 3M | 03029 capex FY2018 ($1,577M) | no (best gold chunk rank 273) | $8,738M, wrong column | wrong |
| 3M | 04672 net PP&E FY2018 ($8.70B) | no (rank 111) | $0.222B, wrong row | wrong |
| AMD | 00222 quick ratio | no (ranks 140 and 401) | not found | correct abstention |
| AMD | 00995 major products | yes, rank 4 | correct list | correct |
| AMD | 01198 revenue drivers | page yes, answer chunk rank 6 | Xilinx acquisition only | partial |
| AMD | 00917 operating margin drivers | yes, rank 4 | correct, plus unsupported text | mostly correct |
| AMD | 01279 largest cash flow source | yes, rank 5 | operating activities | correct |
| AMD | 00563 fastest-growing segment | no | Data Center 64% (from another page) | correct, other page |
| AMD | 00757 customer concentration | no (adjacent page retrieved) | "yes", without the 16% figure | partial |
