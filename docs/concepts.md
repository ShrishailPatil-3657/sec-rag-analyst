# Concepts and design notes

Short explanations of the techniques used here and the reasoning behind the main design choices.

## Retrieval-augmented generation

An LLM answering from memory can be wrong or invent facts. RAG first **retrieves** the relevant passages from the
source documents, then asks the LLM to **generate** an answer from those passages only and cite them.

```
Prepare once:   PDF -> pages -> chunks (+ metadata) -> embeddings -> index
Each question:  question -> embedding -> top-k chunks -> prompt -> LLM -> answer + pages
```

## Chunks, overlap and the 512-token limit

- A chunk is a fixed window of about 1,000 characters cut from one page. Small pieces search better, and the
  LLM reads only five of them. Neighbouring chunks share 200 characters so a sentence cut at the edge appears
  whole in the next chunk. Chunks never cross pages, so each has exactly one page to cite.
- `bge-small` reads at most 512 tokens and silently truncates the rest; the stored text stays whole.
- English runs about 4 characters per token, numeric tables use more, so larger chunks lose their tails.

## In-memory index

Chunks and their normalized embeddings live in a Python list and a NumPy array. Search is one matrix product,
`vectors @ question_vector`, which for normalized vectors is cosine similarity, then a sort. For 84 filings
(about 54k chunks) this takes milliseconds. Metadata filtering is a mask applied before ranking.

## Dense, keyword and hybrid retrieval

- **Dense (bi-encoder):** question and chunks are embedded separately; chunk vectors are computed once. It
  matches meaning, so it handles paraphrase but misses exact line items and acronyms.
- **BM25:** keyword scoring; a chunk scores higher when it contains the question's rarer words. Stopwords are
  removed. It has no notion of synonyms.
- **Reciprocal Rank Fusion (RRF):** merges ranked lists using ranks only: each list contributes
  `weight / (60 + rank)` per chunk. Not to be confused with MRR, which is an evaluation metric.
- **Cross-encoder reranker:** reads the question and one chunk together and outputs a relevance score. More
  accurate per pair and much slower, so it rescores only the top 30 candidates of a fast retriever. It cannot
  recover a page that never made the candidate list.

## Metadata filtering for corpus-wide search

Filings of one company from different years use nearly the same words, so wrong-year retrieval is the main
cost of searching all filings. `pick_filings` reads the company (name or alias, whole word, any case) and the
years named in the question ("2022", "FY2022", "FY22"), keeps the filings of that company from the latest
named year that has a filing, and falls back to the company filter alone otherwise. Optional switches add a
form-type preference (hard filter or score bonus) and a latest-filing default; both are off by default because
they did not help on dev.

## Four kinds of page number

| Name | Where | Starts at |
| --- | --- | --- |
| `evidence_page_num` | FinanceBench gold evidence | 0 (position in the PDF file) |
| `page_index` | pages and chunks here | 0 (same position) |
| `page_number` | pages, chunks and prompt labels | 1 (`page_index` + 1, what a PDF viewer shows) |
| printed page number | the page footer | whatever the filing prints |

Only `page_index` is compared with the gold. The printed number is lower than the position because of
unnumbered front pages (Boeing by 2, AES by 3, Pfizer 2021 by 6 on one chunk checked, Adobe 2016 not at all).

## Dev / held-out split and ablations

No model is trained, but choosing settings by looking at a score overfits that score. Variants are compared on
dev; held-out is run once per stage. Each experiment changes one thing (an ablation) and reports per-question
gains and losses next to the totals, because on 100 questions a few points is within noise.

## Hit rate, accuracy and evidence in context

- **Hit rate** says whether retrieval found a gold page.
- **Accuracy** says whether the final answer matched the gold answer (judge, with rounding tolerance).
- **Supported / evidence in context** says whether the excerpts given to the model contain what is needed to
  derive the gold answer. A correct answer can be unsupported (a lucky yes/no), and a wrong one supported.

If hit is yes and accuracy is no, the problem is reading, arithmetic or a missing chunk from the right page.
If hit is no, retrieval comes first.

## Why tables are hard

A table fails when its labels get separated from its numbers: the table is cut between chunks, or the PDF text
comes out one value per line. A chunk that is mostly numbers also embeds weakly, so it ranks below prose about
the same topic. Tables work when each row stays on one line with its label and the question uses the table's
own words.

## HyDE (hypothetical document embeddings)

Dense search compares a question's vector with chunk vectors, but questions and filings are written differently:
on dev, a median of 32% of a question's content words appear on its gold page. HyDE (Gao et al., arXiv
2212.10496) asks an LLM to write passages that answer the question, embeds them as documents, and searches with
the mean of those vectors and the question vector. The passages' facts may be wrong; they are used only to find
pages, never as an answer. The costs are an LLM call per passage at query time, and drift when the LLM guesses the
wrong topic. Implementation: `src/sec_rag_analyst/hyde.py`; experiment: `scripts/hyde_eval.py`.
