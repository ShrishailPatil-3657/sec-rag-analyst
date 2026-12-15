"""Corpus-wide search: one index over many filings, with an optional metadata filter (company, year).

In-filing search (the earlier phases) was told which filing to search. Here the system has to find the filing
itself, which is the realistic task. A metadata filter guesses the company and year from the question and
searches only the matching filings.
"""

import json
import re
from pathlib import Path

import numpy as np

from sec_rag_analyst.retrieval import PROCESSED_DIR, QUERY_PREFIX, get_model, load_index

DOC_INFO = Path("data/financebench/data/financebench_document_information.jsonl")

# Other names a question may use for a company. Found by reading the dev questions the plain name missed.
ALIASES = {
    "Johnson & Johnson": ["jnj", "j&j"],
    "Coca-Cola": ["coca cola"],
    "JPMorgan": ["jpm"],
    "MGM Resorts": ["mgm"],
    "AES Corporation": ["aes"],
}


def load_filings(doc_names: list[str]) -> list[dict]:
    """Metadata for each filing: doc_name, company, doc_period (year), doc_type."""
    info = {d["doc_name"]: d for d in map(json.loads, DOC_INFO.read_text().splitlines())}
    return [{k: info[name][k] for k in ("doc_name", "company", "doc_period", "doc_type")} for name in doc_names]


def pick_filings(
    question: str, filings: list[dict], use_year: bool = True, latest_if_no_year: bool = False
) -> list[str]:
    """Return the doc_names worth searching for this question (tests/test_corpus.py checks each rule).

    1. Company: keep the filings whose company name, or one of its ALIASES, appears in the question as a whole
       word, ignoring upper/lower case. If no company is found, keep every filing (no company filter).
    2. Year (only if use_year): find every year 2000-2099 written in the question, plus short fiscal years
       written after "FY" ("FY22" -> 2022; a bare "22" is not a year). Keep the filings from step 1 whose
       doc_period equals the LATEST mentioned year that has a filing ("as of 2021 ... in 2024" uses 2021
       when there is no 2024 filing). If no mentioned year has a filing, return the step 1 result.
    3. Latest default (only if latest_if_no_year): if a company was found and the question names NO year,
       keep only that company's filings from its latest doc_period ("what is 3M's dividend trend?" searches
       3M's newest filing). A year that is named but has no filing is not replaced by the latest one.
    Return doc_names in the same order as `filings`.
    """
    # TODO(you): write the two steps.
    # Hints:
    #   - Names to look for, for one filing f:  [f["company"]] + ALIASES.get(f["company"], [])
    #   - Whole-word, case-insensitive match:   re.search(rf"\b{re.escape(name)}\b", question, re.IGNORECASE)
    #     \b is a word boundary, so "aes" does not match inside "sales". re.escape keeps "&" and "." literal.
    #   - Years:  re.findall(r"(?<!\d)20\d\d(?!\d)", question) gives strings like ["2018", "2017"]; int() them,
    #     take max. Not \b here: in "FY2018" there is no word boundary between "Y" and "2", so \b would miss it.
    #     (?<!\d) means "no digit just before", (?!\d) means "no digit just after".
    # Step 1: company
    by_company = []
    for f in filings:
        names = [f["company"]] + ALIASES.get(f["company"], [])
        for name in names:
            if re.search(rf"\b{re.escape(name)}\b", question, re.IGNORECASE):
                by_company.append(f)
                break  # one matching name is enough for this filing
    company_found = bool(by_company)
    if not by_company:
        by_company = filings  # no company found: no company filter

    # Step 2: year
    full = [int(y) for y in re.findall(r"(?<!\d)20\d\d(?!\d)", question)]  # "2022", "FY2022"
    short = [2000 + int(y) for y in re.findall(r"FY\s?(\d\d)(?!\d)", question, re.IGNORECASE)]  # "FY22", "fy 22"
    years = full + short
    if use_year:
        for year in sorted(set(years), reverse=True):  # latest year first; skip years with no filing
            by_year = [f for f in by_company if f["doc_period"] == year]
            if by_year:
                return [f["doc_name"] for f in by_year]

    # Step 3: no year named -> assume the user means the company's latest filing
    if latest_if_no_year and company_found and not years:
        latest = max(f["doc_period"] for f in by_company)
        return [f["doc_name"] for f in by_company if f["doc_period"] == latest]

    return [f["doc_name"] for f in by_company]


def load_corpus(doc_names: list[str], directory: Path = PROCESSED_DIR):
    """Stack every filing's chunks and vectors into one index. Each chunk keeps its doc_name."""
    chunks, vectors = [], []
    for name in doc_names:
        c, v = load_index(name, directory)
        chunks += c
        vectors.append(v)
    return chunks, np.vstack(vectors)


# Form type: which kind of filing (10-K, 10-Q, 8-K, earnings) the question points to.
# Two ways to use it, each behind its own switch so every variant gets its own eval row:
#   hard: drop the other filings (narrow_by_form)
#   soft: keep every filing, give chunks of the preferred type a small score bonus (form_bonus)
FORM_BONUS = 0.05  # fixed before looking at any result; deliberately not tuned on dev


def detect_form_type(question: str) -> str | None:
    """The form type a question explicitly points to: "10k", "10q", "8k", or None (tests/test_corpus.py).

    Cues:
      "Q1", "Q2", "Q3" (also "Q2 2023", "Q22023") or the word "quarter"  -> "10q"
      "10-K" or "10K", or the word "annual"                              -> "10k"
      "8-K" or "8K"                                                      -> "8k"
    No cue -> None. Case is ignored.
    Q4 is NOT a 10-Q cue: companies file no 10-Q for the fourth quarter; its numbers are in the 10-K.
    """
    cues = [
        (r"\bQ[1-3](?!\d\b)|\bquarter", "10q"),  # "Q2", "Q2 2023", "Q22023", "quarter", "quarterly"
        (r"\b10-?K\b|\bannual\b", "10k"),  # "10-K", "10K", "annual"
        (r"\b8-?K\b", "8k"),  # "8-K", "8K"
    ]
    for pattern, form in cues:
        if re.search(pattern, question, re.IGNORECASE):
            return form  # first cue that matches wins
    return None


def form_choice(question: str, prefer_10k: bool = False) -> str | None:
    """The form type to favour: the explicit cue if any, else "10k" when prefer_10k is on, else None."""
    return detect_form_type(question) or ("10k" if prefer_10k else None)


def narrow_by_form(allowed: list[str], filings: list[dict], form: str | None) -> list[str]:
    """Hard filter: keep only the allowed filings of this form type. No form, or none of that type: keep all."""
    if form is None:
        return allowed
    types = {f["doc_name"]: f["doc_type"].lower() for f in filings}
    kept = [name for name in allowed if types[name] == form]
    return kept or allowed


def form_bonus(allowed: list[str], filings: list[dict], form: str | None) -> dict[str, float]:
    """Soft preference: {doc_name: FORM_BONUS} for the allowed filings of this form type (empty if none)."""
    if form is None:
        return {}
    types = {f["doc_name"]: f["doc_type"].lower() for f in filings}
    return {name: FORM_BONUS for name in allowed if types[name] == form}


def search_corpus(
    question: str,
    chunks: list[dict],
    vectors: np.ndarray,
    allowed: set[str] | None = None,
    top_k=5,
    bonus: dict[str, float] | None = None,
):
    """Top_k chunks over the whole corpus, or only over the filings in `allowed`.

    bonus: {doc_name: amount} added to the similarity of that filing's chunks (the soft form-type preference).
    """
    scores = vectors @ get_model().encode(QUERY_PREFIX + question, normalize_embeddings=True)
    if bonus:
        scores = scores + np.array([bonus.get(c["doc_name"], 0.0) for c in chunks])
    if allowed is not None:
        keep = np.array([c["doc_name"] in allowed for c in chunks])
        scores = np.where(keep, scores, -np.inf)  # filtered-out chunks can never rank
    best = np.argsort(-scores)[:top_k]
    return [chunks[i] | {"score": float(scores[i])} for i in best if np.isfinite(scores[i])]
