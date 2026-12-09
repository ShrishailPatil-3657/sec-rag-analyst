"""Rerank a wide list of candidate chunks with a cross-encoder, then keep the best few.

Step 1 (fast, from hybrid.py): a retriever returns the top `depth` candidates, for example 30.
Step 2 (slow, accurate, here): a cross-encoder reads the question together with each candidate and scores it.
Step 3: the candidates are re-sorted by that score and the top_k go to the LLM.
"""

import numpy as np
from rank_bm25 import BM25Okapi

from sec_rag_analyst.hybrid import bm25_ranking, dense_ranking, rrf

RERANKER_NAME = "BAAI/bge-reranker-base"  # about 1 GB, downloaded the first time it is used
DEPTH = 30  # how many candidates the reranker sees

_reranker = None


def get_reranker():
    """Load the cross-encoder on first use."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(RERANKER_NAME, max_length=512)
    return _reranker


def cross_encoder_scores(pairs: list[tuple[str, str]]) -> list[float]:
    """Score (question, chunk_text) pairs with the cross-encoder. Higher means more relevant."""
    return get_reranker().predict(pairs, batch_size=16, show_progress_bar=False).tolist()


def rerank(
    question: str, candidates: list[int], chunks: list[dict], score_fn=cross_encoder_scores, top_k: int = 5
) -> list[int]:
    """Return the top_k chunk positions from `candidates`, best first, ordered by the cross-encoder score.

    candidates: chunk positions (indexes into `chunks`), in whatever order the first-stage search gave them
    score_fn:   takes a list of (question, chunk_text) pairs and returns one score per pair, in the same order

    TODO (yours). Three steps:
    1. Build one (question, text) pair for every candidate. The text is chunks[position]["text"].
    2. Call score_fn once with all the pairs (one call is much faster than one call per pair).
    3. Sort the candidates by their score, highest first, and keep top_k.
    Think about: why is it important that scores stay lined up with candidates?
    """
    pairs = [(question, chunks[i]["text"]) for i in candidates]
    scores = score_fn(pairs)
    best = sorted((zip(candidates, scores)), key=lambda pair: pair[1], reverse=True)[:top_k]
    return [candidate for candidate, _ in best]


def retrieve_reranked(
    method: str,
    question: str,
    chunks: list[dict],
    vectors: np.ndarray,
    bm25: BM25Okapi,
    top_k: int = 5,
    depth: int = DEPTH,
    weights: list[float] | None = None,
    score_fn=cross_encoder_scores,
    merge: bool = False,
) -> list[dict]:
    """Candidates from "dense" or "hybrid" search (`depth` of them), reranked, top_k returned best first.
    Each returned chunk gets a 'rank' field (1 = best after reranking).
    merge=True fuses the first-stage order with the reranker order (RRF, equal weights), so the reranker gets a vote,
    not the final say."""
    if method == "dense":
        candidates = dense_ranking(question, vectors, n=depth)
    elif method == "hybrid":
        candidates = rrf([dense_ranking(question, vectors), bm25_ranking(question, bm25)], weights=weights)[:depth]
    else:
        raise ValueError(f"cannot rerank candidates from method: {method}")
    if merge:
        reranked = rerank(question, candidates, chunks, score_fn=score_fn, top_k=len(candidates))
        order = rrf([candidates, reranked])[:top_k]
    else:
        order = rerank(question, candidates, chunks, score_fn=score_fn, top_k=top_k)
    return [{**chunks[i], "rank": r} for r, i in enumerate(order, start=1)]
