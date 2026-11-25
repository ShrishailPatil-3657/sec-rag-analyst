"""Keyword search (BM25), dense search, and hybrid search that fuses the two with Reciprocal Rank Fusion.

All rankings here are lists of chunk positions (indexes into the filing's chunk list), best first.
"""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from sec_rag_analyst.retrieval import QUERY_PREFIX, get_model

CANDIDATES = 50  # how deep each search looks before the lists are fused
RRF_K = 60  # the usual constant in Reciprocal Rank Fusion


TOKENIZER = "lowercase words and numbers, stopwords removed"  # logged in the run config
STOPWORDS = set(
    "the a an of to in and or for on at by is are was were be been what which who whom how did does do has have had "
    "as with from that this these those its it their there between during per into than then if not any all".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, without very common words that match almost every chunk.
    'Purchases of property, plant' -> ['purchases', 'property', 'plant'].
    A number like 1,577 becomes two tokens ('1' and '577'). Good enough for a first version."""
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def build_bm25(chunks: list[dict]) -> BM25Okapi:
    """BM25 needs every chunk as a list of tokens. Build it once per filing and reuse it."""
    return BM25Okapi([tokenize(c["text"]) for c in chunks])


def bm25_ranking(question: str, bm25: BM25Okapi, n: int = CANDIDATES) -> list[int]:
    """Chunk positions ranked by keyword score, best first."""
    scores = bm25.get_scores(tokenize(question))
    return list(np.argsort(scores)[::-1][:n])


def dense_ranking(question: str, vectors: np.ndarray, n: int = CANDIDATES) -> list[int]:
    """Chunk positions ranked by embedding similarity, best first (same scoring as retrieval.search)."""
    question_vector = get_model().encode(QUERY_PREFIX + question, normalize_embeddings=True)
    return list(np.argsort(vectors @ question_vector)[::-1][:n])


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal Rank Fusion: merge several ranked lists into one.

    Every chunk gets 1 / (k + rank) from each list it appears in (rank starts at 1), and the scores are added.
    Return all chunk positions that appear in any list, highest fused score first.

    TODO (yours). Questions to think about first:
    - What happens to a chunk that is in only one of the lists?
    - Why does a chunk near the top of both lists beat a chunk that is first in just one?
    """
    scores = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk] = 1/(k+rank) if chunk not in scores else scores[chunk]+1/(k+rank)
    order = sorted(scores, key=scores.get, reverse=True)
    return order

    # ranks = set(i for i in rankings)
    # rrfs = {}
    # for i in ranks:
    #     rrfs[i] = 1/(k+rankings[0].index(i) if i in rankings[0] else 0) + ([1/(k+rankings[1].index(i) if i in rankings[1] else 0)])
    # order = sorted(rrfs, key=rrfs.get, reverse=True)
    # return order

def retrieve(method: str, question: str, chunks: list[dict], vectors: np.ndarray, bm25: BM25Okapi, top_k: int = 5) -> list[dict]:
    """Top_k chunks for the question using "dense", "bm25" or "hybrid", best first. Each chunk gets a 'rank' field."""
    if method == "dense":
        order = dense_ranking(question, vectors)
    elif method == "bm25":
        order = bm25_ranking(question, bm25)
    elif method == "hybrid":
        order = rrf([dense_ranking(question, vectors), bm25_ranking(question, bm25)])
    else:
        raise ValueError(f"unknown retrieval method: {method}")
    return [{**chunks[i], "rank": r} for r, i in enumerate(order[:top_k], start=1)]
