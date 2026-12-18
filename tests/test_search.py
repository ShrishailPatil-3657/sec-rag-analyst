"""Dense search and corpus-wide search with a fake embedding model (no download, no network)."""

import numpy as np
import pytest

from sec_rag_analyst import corpus, retrieval

CHUNKS = [
    {"doc_name": "A_2020_10K", "page_index": 3, "page_number": 4, "text": "capex"},
    {"doc_name": "A_2021_10K", "page_index": 5, "page_number": 6, "text": "capex 2021"},
    {"doc_name": "B_2020_10K", "page_index": 1, "page_number": 2, "text": "revenue"},
]
# unit vectors; the fake model embeds every question as [1, 0], so similarity = first coordinate
VECTORS = np.array([[0.6, 0.8], [0.9, np.sqrt(1 - 0.81)], [0.1, np.sqrt(1 - 0.01)]])


class FakeModel:
    def encode(self, text, normalize_embeddings=True):
        return np.array([1.0, 0.0])


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr(retrieval, "get_model", lambda: FakeModel())
    monkeypatch.setattr(corpus, "get_model", lambda: FakeModel())


def test_search_returns_best_first_with_scores():
    hits = retrieval.search("q", CHUNKS, VECTORS, top_k=2)
    assert [h["doc_name"] for h in hits] == ["A_2021_10K", "A_2020_10K"]
    assert hits[0]["score"] == pytest.approx(0.9)


def test_corpus_search_without_filter_ranks_everything():
    hits = corpus.search_corpus("q", CHUNKS, VECTORS, allowed=None, top_k=3)
    assert [h["doc_name"] for h in hits] == ["A_2021_10K", "A_2020_10K", "B_2020_10K"]


def test_corpus_search_filter_excludes_other_filings_and_never_pads():
    hits = corpus.search_corpus("q", CHUNKS, VECTORS, allowed={"A_2020_10K"}, top_k=5)
    assert [h["doc_name"] for h in hits] == ["A_2020_10K"]


def test_corpus_search_bonus_can_reorder():
    hits = corpus.search_corpus("q", CHUNKS, VECTORS, allowed=None, top_k=1, bonus={"A_2020_10K": 0.5})
    assert hits[0]["doc_name"] == "A_2020_10K"
    assert hits[0]["score"] == pytest.approx(1.1)
