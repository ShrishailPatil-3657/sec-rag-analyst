"""Tests for make_chunks: fixed-size character chunks that keep their page labels."""

import pytest

from sec_rag_analyst.prep import make_chunks


def page(index: int, text: str) -> dict:
    return {"doc_name": "X_2020_10K", "page_index": index, "page_number": index + 1, "text": text}


def test_chunks_carry_page_index_and_page_number():
    chunks = make_chunks("X_2020_10K", [page(0, "a" * 300), page(7, "b" * 300)], chunk_size=1000, overlap=200)
    assert [(c["page_index"], c["page_number"]) for c in chunks] == [(0, 1), (7, 8)]
    assert chunks[1]["chunk_id"] == "X_2020_10K_p7_c0"


def test_neighbouring_chunks_overlap():
    text = "".join(chr(ord("a") + i % 26) for i in range(2500))
    chunks = make_chunks("X_2020_10K", [page(0, text)], chunk_size=1000, overlap=200)
    assert [len(c["text"]) for c in chunks][:2] == [1000, 1000]
    assert chunks[0]["text"][-200:] == chunks[1]["text"][:200]  # step is size - overlap


def test_chunks_never_cross_pages():
    chunks = make_chunks("X_2020_10K", [page(0, "a" * 900), page(1, "b" * 900)], chunk_size=1000, overlap=200)
    assert all(set(c["text"]) == {"a"} for c in chunks if c["page_index"] == 0)
    assert all(set(c["text"]) == {"b"} for c in chunks if c["page_index"] == 1)


def test_short_tails_and_empty_pages_are_dropped():
    # 1,050 characters: the second window starts at 800 and holds 250 characters, the third (at 1,600) is empty
    chunks = make_chunks("X_2020_10K", [page(0, "a" * 1050), page(1, "   \n  ")], chunk_size=1000, overlap=200)
    assert [len(c["text"]) for c in chunks] == [1000, 250]


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        make_chunks("X_2020_10K", [page(0, "a")], chunk_size=500, overlap=500)
