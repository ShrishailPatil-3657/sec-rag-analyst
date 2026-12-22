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


# ---- table-aware chunking ---------------------------------------------------------------------------------

from sec_rag_analyst.prep import context_lines, is_table_line, make_table_chunks, pack_table, split_blocks

HEADER = ["Years Ended December 31", "(Millions) | 2018 | 2017"]
ROWS = [f"Row number {i} | {i * 10} | {i * 11}" for i in range(12)]


def test_is_table_line():
    assert is_table_line("Net income | $5,363 | $4,869")
    assert not is_table_line("Cash flows from operating activities can fluctuate.")


def test_split_blocks_groups_consecutive_lines():
    text = "intro\nrow a | 1 | 2\nrow b | 3 | 4\nafter one\nafter two"
    assert split_blocks(text) == [
        ("prose", ["intro"]),
        ("table", ["row a | 1 | 2", "row b | 3 | 4"]),
        ("prose", ["after one", "after two"]),
    ]


def test_split_blocks_empty_text():
    assert split_blocks("") == []


def test_pack_table_every_chunk_starts_with_header():
    chunks = pack_table(HEADER, ROWS, chunk_size=150)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.splitlines()[:2] == HEADER


def test_pack_table_keeps_rows_whole_and_in_order():
    chunks = pack_table(HEADER, ROWS, chunk_size=150)
    rows_seen = [line for chunk in chunks for line in chunk.splitlines()[len(HEADER) :]]
    assert rows_seen == ROWS


def test_pack_table_respects_chunk_size():
    for chunk in pack_table(HEADER, ROWS, chunk_size=150):
        assert len(chunk) <= 150


def test_pack_table_long_row_gets_its_own_chunk():
    long_row = "x" * 300 + " | 1 | 2"
    chunks = pack_table(HEADER, [long_row], chunk_size=100)
    assert chunks == ["\n".join(HEADER + [long_row])]


def test_pack_table_no_rows():
    assert pack_table(HEADER, [], chunk_size=150) == []


def _page(text: str) -> dict:
    return {"doc_name": "T_2020_10K", "page_index": 4, "page_number": 5, "text": text}


def test_table_chunks_prose_page_matches_make_chunks():
    text = "\n".join(f"This is prose line number {i} with some words in it." for i in range(40))
    plain = [c["text"] for c in make_chunks("T_2020_10K", [_page(text)], chunk_size=300, overlap=50)]
    table = [c["text"] for c in make_table_chunks("T_2020_10K", [_page(text)], chunk_size=300, overlap=50)]
    assert table == plain


def test_table_chunks_no_row_is_cut_and_header_repeats():
    text = "\n".join(["Some intro text about cash flows."] + HEADER + ROWS)
    chunks = make_table_chunks("T_2020_10K", [_page(text)], chunk_size=200, overlap=50)
    table_chunks = [c for c in chunks if "Row number" in c["text"]]
    assert len(table_chunks) > 1
    for chunk in table_chunks:
        # header = last prose line before the table + the table's first row
        assert chunk["text"].splitlines()[:2] == HEADER
    rows_seen = [line for c in table_chunks for line in c["text"].splitlines() if line.startswith("Row number")]
    assert rows_seen == ROWS


def test_table_chunks_metadata_and_unique_ids():
    text = "\n".join(["Intro."] + HEADER + ROWS)
    chunks = make_table_chunks("T_2020_10K", [_page(text)], chunk_size=200, overlap=50)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    for c in chunks:
        assert (c["doc_name"], c["page_index"], c["page_number"]) == ("T_2020_10K", 4, 5)


def test_split_blocks_single_table_line_is_prose():
    text = "intro\nlone | 1 | 2\nafter"
    assert split_blocks(text) == [("prose", ["intro", "lone | 1 | 2", "after"])]


def test_table_chunks_lose_no_line():
    text = "\n".join(["Short title"] + HEADER + ROWS + ["Tiny note", "single | 1 | 2", "Last line of the page"])
    chunks = make_table_chunks("T_2020_10K", [_page(text)], chunk_size=200, overlap=50)
    joined = "\n".join(c["text"] for c in chunks)
    for line in text.splitlines():
        assert line in joined, line


def test_context_lines_takes_last_lines_that_fit():
    lines = ["a" * 12, "b" * 88, "c" * 21, "d" * 8]
    assert context_lines(lines, 300) == lines
    assert context_lines(lines, 30) == lines[-2:]  # 21 + 1 + 8 = 30 fits, adding the 88-char line does not
    assert context_lines(lines, 0) == lines[-1:]  # version 1: last line only


def test_context_lines_keeps_last_line_even_if_too_long():
    assert context_lines(["short", "x" * 500], 100) == ["x" * 500]
    assert context_lines([], 100) == []


def test_table_chunks_v2_header_has_title_and_intro():
    intro = ["Note 7. Debt", "Debt obligations as of December 31, 2022 and 2021 are as follows:", "Interest"]
    text = "\n".join(intro + ["At December 31, | 2022 | 2021"] + ROWS)
    v1 = make_table_chunks("T_2020_10K", [_page(text)], chunk_size=300, overlap=50)
    v2 = make_table_chunks("T_2020_10K", [_page(text)], chunk_size=300, overlap=50, context_chars=300)
    assert all(c["text"].startswith("Interest\nAt December 31") for c in v1 if "Row number" in c["text"])
    for c in v2:
        if "Row number" in c["text"]:
            assert c["text"].splitlines()[:4] == intro + ["At December 31, | 2022 | 2021"]
