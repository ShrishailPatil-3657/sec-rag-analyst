"""Tests for the PyMuPDF layout extraction in prep.py (Phase C, table-aware step 1)."""

import json
from pathlib import Path

import pytest

from sec_rag_analyst.prep import clean_layout_text, extract_pages_layout

# --- clean_layout_text ---------------------------------------------------------------------------
# PyMuPDF's layout mode lines up table columns with long runs of spaces. The cleaner turns each
# column gap into " | " so a row reads "label | value | value", and drops the wasted whitespace.


def test_column_gaps_become_pipes():
    assert clean_layout_text("Net sales        100        200") == "Net sales | 100 | 200"


def test_single_spaces_inside_a_label_are_kept():
    label = "Purchases of property, plant and equipment (PP&E)"
    assert clean_layout_text(label) == label


def test_dollar_sign_stays_with_its_number():
    # without this, "$" becomes its own column and the row has more columns than the year header
    row = "Net income including noncontrolling interest      $     5,363   $    4,869   $    5,058"
    assert clean_layout_text(row) == "Net income including noncontrolling interest | $5,363 | $4,869 | $5,058"


def test_header_and_row_have_the_same_number_of_columns():
    header = clean_layout_text("(Millions)                     2018          2017          2016")
    row = clean_layout_text("Net income                 $  5,363   $   4,869   $   5,058")
    assert header.count("|") == row.count("|") == 3


def test_edges_and_blank_lines_are_removed():
    assert clean_layout_text("   Table of Contents   \n\n      \n  Cash Flows  ") == "Table of Contents\nCash Flows"


def test_brackets_mean_negative_and_are_kept():
    assert clean_layout_text("Purchases of PP&E     (1,577)     (1,373)") == "Purchases of PP&E | (1,577) | (1,373)"


# --- extract_pages_layout ------------------------------------------------------------------------
# Uses a real FinanceBench PDF, so it is skipped when the data folder is not present.

PDF = Path("data/financebench/pdfs/3M_2018_10K.pdf")
PYPDF_PAGES = Path("data/processed/3M_2018_10K.pages.json")


@pytest.mark.skipif(not (PDF.exists() and PYPDF_PAGES.exists()), reason="FinanceBench data not present")
def test_layout_pages_line_up_with_pypdf_pages():
    old = json.loads(PYPDF_PAGES.read_text(encoding="utf-8"))
    new = extract_pages_layout("3M_2018_10K")
    assert len(new) == len(old)  # same page count, so page_index still matches the gold evidence
    assert set(new[0]) == set(old[0])  # same keys: doc_name, page_index, page_number, text
    assert [p["page_index"] for p in new] == list(range(len(new)))
    assert new[59]["page_number"] == 60
    assert "Purchases of property, plant and equipment (PP&E) | (1,577) | (1,373) | (1,420)" in new[59]["text"]
