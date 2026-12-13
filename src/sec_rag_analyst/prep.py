"""Turn a FinanceBench PDF into pages and chunks on disk. Skips work that is already done."""

import json
import re
from pathlib import Path

import pymupdf
from pypdf import PdfReader

PDF_DIR = Path("data/financebench/pdfs")
PROCESSED_DIR = Path("data/processed")
CHUNK_SIZE = 1000  # characters per chunk
OVERLAP = 200  # characters shared with the previous chunk


def extract_pages(doc_name: str) -> list[dict]:
    reader = PdfReader(PDF_DIR / f"{doc_name}.pdf")
    return [
        {
            "doc_name": doc_name,
            "page_index": index,  # 0-based, same as FinanceBench evidence_page_num
            "page_number": index + 1,  # 1-based, same as the PDF viewer
            "text": page.extract_text() or "",
        }
        for index, page in enumerate(reader.pages)
    ]


def clean_layout_text(text: str) -> str:
    """Tidy one page of PyMuPDF layout text so table rows read "label | value | value".

    Rules (tests/test_prep.py checks each one):
      1. "$" followed by spaces is glued to its number: "$     5,363" -> "$5,363"
      2. spaces at the start and end of each line are removed
      3. lines that are empty after that are dropped
      4. inside a line, a run of 2 or more spaces (a column gap) becomes " | "; single spaces stay
    """
    # TODO(you): loop over text.splitlines(), apply the rules to each line, join the kept lines with "\n".
    # Hint: the `re` module does rules 1 and 4 in one call each. re.sub(pattern, replacement, line)
    #   r"\$\s+" matches "$" plus the spaces after it;  r" {2,}" matches 2 or more spaces in a row.
    #   Order matters: do rule 1 before rule 4, or the gap after "$" turns into " | " first.
    kept = []
    for line in text.splitlines():
        line = re.sub(r"\$\s+", "$", line)
        line = line.strip()
        if not line:
            continue
        line = re.sub(r" {2,}", " | ", line)
        kept.append(line)
    return "\n".join(kept)


def extract_pages_layout(doc_name: str) -> list[dict]:
    """Like extract_pages, but read with PyMuPDF in layout mode, then cleaned with clean_layout_text."""
    # TODO(you): open the PDF with pymupdf.open(PDF_DIR / f"{doc_name}.pdf"), loop over its pages with
    # enumerate, and build the same dict as extract_pages (doc_name, page_index, page_number, text).
    # Hint: page.get_text(sort=True) gives the layout text ("sort" keeps reading order top-to-bottom,
    #   left-to-right, so a row's label and its numbers end up on one line).
    doc = pymupdf.open(PDF_DIR / f"{doc_name}.pdf")
    return [
        {
            "doc_name": doc_name,
            "page_index": index,  # 0-based, same as FinanceBench evidence_page_num
            "page_number": index + 1,  # 1-based, same as the PDF viewer
            "text": clean_layout_text(page.get_text(sort=True)),
        }
        for index, page in enumerate(doc)
    ]


def make_chunks(doc_name: str, pages: list[dict], chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[dict]:
    chunks = []
    step = chunk_size - overlap
    # shorter pieces are dropped (a tail already inside the previous chunk); capped so a large overlap
    # does not also drop short pages, which would change two things at once in a chunk-size sweep
    min_length = min(overlap, OVERLAP)
    for page in pages:
        text = page["text"]
        for number, start in enumerate(range(0, len(text), step)):
            piece = text[start : start + chunk_size]
            if len(piece.strip()) < min_length:
                continue
            chunks.append(
                {
                    "chunk_id": f"{doc_name}_p{page['page_index']}_c{number}",
                    "doc_name": doc_name,
                    "page_index": page["page_index"],
                    "page_number": page["page_number"],
                    "chunk_number": number,
                    "text": piece,
                }
            )
    return chunks


def prepare(doc_name: str) -> None:
    """Write <doc>.pages.json and <doc>.chunks.json unless the chunks file already exists."""
    chunks_path = PROCESSED_DIR / f"{doc_name}.chunks.json"
    if chunks_path.exists():
        return
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pages = extract_pages(doc_name)
    (PROCESSED_DIR / f"{doc_name}.pages.json").write_text(json.dumps(pages, indent=2), encoding="utf-8")
    chunks_path.write_text(json.dumps(make_chunks(doc_name, pages), indent=2), encoding="utf-8")
