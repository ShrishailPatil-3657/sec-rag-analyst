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
    """Read a FinanceBench PDF with pypdf: one record per page with page_index (0-based) and page_number (1-based)."""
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
    """Like extract_pages, but read with PyMuPDF in layout mode (sort=True keeps a table row's label and values on
    one line), then cleaned with clean_layout_text."""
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


def window(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[tuple[int, str]]:
    """Cut text into fixed-size character windows that overlap by `overlap` characters.

    Returns (number, piece) pairs. The number counts every window, including the short ones that are dropped,
    so numbers can skip.
    """
    if not 0 <= overlap < chunk_size:
        raise ValueError(f"overlap must be in [0, chunk_size), got overlap={overlap}, chunk_size={chunk_size}")
    step = chunk_size - overlap
    # shorter pieces are dropped (a tail already inside the previous chunk); capped so a large overlap
    # does not also drop short pages, which would change two things at once in a chunk-size sweep
    min_length = min(overlap, OVERLAP)
    pieces = []
    for number, start in enumerate(range(0, len(text), step)):
        piece = text[start : start + chunk_size]
        if len(piece.strip()) < min_length:
            continue
        pieces.append((number, piece))
    return pieces


def make_chunks(doc_name: str, pages: list[dict], chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[dict]:
    """Cut each page into fixed-size character windows that overlap by `overlap` characters.

    Chunks never cross a page boundary, so every chunk carries exactly one page_index / page_number.
    """
    chunks = []
    for page in pages:
        for number, piece in window(page["text"], chunk_size, overlap):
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


# ---- Table-aware chunking (work in progress) ---------------------------------------------------------------
# After clean_layout_text, a table row contains " | " and a prose line does not.


def is_table_line(line: str) -> bool:
    """True for a table row. Plain string test, no regex."""
    return " | " in line


def split_blocks(text: str) -> list[tuple[str, list[str]]]:
    """Group the lines of one page into consecutive blocks: ("prose", lines) or ("table", lines).

    Example: "a\nb | 1\nc | 2\nd" -> [("prose", ["a"]), ("table", ["b | 1", "c | 2"]), ("prose", ["d"])]
    Empty text -> []. A run of just one table-looking line is not a table (nothing would be left after its
    header row), so it counts as prose and joins the prose around it.
    """
    blocks: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        kind = "table" if is_table_line(line) else "prose"
        if blocks and blocks[-1][0] == kind:
            blocks[-1][1].append(line)  # same kind as the block we are in: extend it
        else:
            blocks.append((kind, [line]))  # kind changed (or first line): start a new block
    merged: list[tuple[str, list[str]]] = []
    for kind, lines in blocks:
        if kind == "table" and len(lines) == 1:
            kind = "prose"
        if merged and merged[-1][0] == kind == "prose":
            merged[-1][1].extend(lines)
        else:
            merged.append((kind, lines))
    return merged


def pack_table(header: list[str], rows: list[str], chunk_size: int = CHUNK_SIZE) -> list[str]:
    """Pack table rows into chunk texts. Every chunk starts with the header lines and holds whole rows only.

    A chunk is closed before a row would push its length past chunk_size. A row that is too long on its own
    still gets its own chunk (never cut a row). No rows -> [].
    """
    chunks = []
    current = list(header)
    rows_in_current = 0
    for row in rows:
        if rows_in_current > 0 and len("\n".join(current + [row])) > chunk_size:
            chunks.append("\n".join(current))  # the row does not fit: close this chunk
            current = list(header)  # and start the next one with the header again
            rows_in_current = 0
        current.append(row)
        rows_in_current += 1
    if rows_in_current > 0:  # the header alone is never a chunk
        chunks.append("\n".join(current))
    return chunks


def context_lines(prose_lines: list[str], max_chars: int) -> list[str]:
    """The last lines of a prose block, in their original order, that fit in max_chars (newlines counted).

    Always keeps at least the last line, even if it is longer than max_chars. max_chars <= 0 -> last line only.
    Example: lines of 12, 88, 21 and 8 characters with max_chars=300 -> all four; with max_chars=30 -> the last two.
    """
    if not prose_lines:
        return []
    kept = [prose_lines[-1]]
    used = len(prose_lines[-1])
    for line in reversed(prose_lines[:-1]):
        if used + 1 + len(line) > max_chars:
            break
        kept.insert(0, line)
        used += 1 + len(line)
    return kept


def make_table_chunks(
    doc_name: str,
    pages: list[dict],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    context_chars: int = 0,
) -> list[dict]:
    """Like make_chunks, but table rows are never cut and every table chunk repeats the table header.

    Prose blocks use window() as before. For a table block the header is the prose just before it (its title and
    intro sentence) plus the table's first row; the remaining rows go through pack_table. The prose part is the
    last line only when context_chars is 0 (version 1), or as many of the last lines as fit in context_chars
    characters (version 2, tried with 300), so the words a question matches travel with the numbers.
    chunk_number counts 0, 1, 2... per page, so chunk_ids are unique. Dict keys are the same as make_chunks.
    """
    chunks = []
    for page in pages:
        blocks = split_blocks(page["text"])
        texts = []  # chunk texts of this page, in reading order
        for position, (kind, lines) in enumerate(blocks):
            if kind == "prose":
                block_text = "\n".join(lines)
                if len(block_text) <= chunk_size:
                    texts.append(block_text)  # window() would drop a short block as if it were a tail
                else:
                    texts.extend(piece for _, piece in window(block_text, chunk_size, overlap))
                continue
            header = [lines[0]]
            if position > 0:  # the block before a table is always prose: its last lines are the title and intro
                header = context_lines(blocks[position - 1][1], context_chars) + header
            texts.extend(pack_table(header, lines[1:], chunk_size))
        for number, text in enumerate(texts):
            chunks.append(
                {
                    "chunk_id": f"{doc_name}_p{page['page_index']}_c{number}",
                    "doc_name": doc_name,
                    "page_index": page["page_index"],
                    "page_number": page["page_number"],
                    "chunk_number": number,
                    "text": text,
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
