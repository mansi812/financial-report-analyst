"""Ingestion: turn financial PDFs into retrievable chunks.

Financial-report specifics handled here:
  * Extract **tables** separately from prose (numbers live in tables) and keep
    each table intact as one chunk so figures aren't split apart.
  * Track the **page number** of every chunk for precise citations.
  * Parse the **file name** (e.g. AAPL_10K_2023.pdf) into company/year/type
    metadata so the retriever can compare across documents.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pdfplumber

from . import config


def parse_filename(name: str) -> dict:
    """Best-effort parse of `{COMPANY}_{TYPE}_{YEAR}.pdf` into metadata."""
    stem = Path(name).stem
    meta = {"company": "unknown", "doc_type": "unknown", "year": "unknown"}
    parts = stem.split("_")
    if parts:
        meta["company"] = parts[0].upper()
    for p in parts[1:]:
        if re.fullmatch(r"(19|20)\d{2}", p):
            meta["year"] = p
        elif re.fullmatch(r"10[-]?[KQ]|8[-]?K|annual|quarterly", p, re.I):
            meta["doc_type"] = p.upper()
    return meta


def _recursive_split(text: str, size: int, overlap: int) -> list[str]:
    """Split text on natural boundaries, keeping chunks <= size chars."""
    text = text.strip()
    if len(text) <= size:
        return [text] if text else []

    for sep in ["\n\n", "\n", ". ", " "]:
        if sep in text:
            parts, chunks, current = text.split(sep), [], ""
            for part in parts:
                candidate = part if not current else current + sep + part
                if len(candidate) <= size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    # single part longer than size -> hard-split it
                    current = part if len(part) <= size else ""
                    if len(part) > size:
                        chunks.extend(_hard_split(part, size, overlap))
            if current:
                chunks.append(current)
            return [c.strip() for c in chunks if c.strip()]
    return _hard_split(text, size, overlap)


def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size].strip())
        start += size - overlap
    return [c for c in chunks if c]


def _table_to_text(table: list[list]) -> str:
    """Render an extracted table as pipe-separated rows the LLM can read."""
    rows = []
    for row in table:
        cells = [(c or "").replace("\n", " ").strip() for c in row]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def load_pdf(path: Path) -> list[dict]:
    """Return a list of chunk dicts for a single PDF."""
    base_meta = parse_filename(path.name)
    base_meta["source"] = path.name
    chunks: list[dict] = []

    with pdfplumber.open(str(path)) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            # 1) Tables first (and remove their bounding boxes from prose).
            for t_idx, table in enumerate(page.extract_tables() or []):
                table_text = _table_to_text(table)
                if table_text.strip():
                    chunks.append({
                        "text": f"[TABLE p.{page_no}]\n{table_text}",
                        "metadata": {**base_meta, "page": page_no,
                                     "kind": "table", "table_idx": t_idx},
                    })

            # 2) Prose text -> recursive chunks.
            text = page.extract_text() or ""
            for c in _recursive_split(text, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                chunks.append({
                    "text": c,
                    "metadata": {**base_meta, "page": page_no, "kind": "text"},
                })
    return chunks


def load_all(data_dir: Path | None = None) -> list[dict]:
    """Ingest every PDF in the data folder into a flat list of chunks."""
    data_dir = data_dir or config.DATA_DIR
    pdfs = sorted(Path(data_dir).glob("*.pdf"))
    if not pdfs:
        raise SystemExit(
            f"No PDFs found in {data_dir}. Add some 10-K/earnings PDFs (see data/README.md)."
        )
    all_chunks: list[dict] = []
    for pdf in pdfs:
        page_chunks = load_pdf(pdf)
        print(f"  {pdf.name}: {len(page_chunks)} chunks")
        all_chunks.extend(page_chunks)
    # Stable ids.
    for i, ch in enumerate(all_chunks):
        ch["id"] = f"c{i}"
    print(f"Ingested {len(pdfs)} PDF(s) -> {len(all_chunks)} chunks")
    return all_chunks
