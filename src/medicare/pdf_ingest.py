"""PDF text extraction and chunking.

Chunking strategy: the cleaned text of the whole document is cut into sentence-like segments
(paragraph and sentence boundaries; over-long segments are cut at word boundaries). Segments are
packed greedily into chunks of at most ``chunk_size`` characters, and consecutive chunks share
trailing segments of up to ``overlap`` characters. Each chunk remembers which pages it spans.
"""

from __future__ import annotations

import re
import uuid
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError

_NAMESPACE = uuid.UUID("6f1c3a52-6a0e-4b8a-9d55-2f3f8d7c1e01")

# Boundary: sentence-ending punctuation (group 1, with any closing quotes/brackets) followed by
# whitespace, or a paragraph break.
_BOUNDARY_RE = re.compile(r"([.!?…][\"'”’»)\]]*)\s+|\n\s*\n")
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")


class PdfIngestError(ValueError):
    """The PDF could not be read or contains no extractable text."""


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    text: str


@dataclass(frozen=True)
class Chunk:
    doc_name: str
    chunk_index: int
    page_start: int
    page_end: int
    text: str

    @property
    def point_id(self) -> str:
        return str(uuid.uuid5(_NAMESPACE, f"{self.doc_name}#{self.chunk_index}"))


def clean_text(text: str) -> str:
    """Rejoin hyphenated line breaks, keep paragraph breaks, collapse other whitespace."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    paragraphs = re.split(r"\n\s*\n", text)
    cleaned = (" ".join(p.split()) for p in paragraphs)
    return "\n\n".join(p for p in cleaned if p)


def extract_pages(source: Path | BinaryIO) -> list[Page]:
    """Extract cleaned text per page. Pages without text are skipped."""
    try:
        reader = PdfReader(source)
        raw_pages = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as exc:
        raise PdfIngestError(f"Could not read PDF: {exc}") from exc

    pages = [
        Page(number=i, text=text)
        for i, raw in enumerate(raw_pages, start=1)
        if (text := clean_text(raw))
    ]
    if not pages:
        raise PdfIngestError(
            "The PDF contains no extractable text (scanned PDFs are not supported)."
        )
    return pages


def _segments(text: str, max_len: int) -> list[tuple[int, int]]:
    """Split text into (start, end) spans at sentence/paragraph boundaries, each <= max_len."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for match in _BOUNDARY_RE.finditer(text):
        spans.append((pos, match.end(1) if match.group(1) else match.start()))
        pos = match.end()
    spans.append((pos, len(text)))

    result: list[tuple[int, int]] = []
    for start, end in spans:
        if end <= start:
            continue
        while end - start > max_len:
            cut = text.rfind(" ", start, start + max_len)
            if cut <= start:
                cut = start + max_len  # a single "word" longer than max_len
            result.append((start, cut))
            start = cut + 1 if text[cut : cut + 1] == " " else cut
        if end > start:
            result.append((start, end))
    return result


def chunk_pages(
    pages: list[Page], doc_name: str, chunk_size: int = 1000, overlap: int = 150
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    page_starts: list[int] = []
    parts: list[str] = []
    offset = 0
    for page in pages:
        page_starts.append(offset)
        parts.append(page.text)
        offset += len(page.text) + 2  # "\n\n" separator
    text = "\n\n".join(parts)

    def page_at(char_offset: int) -> int:
        return pages[bisect_right(page_starts, char_offset) - 1].number

    spans = _segments(text, chunk_size)
    chunks: list[Chunk] = []
    i = 0
    while i < len(spans):
        j = i + 1
        while j < len(spans) and spans[j][1] - spans[i][0] <= chunk_size:
            j += 1
        start, end = spans[i][0], spans[j - 1][1]
        chunks.append(
            Chunk(
                doc_name=doc_name,
                chunk_index=len(chunks),
                page_start=page_at(start),
                page_end=page_at(end - 1),
                text=text[start:end].strip(),
            )
        )
        if j == len(spans):
            break
        # Start the next chunk with the trailing segments that fit into the overlap budget.
        k = j
        while k - 1 > i and end - spans[k - 1][0] <= overlap:
            k -= 1
        i = k
    return chunks
