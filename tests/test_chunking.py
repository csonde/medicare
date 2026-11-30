import io

import pytest

from medicare.pdf_ingest import Page, PdfIngestError, chunk_pages, clean_text, extract_pages
from tests.helpers import make_pdf


def _sentences(n: int, prefix: str = "Sentence") -> str:
    return " ".join(f"{prefix} number {i} is about something." for i in range(n))


def test_clean_text_rejoins_hyphenation_and_keeps_paragraphs() -> None:
    raw = "The old fisher-\nman went\nto sea.\n\n  Next   paragraph here."
    assert clean_text(raw) == "The old fisherman went to sea.\n\nNext paragraph here."


def test_chunks_respect_size_and_cover_all_text() -> None:
    pages = [Page(1, _sentences(40))]
    chunks = chunk_pages(pages, "doc.pdf", chunk_size=300, overlap=60)

    assert len(chunks) > 1
    assert all(len(c.text) <= 300 for c in chunks)
    # Every sentence appears in at least one chunk, and chunks end at sentence boundaries.
    for i in range(40):
        assert any(f"Sentence number {i} is" in c.text for c in chunks)
    assert all(c.text.endswith(".") for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_consecutive_chunks_overlap() -> None:
    chunks = chunk_pages([Page(1, _sentences(40))], "doc.pdf", chunk_size=300, overlap=80)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        first_sentence_of_next = nxt.text.split(". ")[0]
        assert first_sentence_of_next in prev.text


def test_chunks_record_page_span() -> None:
    pages = [Page(1, _sentences(5, "Alpha")), Page(2, _sentences(5, "Beta")), Page(7, "Last page.")]
    chunks = chunk_pages(pages, "doc.pdf", chunk_size=250, overlap=0)

    markers = {"Alpha": 1, "Beta": 2, "Last page": 7}
    for chunk in chunks:
        pages_in_chunk = [page for marker, page in markers.items() if marker in chunk.text]
        assert (chunk.page_start, chunk.page_end) == (min(pages_in_chunk), max(pages_in_chunk))
    assert {c.page_start for c in chunks} | {c.page_end for c in chunks} >= {1, 2, 7}


def test_overlong_sentence_is_split_at_word_boundaries() -> None:
    long_sentence = " ".join(["word"] * 200)  # ~1000 chars without punctuation
    chunks = chunk_pages([Page(1, long_sentence)], "doc.pdf", chunk_size=100, overlap=0)
    assert all(len(c.text) <= 100 for c in chunks)
    assert all(set(c.text.split()) == {"word"} for c in chunks)


def test_point_ids_are_deterministic_and_unique() -> None:
    a = chunk_pages([Page(1, _sentences(30))], "doc.pdf", chunk_size=200, overlap=0)
    b = chunk_pages([Page(1, _sentences(30))], "doc.pdf", chunk_size=200, overlap=0)
    assert [c.point_id for c in a] == [c.point_id for c in b]
    assert len({c.point_id for c in a}) == len(a)


def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_pages([Page(1, "x.")], "doc.pdf", chunk_size=100, overlap=100)


def test_extract_pages_reads_text_per_page() -> None:
    pdf = make_pdf(["Hello first page.", "", "Third page text."])
    pages = extract_pages(io.BytesIO(pdf))
    assert [(p.number, p.text) for p in pages] == [
        (1, "Hello first page."),
        (3, "Third page text."),
    ]


def test_extract_pages_rejects_pdf_without_text() -> None:
    with pytest.raises(PdfIngestError):
        extract_pages(io.BytesIO(make_pdf(["", ""])))
