# Architecture

## C4 Container diagram

```mermaid
C4Container
    title Mini knowledge base — containers

    Person(user, "User", "Uploads PDFs and asks questions")

    System_Boundary(app, "Mini knowledge base (runs locally)") {
        Container(ui, "Web UI", "Streamlit", "Upload panel, document list, chat with sources")
        Container(api, "Backend API", "FastAPI / Python", "Ingestion (extract, chunk, embed) and RAG answering")
        Container(emb, "Embedding model", "sentence-transformers, multilingual-e5-small", "In-process, CPU")
        ContainerDb(qdrant, "Vector store", "Qdrant (embedded, on-disk)", "Chunk vectors + payload: doc name, pages, text")
        ContainerDb(files, "PDF storage", "Local filesystem", "data/uploads/")
    }

    System_Ext(llm, "LLM", "OpenAI API or local Ollama (OpenAI-compatible)")

    Rel(user, ui, "Uses", "Browser")
    Rel(ui, api, "POST /documents, GET /documents, POST /chat", "HTTP/JSON")
    Rel(api, emb, "Embeds passages / queries", "in-process")
    Rel(api, qdrant, "Upsert / vector search", "qdrant-client local mode")
    Rel(api, files, "Stores uploaded PDFs")
    Rel(api, llm, "Grounded answer generation", "HTTPS, chat completions (JSON)")
```

## Context and data flow

**Ingestion** (`POST /documents`, `src/medicare/api.py`)
1. Validate: `.pdf` name, `%PDF` header, max 50 MB. Save to `data/uploads/<name>`.
2. Extract text per page with `pypdf` (`pdf_ingest.extract_pages`); rejoin hyphenated line breaks, keep
   paragraphs, collapse whitespace. A PDF without any text is rejected (422) — no OCR.
3. Chunk (`pdf_ingest.chunk_pages`): segment at sentence/paragraph boundaries, pack greedily to ≤1000 chars,
   150 chars overlap; each chunk records its first and last page.
4. Embed with `multilingual-e5-small` (`passage:` prefix, normalised) and store in Qdrant with payload
   `doc_name, chunk_index, page_start, page_end, text`. Point ids are deterministic; re-uploading a file with the
   same name first deletes its old chunks.

**Answering** (`POST /chat`, `src/medicare/rag.py`)
1. Embed the question (`query:` prefix), retrieve top-6 chunks by cosine similarity.
2. If the best score is below `MIN_SCORE` → return `insufficient` without calling the LLM.
3. Otherwise build the prompt: fixed system rules + sources as `<source id="S1" doc=".." pages="..">` blocks.
   Document text is HTML-escaped so it cannot close or forge tags.
4. The LLM must reply with JSON `{status, answer, source_ids}`; `status ∈ answered | insufficient | false_premise`.
5. The reply is validated: malformed JSON, unknown status, or an `answered` reply without a valid citation is
   downgraded to `insufficient`. Only cited sources are returned and shown under the answer (document name,
   pages, snippet).

## Key decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| FastAPI backend + Streamlit UI | Clear HTTP API that can be tested with `TestClient`; Streamlit gives a chat UI in ~150 lines | Two processes to start |
| Qdrant embedded mode | Real vector DB, no Docker/server for reviewers; same client API as a Qdrant server | Single process only; swap to `QdrantClient(url=...)` for a server |
| multilingual-e5-small, local | Free, offline, handles Hungarian + English, small (384 dim) | torch dependency (large install); weaker than large API embedding models |
| ~1000 char chunks, 150 overlap, sentence-aligned | Big enough to hold a scene/argument, small enough to show as evidence; corpus is tiny (3 × 20–30 pages) | No semantic/section-aware chunking |
| Score threshold before the LLM | Cheap, deterministic "not enough information" path; no hallucination chance | Threshold needs tuning per embedding model; a too-high value hides answerable questions |
| LLM decides answered / insufficient / false_premise, JSON output | Handles cases retrieval cannot (relevant chunks retrieved but question presupposes a false link) | Depends on instruction-following of the model; small local models are less reliable |
| Prompt-injection defence: rules in system prompt, sources as escaped tagged data, output schema + citation validation | Instructions in documents cannot change the output format or invent sources | Not a complete defence; a model can still be swayed in the free-text answer |
| OpenAI-compatible client with configurable base URL | Same code for OpenAI and local Ollama; no vendor lock-in | Relies on `response_format=json_object` support of the endpoint |

## Not implemented / future work

- Hybrid search (BM25 + vectors) and a reranker for better recall on names.
- Per-document diversity in retrieval; conversation memory (each question is answered independently).
- Streaming answers; async ingestion for large PDFs; OCR for scanned PDFs.
- Evaluation set with automatic scoring of groundedness.
- Voice input/output (see README).
