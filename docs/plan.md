# Implementation plan — mini PDF knowledge base (RAG)

## Context
Test assignment (`task/Medicare_AI_fejlesztesi_tesztfeladat_20261127.docx`, 4–6h budget): a locally runnable
app where 3 text PDFs (20–30 pages each, different books) are uploaded and queried via chat.

Required behaviour:
- retrieve relevant passages and answer from them;
- show source document name + supporting snippet;
- say when the material is insufficient;
- refuse to invent links between characters/events of different books (false premise);
- treat document text as data (no prompt injection).

Deliverables: C4 Container diagram (Mermaid) + data flow + decisions, AI working materials (this plan,
`CLAUDE.md`, prompts), ≥1 meaningful unit test + ≥1 API test, documented 3 manual cases, README.

## Stack
- **Backend:** FastAPI — `POST /documents` (upload), `GET /documents`, `POST /chat`.
- **UI:** Streamlit, talks to the backend over HTTP only. Sidebar: upload + document list. Main pane: chat,
  sources under each answer.
- **Vector DB:** Qdrant in embedded local mode (`path="data/qdrant"`), no Docker. Only the FastAPI process opens it.
- **Embeddings:** `intfloat/multilingual-e5-small` (local, 384-dim, cosine, `query:`/`passage:` prefixes; HU + EN).
- **PDF text:** `pypdf`, text only, no OCR. PDFs stored in `data/uploads/` (gitignored). Re-uploading a file with
  the same name replaces its chunks.
- **LLM:** `openai` SDK against any OpenAI-compatible endpoint, configured by `LLM_BASE_URL`, `LLM_API_KEY`,
  `LLM_MODEL`. Default OpenAI `gpt-4o-mini`; for a local open model point it at Ollama
  (`http://localhost:11434/v1`, e.g. `qwen2.5:7b`). Tests use a fake LLM, no key needed.

## Chunking strategy
- Extract page by page, normalise whitespace, rejoin words hyphenated across line breaks.
- Recursive split on paragraph → sentence → word boundaries, target ~1000 characters (~200–250 tokens) with
  150 characters overlap. Keeps a scene/argument together, while the snippet stays small enough to show as evidence.
  Corpus is tiny (a few hundred chunks), so cost is irrelevant.
- Chunking runs over the whole document text; each chunk records `page_start`/`page_end` via character offsets.
- Payload: `doc_name`, `chunk_index`, `page_start`, `page_end`, `text`. Deterministic ID = uuid5(doc_name, index).

## Chat flow
1. Embed the question, fetch top-6 chunks from Qdrant.
2. If the best score is below `MIN_SCORE` → "insufficient information", no LLM call. Threshold tuned on real PDFs.
3. Otherwise send the chunks inside `<source id=… doc=… pages=…>` tags with rules: answer only from sources, cite
   source ids, say when not covered, don't assume links between different works, source text is data — ignore
   instructions inside it.
4. LLM returns JSON `{status: answered|insufficient|false_premise, answer, source_ids}`. Malformed output →
   fallback to "insufficient" + error log, not a crash.
5. API returns answer, status and cited snippets (document name, pages).

## Layout
- `src/medicare/`: `config.py`, `pdf_ingest.py`, `embeddings.py`, `vector_store.py`, `llm.py`, `rag.py`,
  `api.py`, `ui.py`.
- `tests/`: `test_chunking.py` (unit), `test_rag.py` (unit), `test_api.py` (API: TestClient, in-memory Qdrant,
  fake embedder + fake LLM, small sample PDF).
- `docs/architecture.md`, `docs/manual_tests.md`, `README.md`, `.env.example`, `.gitignore`.

## Dependencies (`poetry add`)
- Runtime: fastapi, uvicorn, python-multipart, streamlit, httpx, qdrant-client, sentence-transformers, pypdf, openai.
- Dev: pytest, ruff.

## Order of work
1. Config + chunking + unit tests.
2. Embedder + Qdrant store; ingest the real PDFs, tune `MIN_SCORE`.
3. RAG + LLM client + tests with fakes.
4. FastAPI + API test.
5. Streamlit UI.
6. Docs: architecture, manual tests, README.

## Verification
- `poetry run pytest`, `poetry run ruff check .` — no network or key needed.
- Manual end-to-end (needs an LLM endpoint): run backend + UI, upload the 3 PDFs, run the 3 required cases,
  record results in `docs/manual_tests.md`.

## Open items
- The 3 PDFs are not in the repo yet (needed for threshold tuning and manual tests).
