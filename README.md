# Medicare — mini knowledge base from PDF documents

Upload PDF documents and ask questions about them in a chat. Answers are grounded in retrieved passages; each
answer shows the source document, pages and the supporting snippet. The app says when the documents do not
contain enough information, and refuses to invent connections between different works.

- Architecture, data flow and decisions: [docs/architecture.md](docs/architecture.md)
- Implementation plan given to the AI assistant: [docs/plan.md](docs/plan.md)
- Development rules for the AI assistant: [CLAUDE.md](CLAUDE.md)
- Manual test cases: [docs/manual_tests.md](docs/manual_tests.md)

## Requirements

- Python 3.12, [Poetry](https://python-poetry.org/)
- An OpenAI-compatible LLM endpoint: an OpenAI API key, **or** a local [Ollama](https://ollama.com/) install
- ~1 GB disk for dependencies (CPU-only torch) plus ~500 MB for the embedding model (downloaded on first start)

## Setup and start

```bash
poetry install

# Configure the LLM: copy .env.example to .env and edit it (never commit .env). Either OpenAI:
#   LLM_API_KEY=sk-...
#   LLM_MODEL=gpt-4o-mini
# ...or a local model via Ollama (the URL must end in /v1, not /api/chat):
#   ollama pull qwen2.5:7b
#   LLM_BASE_URL=http://127.0.0.1:11434/v1
#   LLM_MODEL=qwen2.5:7b
cp .env.example .env

# Terminal 1: backend (http://localhost:8000, API docs at /docs)
poetry run uvicorn medicare.api:app --port 8000

# Terminal 2: UI (http://localhost:8501)
poetry run streamlit run src/medicare/ui.py
```

In the UI: select the PDFs in the sidebar, press **Process**, then ask questions in the chat.
Data is stored under `data/` (`uploads/` for PDFs, `qdrant/` for the vector index); delete the folder to reset.

Configuration: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`,
`TOP_K`, `MIN_SCORE`, `DATA_DIR`, `API_URL` (UI → backend). See `.env.example`. Values are read from `.env` in the
directory you start the app in; variables exported in the shell take precedence (`unset VAR` to drop a stale one).

Check which LLM the backend uses: the startup log prints the endpoint and model, and
`curl -s localhost:8000/health` returns them (the key is never shown).

## Tests

```bash
poetry run pytest          # unit + API tests; no network, model download or API key needed
poetry run ruff check .
```

- `tests/test_chunking.py` — text cleaning, chunk size/overlap, page mapping, PDF extraction (unit)
- `tests/test_rag.py` — score threshold, prompt construction and injection escaping, LLM reply validation (unit)
- `tests/test_api.py` — upload → chat end to end through FastAPI with in-memory Qdrant, a deterministic fake
  embedder and a fake LLM (API)

## Models, services and tools

- Embeddings: `intfloat/multilingual-e5-small` (local, sentence-transformers, CPU)
- LLM: any OpenAI-compatible chat model; default `gpt-4o-mini`, suggested local model `qwen2.5:7b` via Ollama (not yet tried)
- Vector DB: Qdrant (embedded local mode via `qdrant-client`)
- PDF text extraction: `pypdf`
- AI development tool: Claude Code (Claude Opus) — planning, code, tests and docs; rules in `CLAUDE.md`,
  plan in `docs/plan.md`

## Known limitations

- Text PDFs only (no OCR); layout (columns, footnotes, headers) is not reconstructed.
- `MIN_SCORE` (default 0.80) is a starting value for e5 cosine scores; it should be tuned on the real documents.
- Each question is answered independently (no follow-up context).
- Embedded Qdrant allows one backend process; requests are serialised.
- False-premise detection and injection resistance depend on the LLM following instructions; small local models
  are less reliable than hosted ones.
- No authentication; intended for local use.

## Next steps

Hybrid search (BM25 + vectors) and reranking, an evaluation set with hit@k / groundedness metrics, streaming
answers, conversation memory, background ingestion, Qdrant server + Docker Compose.

## Voice input and output (idea)

Record audio in the UI (`st.audio_input`), transcribe it with a speech-to-text model (e.g. Whisper via API, or
`faster-whisper` locally, both support Hungarian), and send the text to the existing `/chat` endpoint. Convert the
answer to speech with a TTS service (e.g. OpenAI TTS, Azure Speech) and play it back with `st.audio`. The RAG
pipeline does not change; only a `/transcribe` endpoint and a TTS call are added.

## Enterprise rollout — what would be needed

- Authentication/SSO and per-user or per-group document access (filter by ACL in the vector search).
- Qdrant server (or managed) with backups; object storage for PDFs; containerised deployment.
- An approved LLM provider with a data processing agreement (or self-hosted model), secrets in a vault.
- Monitoring, logging and audit of questions/answers; cost and rate limits.
- Evaluation and regression test suite for answer quality; review of prompt-injection and data-leak risks;
  GDPR / data retention rules for uploaded documents.

## Time spent

4h

## License

Copyright (C) 2026 Gergely Csönde

This project is licensed under the [GNU Affero General Public License v3.0 or later](LICENSE)
(AGPL-3.0-or-later). You may use, modify and share it, provided you keep the copyright notice and
release derivative works, including versions offered as a network service, under the same license.
