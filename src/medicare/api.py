"""HTTP API: document upload and chat."""

from __future__ import annotations

import io
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from medicare.config import Settings
from medicare.embeddings import E5Embedder, Embedder
from medicare.llm import LLM, LLMError, OpenAICompatLLM
from medicare.pdf_ingest import PdfIngestError, chunk_pages, extract_pages
from medicare.rag import answer_question
from medicare.vector_store import ChunkStore

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
OPENAI_DEFAULT_LABEL = "OpenAI (default)"


@dataclass
class Services:
    settings: Settings
    embedder: Embedder
    store: ChunkStore
    llm: LLM
    # Embedded Qdrant is used from FastAPI's worker threads; serialise access to it.
    lock: threading.Lock = field(default_factory=threading.Lock)


def build_default_services(settings: Settings) -> Services:
    settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    embedder = E5Embedder(settings.embedding_model)
    client = QdrantClient(path=str(settings.qdrant_dir))
    store = ChunkStore(client, settings.collection, embedder.dimension)
    llm = OpenAICompatLLM(settings.llm_model, settings.llm_base_url, settings.llm_api_key)
    return Services(settings, embedder, store, llm)


class DocumentInfo(BaseModel):
    doc_name: str
    chunks: int
    pages: int | None = None


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class SourceOut(BaseModel):
    id: str
    doc_name: str
    page_start: int
    page_end: int
    text: str
    score: float


class ChatResponse(BaseModel):
    status: str
    answer: str
    sources: list[SourceOut]


def log_llm_config(settings: Settings) -> None:
    # uvicorn configures its own logger at INFO; the app's module logger would not be shown.
    startup_log = logging.getLogger("uvicorn.error")
    startup_log.info(
        "LLM endpoint: %s, model: %s",
        settings.llm_base_url or OPENAI_DEFAULT_LABEL,
        settings.llm_model,
    )
    if settings.llm_base_url is None and settings.llm_api_key is None:
        startup_log.warning(
            "Neither LLM_BASE_URL nor LLM_API_KEY is set: chat requests will fail. "
            "Set them in .env or export them (Ollama: LLM_BASE_URL=http://127.0.0.1:11434/v1)."
        )


def create_app(services: Services | None = None) -> FastAPI:
    """Build the app. Tests pass their own services; otherwise real ones are built at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if services is None:
            app.state.services = build_default_services(Settings())
        else:
            app.state.services = services
        log_llm_config(app.state.services.settings)
        yield

    app = FastAPI(title="Medicare mini knowledge base", lifespan=lifespan)

    def get_services() -> Services:
        return app.state.services

    @app.get("/health")
    def health() -> dict[str, str]:
        settings = get_services().settings
        return {
            "status": "ok",
            "llm_base_url": settings.llm_base_url or OPENAI_DEFAULT_LABEL,
            "llm_model": settings.llm_model,
        }

    @app.post("/documents", response_model=DocumentInfo)
    def upload_document(file: UploadFile) -> DocumentInfo:
        svc = get_services()
        doc_name = Path(file.filename or "").name
        if not doc_name.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only .pdf files are accepted")
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File is too large (max 50 MB)")
        if not data.startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail="The file is not a PDF")

        try:
            pages = extract_pages(io.BytesIO(data))
        except PdfIngestError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        chunks = chunk_pages(pages, doc_name, svc.settings.chunk_size, svc.settings.chunk_overlap)
        vectors = svc.embedder.embed_passages([c.text for c in chunks])

        svc.settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        (svc.settings.uploads_dir / doc_name).write_bytes(data)
        with svc.lock:
            svc.store.replace_document(doc_name, chunks, vectors)
        logger.info("Ingested %s: %d pages, %d chunks", doc_name, len(pages), len(chunks))
        return DocumentInfo(doc_name=doc_name, chunks=len(chunks), pages=len(pages))

    @app.get("/documents", response_model=list[DocumentInfo])
    def list_documents() -> list[DocumentInfo]:
        svc = get_services()
        with svc.lock:
            docs = svc.store.list_documents()
        return [DocumentInfo(doc_name=name, chunks=count) for name, count in docs.items()]

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        svc = get_services()
        try:
            with svc.lock:
                result = answer_question(
                    request.question,
                    embedder=svc.embedder,
                    store=svc.store,
                    llm=svc.llm,
                    top_k=svc.settings.top_k,
                    min_score=svc.settings.min_score,
                )
        except LLMError as exc:
            logger.error("LLM failure: %s", exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return ChatResponse(
            status=result.status.value,
            answer=result.answer,
            sources=[SourceOut(**vars(s)) for s in result.sources],
        )

    return app


app = create_app()
