from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from medicare.api import Services, create_app
from medicare.config import Settings
from medicare.vector_store import ChunkStore
from tests.helpers import FakeLLM, HashEmbedder, make_pdf


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def client(tmp_path: Path, llm: FakeLLM) -> Iterator[TestClient]:
    embedder = HashEmbedder()
    services = Services(
        settings=Settings(
            data_dir=tmp_path,
            min_score=0.2,
            top_k=3,
            llm_base_url="http://127.0.0.1:11434/v1",
            llm_api_key="secret-key",
            llm_model="test-model",
        ),
        embedder=embedder,
        store=ChunkStore(QdrantClient(":memory:"), "test", embedder.dimension),
        llm=llm,
    )
    with TestClient(create_app(services)) as test_client:
        yield test_client


def _upload(client: TestClient, name: str, pages: list[str]):
    return client.post("/documents", files={"file": (name, make_pdf(pages), "application/pdf")})


def test_upload_then_chat_returns_grounded_answer_with_source(
    client: TestClient, llm: FakeLLM, tmp_path: Path
) -> None:
    response = _upload(
        client,
        "lighthouse.pdf",
        ["The lighthouse keeper Elias lit the lamp every night.", "A storm broke the old pier."],
    )
    assert response.status_code == 200
    assert response.json() == {"doc_name": "lighthouse.pdf", "chunks": 1, "pages": 2}
    assert (tmp_path / "uploads" / "lighthouse.pdf").is_file()

    llm.reply = {"status": "answered", "answer": "Elias, every night.", "source_ids": ["S1"]}
    response = client.post("/chat", json={"question": "Who lit the lighthouse lamp?"})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "answered"
    assert body["answer"] == "Elias, every night."
    assert body["sources"][0]["doc_name"] == "lighthouse.pdf"
    assert "lighthouse keeper Elias" in body["sources"][0]["text"]
    assert (body["sources"][0]["page_start"], body["sources"][0]["page_end"]) == (1, 2)


def test_reupload_replaces_chunks_and_lists_documents(client: TestClient) -> None:
    _upload(client, "a.pdf", ["First version."])
    _upload(client, "a.pdf", ["Second version."])
    _upload(client, "b.pdf", ["Other book."])

    response = client.get("/documents")
    assert response.status_code == 200
    assert response.json() == [
        {"doc_name": "a.pdf", "chunks": 1, "pages": None},
        {"doc_name": "b.pdf", "chunks": 1, "pages": None},
    ]


def test_chat_with_unrelated_question_reports_insufficient(
    client: TestClient, llm: FakeLLM
) -> None:
    _upload(client, "lighthouse.pdf", ["The lighthouse keeper Elias lit the lamp."])
    response = client.post("/chat", json={"question": "Brazilian GDP statistics?"})
    assert response.status_code == 200
    assert response.json()["status"] == "insufficient"
    assert llm.calls == []


@pytest.mark.parametrize(
    ("name", "content", "status"),
    [
        ("notes.txt", b"%PDF-1.4 fake", 400),
        ("fake.pdf", b"hello", 400),
        ("empty.pdf", make_pdf([""]), 422),
    ],
)
def test_upload_rejects_invalid_files(
    client: TestClient, name: str, content: bytes, status: int
) -> None:
    response = client.post("/documents", files={"file": (name, content, "application/pdf")})
    assert response.status_code == status


def test_chat_validates_question(client: TestClient) -> None:
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_health_shows_llm_config_without_key(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "llm_base_url": "http://127.0.0.1:11434/v1",
        "llm_model": "test-model",
    }
    assert "secret-key" not in response.text
