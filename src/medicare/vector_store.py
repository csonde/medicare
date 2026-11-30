"""Qdrant-backed chunk store."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from medicare.pdf_ingest import Chunk


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


def _doc_filter(doc_name: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="doc_name", match=models.MatchValue(value=doc_name))]
    )


class ChunkStore:
    def __init__(self, client: QdrantClient, collection: str, dimension: int) -> None:
        self._client = client
        self._collection = collection
        if not client.collection_exists(collection):
            client.create_collection(
                collection,
                vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            )

    def replace_document(
        self, doc_name: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> None:
        """Store a document's chunks, replacing chunks stored earlier under the same name."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.delete_document(doc_name)
        points = [
            models.PointStruct(
                id=chunk.point_id,
                vector=vector,
                payload={
                    "doc_name": chunk.doc_name,
                    "chunk_index": chunk.chunk_index,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self._client.upsert(self._collection, points=points)

    def delete_document(self, doc_name: str) -> None:
        self._client.delete(
            self._collection, points_selector=models.FilterSelector(filter=_doc_filter(doc_name))
        )

    def search(self, vector: list[float], limit: int) -> list[ScoredChunk]:
        response = self._client.query_points(
            self._collection, query=vector, limit=limit, with_payload=True
        )
        return [
            ScoredChunk(chunk=Chunk(**point.payload), score=point.score)
            for point in response.points
            if point.payload is not None
        ]

    def list_documents(self) -> dict[str, int]:
        """Document name -> number of stored chunks."""
        counts: Counter[str] = Counter()
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection, limit=256, offset=offset, with_payload=["doc_name"]
            )
            counts.update(p.payload["doc_name"] for p in points if p.payload)
            if offset is None:
                return dict(sorted(counts.items()))
