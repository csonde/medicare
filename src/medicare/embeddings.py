"""Text embedding models."""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    dimension: int

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class E5Embedder:
    """multilingual-e5 models expect 'passage: ' / 'query: ' prefixes."""

    def __init__(self, model_name: str) -> None:
        # Imported lazily: loading torch is slow and not needed by tests that use fakes.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        dimension = self._model.get_sentence_embedding_dimension()
        if dimension is None:
            raise RuntimeError(f"Could not determine embedding dimension of {model_name}")
        self.dimension = dimension

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            [f"passage: {t}" for t in texts], normalize_embeddings=True, batch_size=32
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(f"query: {text}", normalize_embeddings=True)
        return vector.tolist()
