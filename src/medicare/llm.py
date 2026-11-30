"""Chat model client for any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM, ...)."""

from __future__ import annotations

from typing import Protocol

from openai import OpenAI, OpenAIError


class LLM(Protocol):
    def complete_json(self, system: str, user: str) -> str:
        """Return the model's reply, which is asked to be a JSON object."""
        ...


class LLMError(RuntimeError):
    """The language model could not be reached or returned no content."""


class OpenAICompatLLM:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None) -> None:
        # Local servers such as Ollama ignore the key, but the SDK requires a non-empty one.
        if api_key is None and base_url is not None:
            api_key = "not-needed"
        self._base_url = base_url
        self._api_key = api_key
        self._model = model
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        # Created on first use so the app can start (and ingest PDFs) before a key is configured.
        if self._client is None:
            try:
                self._client = OpenAI(base_url=self._base_url, api_key=self._api_key)
            except OpenAIError as exc:
                raise LLMError(f"LLM client is not configured: {exc}") from exc
        return self._client

    def complete_json(self, system: str, user: str) -> str:
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
                temperature=0,
            )
        except OpenAIError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise LLMError("LLM returned an empty response")
        return content
