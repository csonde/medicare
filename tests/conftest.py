import pytest

from tests.helpers import FakeLLM, HashEmbedder


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()
