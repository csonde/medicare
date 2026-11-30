from pathlib import Path

import pytest

from medicare.config import Settings, load_env_file


@pytest.fixture
def env_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("LLM_BASE_URL", "LLM_MODEL", "TOP_K"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / ".env").write_text(
        "LLM_BASE_URL=http://127.0.0.1:11434/v1\nLLM_MODEL=from-dotenv\nTOP_K=3\n"
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_settings_are_read_from_env_file(env_dir: Path) -> None:
    load_env_file()
    settings = Settings()
    assert settings.llm_base_url == "http://127.0.0.1:11434/v1"
    assert settings.llm_model == "from-dotenv"
    assert settings.top_k == 3


def test_exported_variable_wins_over_env_file(
    env_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_MODEL", "from-shell")
    load_env_file()
    assert Settings().llm_model == "from-shell"
