"""Configuration migration and documentation-independent extraction regressions."""

from pathlib import Path

import pytest

from backend.app.core.config import Settings
from backend.app.services.extractor import extract_page


def test_environment_overrides_and_legacy_fallback(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("K8S_RAG_TOP_K", "3")
    monkeypatch.setenv("DOCS_RAG_TOP_K", "8")
    monkeypatch.setenv("DOCS_RAG_RAW_DIR", str(tmp_path / "articles"))
    monkeypatch.setenv("DOCS_RAG_HTTP_TIMEOUT_S", "12.5")
    monkeypatch.setenv("DOCS_RAG_EVAL_QUESTIONS_FILE", str(tmp_path / "questions.jsonl"))
    cfg = Settings.from_env(tmp_path / "missing.env")
    assert cfg.top_k == 8
    assert cfg.raw_dir == tmp_path / "articles"
    assert cfg.http_timeout_s == 12.5
    assert cfg.eval_questions_file == tmp_path / "questions.jsonl"
    monkeypatch.delenv("DOCS_RAG_TOP_K")
    assert Settings.from_env(tmp_path / "missing.env").top_k == 3


def test_invalid_numeric_configuration_names_setting(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DOCS_RAG_TOP_K", "invalid")
    with pytest.raises(ValueError, match="DOCS_RAG_TOP_K"):
        Settings.from_env(tmp_path / "missing.env")


def test_generic_document_title_is_preserved() -> None:
    page = extract_page(
        "<html><head><title>Guide | Example</title></head>"
        "<body><main><p>Example documentation.</p></main></body></html>",
        "https://example.com/guide/",
        "https://example.com/guide/",
    )
    assert page.title == "Guide | Example"
