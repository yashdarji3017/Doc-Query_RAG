"""Application configuration loaded from environment variables and defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Central configuration for scraping, chunking, indexing, retrieval, and generation."""

    APP_NAME: str = "Grounded Documentation Q&A"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False

    urls_file: Path = Path("urls.txt")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    chroma_dir: Path = Path("data/chroma")
    eval_reports_dir: Path = Path("data/eval_reports")
    eval_questions_file: Path = Path("data/eval/development_verified.jsonl")

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_target_tokens: int = 300
    chunk_max_tokens: int = 450
    embed_max_tokens: int = 480

    top_k: int = 6

    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_timeout_s: float = 25.0
    evidence_max_chars: int = 60000

    user_agent: str = "docs-rag/0.1"
    http_timeout_s: float = 20.0
    rate_limit_s: float = 0.3
    max_retries: int = 2

    max_question_chars: int = 1000

    def __post_init__(self) -> None:
        """Validate numeric configuration parameters, bounds, and token limits.

        Ensures that timeouts, token thresholds, and limits are strictly positive
        and compliant with embedding model context window boundaries.
        """
        try:
            for name in (
                "chunk_target_tokens",
                "chunk_max_tokens",
                "embed_max_tokens",
                "top_k",
                "gemini_timeout_s",
                "http_timeout_s",
                "max_question_chars",
                "evidence_max_chars",
            ):
                if getattr(self, name) <= 0:
                    raise ValueError(f"{name} must be positive")
            if self.chunk_target_tokens > self.chunk_max_tokens:
                raise ValueError("chunk_target_tokens must not exceed chunk_max_tokens")
            if self.embed_max_tokens > 480:
                raise ValueError("embed_max_tokens must leave room within BGE's 512-token window")
            if self.max_retries < 0 or self.rate_limit_s < 0:
                raise ValueError("Retries and rate limit cannot be negative")
        except Exception as exc:
            raise ValueError(f"Configuration validation failed: {exc}") from exc

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> Settings:
        """Load settings from `.env` (if present) and environment variables.

        Args:
            env_file: Optional explicit file path to a .env configuration file.

        Returns:
            A fully initialized and validated Settings instance.
        """
        try:
            if env_file is not None:
                load_dotenv(dotenv_path=env_file, override=False)
            else:
                load_dotenv(override=False)

            defaults = cls()
            values: dict[str, object] = {}
            for setting_field in fields(cls):
                name = f"DOCS_RAG_{setting_field.name.upper()}"
                raw = os.getenv(name)
                if raw is None:
                    raw = os.getenv(f"K8S_RAG_{setting_field.name.upper()}")
                if raw is None and (
                    setting_field.name.startswith("gemini_")
                    or setting_field.name in ("APP_NAME", "APP_VERSION", "DEBUG")
                ):
                    raw = os.getenv(setting_field.name.upper())
                if raw is None:
                    continue
                default = getattr(defaults, setting_field.name)
                converter = Path if isinstance(default, Path) else type(default)
                try:
                    values[setting_field.name] = (
                        (raw or None) if default is None else converter(raw)
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid value for {name}") from exc
            return cls(**values)
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load application settings from environment: {exc}"
            ) from exc

    def indexing_signature(self) -> dict[str, object]:
        """Return the configuration fields that invalidate an existing index if changed.

        Returns:
            Dictionary mapping schema version and chunking configuration values.
        """
        try:
            return {
                "schema_version": 2,
                "embedding_model": self.embedding_model,
                "chunk_target_tokens": self.chunk_target_tokens,
                "chunk_max_tokens": self.chunk_max_tokens,
                "embed_max_tokens": self.embed_max_tokens,
            }
        except Exception as exc:
            raise RuntimeError(f"Failed generating indexing signature: {exc}") from exc


settings = Settings.from_env()
