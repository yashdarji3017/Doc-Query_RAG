"""Single-process Q&A orchestration shared by FastAPI, CLI, and evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Protocol

from backend.app.core.config import Settings
from backend.app.services.generator import GeneratedAnswer, GroundedGenerator
from backend.app.services.store import RetrievedChunk, VectorStore


class Retriever(Protocol):
    """Small retrieval contract used by production storage and offline test doubles."""

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]: ...

    def health_info(self) -> tuple[bool, str | None, int]: ...


@dataclass(frozen=True)
class AskTrace:
    """Full retrieval + generation result for API responses and evaluation."""

    retrieved: list[RetrievedChunk]
    result: GeneratedAnswer


class AnswerService:
    """Coordinates retrieval from VectorStore and grounded generation via Gemini."""

    def __init__(
        self,
        settings: Settings,
        store: Retriever | None = None,
        generator: GroundedGenerator | None = None,
    ) -> None:
        """Initialize AnswerService with settings, vector retriever, and generator.

        Accepts optional doubles for testing and synchronizes retrieval and generation
        operations using a re-entrant threading lock.
        """
        try:
            self.settings = settings
            self.store = store or VectorStore(settings)
            self.generator = generator or GroundedGenerator(settings)
            self._lock = RLock()
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize AnswerService: {exc}") from exc

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Expose vector retrieval independently so evaluation survives generation errors.

        Executes thread-safe query embedding and nearest-neighbor vector search
        to retrieve the top ranked documentation passages.
        """
        try:
            with self._lock:
                return self.store.retrieve(question, top_k=top_k)
        except Exception as exc:
            raise exc

    def health_info(self) -> tuple[bool, str | None, int]:
        """Query index health state without raising unhandled exceptions.

        Returns a tuple indicating whether the index is ready, the active collection name,
        and the total count of indexed document chunks.
        """
        try:
            with self._lock:
                return self.store.health_info()
        except Exception:
            return False, None, 0

    def generate(self, question: str, retrieved: list[RetrievedChunk]) -> GeneratedAnswer:
        """Execute grounded generation using retrieved documentation chunks.

        Enforces verified evidence quotes and returns a grounded answer or standard
        refusal using the shared generator component.
        """
        try:
            with self._lock:
                return self.generator.generate(question, retrieved)
        except Exception as exc:
            raise exc

    def answer_with_trace(self, question: str, top_k: int | None = None) -> AskTrace:
        """Retrieve ranked chunks and generate a verified grounded answer with trace.

        Returns both the list of retrieved documentation passages and the final
        generated answer object containing citation metadata.
        """
        try:
            retrieved = self.retrieve(question, top_k=top_k)
            result = self.generate(question, retrieved)
            return AskTrace(retrieved=retrieved, result=result)
        except Exception as exc:
            raise exc

    def answer(self, question: str, top_k: int | None = None) -> GeneratedAnswer:
        """Return only the final GeneratedAnswer for user questions.

        Orchestrates full retrieval and grounded generation, returning the validated
        answer or refusal alongside verified source citations.
        """
        try:
            return self.answer_with_trace(question, top_k=top_k).result
        except Exception as exc:
            raise exc
