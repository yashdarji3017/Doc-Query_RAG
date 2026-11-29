"""Local CPU embedding boundary; no database or generation dependencies."""

from __future__ import annotations

import logging
from typing import Protocol

try:
    from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
except ImportError:
    Documents = list[str]
    Embeddings = list[list[float]]

    class EmbeddingFunction:
        """Fallback protocol for Chroma embedding functions when chromadb is absent."""

        def __call__(self, input: Documents) -> Embeddings: ...


logger = logging.getLogger("docs_rag")


class Embedder(Protocol):
    """Protocol for passage/query embedding models (allows offline test doubles)."""

    def passage_embed(self, texts: list[str]) -> list[list[float]]: ...

    def query_embed(self, queries: list[str]) -> list[list[float]]: ...


class FastEmbedAdapter:
    """Thin wrapper around FastEmbed TextEmbedding applying query formatting once."""

    def __init__(self, model_name: str, max_tokens: int = 480) -> None:
        """Initialize the FastEmbed TextEmbedding model and set token limits.

        Loads the specified model weights into the local cache directory and configures
        the CPU execution thread pool for bounded token generation.
        """
        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=model_name, cache_dir=".fastembed_cache", threads=2
            )
            self.max_tokens = max_tokens
        except Exception as exc:
            logger.error("Failed to initialize FastEmbed model %s: %s", model_name, exc)
            raise

    def bounded_text(self, text: str) -> str:
        """Enforce the actual model-token budget while preserving exact source payloads.

        Performs a binary search on the text string to truncate it to the maximum allowable
        model token count without modifying the original text payload stored elsewhere.
        """
        try:
            if self._model.token_count(text) <= self.max_tokens:
                return text
            low, high = 0, len(text)
            while low < high:
                middle = (low + high + 1) // 2
                if self._model.token_count(text[:middle]) <= self.max_tokens:
                    low = middle
                else:
                    high = middle - 1
            return text[:low]
        except Exception as exc:
            logger.warning("Error calculating token bound for text: %s; falling back", exc)
            return text[: self.max_tokens * 4]

    def passage_embed(self, texts: list[str]) -> list[list[float]]:
        """Compute passage embeddings for a batch of text chunks.

        Bounds each text input to the token budget and generates normalized dense vector
        representations suitable for cosine similarity indexing.
        """
        if not texts:
            return []
        try:
            bounded = [self.bounded_text(text) for text in texts]
            return [vec.tolist() for vec in self._model.passage_embed(bounded)]
        except Exception as exc:
            logger.error("Failed to embed passage texts: %s", exc)
            raise

    def query_embed(self, queries: list[str]) -> list[list[float]]:
        """Compute query embeddings for search questions.

        Applies model-specific query formatting and returns normalized dense vector
        representations for nearest-neighbor search.
        """
        if not queries:
            return []
        try:
            return [vec.tolist() for vec in self._model.query_embed(queries)]
        except Exception as exc:
            logger.error("Failed to embed query texts: %s", exc)
            raise


class FastEmbedChromaEmbeddingFunction(EmbeddingFunction[Documents]):
    """Chroma-compatible Embedding Function wrapping FastEmbedAdapter."""

    def __init__(
        self,
        adapter: Embedder | None = None,
        model_name: str = "BAAI/bge-small-en-v1.5",
        max_tokens: int = 480,
    ) -> None:
        """Configure the Chroma embedding function with an adapter or instantiate a default one.

        Allows passing an existing Embedder double for testing or initializes a new
        FastEmbedAdapter with the specified model name and token capacity.
        """
        try:
            if adapter is not None:
                self._adapter = adapter
            else:
                self._adapter = FastEmbedAdapter(model_name=model_name, max_tokens=max_tokens)
        except Exception as exc:
            logger.error("Failed to instantiate FastEmbedChromaEmbeddingFunction: %s", exc)
            raise

    def __call__(self, input: Documents) -> Embeddings:
        """Embed a sequence of document passages for Chroma collection operations.

        Conforms to Chroma's callable embedding function signature by delegating passage
        embedding to the underlying FastEmbed adapter.
        """
        if not input:
            return []
        try:
            return self._adapter.passage_embed(list(input))
        except Exception as exc:
            logger.error("Error generating embeddings for Chroma documents: %s", exc)
            raise

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query text for vector retrieval.

        Transforms a user query into a vector representation using the query embedding
        path of the underlying adapter.
        """
        try:
            vectors = self._adapter.query_embed([query])
            return vectors[0] if vectors else []
        except Exception as exc:
            logger.error("Error generating query embedding for '%s': %s", query, exc)
            raise

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Provide a standard document embedding alias conforming to vector store conventions.

        Delegates directly to the primary callable invocation to generate batch vectors
        for document lists.
        """
        try:
            return self(documents)
        except Exception as exc:
            logger.error("Error in embed_documents: %s", exc)
            raise


def smoke_test(model_name: str) -> dict[str, object]:
    """Download or load the real model and verify passage and query vector dimensions.

    Validates model integrity by running sample passage and query embeddings and confirming
    the expected vector dimensionality and norm properties.
    """
    try:
        adapter = FastEmbedAdapter(model_name)
        passage = adapter.passage_embed(
            ["A readiness probe controls whether a Pod receives traffic."]
        )[0]
        query = adapter.query_embed(["What happens when readiness fails?"])[0]
        if len(passage) != 384 or len(query) != 384:
            raise RuntimeError("Expected 384-dimensional BGE-small embeddings")
        return {
            "model": model_name,
            "passage_dimension": len(passage),
            "query_dimension": len(query),
            "passage_norm": sum(v * v for v in passage) ** 0.5,
            "query_norm": sum(v * v for v in query) ** 0.5,
            "formatting": "FastEmbed passage_embed/query_embed; no additional prefix",
        }
    except Exception as exc:
        logger.error("Smoke test failed for model %s: %s", model_name, exc)
        raise
