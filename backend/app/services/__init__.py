"""Services package export."""

from backend.app.services.chunker import DocumentChunk, chunk_page, estimate_tokens
from backend.app.services.embeddings import Embedder, FastEmbedAdapter, smoke_test
from backend.app.services.eval import run_evaluation
from backend.app.services.extractor import ContentBlock, ExtractedPage, extract_page
from backend.app.services.generator import (
    GoogleGenAIClient,
    GroundedGenerator,
    MalformedModelOutputError,
    ProviderError,
    ProviderTimeoutError,
)
from backend.app.services.rag_service import AnswerService, AskTrace
from backend.app.services.scraper import PoliteScraper, load_extracted_pages
from backend.app.services.store import (
    IndexConfigMismatchError,
    IndexUnavailableError,
    RetrievedChunk,
    VectorStore,
)
from backend.app.services.urls import canonicalize_page_url, normalize_url, read_urls_file

__all__ = [
    "AnswerService",
    "AskTrace",
    "ContentBlock",
    "DocumentChunk",
    "Embedder",
    "ExtractedPage",
    "FastEmbedAdapter",
    "GoogleGenAIClient",
    "GroundedGenerator",
    "IndexConfigMismatchError",
    "IndexUnavailableError",
    "MalformedModelOutputError",
    "PoliteScraper",
    "ProviderError",
    "ProviderTimeoutError",
    "RetrievedChunk",
    "VectorStore",
    "canonicalize_page_url",
    "chunk_page",
    "estimate_tokens",
    "extract_page",
    "load_extracted_pages",
    "normalize_url",
    "read_urls_file",
    "run_evaluation",
    "smoke_test",
]
