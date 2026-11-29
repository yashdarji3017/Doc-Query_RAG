"""Offline tests for structure-aware chunking, idempotent indexing, and failed update recovery."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import chromadb
import pytest

from backend.app.core.config import Settings
from backend.app.services.chunker import chunk_page, estimate_tokens
from backend.app.services.extractor import ContentBlock, ExtractedPage
from backend.app.services.store import IndexConfigMismatchError, VectorStore
from backend.tests.fakes import MemoryClient


class DeterministicFakeEmbedder:
    """Fast deterministic 8-dim embedder for offline unit tests."""

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.passage_calls = 0
        self.query_calls = 0
        self.fail_on_call = fail_on_call

    def _vec(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vals = [((b / 255.0) * 2.0 - 1.0) for b in digest[:8]]
        norm = sum(v * v for v in vals) ** 0.5 or 1.0
        return [v / norm for v in vals]

    def passage_embed(self, texts: list[str]) -> list[list[float]]:
        self.passage_calls += 1
        if self.fail_on_call is not None and self.passage_calls == self.fail_on_call:
            raise RuntimeError("Simulated embedder crash")
        return [self._vec(t) for t in texts]

    def query_embed(self, queries: list[str]) -> list[list[float]]:
        self.query_calls += 1
        return [self._vec(q) for q in queries]


def test_long_code_block_preserved_intact_while_embed_text_bounded(tmp_path: Path) -> None:
    long_yaml = "\n".join(
        ["apiVersion: v1", "kind: ConfigMap", "metadata:", "  name: big-config", "data:"]
        + [f"  key_{i}: value_{i}_some_long_configuration_string_here" for i in range(180)]
    )
    page = ExtractedPage(
        canonical_url="https://v1-33.docs.kubernetes.io/docs/concepts/configuration/configmap/",
        final_url="https://v1-33.docs.kubernetes.io/docs/concepts/configuration/configmap/",
        title="ConfigMaps",
        content_hash="h1",
        blocks=[
            ContentBlock(
                kind="paragraph",
                text="This ConfigMap stores a large set of application keys.",
                heading_path=["ConfigMap object"],
                anchor="configmap-object",
            ),
            ContentBlock(
                kind="code",
                text=long_yaml,
                heading_path=["ConfigMap object"],
                anchor="configmap-object",
                language="yaml",
            ),
        ],
    )
    settings = Settings(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        chroma_dir=tmp_path / "chroma",
        embed_max_tokens=160,
    )
    chunks = chunk_page(page, settings)
    assert len(chunks) == 1
    assert chunks[0].code_blocks == [long_yaml]
    assert long_yaml in chunks[0].source_text
    assert estimate_tokens(chunks[0].embed_text) <= 220


@pytest.mark.parametrize(
    "native",
    [False, pytest.param(True, marks=pytest.mark.integration)],
    ids=["unit", "native-chroma"],
)
def test_idempotent_indexing_page_replacement_and_failed_update_recovery(
    tmp_path: Path, native: bool
) -> None:
    settings = Settings(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        chroma_dir=tmp_path / "chroma",
    )
    client = chromadb.PersistentClient(path=str(settings.chroma_dir)) if native else MemoryClient()
    embedder = DeterministicFakeEmbedder()
    store = VectorStore(settings, embedder=embedder, client=client)

    page_v1 = ExtractedPage(
        canonical_url="https://docs.example.test/probes/",
        final_url="https://docs.example.test/probes/",
        title="Probes",
        content_hash="hash_v1",
        blocks=[
            ContentBlock(
                "paragraph", "Liveness probe restarts container.", ["Liveness"], "liveness"
            ),
            ContentBlock(
                "paragraph", "Readiness probe controls traffic.", ["Readiness"], "readiness"
            ),
            ContentBlock("paragraph", "Startup probe delays liveness.", ["Startup"], "startup"),
        ],
    )

    res1 = store.index_pages([page_v1])
    assert res1.status == "indexed"
    assert res1.total_chunks == 3
    assert embedder.passage_calls == 1

    res2 = store.index_pages([page_v1])
    assert res2.status == "unchanged"
    assert res2.total_chunks == 3
    assert embedder.passage_calls == 1

    page_v2_fewer = ExtractedPage(
        canonical_url="https://docs.example.test/probes/",
        final_url="https://docs.example.test/probes/",
        title="Probes",
        content_hash="hash_v2",
        blocks=[
            ContentBlock(
                "paragraph", "Liveness probe restarts container.", ["Liveness"], "liveness"
            ),
        ],
    )
    failing_embedder = DeterministicFakeEmbedder(fail_on_call=1)
    failing_store = VectorStore(settings, embedder=failing_embedder, client=client)
    with pytest.raises(RuntimeError, match="Simulated embedder crash"):
        failing_store.index_pages([page_v2_fewer])

    ready, _, count = store.health_info()
    assert ready is True
    assert count == 3
    assert len(store.retrieve("readiness", top_k=3)) == 3

    res3 = store.index_pages([page_v2_fewer])
    assert res3.status == "indexed"
    assert res3.total_chunks == 1
    retrieved = store.retrieve("liveness", top_k=5)
    assert len(retrieved) == 1
    assert retrieved[0].anchor == "liveness"

    changed_settings = Settings(
        raw_dir=tmp_path / "raw",
        processed_dir=tmp_path / "processed",
        chroma_dir=tmp_path / "chroma",
        chunk_target_tokens=200,
    )
    changed_store = VectorStore(changed_settings, embedder=embedder, client=client)
    with pytest.raises(IndexConfigMismatchError, match="--rebuild"):
        changed_store.index_pages([page_v2_fewer])


def test_partial_staged_update_is_removed_and_retry_succeeds(tmp_path: Path) -> None:
    settings = Settings(processed_dir=tmp_path)
    client = MemoryClient()
    pages = [
        ExtractedPage(
            canonical_url=f"https://example.test/{name}/",
            final_url=f"https://example.test/{name}/",
            title=name,
            content_hash="v1",
            blocks=[ContentBlock("paragraph", name, [], None)],
        )
        for name in ("one", "two")
    ]
    store = VectorStore(settings, DeterministicFakeEmbedder(), client)
    first = store.index_pages(pages)
    manifest_before = store.manifest_path.read_bytes()
    changed = [replace(page, content_hash="v2") for page in pages]
    failing = VectorStore(settings, DeterministicFakeEmbedder(fail_on_call=2), client)
    with pytest.raises(RuntimeError, match="Simulated"):
        failing.index_pages(changed)
    assert store.manifest_path.read_bytes() == manifest_before
    assert set(client.collections) == {first.collection}
    assert store.health_info()[2] == 2
    assert store.index_pages(changed).total_chunks == 2
    assert len(client.collections) == 1


def test_empty_update_preserves_active_index(tmp_path: Path) -> None:
    settings = Settings(processed_dir=tmp_path)
    client = MemoryClient()
    page = ExtractedPage(
        "https://example.test/",
        "https://example.test/",
        "Title",
        "v1",
        [ContentBlock("paragraph", "Evidence", [], None)],
    )
    store = VectorStore(settings, DeterministicFakeEmbedder(), client)
    store.index_pages([page])
    before = store.manifest_path.read_bytes()
    for empty_pages in ([], [replace(page, content_hash="v2", blocks=[])]):
        with pytest.raises(ValueError):
            store.index_pages(empty_pages)
        assert store.manifest_path.read_bytes() == before
    assert len(client.collections) == 1
