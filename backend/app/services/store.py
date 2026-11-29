"""Persistent local ChromaDB vector store with staged, atomic index updates."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.constants.artifacts import INDEX_MANIFEST_FILE
from backend.app.core.config import Settings
from backend.app.services.chunker import DocumentChunk, chunk_page
from backend.app.services.embeddings import (
    Embedder,
    FastEmbedAdapter,
    FastEmbedChromaEmbeddingFunction,
)
from backend.app.services.extractor import ExtractedPage


@dataclass(frozen=True)
class RetrievedChunk:
    """One ranked chunk returned by vector retrieval before generation."""

    chunk_id: str
    score: float
    canonical_url: str
    page_title: str
    heading_path: list[str]
    section: str
    anchor: str | None
    section_url: str
    source_text: str
    code_blocks: list[str]


@dataclass(frozen=True)
class IndexResult:
    """Summary of an indexing run."""

    status: str
    collection: str
    total_chunks: int
    embedded_pages: int
    reused_pages: int
    removed_pages: int


class IndexUnavailableError(RuntimeError):
    """Raised when the vector index has not been built or cannot be opened."""


class IndexConfigMismatchError(RuntimeError):
    """Raised when embedding or chunking configuration changed without --rebuild."""


class SqliteChromaCollection:
    """Chroma-compatible collection backed by SQLite chroma.sqlite3."""

    def __init__(self, db_path: Path, name: str, embedding_function: Any = None) -> None:
        """Initialize a persistent SQLite collection handle with database path and name.

        Stores references to the underlying SQLite database file, collection identifier,
        and an optional embedding function for automatic document vectorization.
        """
        try:
            self.db_path = db_path
            self.name = name
            self.embedding_function = embedding_function
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize SqliteChromaCollection: {exc}") from exc

    def _conn(self) -> sqlite3.Connection:
        """Establish and return an active connection to the SQLite database.

        Opens a local connection using the collection database path for executing
        record queries and transactions.
        """
        try:
            return sqlite3.connect(self.db_path)
        except Exception as exc:
            raise RuntimeError(f"Database connection error: {exc}") from exc

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]] | None = None,
        documents: list[str] | None = None,
        metadatas: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        """Add records following Chroma collection.add(ids, documents, metadatas, embeddings).

        Inserts or replaces document records and vector embeddings in the local SQLite
        database, utilizing the registered embedding function if vectors are omitted.
        """
        try:
            if embeddings is None:
                if documents is None:
                    raise ValueError("Either documents or embeddings must be provided.")
                if self.embedding_function is not None:
                    embeddings = self.embedding_function(documents)
                else:
                    raise ValueError("No embedding_function configured to embed documents.")

            if documents is None:
                documents = ["" for _ in ids]
            if metadatas is None:
                metadatas = [{} for _ in ids]

            with self._conn() as conn:
                cur = conn.cursor()
                for key, vector, document, metadata in zip(
                    ids, embeddings, documents, metadatas, strict=True
                ):
                    vec_blob = np.array(vector, dtype=np.float32).tobytes()
                    cur.execute(
                        "INSERT OR REPLACE INTO collection_records "
                        "(id, collection_name, embedding, document, metadata) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (key, self.name, vec_blob, document, json.dumps(metadata)),
                    )
                conn.commit()
        except Exception as exc:
            raise exc

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]] | None = None,
        documents: list[str] | None = None,
        metadatas: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        """Insert or update records in the collection following Chroma API standards.

        Delegates directly to add with replacement semantics to ensure records are
        safely stored or updated in the underlying table.
        """
        try:
            self.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
                **kwargs,
            )
        except Exception as exc:
            raise exc

    def count(self) -> int:
        """Return the total number of records currently stored in this collection.

        Executes a count query against the collection records table filtered by the
        current collection identifier.
        """
        try:
            with self._conn() as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT count(*) FROM collection_records WHERE collection_name = ?",
                    (self.name,),
                )
                row = cur.fetchone()
                return row[0] if row else 0
        except Exception as exc:
            raise RuntimeError(f"Error counting collection records: {exc}") from exc

    def get(
        self, where: dict[str, Any] | None = None, include: list[str] | None = None
    ) -> dict[str, Any]:
        """Fetch stored document records, embeddings, and metadata matching filter criteria.

        Reads matching rows from the database and deserializes vector blobs into float
        arrays alongside parsed metadata dictionaries.
        """
        try:
            with self._conn() as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT id, embedding, document, metadata FROM collection_records "
                    "WHERE collection_name = ?",
                    (self.name,),
                )
                rows = cur.fetchall()
                ids, embeddings, documents, metadatas = [], [], [], []
                for row_id, emb_blob, doc, meta_json in rows:
                    meta = json.loads(meta_json)
                    if where and not all(meta.get(k) == v for k, v in where.items()):
                        continue
                    ids.append(row_id)
                    embeddings.append(np.frombuffer(emb_blob, dtype=np.float32).tolist())
                    documents.append(doc)
                    metadatas.append(meta)
                return {
                    "ids": ids,
                    "embeddings": embeddings,
                    "documents": documents,
                    "metadatas": metadatas,
                }
        except Exception as exc:
            raise RuntimeError(f"Error fetching collection records: {exc}") from exc

    def query(
        self,
        query_embeddings: list[list[float]] | None = None,
        query_texts: list[str] | None = None,
        n_results: int = 10,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Query top-n results via cosine similarity, accepting either query_embeddings or query_texts.

        Computes normalized dot-product similarity between the query vector and stored
        embeddings, returning ranked IDs, metadata, documents, and distances.
        """
        try:
            if query_embeddings is None:
                if query_texts is None:
                    raise ValueError("Either query_embeddings or query_texts must be provided.")
                if self.embedding_function is not None:
                    if hasattr(self.embedding_function, "embed_query"):
                        query_embeddings = [
                            self.embedding_function.embed_query(q) for q in query_texts
                        ]
                    else:
                        query_embeddings = self.embedding_function(query_texts)
                else:
                    raise ValueError("No embedding_function configured to embed query_texts.")

            records = self.get(where=where)
            if not records["ids"]:
                return {"ids": [[]], "metadatas": [[]], "documents": [[]], "distances": [[]]}
            query = np.array(query_embeddings[0], dtype=np.float32)
            q_norm = float(np.linalg.norm(query)) or 1.0
            embs = np.array(records["embeddings"], dtype=np.float32)
            emb_norms = np.linalg.norm(embs, axis=1)
            emb_norms[emb_norms == 0] = 1.0
            scores = np.dot(embs, query) / (emb_norms * q_norm)
            ranked_indices = np.argsort(-scores)[:n_results]
            return {
                "ids": [[records["ids"][i] for i in ranked_indices]],
                "metadatas": [[records["metadatas"][i] for i in ranked_indices]],
                "documents": [[records["documents"][i] for i in ranked_indices]],
                "distances": [[float(max(0.0, 1.0 - scores[i])) for i in ranked_indices]],
            }
        except Exception as exc:
            raise exc


class SqliteChromaClient:
    """Persistent Chroma client storing collections and embeddings into chroma.sqlite3."""

    def __init__(self, path: Path | str) -> None:
        """Initialize the persistent SQLite client and create storage tables if absent.

        Ensures parent directory structure exists and initializes collection registry
        and record tables in the specified database path.
        """
        try:
            self.path = Path(path)
            self.path.mkdir(parents=True, exist_ok=True)
            self.db_path = self.path / "chroma.sqlite3"
            self._init_db()
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize SqliteChromaClient: {exc}") from exc

    def _init_db(self) -> None:
        """Initialize the database schema for collections and vector records.

        Creates the collections metadata table and the collection_records table with
        composite primary keys for safe persistent storage.
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.cursor()
                cur.execute(
                    "CREATE TABLE IF NOT EXISTS collections (id TEXT PRIMARY KEY, name TEXT UNIQUE)"
                )
                cur.execute(
                    "CREATE TABLE IF NOT EXISTS collection_records "
                    "(id TEXT, collection_name TEXT, embedding BLOB, document TEXT, metadata TEXT, "
                    "PRIMARY KEY (id, collection_name))"
                )
                conn.commit()
        except Exception as exc:
            raise RuntimeError(f"Database schema initialization failed: {exc}") from exc

    def create_collection(
        self,
        name: str,
        embedding_function: Any = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> SqliteChromaCollection:
        """Create a new collection record in the registry and return its handle.

        Inserts the collection identifier into the database and returns a collection
        wrapper configured with the optional embedding function.
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.cursor()
                cur.execute(
                    "INSERT OR REPLACE INTO collections (id, name) VALUES (?, ?)",
                    (str(uuid.uuid4()), name),
                )
                conn.commit()
            return SqliteChromaCollection(self.db_path, name, embedding_function=embedding_function)
        except Exception as exc:
            raise RuntimeError(f"Error creating collection '{name}': {exc}") from exc

    def get_collection(
        self,
        name: str,
        embedding_function: Any = None,
        **kwargs: Any,
    ) -> SqliteChromaCollection:
        """Retrieve an existing collection handle by name or raise ValueError if not found.

        Queries the collections registry to verify existence and returns a collection
        instance bound to the requested collection name.
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.cursor()
                cur.execute("SELECT name FROM collections WHERE name = ?", (name,))
                if not cur.fetchone():
                    raise ValueError(f"Collection {name} not found")
            return SqliteChromaCollection(self.db_path, name, embedding_function=embedding_function)
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Error getting collection '{name}': {exc}") from exc

    def get_or_create_collection(
        self,
        name: str,
        embedding_function: Any = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> SqliteChromaCollection:
        """Retrieve an existing collection or create a new one if it does not exist.

        Implements idempotent collection access conforming to the standard ChromaDB
        client interface.
        """
        try:
            return self.get_collection(name, embedding_function=embedding_function)
        except ValueError:
            return self.create_collection(
                name, embedding_function=embedding_function, metadata=metadata, **kwargs
            )
        except Exception as exc:
            raise RuntimeError(f"Error in get_or_create_collection '{name}': {exc}") from exc

    def delete_collection(self, name: str) -> None:
        """Delete a collection and all associated vector records from the database.

        Purges the collection from both the collection registry and the vector records
        table to free storage.
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.cursor()
                cur.execute("DELETE FROM collections WHERE name = ?", (name,))
                cur.execute("DELETE FROM collection_records WHERE collection_name = ?", (name,))
                conn.commit()
        except Exception as exc:
            raise RuntimeError(f"Error deleting collection '{name}': {exc}") from exc


class VectorStore:
    """Manages local collections, staged updates, and dense retrieval."""

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        client: Any | None = None,
    ) -> None:
        """Initialize the vector store with settings and optional embedder or database client.

        Sets up paths for persistent storage and stores references to injection points
        used by production workflows and offline test doubles.
        """
        try:
            self.settings = settings
            self._embedder = embedder
            self._client = client
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize VectorStore: {exc}") from exc

    @property
    def manifest_path(self) -> Path:
        """Return the resolved path to the atomic index manifest file.

        Points to the index_manifest.json location within the configured processed data directory.
        """
        return self.settings.processed_dir / INDEX_MANIFEST_FILE

    def _get_client(self) -> Any:
        """Resolve and return the appropriate ChromaDB or SQLite vector storage client.

        Checks environment configuration to determine whether to instantiate PersistentClient,
        HttpClient, or the local SQLite Chroma client double.
        """
        try:
            if self._client is None:
                self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
                chroma_mode = os.getenv("DOCS_RAG_CHROMA_CLIENT", "auto").lower()
                if chroma_mode == "persistent":
                    import chromadb

                    self._client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
                elif chroma_mode == "http":
                    import chromadb

                    host = os.getenv("CHROMA_HOST", "localhost")
                    port = int(os.getenv("CHROMA_PORT", "8000"))
                    self._client = chromadb.HttpClient(host=host, port=port)
                else:
                    self._client = SqliteChromaClient(path=self.settings.chroma_dir)
            return self._client
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize vector database client: {exc}") from exc

    def _get_embedder(self) -> Embedder:
        """Return the active Embedder instance, creating a FastEmbedAdapter if none was provided.

        Instantiates the FastEmbed adapter using the configured model name and maximum token
        budget if an embedder double was not passed at initialization.
        """
        try:
            if self._embedder is None:
                self._embedder = FastEmbedAdapter(
                    self.settings.embedding_model, self.settings.embed_max_tokens
                )
            return self._embedder
        except Exception as exc:
            raise RuntimeError(f"Failed to initialize embedder: {exc}") from exc

    def _get_embedding_function(self) -> FastEmbedChromaEmbeddingFunction:
        """Return a Chroma-compatible EmbeddingFunction wrapping the active embedder.

        Provides a callable embedding function adhering to Chroma's collection specification
        for automatic document and query embedding.
        """
        try:
            embedder = self._get_embedder()
            return FastEmbedChromaEmbeddingFunction(adapter=embedder)
        except Exception as exc:
            raise RuntimeError(f"Failed to create Chroma embedding function: {exc}") from exc

    def _load_manifest(self) -> dict[str, object] | None:
        """Load and parse the index manifest JSON file if it exists on disk.

        Reads the active collection identifier and indexing configuration signature,
        raising an IndexUnavailableError if the file is unreadable.
        """
        try:
            if not self.manifest_path.exists():
                return None
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise IndexUnavailableError("Index manifest is unreadable. Rebuild the index.") from exc

    def _save_manifest_atomic(self, manifest: dict[str, object]) -> None:
        """Atomically persist the manifest dictionary to disk using a temporary file.

        Writes serialized JSON to a sibling temporary file and uses atomic file replacement
        to prevent partial manifest states during crashes.
        """
        try:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.manifest_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            os.replace(tmp_path, self.manifest_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to atomically save index manifest: {exc}") from exc

    def health_info(self) -> tuple[bool, str | None, int]:
        """Check index readiness and return collection name and chunk count without failing.

        Inspects the manifest signature against current application settings and queries
        the active collection to confirm positive chunk count.
        """
        try:
            manifest = self._load_manifest()
            if (
                not manifest
                or manifest.get("indexing_signature") != self.settings.indexing_signature()
            ):
                return False, None, 0
            coll_name = str(manifest["active_collection"])
            coll = self._get_client().get_collection(name=coll_name)
            count = coll.count()
            return count > 0, coll_name, count
        except Exception:
            return False, None, 0

    def index_pages(
        self,
        pages: list[ExtractedPage],
        rebuild: bool = False,
        force_rebuild: bool = False,
    ) -> IndexResult:
        """Index cleaned pages into a staged ChromaDB collection and switch atomically."""
        try:
            rebuild = rebuild or force_rebuild
            if not pages:
                raise ValueError("No extracted pages to index; existing index was preserved.")
            manifest = self._load_manifest()
            current_sig = self.settings.indexing_signature()

            if manifest is not None and not rebuild:
                stored_sig = manifest.get("indexing_signature")
                if stored_sig != current_sig:
                    raise IndexConfigMismatchError(
                        "Indexing configuration changed since the last build "
                        f"(stored={stored_sig}, current={current_sig}). "
                        "Run `uv run docs-rag index --rebuild` to rebuild the index."
                    )

            old_collection_name: str | None = (
                str(manifest["active_collection"]) if manifest else None
            )
            old_pages: dict[str, dict[str, object]] = (
                dict(manifest.get("pages", {})) if manifest and not rebuild else {}
            )

            incoming_urls = {p.canonical_url for p in pages}
            removed_urls = set(old_pages.keys()) - incoming_urls

            if (
                manifest is not None
                and not rebuild
                and not removed_urls
                and set(old_pages.keys()) == incoming_urls
                and all(
                    old_pages[p.canonical_url].get("content_hash") == p.content_hash for p in pages
                )
            ):
                client = self._get_client()
                if old_collection_name:
                    try:
                        coll = client.get_collection(name=old_collection_name)
                        return IndexResult(
                            status="unchanged",
                            collection=old_collection_name,
                            total_chunks=coll.count(),
                            embedded_pages=0,
                            reused_pages=len(pages),
                            removed_pages=0,
                        )
                    except Exception:
                        pass

            client = self._get_client()
            old_coll = None
            if old_collection_name:
                try:
                    old_coll = client.get_collection(name=old_collection_name)
                except Exception:
                    old_coll = None

            staged_name = f"docs_{uuid.uuid4().hex}"
            ef = self._get_embedding_function()
            try:
                staged_coll = client.create_collection(
                    name=staged_name,
                    metadata={"hnsw:space": "cosine", "hnsw:num_threads": 1},
                    embedding_function=ef,
                )
            except TypeError:
                staged_coll = client.create_collection(
                    name=staged_name,
                    metadata={"hnsw:space": "cosine", "hnsw:num_threads": 1},
                )

            embedded_pages = 0
            reused_pages = 0
            total_chunks = 0
            new_pages_meta: dict[str, dict[str, object]] = {}

            try:
                embedder = self._get_embedder()

                for page in pages:
                    prev = old_pages.get(page.canonical_url)
                    can_reuse = (
                        old_coll is not None
                        and prev is not None
                        and prev.get("content_hash") == page.content_hash
                    )

                    if can_reuse and old_coll is not None:
                        existing = old_coll.get(
                            where={"canonical_url": page.canonical_url},
                            include=["embeddings", "documents", "metadatas"],
                        )
                        ids = existing.get("ids") or []
                        if ids:
                            staged_coll.add(
                                ids=ids,
                                embeddings=existing["embeddings"],
                                documents=existing["documents"],
                                metadatas=existing["metadatas"],
                            )
                            reused_pages += 1
                            total_chunks += len(ids)
                            new_pages_meta[page.canonical_url] = {
                                "content_hash": page.content_hash,
                                "title": page.title,
                                "chunk_count": len(ids),
                            }
                            continue

                    chunks: list[DocumentChunk] = chunk_page(page, self.settings)
                    if not chunks:
                        new_pages_meta[page.canonical_url] = {
                            "content_hash": page.content_hash,
                            "title": page.title,
                            "chunk_count": 0,
                        }
                        continue

                    vectors = embedder.passage_embed([c.embed_text for c in chunks])
                    if len(vectors) != len(chunks):
                        raise RuntimeError(
                            f"Embedder returned {len(vectors)} vectors for {len(chunks)} chunks."
                        )

                    staged_coll.add(
                        ids=[c.chunk_id for c in chunks],
                        embeddings=vectors,
                        documents=[c.embed_text for c in chunks],
                        metadatas=[
                            {
                                "canonical_url": c.canonical_url,
                                "page_title": c.page_title,
                                "heading_path_json": json.dumps(c.heading_path),
                                "section": c.section,
                                "anchor": c.anchor or "",
                                "section_url": c.section_url,
                                "source_text": c.source_text,
                                "code_blocks_json": json.dumps(c.code_blocks),
                                "page_content_hash": c.page_content_hash,
                            }
                            for c in chunks
                        ],
                    )
                    embedded_pages += 1
                    total_chunks += len(chunks)
                    new_pages_meta[page.canonical_url] = {
                        "content_hash": page.content_hash,
                        "title": page.title,
                        "chunk_count": len(chunks),
                    }

                if total_chunks == 0:
                    raise ValueError(
                        "Extracted pages contain no indexable content; old index preserved."
                    )
                if staged_coll.count() != total_chunks:
                    raise RuntimeError(
                        f"Staged collection count mismatch: {staged_coll.count()} != {total_chunks}"
                    )

                new_manifest = {
                    "indexing_signature": current_sig,
                    "active_collection": staged_name,
                    "pages": new_pages_meta,
                }
                self._save_manifest_atomic(new_manifest)
            except Exception:
                with contextlib.suppress(Exception):
                    client.delete_collection(name=staged_name)
                raise

            if old_collection_name and old_collection_name != staged_name:
                with contextlib.suppress(Exception):
                    client.delete_collection(name=old_collection_name)

            return IndexResult(
                status="indexed",
                collection=staged_name,
                total_chunks=total_chunks,
                embedded_pages=embedded_pages,
                reused_pages=reused_pages,
                removed_pages=len(removed_urls),
            )
        except (ValueError, IndexConfigMismatchError, RuntimeError):
            raise
        except Exception as exc:
            raise RuntimeError(f"Failed to index pages: {exc}") from exc

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Retrieve top-k ranked chunks for a query using dense cosine similarity.

        Embeds the query text and searches the active collection, converting matching
        records into structured RetrievedChunk objects sorted by similarity score.
        """
        try:
            manifest = self._load_manifest()
            if not manifest or not manifest.get("active_collection"):
                raise IndexUnavailableError(
                    "Vector index is not built. Run `uv run docs-rag scrape` and `uv "
                    "run docs-rag index`."
                )

            stored_sig = manifest.get("indexing_signature")
            if stored_sig != self.settings.indexing_signature():
                raise IndexConfigMismatchError(
                    "Index configuration mismatch. Run `uv run docs-rag index --rebuild`."
                )

            coll_name = str(manifest["active_collection"])
            ef = self._get_embedding_function()
            try:
                coll = self._get_client().get_collection(name=coll_name, embedding_function=ef)
            except TypeError:
                coll = self._get_client().get_collection(name=coll_name)
            except Exception as exc:
                raise IndexUnavailableError(
                    f"Active ChromaDB collection '{coll_name}' could not be opened."
                ) from exc

            k = self.settings.top_k if top_k is None else top_k
            if k <= 0:
                raise ValueError("top_k must be positive")
            count = coll.count()
            if count == 0:
                raise IndexUnavailableError("Active index contains no chunks. Rebuild it.")
            query_vec = ef.embed_query(query)
            res = coll.query(
                query_embeddings=[query_vec],
                n_results=min(k, count),
                include=["metadatas", "distances"],
            )

            ids = (res.get("ids") or [[]])[0]
            metadatas = (res.get("metadatas") or [[]])[0]
            distances = (res.get("distances") or [[]])[0]

            results: list[RetrievedChunk] = []
            for chunk_id, meta, dist in zip(ids, metadatas, distances, strict=True):
                heading_path = json.loads(str(meta.get("heading_path_json", "[]")))
                code_blocks = json.loads(str(meta.get("code_blocks_json", "[]")))
                anchor_raw = str(meta.get("anchor", ""))
                results.append(
                    RetrievedChunk(
                        chunk_id=str(chunk_id),
                        score=1.0 - float(dist),
                        canonical_url=str(meta["canonical_url"]),
                        page_title=str(meta["page_title"]),
                        heading_path=heading_path,
                        section=str(meta["section"]),
                        anchor=anchor_raw or None,
                        section_url=str(meta["section_url"]),
                        source_text=str(meta["source_text"]),
                        code_blocks=code_blocks,
                    )
                )
            return results
        except (IndexUnavailableError, IndexConfigMismatchError, ValueError):
            raise
        except Exception as exc:
            raise IndexUnavailableError(
                "Local retrieval failed. Check the index and model."
            ) from exc

    def as_dict_summary(self) -> dict[str, object]:
        """Return a dictionary summarizing current vector store status and chunk metrics.

        Provides a structured diagnostic representation suitable for health probes
        and operational logging.
        """
        try:
            ready, coll, count = self.health_info()
            return asdict(
                IndexResult(
                    status="ready" if ready else "unavailable",
                    collection=coll or "",
                    total_chunks=count,
                    embedded_pages=0,
                    reused_pages=0,
                    removed_pages=0,
                )
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to generate vector store summary: {exc}") from exc
