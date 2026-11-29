"""In-memory Chroma boundary double for testing atomic updates without native code."""

from typing import Any


class MemoryCollection:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    def add(self, ids, embeddings, documents, metadatas) -> None:
        for key, vector, document, metadata in zip(
            ids, embeddings, documents, metadatas, strict=True
        ):
            if key in self.rows:
                raise ValueError("Duplicate chunk ID")
            self.rows[key] = {"embedding": vector, "document": document, "metadata": metadata}

    def count(self) -> int:
        return len(self.rows)

    def get(self, where, include) -> dict[str, Any]:
        rows = [
            (key, row)
            for key, row in self.rows.items()
            if all(row["metadata"].get(k) == v for k, v in where.items())
        ]
        return {
            "ids": [key for key, _ in rows],
            "embeddings": [row["embedding"] for _, row in rows],
            "documents": [row["document"] for _, row in rows],
            "metadatas": [row["metadata"] for _, row in rows],
        }

    def query(self, query_embeddings, n_results, include) -> dict[str, Any]:
        query = query_embeddings[0]
        ranked = sorted(
            self.rows.items(),
            key=lambda item: -sum(a * b for a, b in zip(query, item[1]["embedding"], strict=True)),
        )[:n_results]
        return {
            "ids": [[key for key, _ in ranked]],
            "metadatas": [[row["metadata"] for _, row in ranked]],
            "distances": [
                [
                    1 - sum(a * b for a, b in zip(query, row["embedding"], strict=True))
                    for _, row in ranked
                ]
            ],
        }


class MemoryClient:
    def __init__(self) -> None:
        self.collections: dict[str, MemoryCollection] = {}

    def create_collection(self, name: str, **kwargs) -> MemoryCollection:
        if name in self.collections:
            raise ValueError("Duplicate collection")
        collection = MemoryCollection()
        self.collections[name] = collection
        return collection

    def get_collection(self, name: str) -> MemoryCollection:
        return self.collections[name]

    def delete_collection(self, name: str) -> None:
        del self.collections[name]
