"""Persistent Chroma collection of chunk vectors (the VectorIndex adapter).

Written against chromadb 1.5.9: the cosine space is set with
`configuration={"hnsw": {"space": "cosine"}}` (older versions used
`metadata={"hnsw:space": "cosine"}`). Vectors always come from our Embedder, so the
collection has no embedding function and Chroma never downloads a model.
"""

from collections.abc import Sequence
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from spec_rag.ports import Ranking
from spec_rag.schemas import Chunk, Spec

BATCH = 1000  # Chroma rejects very large single writes; stay well below its limit.


def _metadata(chunk: Chunk) -> dict[str, str]:
    """Flatten a chunk into Chroma's scalar-only metadata."""
    return {
        "spec": chunk.spec,
        "section": chunk.section,
        "section_id": chunk.section_id,
        "title": chunk.title,
        "version": chunk.version,
        "release": chunk.release,
        "path": " > ".join(chunk.path),
    }


class ChromaIndex:
    """Chunk vectors in a persistent Chroma collection (cosine similarity)."""

    def __init__(self, path: Path, collection: str = "specs") -> None:
        settings = ChromaSettings(anonymized_telemetry=False)
        self._client = chromadb.PersistentClient(path=str(path), settings=settings)
        self._name = collection
        self._collection = self._open()

    def _open(self) -> chromadb.Collection:
        return self._client.get_or_create_collection(
            self._name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
        )

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Insert or replace the chunks (document = embed_text) with their vectors."""
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        for start in range(0, len(chunks), BATCH):
            batch = chunks[start : start + BATCH]
            self._collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=[list(vector) for vector in vectors[start : start + BATCH]],
                documents=[chunk.embed_text for chunk in batch],
                metadatas=[_metadata(chunk) for chunk in batch],
            )

    def search(
        self, vector: Sequence[float], k: int, specs: Sequence[Spec] | None = None
    ) -> Ranking:
        """Return up to k (chunk_id, cosine similarity) pairs, best first."""
        if k <= 0 or (specs is not None and not specs) or self._collection.count() == 0:
            return []
        where = {"spec": {"$in": list(specs)}} if specs is not None else None
        result = self._collection.query(
            query_embeddings=[list(vector)], n_results=k, where=where, include=["distances"]
        )
        distances = result["distances"] or [[]]
        return [(i, 1.0 - d) for i, d in zip(result["ids"][0], distances[0], strict=True)]

    def ids(self) -> set[str]:
        """Return the ids of all stored chunks."""
        return set(self._collection.get(include=[])["ids"])

    def delete(self, ids: Sequence[str]) -> None:
        """Remove the given chunk ids (unknown ids are ignored)."""
        for start in range(0, len(ids), BATCH):
            self._collection.delete(ids=list(ids[start : start + BATCH]))

    def reset(self) -> None:
        """Drop and recreate the collection (e.g. after switching to another embedding size)."""
        self._client.delete_collection(self._name)
        self._collection = self._open()
