"""Ports: the small interfaces the core depends on; adapters implement them structurally."""

from collections.abc import Sequence
from typing import Protocol

from spec_rag.schemas import Chunk, Spec

Message = dict[str, str]  # {"role": "system"|"user"|"assistant", "content": str}
Ranking = list[tuple[str, float]]  # (chunk_id, score), best first


class Embedder(Protocol):
    """Turns texts into dense vectors."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per text, in input order; [] -> []."""
        ...


class Reranker(Protocol):
    """Scores (query, text) pairs with a cross-encoder."""

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return one score per text, in input order; higher = better."""
        ...


class ChatModel(Protocol):
    """A chat-completion LLM."""

    @property
    def model_id(self) -> str:
        """Identifier of the underlying model."""
        ...

    def complete(self, messages: Sequence[Message]) -> str:
        """Return the assistant reply (deterministic, temperature 0)."""
        ...


class VectorIndex(Protocol):
    """Dense vector store over chunks."""

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Insert or replace the chunks with their vectors."""
        ...

    def search(
        self, vector: Sequence[float], k: int, specs: Sequence[Spec] | None = None
    ) -> Ranking:
        """Return the k nearest chunks, optionally restricted to `specs`."""
        ...

    def ids(self) -> set[str]:
        """Return the ids of all stored chunks."""
        ...

    def delete(self, ids: Sequence[str]) -> None:
        """Remove the given chunk ids."""
        ...


class LexicalIndex(Protocol):
    """Sparse (keyword) index over chunks."""

    def search(self, query: str, k: int, specs: Sequence[Spec] | None = None) -> Ranking:
        """Return the k best keyword matches, optionally restricted to `specs`."""
        ...
