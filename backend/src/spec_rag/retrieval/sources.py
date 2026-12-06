"""Candidate sources: the first-stage searches the retriever fuses (Strategy).

"hybrid" is not a class: it is the registry entry `"hybrid": (dense, lexical)` in container.py,
so every search mode is pure configuration.
"""

from collections.abc import Sequence
from typing import Literal, Protocol

from spec_rag.ports import Embedder, LexicalIndex, Ranking, VectorIndex
from spec_rag.schemas import Spec

SourceName = Literal["dense", "bm25"]


class CandidateSource(Protocol):
    """One first-stage search returning a ranking of chunk ids."""

    name: SourceName

    def search(self, query: str, k: int, specs: Sequence[Spec] | None) -> Ranking:
        """Return up to k (chunk_id, score) pairs, best first, optionally limited to `specs`."""
        ...


class DenseSource:
    """Embeds the query and searches the vector index."""

    name: SourceName = "dense"

    def __init__(self, embedder: Embedder, index: VectorIndex) -> None:
        self._embedder = embedder
        self._index = index

    def search(self, query: str, k: int, specs: Sequence[Spec] | None) -> Ranking:
        """Return the k nearest chunks to the query's embedding."""
        [vector] = self._embedder.embed([query])
        return self._index.search(vector, k, specs)


class LexicalSource:
    """Keyword (BM25) search over the lexical index."""

    name: SourceName = "bm25"

    def __init__(self, index: LexicalIndex) -> None:
        self._index = index

    def search(self, query: str, k: int, specs: Sequence[Spec] | None) -> Ranking:
        """Return the k best keyword matches for the query."""
        return self._index.search(query, k, specs)
