"""In-memory fakes implementing the ports, for tests without network."""

import hashlib
import math
from collections.abc import Sequence

from spec_rag.ports import Message, Ranking
from spec_rag.schemas import Chunk, Spec


class FakeEmbedder:
    """Deterministic vectors derived from a hash of each text; records every call."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one hash-derived vector per text."""
        if texts:
            self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [byte / 255 for byte in digest[: self.dim]]


class FakeReranker:
    """Scores = share of query words found in the text; records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return the word-overlap score of each text with the query."""
        if texts:
            self.calls.append((query, list(texts)))
        words = set(query.lower().split())
        return [len(words & set(text.lower().split())) / max(len(words), 1) for text in texts]


class FakeChatModel:
    """Replies with the first scripted reply whose key occurs in the messages; records calls."""

    def __init__(
        self, replies: dict[str, str] | None = None, default: str = "OK", model_id: str = "fake"
    ) -> None:
        self.replies = replies or {}
        self.default = default
        self._model_id = model_id
        self.calls: list[list[Message]] = []

    @property
    def model_id(self) -> str:
        """The fake model's id."""
        return self._model_id

    def complete(self, messages: Sequence[Message]) -> str:
        """Return the scripted reply for the first matching substring, else the default."""
        self.calls.append(list(messages))
        text = "\n".join(message["content"] for message in messages)
        return next((reply for key, reply in self.replies.items() if key in text), self.default)


class FakeVectorIndex:
    """Dict-backed VectorIndex with exact cosine search; records upserts and deletes."""

    def __init__(self) -> None:
        self.vectors: dict[str, tuple[Spec, list[float]]] = {}
        self.upserts: list[list[str]] = []
        self.deletes: list[list[str]] = []

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Store or replace each chunk's vector."""
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.upserts.append([chunk.chunk_id for chunk in chunks])
        for chunk, vector in zip(chunks, vectors, strict=True):
            self.vectors[chunk.chunk_id] = (chunk.spec, list(vector))

    def search(
        self, vector: Sequence[float], k: int, specs: Sequence[Spec] | None = None
    ) -> Ranking:
        """Return the k most cosine-similar ids, best first (ties in insertion order)."""
        scored = [
            (chunk_id, _cosine(vector, stored))
            for chunk_id, (spec, stored) in self.vectors.items()
            if specs is None or spec in specs
        ]
        return sorted(scored, key=lambda pair: -pair[1])[: max(k, 0)]

    def ids(self) -> set[str]:
        """Return every stored id."""
        return set(self.vectors)

    def delete(self, ids: Sequence[str]) -> None:
        """Remove the given ids (unknown ids are ignored)."""
        self.deletes.append(list(ids))
        for chunk_id in ids:
            self.vectors.pop(chunk_id, None)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


class FakeLexicalIndex:
    """LexicalIndex scoring each chunk by how often the query's words occur in its text."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._docs = [
            (chunk.chunk_id, chunk.spec, chunk.embed_text.lower().split()) for chunk in chunks
        ]

    def search(self, query: str, k: int, specs: Sequence[Spec] | None = None) -> Ranking:
        """Return up to k ids with a positive word-overlap count, best first."""
        words = set(query.lower().split())
        scored = [
            (chunk_id, float(sum(word in words for word in doc)))
            for chunk_id, spec, doc in self._docs
            if specs is None or spec in specs
        ]
        ranked = sorted(scored, key=lambda pair: -pair[1])
        return [pair for pair in ranked if pair[1] > 0][: max(k, 0)]


def make_chunk(
    chunk_id: str, text: str = "", parent: str | None = None, title: str = "Title"
) -> Chunk:
    """Build a chunk from an id like "24.501:5.5.1:0" (spec, section and index parsed from it)."""
    spec, section, _ = chunk_id.split(":")
    return Chunk(
        chunk_id=chunk_id,
        section_id=f"{spec}:{section}",
        spec=spec,
        version="18.0.0",
        release="Rel-18",
        section=section,
        title=title,
        path=[f"{section} {title}"],
        parent=parent,
        text=text,
    )


class FakeSource:
    """CandidateSource returning a fixed id list (filtered to `specs`); records each call."""

    def __init__(self, name: str, chunk_ids: Sequence[str]) -> None:
        self.name = name
        self.chunk_ids = list(chunk_ids)
        self.calls: list[tuple[str, int, list[Spec] | None]] = []

    def search(self, query: str, k: int, specs: Sequence[Spec] | None) -> Ranking:
        """Return the ids of `specs` in list order, scored 1/rank."""
        self.calls.append((query, k, None if specs is None else list(specs)))
        ids = [cid for cid in self.chunk_ids if specs is None or cid.split(":")[0] in specs]
        return [(cid, 1.0 / rank) for rank, cid in enumerate(ids[: max(k, 0)], start=1)]
