"""Caching decorators: each wraps any implementation of a port and behaves exactly like it."""

from collections.abc import Sequence

from spec_rag.clients.cache import DiskCache
from spec_rag.ports import ChatModel, Embedder, Message, Reranker


class CachedEmbedder:
    """Embedder decorator caching one vector per (model_id, text); only misses reach `inner`."""

    def __init__(self, inner: Embedder, cache: DiskCache, model_id: str) -> None:
        self._inner = inner
        self._cache = cache
        self._model_id = model_id

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return cached vectors, embedding all misses in one inner call; order is preserved."""
        keys = [DiskCache.make_key(self._model_id, text) for text in texts]
        vectors = [self._cache.get(key) for key in keys]
        misses = [i for i, vector in enumerate(vectors) if vector is None]
        if misses:
            fresh = self._inner.embed([texts[i] for i in misses])
            for i, vector in zip(misses, fresh, strict=True):
                self._cache.set(keys[i], vector)
                vectors[i] = vector
        return vectors


class CachedReranker:
    """Reranker decorator caching the scores of each (model_id, query, texts) call."""

    def __init__(self, inner: Reranker, cache: DiskCache, model_id: str) -> None:
        self._inner = inner
        self._cache = cache
        self._model_id = model_id

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Return the cached scores, or score with `inner` and cache them."""
        key = DiskCache.make_key(self._model_id, query, list(texts))
        scores = self._cache.get(key)
        if scores is None:
            scores = self._inner.score(query, texts)
            self._cache.set(key, scores)
        return scores


class CachedChatModel:
    """ChatModel decorator caching each reply by (model_id, messages)."""

    def __init__(self, inner: ChatModel, cache: DiskCache) -> None:
        self._inner = inner
        self._cache = cache

    @property
    def model_id(self) -> str:
        """The wrapped model's id."""
        return self._inner.model_id

    def complete(self, messages: Sequence[Message]) -> str:
        """Return the cached reply, or ask `inner` and cache it."""
        key = DiskCache.make_key(self.model_id, list(messages))
        reply = self._cache.get(key)
        if reply is None:
            reply = self._inner.complete(messages)
            self._cache.set(key, reply)
        return reply
