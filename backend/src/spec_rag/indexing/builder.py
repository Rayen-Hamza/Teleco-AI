"""Application service that keeps the vector index in sync with the chunk store."""

import logging
from dataclasses import dataclass

from spec_rag.indexing.chunk_store import ChunkStore
from spec_rag.ports import Embedder, VectorIndex

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SyncReport:
    """Outcome of one sync: chunks embedded, ids deleted, ids in the index afterwards."""

    added: int
    removed: int
    total: int


class IndexBuilder:
    """Embeds and upserts missing chunks, deletes stale ids; never touches unchanged ones."""

    def __init__(
        self, chunks: ChunkStore, embedder: Embedder, index: VectorIndex, batch: int = 500
    ) -> None:
        if batch < 1:
            raise ValueError("batch must be >= 1")
        self._chunks = chunks
        self._embedder = embedder
        self._index = index
        self._batch = batch

    def sync(self, *, rebuild: bool = False) -> SyncReport:
        """Bring the index in line with the store; `rebuild` first deletes every stored id."""
        removed = 0
        if rebuild:
            removed += self._delete(sorted(self._index.ids()))
        present = self._index.ids()
        wanted = {chunk.chunk_id for chunk in self._chunks.all()}
        removed += self._delete(sorted(present - wanted))
        missing = [chunk for chunk in self._chunks.all() if chunk.chunk_id not in present]
        log.info("index has %d ids; embedding %d missing chunks", len(present), len(missing))
        for start in range(0, len(missing), self._batch):
            batch = missing[start : start + self._batch]
            vectors = self._embedder.embed([chunk.embed_text for chunk in batch])
            self._index.upsert(batch, vectors)
            log.info("upserted %d/%d", start + len(batch), len(missing))
        return SyncReport(added=len(missing), removed=removed, total=len(self._index.ids()))

    def _delete(self, ids: list[str]) -> int:
        if ids:
            self._index.delete(ids)
            log.info("deleted %d ids", len(ids))
        return len(ids)
