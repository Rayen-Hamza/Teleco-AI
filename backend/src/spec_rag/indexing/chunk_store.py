"""In-memory read model of the corpus: chunk lookup by id and parent lookup."""

from collections.abc import Sequence

from spec_rag.schemas import Chunk


class ChunkStore:
    """Repository over the chunks, in corpus order; ids must be unique."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._by_id: dict[str, Chunk] = {}
        self._first_of_section: dict[str, Chunk] = {}
        for chunk in chunks:
            if chunk.chunk_id in self._by_id:
                raise ValueError(f"duplicate chunk id {chunk.chunk_id}")
            self._by_id[chunk.chunk_id] = chunk
            self._first_of_section.setdefault(chunk.section_id, chunk)

    def get(self, chunk_id: str) -> Chunk:
        """Return the chunk with this id; KeyError if unknown."""
        return self._by_id[chunk_id]

    def many(self, chunk_ids: Sequence[str]) -> list[Chunk]:
        """Return the chunks with these ids, in the given order; KeyError if any is unknown."""
        return [self._by_id[chunk_id] for chunk_id in chunk_ids]

    def parent_of(self, chunk: Chunk) -> Chunk | None:
        """Return the first chunk of the chunk's parent section, or None if it has none."""
        if chunk.parent is None:
            return None
        return self._first_of_section.get(f"{chunk.spec}:{chunk.parent}")

    def all(self) -> list[Chunk]:
        """Return every chunk, in corpus order."""
        return list(self._by_id.values())

    def __len__(self) -> int:
        return len(self._by_id)
