"""Parent-section expansion (port of Teleco-HIRAG's hierarchical_expander)."""

from collections.abc import Sequence
from typing import Protocol

from spec_rag.schemas import Chunk


class ChunkLookup(Protocol):
    """The read side of the chunk store the retrieval core needs (`indexing.ChunkStore`)."""

    def get(self, chunk_id: str) -> Chunk:
        """Return the chunk with this id; KeyError if unknown."""
        ...

    def parent_of(self, chunk: Chunk) -> Chunk | None:
        """Return the first chunk of the chunk's parent section, or None."""
        ...


def expand_parents(ids: Sequence[str], store: ChunkLookup) -> list[str]:
    """Insert, right after each id, the first chunk of its parent section (if not present).

    A parent already in `ids` keeps its own position; a parent shared by several ids is
    inserted once, after the first (best-ranked) of them.
    """
    present = set(ids)
    expanded: list[str] = []
    for chunk_id in ids:
        expanded.append(chunk_id)
        parent = store.parent_of(store.get(chunk_id))
        if parent is not None and parent.chunk_id not in present:
            expanded.append(parent.chunk_id)
            present.add(parent.chunk_id)
    return expanded
