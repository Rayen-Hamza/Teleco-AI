"""ChunkStore: lookup by id, order, parents."""

import pytest
from fakes import make_chunk

from spec_rag.indexing.chunk_store import ChunkStore

CHUNKS = [
    make_chunk("24.501:5.5:0", "parent body"),
    make_chunk("24.501:5.5:1", "parent body continued"),
    make_chunk("24.501:5.5.1:0", "child", parent="5.5"),
    make_chunk("23.501:5.5.1:0", "same number, other spec", parent="5.5"),
    make_chunk("24.501:5.6.1:0", "orphan", parent="5.6"),
    make_chunk("24.501:9:0", "top level"),
]


@pytest.fixture
def store() -> ChunkStore:
    return ChunkStore(CHUNKS)


def test_get_and_len(store: ChunkStore) -> None:
    assert len(store) == len(CHUNKS)
    assert store.get("24.501:5.5.1:0") is CHUNKS[2]


def test_get_unknown_raises(store: ChunkStore) -> None:
    with pytest.raises(KeyError):
        store.get("24.501:nope:0")


def test_many_keeps_requested_order(store: ChunkStore) -> None:
    ids = ["24.501:9:0", "24.501:5.5:0"]
    assert [chunk.chunk_id for chunk in store.many(ids)] == ids
    assert store.many([]) == []
    with pytest.raises(KeyError):
        store.many(["24.501:9:0", "missing"])


def test_all_in_corpus_order(store: ChunkStore) -> None:
    assert store.all() == CHUNKS


def test_parent_is_first_chunk_of_parent_section_in_same_spec(store: ChunkStore) -> None:
    assert store.parent_of(CHUNKS[2]) is CHUNKS[0]
    assert store.parent_of(CHUNKS[3]) is None  # 23.501:5.5 has no chunk
    assert store.parent_of(CHUNKS[4]) is None  # parent section not chunked
    assert store.parent_of(CHUNKS[5]) is None  # top level


def test_duplicate_ids_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ChunkStore([CHUNKS[0], CHUNKS[0]])
