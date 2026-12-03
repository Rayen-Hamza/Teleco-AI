"""IndexBuilder with fakes: adds missing, removes stale, rebuild starts from scratch."""

from fakes import FakeEmbedder, FakeVectorIndex, make_chunk

from spec_rag.indexing.builder import IndexBuilder, SyncReport
from spec_rag.indexing.chunk_store import ChunkStore

CHUNKS = [make_chunk(f"24.501:5.{i}:0", f"text {i}") for i in range(5)]


def make_builder(index: FakeVectorIndex, embedder: FakeEmbedder, batch: int = 2) -> IndexBuilder:
    return IndexBuilder(ChunkStore(CHUNKS), embedder, index, batch=batch)


def test_first_sync_embeds_everything_in_batches() -> None:
    index, embedder = FakeVectorIndex(), FakeEmbedder()
    report = make_builder(index, embedder).sync()
    assert report == SyncReport(added=5, removed=0, total=5)
    assert len(index.ids()) == len(CHUNKS)
    assert [len(call) for call in embedder.calls] == [2, 2, 1]
    assert embedder.calls[0][0] == CHUNKS[0].embed_text


def test_second_sync_is_a_no_op_without_embedding() -> None:
    index, embedder = FakeVectorIndex(), FakeEmbedder()
    make_builder(index, embedder).sync()
    embedder.calls.clear()
    assert make_builder(index, embedder).sync() == SyncReport(added=0, removed=0, total=5)
    assert embedder.calls == []
    assert index.deletes == []


def test_adds_only_missing_chunks() -> None:
    index, embedder = FakeVectorIndex(), FakeEmbedder()
    index.upsert(CHUNKS[:3], FakeEmbedder().embed([c.embed_text for c in CHUNKS[:3]]))
    report = make_builder(index, embedder, batch=10).sync()
    assert report == SyncReport(added=2, removed=0, total=5)
    assert embedder.calls == [[CHUNKS[3].embed_text, CHUNKS[4].embed_text]]


def test_removes_stale_ids() -> None:
    index, embedder = FakeVectorIndex(), FakeEmbedder()
    stale = make_chunk("24.501:old:0", "gone")
    index.upsert([stale, *CHUNKS], FakeEmbedder().embed(["x"] * 6))
    report = make_builder(index, embedder).sync()
    assert report == SyncReport(added=0, removed=1, total=5)
    assert index.deletes == [["24.501:old:0"]]
    assert embedder.calls == []


def test_rebuild_deletes_everything_first() -> None:
    index, embedder = FakeVectorIndex(), FakeEmbedder()
    stale = make_chunk("24.501:old:0", "gone")
    index.upsert([stale, *CHUNKS], FakeEmbedder().embed(["x"] * 6))
    report = make_builder(index, embedder).sync(rebuild=True)
    assert report == SyncReport(added=5, removed=6, total=5)
    assert sorted(index.deletes[0]) == sorted([stale.chunk_id, *(c.chunk_id for c in CHUNKS)])
    assert sum(len(call) for call in embedder.calls) == 5
    assert index.ids() == {chunk.chunk_id for chunk in CHUNKS}
