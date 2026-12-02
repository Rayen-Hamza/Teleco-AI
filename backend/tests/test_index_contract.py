"""VectorIndex / LexicalIndex contracts, run against every implementation (LSP).

Real adapters run locally: ChromaIndex on a tmp_path, BM25Index in memory.
"""

from collections.abc import Callable
from pathlib import Path

import pytest
from fakes import FakeLexicalIndex, FakeVectorIndex, make_chunk

from spec_rag.indexing.bm25_index import BM25Index
from spec_rag.indexing.chroma_index import ChromaIndex
from spec_rag.ports import LexicalIndex, VectorIndex

CHUNKS = [
    make_chunk("24.501:A.1:0", "cause #9 UE identity cannot be derived by the network"),
    make_chunk("24.501:A.2:0", "cause #11 PLMN not allowed"),
    make_chunk("24.501:5.5.1:0", "registration procedure timer t3510"),
    make_chunk("23.501:5.7:0", "QoS flow cause #9 is not used here"),
    make_chunk("23.501:4.2:0", "architecture reference model"),
]
VECTORS = [[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.0, 1.0, 0.0], [0.9, 0.1, 0.1], [0.0, 0.0, 1.0]]
QUERY = [1.0, 0.05, 0.0]


VECTOR_FACTORIES: dict[str, Callable[[Path], VectorIndex]] = {
    "fake": lambda _: FakeVectorIndex(),
    "chroma": lambda path: ChromaIndex(path / "chroma"),
}
LEXICAL_FACTORIES: dict[str, Callable[[], LexicalIndex]] = {
    "fake": lambda: FakeLexicalIndex(CHUNKS),
    "bm25": lambda: BM25Index(CHUNKS),
}


@pytest.fixture(params=list(VECTOR_FACTORIES))
def vector_index(request: pytest.FixtureRequest, tmp_path: Path) -> VectorIndex:
    index = VECTOR_FACTORIES[request.param](tmp_path)
    index.upsert(CHUNKS, VECTORS)
    return index


@pytest.fixture(params=list(LEXICAL_FACTORIES))
def lexical_index(request: pytest.FixtureRequest) -> LexicalIndex:
    return LEXICAL_FACTORIES[request.param]()


def _ids(ranking: list[tuple[str, float]]) -> list[str]:
    return [chunk_id for chunk_id, _ in ranking]


def _is_best_first(ranking: list[tuple[str, float]]) -> bool:
    scores = [score for _, score in ranking]
    return scores == sorted(scores, reverse=True)


# VectorIndex


def test_vector_ids_after_upsert(vector_index: VectorIndex) -> None:
    assert vector_index.ids() == {chunk.chunk_id for chunk in CHUNKS}


def test_vector_search_best_first(vector_index: VectorIndex) -> None:
    ranking = vector_index.search(QUERY, 5)
    assert _ids(ranking)[:3] == ["24.501:A.1:0", "23.501:5.7:0", "24.501:A.2:0"]
    assert _is_best_first(ranking)
    assert ranking[0][1] == pytest.approx(0.99875, abs=1e-3)  # cosine similarity


def test_vector_search_respects_k(vector_index: VectorIndex) -> None:
    assert len(vector_index.search(QUERY, 2)) == 2
    assert len(vector_index.search(QUERY, 50)) == len(CHUNKS)
    assert vector_index.search(QUERY, 0) == []


def test_vector_spec_filter_excludes_other_spec(vector_index: VectorIndex) -> None:
    ids = _ids(vector_index.search(QUERY, 5, ["23.501"]))
    assert ids == ["23.501:5.7:0", "23.501:4.2:0"]
    assert all(i.startswith("24.501:") for i in _ids(vector_index.search(QUERY, 5, ["24.501"])))
    assert len(vector_index.search(QUERY, 5, ["23.501", "24.501"])) == len(CHUNKS)


def test_vector_upsert_replaces_and_delete_removes(vector_index: VectorIndex) -> None:
    vector_index.upsert([CHUNKS[4]], [QUERY])
    assert _ids(vector_index.search(QUERY, 1)) == ["23.501:4.2:0"]
    vector_index.delete(["23.501:4.2:0", "unknown:id:0"])
    assert "23.501:4.2:0" not in vector_index.ids()
    assert len(vector_index.ids()) == len(CHUNKS) - 1


def test_vector_upsert_length_mismatch_raises(vector_index: VectorIndex) -> None:
    with pytest.raises(ValueError):
        vector_index.upsert(CHUNKS[:2], VECTORS[:1])


# LexicalIndex


def test_lexical_search_best_first(lexical_index: LexicalIndex) -> None:
    ranking = lexical_index.search("cause #9 identity", 5)
    assert _ids(ranking)[0] == "24.501:A.1:0"
    assert _is_best_first(ranking)
    assert all(score > 0 for _, score in ranking)


def test_lexical_search_respects_k(lexical_index: LexicalIndex) -> None:
    assert len(lexical_index.search("cause", 1)) == 1
    assert lexical_index.search("cause", 0) == []


def test_lexical_spec_filter_excludes_other_spec(lexical_index: LexicalIndex) -> None:
    assert _ids(lexical_index.search("cause #9", 5, ["23.501"])) == ["23.501:5.7:0"]
    ids = _ids(lexical_index.search("cause #9", 5, ["24.501"]))
    assert ids and all(i.startswith("24.501:") for i in ids)


def test_lexical_no_match_returns_nothing(lexical_index: LexicalIndex) -> None:
    assert lexical_index.search("zzzz", 5) == []


def test_only_the_container_instantiates_the_real_indexes() -> None:
    package = Path(__file__).resolve().parents[1] / "src" / "spec_rag"
    offenders = [
        path.relative_to(package).as_posix()
        for path in package.rglob("*.py")
        if path.name not in {"container.py", "chroma_index.py", "bm25_index.py"}
        and any(name in path.read_text(encoding="utf-8") for name in ("ChromaIndex(", "BM25Index("))
    ]
    assert offenders == []
