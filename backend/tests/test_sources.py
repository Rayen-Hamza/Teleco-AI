"""Candidate sources: dense and lexical strategies and the CandidateSource contract."""

from collections.abc import Callable

import pytest
from fakes import FakeEmbedder, FakeLexicalIndex, FakeVectorIndex, make_chunk

from spec_rag.retrieval.sources import CandidateSource, DenseSource, LexicalSource

CHUNKS = [
    make_chunk("23.501:6.2.1:0", "the amf handles registration and mobility"),
    make_chunk("23.501:6.2.3:0", "the upf forwards user plane packets"),
    make_chunk("24.501:5.5.1:0", "registration request sent by the ue to the amf"),
    make_chunk("24.501:A.1:0", "cause 9 ue identity cannot be derived by the network"),
]


def _dense() -> DenseSource:
    embedder, index = FakeEmbedder(), FakeVectorIndex()
    index.upsert(CHUNKS, embedder.embed([c.embed_text for c in CHUNKS]))
    return DenseSource(embedder, index)


def _lexical() -> LexicalSource:
    return LexicalSource(FakeLexicalIndex(CHUNKS))


SOURCES: list[Callable[[], CandidateSource]] = [_dense, _lexical]


@pytest.mark.parametrize("make", SOURCES)
def test_contract_respects_k_and_specs(make: Callable[[], CandidateSource]) -> None:
    source = make()
    assert len(source.search("registration amf ue", 2, None)) <= 2
    ranking = source.search("registration amf ue cause", 10, ["24.501"])
    assert ranking
    assert all(cid.startswith("24.501:") for cid, _ in ranking)
    assert source.search("registration", 10, []) == []


@pytest.mark.parametrize("make", SOURCES)
def test_contract_best_first(make: Callable[[], CandidateSource]) -> None:
    scores = [score for _, score in make().search("registration amf ue", 10, None)]
    assert scores == sorted(scores, reverse=True)


def test_names() -> None:
    assert _dense().name == "dense"
    assert _lexical().name == "bm25"


def test_dense_embeds_the_query_once_and_searches_its_vector() -> None:
    embedder, index = FakeEmbedder(), FakeVectorIndex()
    index.upsert(CHUNKS, [embedder.embed([c.embed_text])[0] for c in CHUNKS])
    embedder.calls.clear()
    source = DenseSource(embedder, index)
    target = CHUNKS[3].embed_text
    assert source.search(target, 1, None) == [("24.501:A.1:0", pytest.approx(1.0))]
    assert embedder.calls == [[target]]


def test_lexical_delegates_to_the_index() -> None:
    ranking = _lexical().search("upf packets", 5, None)
    assert ranking[0][0] == "23.501:6.2.3:0"
