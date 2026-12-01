"""tokenize and BM25Index specifics (the shared contract is in test_index_contract.py)."""

import time
from pathlib import Path

import pytest
from fakes import make_chunk

from spec_rag.indexing.bm25_index import BM25Index, tokenize
from spec_rag.ingestion.repository import CorpusRepository
from spec_rag.settings import get_settings

CAUSE_9_CHUNK = "24.501:A.1:0"


@pytest.mark.parametrize("token", ["#9", "t3510", "n2", "5.5.1.2", "5gmm"])
def test_tokenize_keeps_spec_tokens_whole(token: str) -> None:
    assert token in tokenize(f"See {token.upper()} in clause 5.5.1.2 for 5GMM cause #9, T3510, N2.")


def test_tokenize_lowercases_and_drops_stop_words_and_punctuation() -> None:
    assert tokenize("The UE shall start the timer, and then stop.") == [
        "ue",
        "shall",
        "start",
        "timer",
        "stop",
    ]


def test_tokenize_splits_hyphen_and_slash_tokens_but_keeps_the_whole() -> None:
    tokens = tokenize("NAS/AS N2-AP")
    assert tokens == ["nas/as", "nas", "n2-ap", "n2", "ap"]  # "as" is a stop word


def test_tokenize_empty() -> None:
    assert tokenize("") == []
    assert tokenize("the of and") == []


def test_scores_are_positive_and_stop_word_query_returns_nothing() -> None:
    index = BM25Index([make_chunk("24.501:1:0", "timer t3510"), make_chunk("24.501:2:0", "qos")])
    assert all(score > 0 for _, score in index.search("t3510", 5))
    assert index.search("the of", 5) == []
    assert index.search("t3510", 0) == []


def test_empty_index_returns_nothing() -> None:
    assert BM25Index([]).search("anything", 5) == []


def _real_chunks_path() -> Path:
    return get_settings().processed_dir


@pytest.mark.skipif(
    not (_real_chunks_path() / "chunks.jsonl").exists(), reason="processed corpus not built"
)
def test_real_corpus_builds_fast_and_finds_cause_9() -> None:
    chunks = CorpusRepository(_real_chunks_path()).load_chunks()
    start = time.perf_counter()
    index = BM25Index(chunks)
    assert time.perf_counter() - start < 5
    hits = [chunk_id for chunk_id, _ in index.search("cause #9", 10, ["24.501"])]
    assert CAUSE_9_CHUNK in hits
    assert all(chunk_id.startswith("24.501:") for chunk_id in hits)
