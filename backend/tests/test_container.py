"""Composition root: registry completeness check and the missing-index guard."""

from pathlib import Path
from typing import Literal

import pytest
from fakes import make_chunk

from spec_rag.container import IndexNotBuiltError, build_pipeline, check_registry
from spec_rag.ingestion.repository import CorpusRepository
from spec_rag.schemas import PromptName, RouterName, SearchMode
from spec_rag.settings import Settings

Toy = Literal["a", "b", "c"]


def test_complete_registry_passes() -> None:
    check_registry("toy", {"a": 1, "b": 2, "c": 3}, Toy)


def test_registry_missing_an_entry_fails_with_a_clear_message() -> None:
    with pytest.raises(ValueError, match=r"toy registry .* missing \['c'\], unexpected \[\]"):
        check_registry("toy", {"a": 1, "b": 2}, Toy)


def test_registry_with_an_unknown_entry_fails() -> None:
    with pytest.raises(ValueError, match=r"missing \[\], unexpected \['z'\]"):
        check_registry("toy", {"a": 1, "b": 2, "c": 3, "z": 4}, Toy)


@pytest.mark.parametrize(
    ("literal", "keys"),
    [
        (SearchMode, {"hybrid", "dense", "bm25"}),
        (RouterName, {"keyword", "llm", "none"}),
        (PromptName, {"strict", "paper"}),
    ],
)
def test_schema_literals_are_the_registry_keys_build_pipeline_checks(
    literal: object, keys: set[str]
) -> None:
    check_registry("real", dict.fromkeys(keys), literal)


def test_build_pipeline_without_a_corpus_raises_index_not_built(tmp_path: Path) -> None:
    with pytest.raises(IndexNotBuiltError, match="build-corpus"):
        build_pipeline(Settings(data_dir=tmp_path))


def test_build_pipeline_with_an_empty_vector_index_raises_index_not_built(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path)
    CorpusRepository(settings.processed_dir).save_chunks([make_chunk("24.501:A.1:0", "x")])
    with pytest.raises(IndexNotBuiltError, match="spec-rag index"):
        build_pipeline(settings)
