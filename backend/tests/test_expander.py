"""Parent-section expansion."""

from fakes import make_chunk

from spec_rag.indexing.chunk_store import ChunkStore
from spec_rag.retrieval.expander import expand_parents

STORE = ChunkStore(
    [
        make_chunk("24.501:5.5:0"),
        make_chunk("24.501:5.5:1"),
        make_chunk("24.501:5.5.1:0", parent="5.5"),
        make_chunk("24.501:5.5.2:0", parent="5.5"),
        make_chunk("24.501:5.5.2:1", parent="5.5"),
        make_chunk("24.501:9.1:0", parent="9"),  # parent section "9" has no chunk
        make_chunk("23.501:5.5:0"),
        make_chunk("23.501:5.5.1:0", parent="5.5"),
    ]
)


def test_parent_inserted_right_after_its_child() -> None:
    assert expand_parents(["24.501:5.5.1:0", "23.501:5.5:0"], STORE) == [
        "24.501:5.5.1:0",
        "24.501:5.5:0",
        "23.501:5.5:0",
    ]


def test_parent_is_the_first_chunk_of_its_section_in_the_same_spec() -> None:
    assert expand_parents(["23.501:5.5.1:0"], STORE) == ["23.501:5.5.1:0", "23.501:5.5:0"]


def test_shared_parent_inserted_once_after_the_first_child() -> None:
    assert expand_parents(["24.501:5.5.2:1", "24.501:5.5.1:0", "24.501:5.5.2:0"], STORE) == [
        "24.501:5.5.2:1",
        "24.501:5.5:0",
        "24.501:5.5.1:0",
        "24.501:5.5.2:0",
    ]


def test_parent_already_present_keeps_its_position() -> None:
    ids = ["24.501:5.5.1:0", "23.501:5.5:0", "24.501:5.5:0"]
    assert expand_parents(ids, STORE) == ids


def test_top_level_and_missing_parents_add_nothing() -> None:
    ids = ["24.501:5.5:1", "24.501:9.1:0"]
    assert expand_parents(ids, STORE) == ids


def test_empty() -> None:
    assert expand_parents([], STORE) == []
