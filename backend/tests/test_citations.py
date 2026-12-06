"""Citation parsing, exact-match validation and refusal detection (pure functions)."""

import pytest
from fakes import make_chunk

from spec_rag.generation.citations import invalid_citations, is_refusal, parse_citations
from spec_rag.schemas import REFUSAL, Hit


def hits(*chunk_ids: str) -> list[Hit]:
    """Hits over fake chunks, ranked in the given order."""
    return [
        Hit(chunk=make_chunk(cid), score=1.0, rank=rank, stage="rerank")
        for rank, cid in enumerate(chunk_ids, start=1)
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Started. [TS 24.501 §5.5.1.2.4]", ["24.501:5.5.1.2.4"]),
        ("Cause #9 [TS 24.501 §A.1].", ["24.501:A.1"]),
        ("Annex [TS 24.501 §A]", ["24.501:A"]),
        (
            "Lettered [TS 23.501 §5.35A.3.1] and [TS 23.501 §4.2.5a].",
            ["23.501:5.35A.3.1", "23.501:4.2.5a"],
        ),
        ("Both [TS 24.501 §A.1][TS 23.501 §5.3.2]", ["24.501:A.1", "23.501:5.3.2"]),
        (
            "Listed [TS 23.501 §5.3.2, §5.3.3 and 5.3.4]",
            ["23.501:5.3.2", "23.501:5.3.3", "23.501:5.3.4"],
        ),
        ("TS 24.501, clause A.2 and TS 23.501 section 5.15", ["24.501:A.2", "23.501:5.15"]),
        ("see TS 24.501 Clause 5.5.", ["24.501:5.5"]),
        ("Foreign [TS 38.331 §5.5.2]", ["38.331:5.5.2"]),
    ],
)
def test_parse_citations_formats(text: str, expected: list[str]) -> None:
    assert parse_citations(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "No citation here.",
        "TS 23.501 section Describes the architecture",
        "TS 24.501 is the NAS spec; §5.5 alone has no spec.",
    ],
)
def test_parse_citations_ignores_prose(text: str) -> None:
    assert parse_citations(text) == []


def test_parse_citations_keeps_an_annex_only_with_its_own_mark() -> None:
    assert parse_citations("[TS 24.501 §5.5.1] and A UE sends it") == ["24.501:5.5.1"]


def test_parse_citations_dedupes_in_first_appearance_order() -> None:
    text = "a [TS 24.501 §A.1] b [TS 23.501 §5.3.2] c [TS 24.501 §A.1] d [TS 23.501 §5.3.2]"
    assert parse_citations(text) == ["24.501:A.1", "23.501:5.3.2"]


def test_invalid_citations_is_exact_match_on_section_ids() -> None:
    provided = hits("24.501:A.1:0", "23.501:5.3.2:1")
    cited = ["24.501:A.1", "23.501:5.3.2", "24.501:A", "24.501:A.1.1", "38.331:5.5.2"]
    assert invalid_citations(cited, provided) == ["24.501:A", "24.501:A.1.1", "38.331:5.5.2"]


def test_invalid_citations_flags_everything_without_hits() -> None:
    assert invalid_citations(["24.501:A.1"], []) == ["24.501:A.1"]


@pytest.mark.parametrize(
    "answer",
    [
        REFUSAL,
        "I could not find this information in the documents",
        "i could NOT find this information in the documents!",
        "  I could not find this information, in the documents.  ",
        "Part one is X [TS 24.501 §A.1]. I could not find this information in the documents.",
    ],
)
def test_is_refusal_variants(answer: str) -> None:
    assert is_refusal(answer)


@pytest.mark.parametrize(
    "answer", ["Cause #9 means X. [TS 24.501 §A.1]", "I could not find it.", "The documents say X."]
)
def test_is_refusal_rejects_answers(answer: str) -> None:
    assert not is_refusal(answer)
