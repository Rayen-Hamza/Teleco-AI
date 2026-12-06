import logging

import pytest

from spec_rag.ingestion.chunker import (
    ChunkingPolicy,
    chunk_section,
    chunk_sections,
    count_words,
)
from spec_rag.schemas import Section

MAX_WORDS = ChunkingPolicy().max_words


def make_section(text: str, section: str = "5.5.1.2.4") -> Section:
    return Section(
        spec="24.501",
        version="18.14.0",
        release="Rel-18",
        section=section,
        title="Initial registration initiation",
        path=["5 Elementary procedures", "5.5.1.2 Initial registration", f"{section} Initiation"],
        parent="5.5.1.2",
        text=text,
    )


def paragraph(tag: str, n_words: int) -> str:
    return " ".join(f"{tag}w{i}" for i in range(n_words))


def test_count_words() -> None:
    assert count_words("  The UE\nshall   start T3510.\n\n") == 5
    assert count_words("") == 0


def test_short_section_gives_one_chunk() -> None:
    section = make_section("The UE shall send a REGISTRATION REQUEST message.\n\nNOTE: x y z.")
    chunks = chunk_section(section)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "24.501:5.5.1.2.4:0"
    assert chunks[0].text == section.text


def test_metadata_is_copied() -> None:
    section = make_section("The UE shall start timer T3510.")
    chunk = chunk_section(section)[0]
    assert chunk.section_id == section.section_id
    for field in ("spec", "version", "release", "section", "title", "path", "parent"):
        assert getattr(chunk, field) == getattr(section, field)


def test_long_section_is_packed_with_paragraph_overlap() -> None:
    paragraphs = [paragraph(f"p{i}", 80) for i in range(12)]
    section = make_section("\n\n".join(paragraphs))
    chunks = chunk_section(section)

    assert len(chunks) > 1
    assert [c.chunk_id for c in chunks] == [f"24.501:5.5.1.2.4:{i}" for i in range(len(chunks))]
    assert all(count_words(c.text) <= MAX_WORDS for c in chunks)
    parts = [c.text.split("\n\n") for c in chunks]
    for previous, current in zip(parts, parts[1:], strict=False):
        assert current[:1] == previous[-1:]  # exactly one paragraph repeated
        assert previous[-2] not in current
    assert {p for chunk_parts in parts for p in chunk_parts} == set(paragraphs)


def test_overlap_zero_repeats_nothing() -> None:
    paragraphs = [paragraph(f"p{i}", 80) for i in range(12)]
    chunks = chunk_section(make_section("\n\n".join(paragraphs)), ChunkingPolicy(overlap=0))
    assert [p for c in chunks for p in c.text.split("\n\n")] == paragraphs


def test_overlap_dropped_when_it_leaves_no_room() -> None:
    paragraphs = [paragraph("a", 200), paragraph("b", 200)]
    chunks = chunk_section(make_section("\n\n".join(paragraphs)))
    assert [c.text for c in chunks] == paragraphs


def test_oversized_table_paragraph_is_split_by_lines() -> None:
    rows = [f"| IE{i} | " + " ".join(f"r{i}c{j}" for j in range(20)) + " |" for i in range(40)]
    table = "\n".join(rows)
    chunks = chunk_section(make_section(f"Intro text here.\n\n{table}"))

    assert len(chunks) > 1
    assert all(count_words(c.text) <= MAX_WORDS for c in chunks)
    lines = {line for c in chunks for line in c.text.splitlines()}
    assert set(rows) <= lines  # rows are never cut


def test_oversized_line_is_split_into_word_windows(caplog: pytest.LogCaptureFixture) -> None:
    line = paragraph("x", 700)
    with caplog.at_level(logging.WARNING):
        chunks = chunk_section(make_section(line))

    assert len(chunks) >= 3
    assert all(count_words(c.text) <= MAX_WORDS for c in chunks)
    words = {w for c in chunks for w in c.text.split()}
    assert words == set(line.split())
    assert "24.501:5.5.1.2.4" in caplog.text


def test_empty_section_gives_no_chunk() -> None:
    assert chunk_section(make_section("")) == []
    assert chunk_section(make_section("  \n\n ")) == []


def test_chunk_sections_skips_tiny_sections_and_keeps_order() -> None:
    sections = [
        make_section("", section="4"),
        make_section("Void.", section="4.1"),
        make_section("The AMF shall accept the request.", section="4.2"),
        make_section("\n\n".join(paragraph(f"p{i}", 80) for i in range(6)), section="4.3"),
    ]
    chunks = chunk_sections(sections)
    assert [c.section for c in chunks][0] == "4.2"
    assert {c.section for c in chunks} == {"4.2", "4.3"}
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_custom_policy_is_respected() -> None:
    text = "\n\n".join(paragraph(f"p{i}", 20) for i in range(10))
    chunks = chunk_section(make_section(text), ChunkingPolicy(max_words=50))
    assert len(chunks) > 4
    assert all(count_words(c.text) <= 50 for c in chunks)


@pytest.mark.parametrize("kwargs", [{"max_words": 0}, {"overlap": -1}])
def test_invalid_policy_is_rejected(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        ChunkingPolicy(**kwargs)


def test_deterministic() -> None:
    section = make_section("\n\n".join(paragraph(f"p{i}", 90) for i in range(9)))
    assert chunk_section(section) == chunk_section(section)


# --- tables -----------------------------------------------------------------------------------

TIMER_HEADER = "| TIMER NUM. | TIMER VALUE | STATE | CAUSE OF START |"


def timers_table(n_rows: int) -> str:
    rows = [TIMER_HEADER]
    for i in range(n_rows):
        rows.append(f"| T35{i:02d} | 15s | 5GMM-STATE-{i} | " + " ".join(["start"] * 8) + " |")
        rows.append(f"| | | 5GMM-STATE-{i}B | " + " ".join(["also"] * 8) + " |")  # continuation
    return "\n".join(rows)


def test_split_table_repeats_caption_and_header_in_every_piece() -> None:
    caption = "Table 10.2.1: Timers of 5GS mobility management -- UE side"
    chunks = chunk_section(make_section(f"Intro text.\n\n{caption}\n\n{timers_table(40)}"))
    table_chunks = [c for c in chunks if "T35" in c.text]
    assert len(table_chunks) > 2
    assert all(TIMER_HEADER in c.text for c in table_chunks)
    assert all(caption in c.text for c in table_chunks[1:])
    assert all(count_words(c.text) <= MAX_WORDS for c in chunks)


def test_row_span_lines_inherit_leading_cells_from_the_row_above() -> None:
    chunks = chunk_section(make_section(timers_table(40)))
    text = "\n".join(c.text for c in chunks)
    assert "| T3507 | 15s | 5GMM-STATE-7B |" in text
    assert "| | |" not in text


def test_header_row_is_never_copied_into_data_rows() -> None:
    table = "\n".join([TIMER_HEADER, "| | | only state | cause |", "| T3510 | 15s | s | c |"])
    [chunk] = chunk_section(make_section(table))
    assert "| | | only state | cause |" in chunk.text
