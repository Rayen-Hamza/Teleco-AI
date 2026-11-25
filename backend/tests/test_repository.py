from pathlib import Path

from spec_rag.ingestion.repository import CorpusRepository
from spec_rag.schemas import Chunk, Section


def make_section(number: str, parent: str | None, text: str) -> Section:
    return Section(
        spec="23.501",
        version="18.12.0",
        release="Rel-18",
        section=number,
        title=f'Title "{number}"',
        path=[f"{number} Title"],
        parent=parent,
        text=text,
    )


def make_chunk(number: str, index: int) -> Chunk:
    return Chunk(
        chunk_id=f"23.501:{number}:{index}",
        section_id=f"23.501:{number}",
        spec="23.501",
        version="18.12.0",
        release="Rel-18",
        section=number,
        title="Title",
        path=[f"{number} Title"],
        parent=None,
        text=f"chunk {index}",
    )


SECTIONS = [make_section("5", None, ""), make_section("5.15", "5", "Network slicing text")]


def test_sections_round_trip(tmp_path: Path) -> None:
    repo = CorpusRepository(tmp_path / "processed")
    repo.save_sections(SECTIONS)
    assert repo.load_sections() == SECTIONS


def test_chunks_round_trip(tmp_path: Path) -> None:
    repo = CorpusRepository(tmp_path)
    chunks = [make_chunk("5.15", 0), make_chunk("5.15", 1)]
    repo.save_chunks(chunks)
    assert repo.load_chunks() == chunks


def test_index_has_header_and_one_row_per_section(tmp_path: Path) -> None:
    CorpusRepository(tmp_path).save_sections(SECTIONS)
    lines = (tmp_path / "sections_index.tsv").read_text(encoding="utf-8").splitlines()
    rows = [line.split("\t") for line in lines]
    assert rows == [  # unquoted: titles keep their double quotes as-is
        ["section_id", "title", "n_words", "parent"],
        ["23.501:5", 'Title "5"', "0", ""],
        ["23.501:5.15", 'Title "5.15"', "3", "5"],
    ]
