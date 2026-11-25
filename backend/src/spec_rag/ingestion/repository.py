"""Persistence of the processed corpus (sections, chunks and the browsing index)."""

from collections.abc import Sequence
from pathlib import Path

from spec_rag.jsonl import read_jsonl, write_jsonl
from spec_rag.schemas import Chunk, Section

# File names inside the processed directory.
SECTIONS_FILE = "sections.jsonl"
SECTIONS_INDEX_FILE = "sections_index.tsv"
CHUNKS_FILE = "chunks.jsonl"
# Columns of the TSV index used to browse sections when writing the test set.
INDEX_COLUMNS = ("section_id", "title", "n_words", "parent")


class CorpusRepository:
    """Persists the processed corpus under one directory."""

    def __init__(self, processed_dir: Path) -> None:
        self._dir = processed_dir

    def save_sections(self, sections: Sequence[Section]) -> None:
        """Write sections.jsonl and the sections_index.tsv browsing index."""
        write_jsonl(self._dir / SECTIONS_FILE, sections)
        self._write_index(sections)

    def load_sections(self) -> list[Section]:
        """Read every section from sections.jsonl."""
        return read_jsonl(self._dir / SECTIONS_FILE, Section)

    def save_chunks(self, chunks: Sequence[Chunk]) -> None:
        """Write chunks.jsonl."""
        write_jsonl(self._dir / CHUNKS_FILE, chunks)

    def load_chunks(self) -> list[Chunk]:
        """Read every chunk from chunks.jsonl."""
        return read_jsonl(self._dir / CHUNKS_FILE, Chunk)

    def _write_index(self, sections: Sequence[Section]) -> None:
        """Write one unquoted TSV row per section: id, title, word count, parent number."""
        rows = [INDEX_COLUMNS] + [
            (s.section_id, " ".join(s.title.split()), str(len(s.text.split())), s.parent or "")
            for s in sections
        ]
        text = "".join("\t".join(row) + "\n" for row in rows)
        (self._dir / SECTIONS_INDEX_FILE).write_text(text, encoding="utf-8")
