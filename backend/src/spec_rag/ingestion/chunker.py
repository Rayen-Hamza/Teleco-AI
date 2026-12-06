"""Structural chunker: sections → retrieval chunks that never cross a section boundary."""

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass

from spec_rag.schemas import Chunk, Section

logger = logging.getLogger(__name__)

# Sections with fewer body words than this (heading-only clauses) produce no chunk.
MIN_SECTION_WORDS = 3
# Overlap between consecutive word windows when a single line exceeds `max_words`.
LINE_WINDOW_OVERLAP = 0.2
_BLANK_LINE = re.compile(r"\n\s*\n")
# "Table 10.2.1: Timers of 5GS mobility management -- UE side" (a paragraph of its own).
_TABLE_CAPTION = re.compile(r"^Table \S+:")
# A carried table header (caption + header rows) may take at most this share of a chunk.
MAX_HEADER_SHARE = 1 / 3


@dataclass(frozen=True)
class ChunkingPolicy:
    """Size and overlap of chunks, in words and paragraphs."""

    # 3GPP text is ~1.6 bge-m3 tokens/word: 200 words + header ≈ 300 tokens on average,
    # keeping all but ~0.4 % of embed_texts within the reranker's 512-token window.
    max_words: int = 200
    overlap: int = 1  # paragraphs repeated between consecutive chunks of one section

    def __post_init__(self) -> None:
        """Reject sizes that would produce empty or malformed windows."""
        if self.max_words < 1 or self.overlap < 0:
            raise ValueError(f"invalid ChunkingPolicy: {self}")


def count_words(text: str) -> int:
    """Number of whitespace-separated words in `text`."""
    return len(text.split())


def chunk_section(section: Section, policy: ChunkingPolicy = ChunkingPolicy()) -> list[Chunk]:
    """One chunk if the body fits, else paragraph-packed windows repeating `overlap` paragraphs."""
    body = section.text.strip()
    if not body:
        return []
    if count_words(body) <= policy.max_words:
        return [_make_chunk(section, 0, body)]
    long_lines = sum(count_words(line) > policy.max_words for line in body.splitlines())
    if long_lines:
        logger.warning(
            "%s: %d line(s) over %d words split into word windows",
            section.section_id,
            long_lines,
            policy.max_words,
        )
    units: list[str] = []
    caption: str | None = None
    for paragraph in _paragraphs(body):
        if _is_table(paragraph):
            paragraph = _fill_row_spans(paragraph)
        if count_words(paragraph) <= policy.max_words:
            units.append(paragraph)
        elif _is_table(paragraph):
            units.extend(_split_table(paragraph, caption, policy.max_words))
        else:
            units.extend(_split_long_paragraph(paragraph, policy.max_words))
        caption = paragraph if _TABLE_CAPTION.match(paragraph) else None
    windows = _pack_paragraphs(units, policy)
    return [_make_chunk(section, i, "\n\n".join(w)) for i, w in enumerate(windows)]


def chunk_sections(
    sections: Iterable[Section], policy: ChunkingPolicy = ChunkingPolicy()
) -> list[Chunk]:
    """Chunk all sections in order, skipping sections with < 3 words of body."""
    return [
        chunk
        for section in sections
        if count_words(section.text) >= MIN_SECTION_WORDS
        for chunk in chunk_section(section, policy)
    ]


def _paragraphs(text: str) -> list[str]:
    """Split on blank lines, dropping empty paragraphs."""
    return [p.strip() for p in _BLANK_LINE.split(text) if p.strip()]


def _pack_paragraphs(paragraphs: list[str], policy: ChunkingPolicy) -> list[list[str]]:
    """Greedy packing of paragraphs (each ≤ max_words) into windows of ≤ max_words.

    A new window starts with the last `policy.overlap` paragraphs of the previous one,
    dropping the oldest of them when they would not leave room for the next paragraph.
    """
    windows: list[list[str]] = []
    current: list[str] = []
    for paragraph in paragraphs:
        size = count_words(paragraph)
        if current and _words(current) + size > policy.max_words:
            windows.append(current)
            current = current[-policy.overlap :] if policy.overlap > 0 else []
            while current and _words(current) + size > policy.max_words:
                current = current[1:]
        current.append(paragraph)
    if current:
        windows.append(current)
    return windows


def _split_long_paragraph(paragraph: str, max_words: int) -> list[str]:
    """Split a paragraph over `max_words` into line-packed pieces of ≤ max_words.

    Lines stay intact (tables keep their rows); a single line over `max_words` is cut
    into word windows with `LINE_WINDOW_OVERLAP` overlap.
    """
    pieces: list[str] = []
    current: list[str] = []
    for line in (ln.strip() for ln in paragraph.splitlines()):
        if not line:
            continue
        parts = [line] if count_words(line) <= max_words else _word_windows(line, max_words)
        for part in parts:
            if current and _words(current) + count_words(part) > max_words:
                pieces.append("\n".join(current))
                current = []
            current.append(part)
    if current:
        pieces.append("\n".join(current))
    return pieces


def _is_table(paragraph: str) -> bool:
    """A paragraph of table rows ("| a | b |"), as left by the parser's table cleaning."""
    lines = paragraph.splitlines()
    return len(lines) >= 2 and all(line.lstrip().startswith("|") for line in lines)


def _cells(row: str) -> list[str]:
    """Cell texts of one table row ("| a | | b |" -> ["a", "", "b"])."""
    inner = row.strip()[1:]
    inner = inner[:-1] if inner.endswith("|") else inner
    return [cell.strip() for cell in inner.split("|")]


def _header_size(rows: list[str]) -> int:
    """Number of header rows: the first row plus its continuation lines (empty first cell)."""
    size = 1
    while size < len(rows) and not _cells(rows[size])[0]:
        size += 1
    return size if size < len(rows) else 1


def _fill_row_spans(table: str) -> str:
    """Copy leading empty cells of a data row from the row above.

    Pandoc spreads one multi-line grid row (or a row-spanning cell) over several lines whose
    leading cells are empty: "| | | 5GMM-DEREGISTERED | ..." under "| T3502 | 12 min | ...".
    Filling them keeps each line attached to its timer / IE / message name once split.
    """
    rows = table.splitlines()
    header = _header_size(rows)
    out = rows[:header]
    previous: list[str] | None = None
    for row in rows[header:]:
        cells = _cells(row)
        lead = next((i for i, cell in enumerate(cells) if cell), len(cells))
        if previous is not None and 0 < lead < len(cells) and len(previous) == len(cells):
            cells = previous[:lead] + cells[lead:]
            row = "| " + " | ".join(cells) + " |"
        out.append(row)
        previous = cells
    return "\n".join(out)


def _split_table(table: str, caption: str | None, max_words: int) -> list[str]:
    """Split a long table by rows; every piece after the first repeats caption + header rows."""
    rows = table.splitlines()
    head = rows[: _header_size(rows)]
    carried = "\n".join(([caption] if caption else []) + head)
    if count_words(carried) > max_words * MAX_HEADER_SHARE:  # huge header: plain split
        return _split_long_paragraph(table, max_words)
    budget = max_words - count_words(carried)
    first, *rest = _split_long_paragraph("\n".join(rows[len(head) :]), budget)
    return ["\n".join(head + [first])] + [f"{carried}\n{piece}" for piece in rest]


def _word_windows(line: str, max_words: int) -> list[str]:
    """Sliding windows of `max_words` words with `LINE_WINDOW_OVERLAP` overlap."""
    words = line.split()
    stride = max(1, int(max_words * (1 - LINE_WINDOW_OVERLAP)))
    windows = []
    for start in range(0, len(words), stride):
        windows.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            break
    return windows


def _words(parts: list[str]) -> int:
    """Total word count of a list of text parts."""
    return sum(count_words(p) for p in parts)


def _make_chunk(section: Section, index: int, text: str) -> Chunk:
    """Chunk `index` of `section`, carrying the section's metadata."""
    return Chunk(
        chunk_id=f"{section.section_id}:{index}",
        section_id=section.section_id,
        spec=section.spec,
        version=section.version,
        release=section.release,
        section=section.section,
        title=section.title,
        path=section.path,
        parent=section.parent,
        text=text,
    )
