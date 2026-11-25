"""Split a spec's markdown into ordered `Section`s (pure functions, no I/O)."""

import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from spec_rag.schemas import Section, SpecInfo

logger = logging.getLogger(__name__)

# --- heading recognition (ported from Teleco-HIRAG core/ingestion/parser.py) ---
# ATX heading: 1-9 hashes (annex titles come out of pandoc as 8-hash "Heading 8").
_ATX_HEAD = re.compile(r"^(#{1,9})\s+(.*)")
# Word heading that lost its style; pandoc kept only its anchor: "[]{#_Toc5921 .anchor}4.22 …".
_ANCHORED_HEAD = re.compile(r"^\[\]\{#_Toc\w* \.anchor\}\s*(\S.*)")
# Setext underline (=== level 1, --- level 2); kept for the TSpec markdown fallback.
_SETEXT_UNDERLINE = re.compile(r"^(=+|-+)\s*$")
# Section number + title: "5.5.1.2 Title", "4.2.5a Title" or annex sub-clause "A.1 Title".
_HEAD_NUM = re.compile(r"^(\d+(?:[.]\d+[a-zA-Z]?)*|[A-Z][.]\d+(?:[.]\d+[a-zA-Z]?)*)\s+(.*)")
# Annex title "Annex A (informative): ..." (detected on any line, heading or paragraph).
_ANNEX_RE = re.compile(r"^Annex\s+([A-Z])\s*[\(:]")
# Cheap pre-check before the annex regex runs on a line.
_ANNEX_WORD = "Annex"
# Characters stripped around a line before testing it for an annex title.
_ANNEX_WRAPPERS = " \t*#"
# Markdown bold marker removed from heading texts.
_BOLD = "**"
# Pandoc attribute block at the end of a heading: "{#general-32 .H6}".
_HEADING_ATTR = re.compile(r"\s*\{[#.][^}]*\}\s*$")
# TOC page-number link left in a title: "[1087](#annex-a-informative-...)".
_TOC_LINK = re.compile(r"\s*\[\d+\]\(#[^)]*\)")
# Unnumbered headings whose body is front matter, not content.
_SKIP_TITLES = frozenset({"contents", "table of contents", "foreword"})
# An annex with this in its title is dropped with everything after it inside that annex.
_CHANGE_HISTORY = "change history"

# --- text hygiene (clean_text) ---
# Grid-table border or header separator: "+----+----+", "+====+".
_GRID_BORDER = re.compile(r"^\s*\+[-=:+]+\+\s*$")
# Simple/multiline-table rule: dash groups separated by spaces, "  -------   ------".
_RULE_LINE = re.compile(r"^\s*[-=]{3,}[-=\s]*$")
# Table row with only empty cells (after squeezing): "| | |".
_EMPTY_ROW = re.compile(r"^\s*\|[\s|]*$")
# Run of 2+ spaces/tabs (squeezed on every line: pipe rows and simple-table columns).
_SPACE_RUN = re.compile(r"[ \t]{2,}")
# Image reference, with optional attributes: "![](media/image1.emf){width=...}".
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)(?:\{[^}]*\})?")
# Grid border segment inside a row (row-spanning cells): "| x +-----+-----+".
_INLINE_BORDER = re.compile(r"\+[-=:]{3,}[-=:+]*")
# Numeric superscript is an exponent, so keep the caret: "10^-6^" -> "10^-6", "2^24^" -> "2^24".
_EXPONENT = re.compile(r"\^(-?\d+)\^")
# Other pandoc subscript/superscript markers: "K~AUSF~" -> "KAUSF", "1^st^" -> "1st".
_SUB_SUPER = re.compile(r"([~^])([^~^\s]+)\1")
# Pandoc span "[text]{.underline}" -> "text".
_SPAN = re.compile(r"\[([^\]]*)\]\{[^}]*\}")
# Remaining pandoc attribute block: "{#_Toc123 .anchor}", "{.underline}".
_ATTRIBUTE = re.compile(r"\{[#.][^}]*\}")
# Hard line break: a backslash at the end of a line.
_HARD_BREAK = re.compile(r"\\$")
# Markdown backslash escape of ASCII punctuation or space: "UE\'s", "\[3\]".
_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~ ])")
# Non-breaking space (Word uses it in "TS 38.300", "clause 4.2"): made a plain space.
_NBSP = " "
# Three or more newlines (squeezed to one blank line).
_BLANK_RUNS = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class _Heading:
    """A section-creating heading: its number ("5.5.1.2", "A"), title and breadcrumb label."""

    number: str
    title: str
    label: str
    is_annex: bool = False


@dataclass(frozen=True)
class _PathStack:
    """Breadcrumb of open headings as (depth, number, label), deepest last."""

    entries: tuple[tuple[int, str, str], ...] = ()

    def push(self, number: str, label: str) -> "_PathStack":
        """Pop entries at depth >= the new one, then push it (depth = number of dot parts)."""
        depth = len(number.split("."))
        entries = list(self.entries)
        while entries and entries[-1][0] >= depth:
            entries.pop()
        return _PathStack((*entries, (depth, number, label)))

    @property
    def path(self) -> list[str]:
        """Labels from the top-level heading down to the current one."""
        return [label for _, _, label in self.entries]

    @property
    def parent(self) -> str | None:
        """Number of the enclosing heading, or None at top level."""
        return self.entries[-2][1] if len(self.entries) > 1 else None


@dataclass
class _Block:
    """One section being collected: its heading, breadcrumb and raw body lines."""

    heading: _Heading
    stack: _PathStack
    lines: list[str] = field(default_factory=list)


def clean_text(text: str) -> str:
    """Remove grid-table borders, pandoc attributes/spans, image refs and excess whitespace."""
    lines = [
        _clean_line(line)
        for line in text.splitlines()
        if not (_GRID_BORDER.match(line) or _RULE_LINE.match(line))
    ]
    kept = [line for line in lines if not _EMPTY_ROW.match(line)]
    return _BLANK_RUNS.sub("\n\n", "\n".join(kept)).strip()


def _clean_line(line: str) -> str:
    """Apply the inline hygiene rules to one line and squeeze its space runs."""
    line = _INLINE_BORDER.sub("", _IMAGE.sub("", line.replace(_NBSP, " ")))
    line = _SUB_SUPER.sub(r"\2", _EXPONENT.sub(r"^\1", line))
    line = _SPAN.sub(r"\1", line)
    line = _ATTRIBUTE.sub("", line)
    line = _HARD_BREAK.sub("", line.rstrip())
    line = _ESCAPE.sub(r"\1", line)
    # Squeeze padding everywhere: pipe rows and pandoc simple-table rows ("  AMF      Access").
    return _SPACE_RUN.sub(" ", line).strip()


def _clean_title(text: str) -> str:
    """Strip heading attributes, TOC links, bold markers and escapes from a heading text."""
    text = _TOC_LINK.sub("", _HEADING_ATTR.sub("", text))
    text = _ESCAPE.sub(r"\1", text.replace(_BOLD, ""))
    return " ".join(text.split())


def _heading_text(line: str) -> str | None:
    """Return the text of an ATX (or anchor-only) heading line, else None."""
    match = _ATX_HEAD.match(line) or _ANCHORED_HEAD.match(line)
    return match.groups()[-1] if match else None


def _match_heading(line: str) -> _Heading | None:
    """Return the section heading on `line` (numbered heading or annex title), else None."""
    bare = _clean_title(line.strip(_ANNEX_WRAPPERS)) if _ANNEX_WORD in line else ""
    annex = _ANNEX_RE.match(bare)
    if annex:
        return _Heading(annex.group(1), bare, bare, is_annex=True)
    text = _heading_text(line)
    numbered = _HEAD_NUM.match(_clean_title(text)) if text is not None else None
    if numbered is None or not numbered.group(2):
        return None
    number, title = numbered.groups()
    return _Heading(number, title, f"{number} {title}")


def _unnumbered_title(line: str) -> str | None:
    """Return the lower-cased title of an ATX heading that creates no section, else None."""
    atx = _ATX_HEAD.match(line)
    return _clean_title(atx.group(2)).lower() if atx else None


def _setext_to_atx(lines: list[str]) -> Iterator[str]:
    """Rewrite setext headings ("Title" over "===" / "---") as ATX lines, dropping underlines."""
    previous: str | None = None
    for line in lines:
        if previous is not None and previous.strip() and _SETEXT_UNDERLINE.match(line):
            level = "#" if line.lstrip().startswith("=") else "##"
            yield f"{level} {previous.strip()}"
            previous = None
            continue
        if previous is not None:
            yield previous
        previous = line
    if previous is not None:
        yield previous


def _split_blocks(lines: list[str]) -> Iterator[_Block]:
    """Group lines into blocks, one per numbered heading or annex title, in document order."""
    stack = _PathStack()
    block: _Block | None = None
    started = in_change_history = False  # started: the first numbered heading has been seen
    for line in _setext_to_atx(lines):
        heading = _match_heading(line)
        if heading is None:
            title = _unnumbered_title(line)
            if title in _SKIP_TITLES and block is not None:
                yield block
                block = None
            elif title is None and block is not None:
                block.lines.append(line)
            continue
        started = started or not heading.is_annex
        if started and heading.is_annex:  # the TOC also lists annex titles: ignore those
            in_change_history = _CHANGE_HISTORY in heading.title.lower()
        if block is not None:
            yield block
            block = None
        if started and not in_change_history:
            stack = stack.push(heading.number, heading.label)
            block = _Block(heading, stack)
    if block is not None:
        yield block


def _to_section(block: _Block, info: SpecInfo) -> Section:
    """Build the `Section` contract from a collected block."""
    return Section(
        spec=info.spec,
        version=info.version,
        release=info.release,
        section=block.heading.number,
        title=block.heading.title,
        path=block.stack.path,
        parent=block.stack.parent,
        text=clean_text("\n".join(block.lines)),
    )


def _dedupe(sections: list[Section]) -> list[Section]:
    """Keep one section per number (the longest text), in document order; warn on duplicates."""
    best: dict[str, Section] = {}
    for section in sections:
        kept = best.get(section.section)
        if kept is not None:
            logger.warning("duplicate section %s: keeping the longest text", section.section_id)
        if kept is None or len(section.text) > len(kept.text):
            best[section.section] = section
    return [s for s in sections if best[s.section] is s]


def parse_markdown(md_text: str, info: SpecInfo) -> list[Section]:
    """Split markdown into Sections in document order; skip cover/TOC/Foreword/Change history."""
    blocks = _split_blocks(md_text.splitlines())
    return _dedupe([_to_section(block, info) for block in blocks])
