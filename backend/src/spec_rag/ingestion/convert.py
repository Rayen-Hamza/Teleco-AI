"""Convert docx parts to one markdown file with pandoc, and check the cover-page version."""

import logging
import os
import re
from collections.abc import Sequence
from itertools import islice
from pathlib import Path

import pypandoc

from spec_rag.schemas import SpecInfo

log = logging.getLogger(__name__)

PANDOC_ARGS = ["--wrap=none", "--markdown-headings=atx"]


def docx_to_markdown(docx_paths: Sequence[Path], out_path: Path, *, force: bool = False) -> Path:
    """Convert docx parts (in order) with pandoc to one markdown file at out_path."""
    if out_path.exists() and not force:
        log.info("skipped conversion to %s (already present)", out_path.name)
        return out_path
    log.info("pandoc %s", pypandoc.get_pandoc_version())
    parts = []
    for i, path in enumerate(docx_paths, start=1):
        log.info("converting %s (%d/%d)", path.name, i, len(docx_paths))
        markdown = pypandoc.convert_file(str(path), "markdown", extra_args=PANDOC_ARGS)
        parts.append(markdown.replace("\r\n", "\n"))  # pandoc emits CRLF on Windows
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".md.part")
    tmp.write_text("\n\n".join(parts), encoding="utf-8", newline="\n")
    os.replace(tmp, out_path)
    return out_path


def assert_version(md_path: Path, info: SpecInfo, *, head_lines: int = 200) -> None:
    """Raise ValueError if the cover page doesn't state V<info.version> and its release."""
    with md_path.open(encoding="utf-8") as f:
        head = "".join(islice(f, head_lines))
    release = info.release.replace("Rel-", "Release ")
    for expected in (f"V{info.version}", release):
        if not re.search(rf"\b{re.escape(expected)}\b", head):
            raise ValueError(f"{md_path.name}: cover page does not state {expected!r}")
