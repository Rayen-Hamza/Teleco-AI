"""Ingestion use cases: acquire the corpus (download + convert) and build sections + chunks.

The CLI only parses arguments and prints these results (ARCHITECTURE §4: commands stay thin).
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from spec_rag.ingestion.chunker import ChunkingPolicy, chunk_sections, count_words
from spec_rag.ingestion.convert import assert_version, docx_to_markdown
from spec_rag.ingestion.download import download_spec, sha256_file
from spec_rag.ingestion.parser import parse_markdown
from spec_rag.ingestion.repository import CorpusRepository
from spec_rag.schemas import Chunk, Section, SpecInfo


@dataclass(frozen=True)
class AcquiredSpec:
    """One downloaded, converted and version-checked spec."""

    info: SpecInfo
    zip_sha256: str
    docx_names: list[str]
    md_path: Path


@dataclass(frozen=True)
class SpecStats:
    """Per-spec counts of the processed corpus."""

    spec: str
    version: str
    sections: int
    chunks: int
    chunked_sections: int
    multi_chunk_sections: int
    mean_words: float
    max_words: int


@dataclass(frozen=True)
class CorpusStats:
    """What `build_corpus` wrote, with the overlap cost in words."""

    per_spec: list[SpecStats]
    section_words: int
    chunk_words: int

    @property
    def overlap_pct(self) -> float:
        """Extra words added by chunk overlap, as a percentage of the section words."""
        return 100 * (self.chunk_words / max(self.section_words, 1) - 1)


def acquire_corpus(
    corpus: Sequence[SpecInfo], raw_dir: Path, md_dir: Path, *, force: bool = False
) -> list[AcquiredSpec]:
    """Download, extract and convert every spec, then check its version on the cover page."""
    acquired = []
    for info in corpus:
        docx_paths = download_spec(info, raw_dir, force=force)
        md_path = docx_to_markdown(docx_paths, md_dir / f"{info.code}.md", force=force)
        assert_version(md_path, info)
        zip_sha = sha256_file(raw_dir / f"{info.code}.zip")
        acquired.append(AcquiredSpec(info, zip_sha, [p.name for p in docx_paths], md_path))
    return acquired


def build_corpus(
    corpus: Sequence[SpecInfo],
    md_dir: Path,
    repo: CorpusRepository,
    policy: ChunkingPolicy | None = None,
) -> CorpusStats:
    """Parse every spec's markdown into sections, chunk them and save both via `repo`."""
    sections: list[Section] = []
    for info in corpus:
        sections.extend(parse_markdown((md_dir / f"{info.code}.md").read_text("utf-8"), info))
    chunks = chunk_sections(sections, policy or ChunkingPolicy())
    repo.save_sections(sections)
    repo.save_chunks(chunks)
    return _stats(corpus, sections, chunks)


def _stats(
    corpus: Sequence[SpecInfo], sections: Sequence[Section], chunks: Sequence[Chunk]
) -> CorpusStats:
    """Summarise sections and chunks per spec."""
    per_spec = []
    for info in corpus:
        sizes = [count_words(c.text) for c in chunks if c.spec == info.spec]
        per_section = Counter(c.section_id for c in chunks if c.spec == info.spec)
        per_spec.append(
            SpecStats(
                spec=info.spec,
                version=info.version,
                sections=sum(s.spec == info.spec for s in sections),
                chunks=len(sizes),
                chunked_sections=len(per_section),
                multi_chunk_sections=sum(n > 1 for n in per_section.values()),
                mean_words=sum(sizes) / max(len(sizes), 1),
                max_words=max(sizes, default=0),
            )
        )
    return CorpusStats(
        per_spec=per_spec,
        section_words=sum(count_words(s.text) for s in sections),
        chunk_words=sum(count_words(c.text) for c in chunks),
    )
