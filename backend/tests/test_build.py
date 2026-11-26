import shutil
from pathlib import Path

from spec_rag.ingestion.build import build_corpus
from spec_rag.ingestion.chunker import ChunkingPolicy
from spec_rag.ingestion.repository import CorpusRepository
from spec_rag.schemas import SpecInfo

FIXTURE = Path(__file__).parent / "fixtures" / "mini_spec.md"
INFO = SpecInfo(
    spec="24.501",
    title="Mini spec",
    version="18.14.0",
    release="Rel-18",
    code="24501-ie0",
    url="https://example.test/24501-ie0.zip",
)


def test_build_corpus_saves_sections_and_chunks_and_reports_stats(tmp_path: Path) -> None:
    md_dir = tmp_path / "md"
    md_dir.mkdir()
    shutil.copy(FIXTURE, md_dir / f"{INFO.code}.md")
    repo = CorpusRepository(tmp_path / "processed")

    stats = build_corpus([INFO], md_dir, repo, ChunkingPolicy(max_words=50))

    sections, chunks = repo.load_sections(), repo.load_chunks()
    (spec_stats,) = stats.per_spec
    assert spec_stats.sections == len(sections) > 0
    assert spec_stats.chunks == len(chunks) > 0
    assert spec_stats.max_words <= 50
    assert stats.section_words > 0 and stats.chunk_words > 0
    assert {c.section_id for c in chunks} <= {s.section_id for s in sections}
