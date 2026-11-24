from pathlib import Path

import pypandoc
import pytest

from spec_rag.ingestion.convert import assert_version, docx_to_markdown
from spec_rag.schemas import SpecInfo

INFO = SpecInfo(
    spec="24.501",
    title="Non-Access-Stratum (NAS) protocol for 5G System (5GS); Stage 3",
    version="18.14.0",
    release="Rel-18",
    code="24501-ie0",
    url="https://example.test/24501-ie0.zip",
)


def write_md(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "spec.md"
    path.write_text(text, encoding="utf-8")
    return path


def test_assert_version_passes_on_matching_cover(tmp_path: Path) -> None:
    md = write_md(tmp_path, "3GPP TS 24.501 V18.14.0 (2025-09)\n\nRelease 18\n")
    assert_version(md, INFO)


@pytest.mark.parametrize(
    "cover",
    [
        "3GPP TS 24.501 V18.4.0 (2023-09)\n\nRelease 18\n",
        "3GPP TS 24.501 V18.14.01\n\nRelease 18\n",
        "3GPP TS 24.501 V18.14.0\n\nRelease 19\n",
    ],
)
def test_assert_version_raises_on_wrong_cover(tmp_path: Path, cover: str) -> None:
    with pytest.raises(ValueError, match="cover page"):
        assert_version(write_md(tmp_path, cover), INFO)


def test_assert_version_only_reads_head(tmp_path: Path) -> None:
    md = write_md(tmp_path, "filler\n" * 5 + "V18.14.0 Release 18\n")
    with pytest.raises(ValueError):
        assert_version(md, INFO, head_lines=5)


def test_docx_to_markdown_joins_parts_with_atx_headings(tmp_path: Path) -> None:
    parts = []
    for name, text in [("a", "# 5 Procedures\n\nBody."), ("b", "## 5.5 Registration")]:
        path = tmp_path / f"{name}.docx"
        pypandoc.convert_text(text, "docx", format="markdown", outputfile=str(path))
        parts.append(path)
    out = docx_to_markdown(parts, tmp_path / "md" / "spec.md")
    assert b"\r" not in out.read_bytes()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[:3] == ["# 5 Procedures", "", "Body."]
    assert "## 5.5 Registration" in lines

    out.write_text("kept", encoding="utf-8")
    assert docx_to_markdown(parts, out).read_text(encoding="utf-8") == "kept"
