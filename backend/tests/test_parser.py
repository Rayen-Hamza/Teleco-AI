from pathlib import Path

import pytest

from spec_rag.ingestion.parser import clean_text, parse_markdown
from spec_rag.schemas import Section, SpecInfo

FIXTURE = Path(__file__).parent / "fixtures" / "mini_spec.md"
INFO = SpecInfo(
    spec="24.501",
    title="Mini spec",
    version="18.14.0",
    release="Rel-18",
    code="24501-ie0",
    url="https://example.test/24501-ie0.zip",
)


@pytest.fixture(scope="module")
def sections() -> dict[str, Section]:
    parsed = parse_markdown(FIXTURE.read_text(encoding="utf-8"), INFO)
    return {s.section: s for s in parsed}


def test_sections_in_document_order(sections: dict[str, Section]) -> None:
    assert list(sections) == ["1", "4", "4.1", "4.1.1", "4.1.2", "4.2", "5", "A", "A.1", "B"]


def test_metadata_comes_from_spec_info(sections: dict[str, Section]) -> None:
    section = sections["4.1.1"]
    assert (section.spec, section.version, section.release) == ("24.501", "18.14.0", "Rel-18")
    assert section.section_id == "24.501:4.1.1"


def test_toc_cover_and_foreword_are_skipped(sections: dict[str, Section]) -> None:
    all_text = " ".join(s.text for s in sections.values())
    assert "Foreword" not in all_text
    assert "Mini spec for parser tests" not in all_text
    assert "[5](#foreword)" not in all_text
    assert sections["1"].text == "The present document is a mini spec."


def test_numbers_and_titles(sections: dict[str, Section]) -> None:
    assert sections["1"].title == "Scope"
    assert sections["4.1.1"].title == "Initial registration"  # pandoc attributes stripped
    assert sections["4.2"].title == "Anchored heading lost by pandoc"


def test_three_level_path_and_parent(sections: dict[str, Section]) -> None:
    section = sections["4.1.1"]
    assert section.path == ["4 Procedures", "4.1 Registration", "4.1.1 Initial registration"]
    assert section.parent == "4.1"
    assert sections["4.1"].parent == "4"
    assert sections["4"].parent is None
    assert sections["4.2"].parent == "4"  # 4.1.x popped by the shallower heading


def test_annex_path_and_parent(sections: dict[str, Section]) -> None:
    annex = sections["A"]
    assert annex.title == "Annex A (informative): Cause values"  # TOC link remnant stripped
    assert annex.parent is None
    assert sections["5"].text == "Session text."  # annex title closes clause 5
    child = sections["A.1"]
    assert child.parent == "A"
    assert child.path == [
        "Annex A (informative): Cause values",
        "A.1 Causes related to UE identification",
    ]
    assert "Cause #9 -- UE identity cannot be derived by the network." in child.text


def test_bold_paragraph_annex(sections: dict[str, Section]) -> None:
    assert sections["B"].title == "Annex B (normative): Bold annex title"
    assert sections["B"].text == "Bold annex text."


def test_change_history_annex_is_dropped(sections: dict[str, Section]) -> None:
    assert "C" not in sections
    assert "C.1" not in sections
    assert all("change history" not in s.text for s in sections.values())


def test_unnumbered_heading_keeps_body_in_current_section(sections: dict[str, Section]) -> None:
    text = sections["4.1.1"].text
    assert "This body stays in 4.1.1." in text
    assert "Unnumbered heading" not in text


def test_heading_only_section_is_kept_with_empty_text(sections: dict[str, Section]) -> None:
    assert sections["4"].text == ""


def test_body_is_cleaned(sections: dict[str, Section]) -> None:
    text = sections["4.1.1"].text
    assert "The UE's registration uses an underlined word and KAUSF." in text
    assert "| REGISTRATION | UE to network |" in text
    for leftover in ("+---", "+===", "![", "{.underline}", "\\", "| | |"):
        assert leftover not in text


def test_duplicate_numbers_keep_longest_text() -> None:
    md = "# 1 Scope\n\nshort\n\n# 1 Scope\n\na much longer body text\n"
    parsed = parse_markdown(md, INFO)
    assert [(s.section, s.text) for s in parsed] == [("1", "a much longer body text")]


def test_setext_headings_are_parsed() -> None:
    md = "1 Scope\n=======\n\nScope text.\n\n1.1 General\n-----------\n\nGeneral text.\n"
    parsed = parse_markdown(md, INFO)
    assert [(s.section, s.parent, s.text) for s in parsed] == [
        ("1", None, "Scope text."),
        ("1.1", "1", "General text."),
    ]


def test_clean_text_removes_borders_images_and_squeezes_cells() -> None:
    raw = (
        "+------+-------+\n"
        "| a      | b     |\n"
        "+======+=======+\n"
        "| c    | d +---+---+\n"
        "|      |       |\n"
        "+------+-------+\n"
        "\n\n\n"
        '![](media/image1.emf){width="6in"}\n'
        "Figure 1 \\[3\\]\n"
    )
    assert clean_text(raw) == "| a | b |\n| c | d\n\nFigure 1 [3]"


def test_clean_text_drops_simple_table_rules() -> None:
    raw = "  ------   ------\n  AMF      Access\n  ------   ------\n---\nkept - text"
    assert "---" not in clean_text(raw)
    assert "AMF Access" in clean_text(raw)
    assert clean_text(raw).endswith("kept - text")


def test_clean_text_strips_spans_attributes_and_hard_breaks() -> None:
    raw = "[x]{.underline} y[]{#_Toc1 .anchor} K~AUSF~ 1^st^\\\nnext"
    assert clean_text(raw) == "x y KAUSF 1st\nnext"


def test_clean_text_keeps_exponents() -> None:
    raw = "PER 10^-6^ and 10^-4^; 2^24^ values; bits 2^1^ 2^0^"
    assert clean_text(raw) == "PER 10^-6 and 10^-4; 2^24 values; bits 2^1 2^0"
