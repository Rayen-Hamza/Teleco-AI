import json
from pathlib import Path

import pytest

from evaluation.testset import (
    DEFAULT_PATH,
    TestItem,
    TestsetError,
    load_testset,
    validate_testset,
)
from spec_rag.ingestion.repository import SECTIONS_FILE, CorpusRepository
from spec_rag.schemas import REFUSAL
from spec_rag.settings import get_settings

SECTION_IDS = {"23.501:5.7", "23.501:6.2.1", "24.501:A.1", "24.501:5.5.1"}


def simple(item_id: str, spec: str, gold: str) -> TestItem:
    return TestItem(
        id=item_id,
        type="simple",
        specs=[spec],
        question="q?",
        gold_sections=[gold],
        reference_answer="answer",
    )


def cross(item_id: str) -> TestItem:
    return TestItem(
        id=item_id,
        type="cross",
        specs=["23.501", "24.501"],
        question="q?",
        gold_sections=["23.501:6.2.1", "24.501:5.5.1"],
        reference_answer="answer",
    )


def ooc(item_id: str) -> TestItem:
    return TestItem(
        id=item_id,
        type="ooc",
        specs=[],
        question="q?",
        gold_sections=[],
        reference_answer=REFUSAL,
    )


def valid_set() -> list[TestItem]:
    return (
        [simple(f"S23-{i:02d}", "23.501", "23.501:6.2.1") for i in range(1, 11)]
        + [simple(f"S24-{i:02d}", "24.501", "24.501:A.1") for i in range(1, 11)]
        + [cross(f"X-{i:02d}") for i in range(1, 8)]
        + [ooc(f"O-{i:02d}") for i in range(1, 4)]
    )


def violations(items: list[TestItem]) -> list[str]:
    with pytest.raises(TestsetError) as excinfo:
        validate_testset(items, SECTION_IDS)
    return excinfo.value.violations


def test_valid_toy_set_passes():
    validate_testset(valid_set(), SECTION_IDS)


def test_counts_rule():
    items = valid_set()
    del items[0]  # 9 simple items for 23.501
    del items[-1]  # 2 ooc items
    found = violations(items)
    assert any("simple items for 23.501, got 9" in v for v in found)
    assert any("ooc items, got 2" in v for v in found)


def test_cross_count_outside_range():
    items = [item for item in valid_set() if item.type != "cross"] + [cross("X-01")]
    assert any("cross items, got 1" in v for v in violations(items))


def test_unique_ids_rule():
    items = valid_set()
    items[1] = items[1].model_copy(update={"id": "S23-01"})
    assert any("duplicate id S23-01" in v for v in violations(items))


def test_gold_exists_rule():
    items = valid_set()
    items[0] = items[0].model_copy(update={"gold_sections": ["23.501:99.9"]})
    assert violations(items) == ["S23-01: gold section 23.501:99.9 not in the corpus"]


def test_cross_needs_both_specs_and_gold_in_each():
    items = valid_set()
    index = next(i for i, item in enumerate(items) if item.type == "cross")
    items[index] = items[index].model_copy(
        update={"specs": ["24.501"], "gold_sections": ["24.501:5.5.1"]}
    )
    found = violations(items)
    assert any("must list both specs" in v for v in found)
    assert any("no gold section in 23.501" in v for v in found)


def test_ooc_rule():
    items = valid_set()
    items[-1] = items[-1].model_copy(
        update={"gold_sections": ["24.501:A.1"], "reference_answer": "something"}
    )
    items[0] = items[0].model_copy(update={"reference_answer": REFUSAL})
    found = violations(items)
    assert any("O-03: ooc item must have no specs and no gold" in v for v in found)
    assert any("O-03: ooc reference answer must be the refusal" in v for v in found)
    assert any("S23-01: in-corpus item has the refusal" in v for v in found)


def test_simple_spec_consistency_rule():
    items = valid_set()
    items[0] = items[0].model_copy(update={"gold_sections": ["24.501:A.1"]})
    items[1] = items[1].model_copy(update={"gold_sections": []})
    found = violations(items)
    assert any("S23-01: gold sections ['24.501:A.1'] are not in 23.501" in v for v in found)
    assert any("S23-02: simple item has no gold section" in v for v in found)


def test_simple_with_two_specs():
    items = valid_set()
    items[0] = items[0].model_copy(update={"specs": ["23.501", "24.501"]})
    assert any("exactly one spec" in v for v in violations(items))


def test_all_violations_reported_together():
    items = valid_set()
    items[1] = items[1].model_copy(update={"id": "S23-01", "gold_sections": ["23.501:0"]})
    found = violations(items)
    assert len(found) == 2
    assert "Invalid test set" in str(TestsetError(found))


def test_load_testset_roundtrip(tmp_path: Path):
    path = tmp_path / "set.jsonl"
    items = valid_set()
    path.write_text("".join(json.dumps(item.model_dump()) + "\n" for item in items), "utf-8")
    assert load_testset(path) == items


def test_real_testset_is_valid():
    processed = get_settings().processed_dir
    if not (processed / SECTIONS_FILE).exists():
        pytest.skip("processed corpus not built")
    section_ids = {s.section_id for s in CorpusRepository(processed).load_sections()}
    items = load_testset(DEFAULT_PATH)
    validate_testset(items, section_ids)
    questions = {item.question for item in items}
    assert "What does cause #9 mean in 5GMM?" in questions
    assert (
        "Describe the registration procedure and the NAS messages exchanged between the UE "
        "and the AMF." in questions
    )
