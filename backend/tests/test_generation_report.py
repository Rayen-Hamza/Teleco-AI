import pytest

pytest.importorskip("pandas")
pytest.importorskip("tabulate")

from evaluation.records import AnswerRecord  # noqa: E402
from evaluation.run_generation import (  # noqa: E402
    pick_examples,
    refusal_table,
    render_report,
    select_configs,
)
from spec_rag.schemas import REFUSAL  # noqa: E402


def record(config: str, item_id: str, kind: str, citations: list[str], refused: bool = False):
    gold = {"simple": ["24.501:A"], "cross": ["24.501:A", "23.501:5"], "ooc": []}[kind]
    return AnswerRecord(
        config=config,
        id=item_id,
        type=kind,
        specs=[],
        question=f"question {item_id}?",
        reference_answer="a",
        gold_sections=gold,
        answer=REFUSAL if refused else f"answer {item_id} [TS 24.501 §A].",
        refused=refused,
        citations=citations,
        invalid_citations=[],
        route=["24.501"],
        sub_queries=[],
        contexts=[],
    )


def records() -> list[AnswerRecord]:
    rows = []
    for config, refuses_simple in [
        ("full", False),
        ("no_hybrid", True),
        ("no_rerank", False),
        ("no_routing", False),
        ("cap1", True),
    ]:
        rows.append(
            record(
                config,
                "S24-01",
                "simple",
                [] if refuses_simple else ["24.501:A.1"],
                refused=refuses_simple,
            )
        )
        rows.append(record(config, "X-01", "cross", ["24.501:A", "23.501:5"]))
        rows.append(record(config, "O-01", "ooc", [], refused=config != "no_rerank"))
    return rows


def test_report_has_overall_refusals_deltas_types_and_examples() -> None:
    report = render_report(records())
    assert "## All test items" in report
    assert "## Type simple (n = 1)" in report and "## Type ooc (n = 1)" in report
    no_hybrid = next(line for line in report.splitlines() if line.startswith("| no_hybrid"))
    assert "| 0.500 " in no_hybrid and "**0.500**" not in no_hybrid  # not the best accuracy
    assert "+0.500" in report  # full vs no_hybrid accuracy
    assert "### S24-01 (simple)" in report and "### X-01 (cross)" in report


def test_refusal_table_counts_and_names_items() -> None:
    table = refusal_table(records()).set_index("config")
    assert table.loc["full", "ooc refused"] == "1/1"
    assert table.loc["no_rerank", "ooc answered (ids)"] == "O-01"
    assert table.loc["cap1", "in-corpus refused"] == "1/2"
    assert table.loc["cap1", "false refusals (ids)"] == "S24-01"


def test_examples_are_one_simple_and_one_cross_answer_of_full() -> None:
    examples = pick_examples(records())
    assert [(r.config, r.id) for r in examples] == [("full", "S24-01"), ("full", "X-01")]


def test_select_configs_keeps_table_order_and_skips_extras() -> None:
    assert list(select_configs("cap1,full", skip_extra=False)) == ["full", "cap1"]
    assert list(select_configs(None, skip_extra=True)) == [
        "full",
        "no_hybrid",
        "no_rerank",
        "no_routing",
    ]
    with pytest.raises(SystemExit):
        select_configs("nope", skip_extra=False)
