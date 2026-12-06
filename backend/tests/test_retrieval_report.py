import pytest

pytest.importorskip("pandas")
pytest.importorskip("tabulate")

from evaluation.records import RetrievalRecord  # noqa: E402
from evaluation.run_retrieval import render_report, select_configs  # noqa: E402


def record(config: str, item_id: str, kind: str, r5: float, route: list[str] | None):
    specs = ["23.501", "24.501"] if kind == "cross" else ["24.501"]
    return RetrievalRecord(
        config=config,
        id=item_id,
        type=kind,
        specs=specs,
        gold_sections=["24.501:A"],
        ranked_sections=["24.501:B", "23.501:5"],
        route=route,
        sub_queries=["q?"],
        recall={1: r5, 3: r5, 5: r5, 10: r5},
        rr=r5,
        routing_correct=None if route is None else sorted(route) == specs,
    )


def records() -> list[RetrievalRecord]:
    both = ["23.501", "24.501"]
    rows = []
    for config, r5, route in [
        ("dense+rerank+route", 0.5, both),
        ("hybrid+route", 0.25, both),
        ("hybrid+rerank", 0.75, None),
        ("full", 1.0, both),
        ("full+llm_router", 1.0, ["24.501"]),
    ]:
        rows.append(record(config, "S24-03", "simple", r5, route))
        rows.append(record(config, "X-01", "cross", r5 / 2, route))
    return rows


def test_report_has_type_breakdown_deltas_routing_and_bold_best() -> None:
    report = render_report(records())
    assert "## Simple questions (n = 1)" in report
    assert "## Cross questions (n = 1)" in report
    assert "| **1.000** |" in report  # full's R@5 on the simple question is the best
    assert "+0.500" in report  # full vs dense+rerank+route, R@5 simple
    keyword, llm = [line for line in report.splitlines() if line.startswith(("| keyword", "| llm"))]
    assert "| 1/2 " in keyword and "S24-03" in keyword  # over-routed to both specs
    assert "| 1/2 " in llm and "X-01 (→ 24.501)" in llm  # dropped 23.501 for a cross item
    assert "`full`: items not fully found" in report


def test_select_configs_keeps_table_order_and_skips_extras() -> None:
    assert list(select_configs("full,bm25", skip_extra=False)) == ["bm25", "full"]
    assert "full+llm_router" not in select_configs(None, skip_extra=True)
    with pytest.raises(SystemExit):
        select_configs("nope", skip_extra=False)
