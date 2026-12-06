"""T15 consolidated report: rendering on toy result frames (no files, no network)."""

import pytest

pandas = pytest.importorskip("pandas")
pytest.importorskip("tabulate")

from evaluation.configs import GENERATION_CONFIGS, RETRIEVAL_CONFIGS, describe  # noqa: E402
from evaluation.report import (  # noqa: E402
    DEFAULT_RETRIEVAL,
    MAIN_JUDGE,
    MIXED_JUDGE_CONFIGS,
    ROUTERS,
    SINGLE_JUDGE_CONFIGS,
    ReportData,
    dropped_spec,
    misses,
    over_routed,
    refusal_table,
    render_report,
    retrieval_deltas,
    single_judge_table,
    value,
)

TYPES = {"simple": 20, "cross": 7}
ITEMS = [  # id, type, specs
    ("S23-06", "simple", {"23.501"}),
    ("S24-10", "simple", {"24.501"}),
    ("X-01", "cross", {"23.501", "24.501"}),
    ("O-01", "ooc", set()),
]


def retrieval_frame() -> pandas.DataFrame:
    rows = []
    for i, (config, cfg) in enumerate(RETRIEVAL_CONFIGS.items()):
        for kind, n in [("all", 27), *TYPES.items()]:
            metrics = {m: 0.5 + i / 100 for m in ("R@1", "R@3", "R@5", "R@10", "MRR")}
            routing = None if cfg.router == "none" else 0.4
            rows.append(
                {
                    "config": config,
                    **describe(cfg),
                    "type": kind,
                    "n": n,
                    **metrics,
                    "routing": routing,
                }
            )
    return pandas.DataFrame(rows)


def generation_frame() -> pandas.DataFrame:
    rows = []
    for config, cfg in GENERATION_CONFIGS.items():
        for kind in ("all", "simple", "cross", "ooc"):
            metrics = {
                "validity": 1.0,
                "any invalid": 0.0,
                "accuracy": 0.8,
                "coverage": 0.5,
                "refusal acc": 0.0 if config == "paper_prompt" else 1.0,
                "false refusal": 0.1,
                "words": 100.0,
            }
            rows.append({"config": config, **describe(cfg), "type": kind, "n": 30, **metrics})
    return pandas.DataFrame(rows)


def answers_frame() -> pandas.DataFrame:
    rows = []
    for config in GENERATION_CONFIGS:
        for item_id, kind, _ in ITEMS:
            refused = kind == "ooc" or (item_id == "S23-06" and config != "no_rerank")
            if config == "paper_prompt":
                refused = False
            rows.append(
                {
                    "config": config,
                    "id": item_id,
                    "type": kind,
                    "refused": refused,
                    "citations": 0 if refused else 2,
                    "invalid": 0,
                }
            )
    return pandas.DataFrame(rows)


def routes_frame() -> pandas.DataFrame:
    rows = []
    for config in ROUTERS.values():
        for item_id, kind, specs in ITEMS[:3]:
            route = None if config == "hybrid+rerank" else {"23.501", "24.501"}
            if config == "full" and item_id == "X-01":
                route = {"24.501"}
            rows.append(
                {
                    "config": config,
                    "id": item_id,
                    "type": kind,
                    "specs": specs,
                    "route": route,
                    "R@5": 0.0 if item_id == "X-01" else 1.0,
                    "gold": "g",
                    "top 5 sections": "t",
                }
            )
    return pandas.DataFrame(rows)


def judge_rows(config: str, ids: list[tuple[str, str]], score: float) -> list[dict]:
    return [
        {
            "config": config,
            "id": item_id,
            "calls": 6,
            "tokens": 100,
            "seconds": 1.0,
            "faithfulness": score,
            "factual_correctness_f1": 0.0 if item_id == "S23-06" else score / 2,
            "context_recall": score,
            "type": kind,
            "refused": item_id == "S23-06",
        }
        for item_id, kind in ids
    ]


def ragas_frame(main_judge_everywhere: bool = True) -> pandas.DataFrame:
    rows = []
    for config in (*SINGLE_JUDGE_CONFIGS, *MIXED_JUDGE_CONFIGS):
        single = config in SINGLE_JUDGE_CONFIGS and main_judge_everywhere
        judges = f"{MAIN_JUDGE} 27" if single else f"{MAIN_JUDGE} 12, other (self-eval) 15"
        rows.append(
            {
                "config": config,
                "n": "27/27",
                "faithfulness": 0.9,
                "factual_correctness_f1": 0.5,
                "context_recall": 0.6,
                "refused": 2,
                "judges": judges,
            }
        )
    return pandas.DataFrame(rows)


def toy_data(**changes: object) -> ReportData:
    ids = [("S23-06", "simple"), ("S24-10", "simple"), ("X-01", "cross")]
    judge = pandas.DataFrame(
        [
            row
            for i, c in enumerate(SINGLE_JUDGE_CONFIGS)
            for row in judge_rows(c, ids, 0.9 - i / 10)
        ]
    )
    check = pandas.DataFrame(judge_rows("full", ids, 0.8)).drop(columns=["type", "refused"])
    check["faithfulness"] = [0.7, 0.8, 1.0]
    fields = {
        "retrieval": retrieval_frame(),
        "routes": routes_frame(),
        "generation": generation_frame(),
        "answers": answers_frame(),
        "judge": judge,
        "check": check,
        "ragas": ragas_frame(),
    }
    return ReportData(**(fields | changes))


def test_render_report_has_every_section():
    text = render_report(toy_data())
    for heading in [
        "# Results report",
        "## 1. Setup",
        "## 2. Retrieval (T12)",
        "### 2.3 Routing accuracy",
        "## 3. Generation: citations and refusals (T13)",
        "## 4. Answer quality: RAGAS",
        f"### 4.1 Main table: single judge (`{MAIN_JUDGE}`)",
        "## 5. Analysis",
        "## 6. Limitations",
        "## Appendix A. Mixed-judge RAGAS rows",
        "## Appendix B. Reproduce",
    ]:
        assert heading in text
    assert text.endswith("```\n")


def test_main_table_rejects_a_mixed_judge_config():
    with pytest.raises(ValueError, match="not single-judge"):
        single_judge_table(toy_data(ragas=ragas_frame(main_judge_everywhere=False)))


def test_main_table_holds_only_the_single_judge_configs():
    table = single_judge_table(toy_data())
    assert list(table["config"]) == list(SINGLE_JUDGE_CONFIGS)


def test_mixed_judge_rows_only_in_the_appendix():
    text = render_report(toy_data())
    main, appendix = text.split("## Appendix A.")
    assert "self-eval" not in main.split("### 4.1")[1].split("### 4.2")[0]
    assert all(f"| {config}" in appendix for config in MIXED_JUDGE_CONFIGS)


def test_refusal_table_lists_false_refusal_ids():
    table = refusal_table(toy_data()).set_index("config")
    assert table.loc["full", "ooc refused (exact sentence)"] == "1/1"
    assert table.loc["full", "false refusals (ids)"] == "S23-06"
    assert table.loc["no_rerank", "in-corpus refused"] == "0/3"
    assert table.loc["paper_prompt", "ooc refused (exact sentence)"] == "0/1"


def test_routing_errors_from_the_per_item_routes():
    data = toy_data()
    assert set(over_routed(data, DEFAULT_RETRIEVAL)["id"]) == {"S23-06", "S24-10"}
    assert set(dropped_spec(data, "full")["id"]) == {"X-01"}
    assert dropped_spec(data, DEFAULT_RETRIEVAL).empty
    assert list(misses(data)["id"]) == ["X-01"]


def test_retrieval_deltas_are_full_minus_other():
    table = retrieval_deltas(toy_data()).set_index("component")
    configs = list(RETRIEVAL_CONFIGS)
    expected = (configs.index("full") - configs.index("hybrid+route")) / 100
    assert table.loc["reranker", "ΔR@5 all"] == f"{expected:+.3f}"


def test_value_needs_exactly_one_row():
    with pytest.raises(KeyError):
        value(retrieval_frame(), "no-such-config", "R@5")
