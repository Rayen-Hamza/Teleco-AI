"""T14 comparison report on fake `JudgeScore`s (no judge framework, no network)."""

import json
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("tabulate")

from evaluation.judges.base import (  # noqa: E402
    JudgeRecord,
    JudgeScore,
    append_scores,
    meta_path,
    scores_path,
)
from evaluation.judges.compare import (  # noqa: E402
    cost,
    coverage,
    disagreements,
    find_judges,
    judge_agreement,
    judge_mix,
    merged,
    paired,
    render_report,
    score_frame,
    summarise,
)

IDS = ["S-1", "S-2", "S-3", "S-4"]


def records(config: str, refused: tuple[str, ...] = ()) -> list[JudgeRecord]:
    return [
        JudgeRecord(
            config=config,
            id=i,
            type="simple",
            question=f"question {i}?",
            reference_answer="r",
            answer="a",
            refused=i in refused,
            contexts=[],
        )
        for i in IDS
    ]


def store(
    scores_dir: Path, judge: str, config: str, rows: dict[str, dict[str, float | None]]
) -> None:
    append_scores(
        scores_path(judge, config, scores_dir),
        [JudgeScore(id=i, metrics=m, calls=5, tokens=100, seconds=10.0) for i, m in rows.items()],
    )


def ragas(f: float, fc: float, cr: float = 1.0) -> dict[str, float | None]:
    return {"faithfulness": f, "factual_correctness_f1": fc, "context_recall": cr}


@pytest.fixture
def scores(tmp_path: Path) -> Path:
    store(tmp_path, "ragas_gemini-x", "full", {
        "S-1": ragas(1.0, 0.8), "S-2": ragas(0.5, 0.4), "S-3": ragas(0.0, 0.0),
        "S-4": ragas(None, 0.2),  # undefined faithfulness: left out of the mean
    })  # fmt: skip
    store(tmp_path, "ragas_gemini-x", "cap1", {"S-1": ragas(1.0, 0.9), "S-2": ragas(0.4, 0.4)})
    store(tmp_path, "ragas_groq", "full", {
        "S-1": ragas(1.0, 0.6), "S-2": ragas(0.5, 0.2), "S-3": ragas(0.7, 0.0),
    })  # fmt: skip
    store(tmp_path, "ragas_gemini-y", "no_routing", {"S-1": ragas(1.0, 0.5)})  # no full
    for run in ("ragas_gemini-x", "ragas_groq", "ragas_gemini-y"):
        info = {"framework": f"{run} 1.0", "model": "m", "llm_client": "c"}
        meta_path(run, tmp_path).write_text(json.dumps(info), encoding="utf-8")
    return tmp_path


def recs() -> dict[str, list[JudgeRecord]]:
    return {c: records(c) for c in ("full", "no_routing", "cap1")}


def test_judges_are_found_from_the_score_files(scores: Path) -> None:
    # known presets first (in PRESETS order), then unknown names alphabetically
    assert find_judges(scores) == ["groq", "gemini-x", "gemini-y"]


def test_summary_means_skip_undefined_and_report_coverage(scores: Path) -> None:
    frame = score_frame("ragas_gemini-x", ["full", "cap1"], scores)
    by_config = {"full": records("full", refused=("S-3",)), "cap1": records("cap1")}
    summary = summarise(frame, ["faithfulness", "factual_correctness_f1"], by_config)
    summary = summary.set_index("config")
    assert summary.loc["full", "n"] == "4/4" and summary.loc["cap1", "n"] == "2/4"
    assert summary.loc["full", "faithfulness"] == pytest.approx(0.5)  # (1 + .5 + 0) / 3
    assert summary.loc["full", "refused"] == 1 and summary.loc["cap1", "refused"] == 0


def test_paired_compares_only_common_items(scores: Path) -> None:
    frame = score_frame("ragas_gemini-x", ["full", "cap1"], scores)
    row = paired(frame, "cap1", "full", ["factual_correctness_f1"]).iloc[0]
    assert row["n"] == 2
    assert row["Δ"] == pytest.approx(0.05)  # (0.9 − 0.8 + 0.4 − 0.4) / 2
    assert (row["cap1 better"], row["full better"], row["tie"]) == (1, 0, 1)


def test_judge_agreement_pairs_every_judge_on_common_items(scores: Path) -> None:
    frames = {j: score_frame(f"ragas_{j}", ["full"], scores) for j in ("groq", "gemini-x")}
    table = judge_agreement(frames)
    row = table[table["metric"] == "factual corr. F1"].iloc[0]
    assert (row["judge A"], row["judge B"], row["n"]) == ("groq", "gemini-x", 3)
    assert row["mean Δ (B − A)"] == pytest.approx(0.4 / 3)  # (.2 + .2 + 0) / 3
    assert row["pearson"] == pytest.approx(1.0, abs=0.02)


def test_largest_judge_disagreements(scores: Path) -> None:
    a = score_frame("ragas_groq", ["full"], scores)
    b = score_frame("ragas_gemini-x", ["full"], scores)
    top = disagreements(a, b, "full", records("full"), ("groq", "gemini-x"), top=2)
    assert len(top) == 2 and top.iloc[0]["id"] == "S-3"  # faithfulness 0.7 vs 0.0
    assert (top.iloc[0]["metric"], top.iloc[0]["|Δ|"]) == ("faithfulness", pytest.approx(0.7))


def frames_of(scores: Path) -> dict:
    return {j: score_frame(f"ragas_{j}", list(recs()), scores) for j in find_judges(scores)}


def test_coverage_counts_items_per_config_and_judge(scores: Path) -> None:
    table = coverage(frames_of(scores), recs()).set_index("config")
    assert (table.loc["full", "groq"], table.loc["full", "gemini-x"]) == (3, 4)
    assert table.loc["full", "gemini-y"] == "–" and table.loc["full", "any judge"] == "4/4"
    assert table.loc["no_routing", "any judge"] == "1/4"


def test_merged_scores_each_item_once_with_the_first_judge(scores: Path) -> None:
    frame = merged(frames_of(scores))  # judge order: groq, gemini-x, gemini-y
    full = frame[frame["config"] == "full"].set_index("id")
    assert list(full["judge"]) == ["groq", "groq", "groq", "gemini-x"]  # S-4: only gemini-x
    mix = judge_mix(frame, recs()).set_index("config")
    assert mix.loc["full", "judges"] == "groq 3, gemini-x 1"
    assert mix.loc["no_routing", "judges"] == "gemini-y 1" and mix.loc["no_routing", "n"] == "1/4"


def test_cost_counts_calls_tokens_and_runtime(scores: Path) -> None:
    frame = score_frame("ragas_gemini-x", ["full", "cap1"], scores)
    table = cost({"ragas_gemini-x": frame}).iloc[0]
    assert table["items scored"] == 6 and table["total calls"] == 30
    assert table["calls / item"] == 5 and table["tokens / item"] == 100
    assert table["total tokens"] == 600 and table["total runtime (min)"] == pytest.approx(1.0)


def test_report_keeps_one_judge_per_comparison(scores: Path) -> None:
    report, summary = render_report(recs(), scores)
    for heading in (
        "## Coverage",
        "## 1. RAGAS",
        "### Judge `gemini-x`",
        "## 2. Judge agreement",
        "## 3. Cost",
    ):
        assert heading in report
    assert "RAGChecker is out of scope" in report and "RAGChecker per" not in report
    assert "**Judge bias.**" in report and "self-preference" in report
    assert "**Partial run.**" in report
    single_judge = report.split("## 1. RAGAS")[1].split("## 2.")[0]
    assert "`full` vs `cap1`" in single_judge  # gemini-x scored both
    assert "`full` vs `no_routing`" not in single_judge  # gemini-y has no full: no mixed pair
    assert "`full` vs `no_routing`" in report.split("## 1. RAGAS")[0]  # §0 mixes judges
    assert "Largest `groq` vs `gemini-x` disagreements" in report
    assert "`ragas_gemini-x`: ragas_gemini-x 1.0; judge `m`" in report
    assert "## 0. Final RAGAS table" in report and "accepted to" in report
    assert set(summary["config"]) == {"full", "no_routing", "cap1"}


def test_report_without_scores_says_so(tmp_path: Path) -> None:
    report, summary = render_report({"full": records("full")}, tmp_path)
    assert "No RAGAS score is stored." in report and "Not available" in report
    assert "**Partial run.**" in report and summary.empty


def test_generator_judge_items_are_flagged_as_self_evaluation(tmp_path: Path) -> None:
    store(tmp_path, "ragas_gemini-3.1-flash-lite", "cap1", {"S-1": ragas(1.0, 0.5)})
    store(tmp_path, "ragas_gemini-3.5-flash-lite", "cap1", {"S-2": ragas(1.0, 0.7)})
    frames = {j: score_frame(f"ragas_{j}", ["cap1"], tmp_path) for j in find_judges(tmp_path)}
    mix = judge_mix(merged(frames), {"cap1": records("cap1")}).set_index("config")
    assert mix.loc["cap1", "judges"] == (
        "gemini-3.1-flash-lite 1, gemini-3.5-flash-lite (self-eval) 1"
    )
