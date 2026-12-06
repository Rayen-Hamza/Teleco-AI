from pathlib import Path

import pytest
from pydantic import BaseModel

from evaluation.records import RetrievalRecord
from evaluation.runner import load_records, record_path, run_experiment
from evaluation.testset import TestItem
from spec_rag.jsonl import read_jsonl
from spec_rag.schemas import PipelineConfig, RetrievalResult

CONFIGS = {"a": PipelineConfig(k=10), "b": PipelineConfig(k=10, rerank=False)}


class ToyRecord(BaseModel):
    config: str
    id: str
    k: int
    rerank: bool


class FakeTask:
    """Records every call; raises once it has made `fail_after` calls (simulated quota stop)."""

    def __init__(self, fail_after: int | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fail_after = fail_after

    def __call__(self, name: str, item: TestItem, cfg: PipelineConfig) -> ToyRecord:
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise RuntimeError("quota exhausted")
        self.calls.append((name, item.id))
        return ToyRecord(config=name, id=item.id, k=cfg.k, rerank=cfg.rerank)


def items(n: int) -> list[TestItem]:
    return [
        TestItem(
            id=f"S24-{i:02d}",
            type="simple",
            specs=["24.501"],
            question=f"q{i}?",
            gold_sections=["24.501:A"],
            reference_answer="a",
        )
        for i in range(1, n + 1)
    ]


def run(task: FakeTask, out: Path, n: int = 3, force: bool = False) -> dict[str, list[ToyRecord]]:
    return run_experiment(CONFIGS, items(n), task, out, record_type=ToyRecord, force=force)


def lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def test_writes_one_file_per_config_and_returns_records_in_item_order(tmp_path: Path) -> None:
    task = FakeTask()
    results = run(task, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.jsonl", "b.jsonl"]
    assert [r.id for r in results["a"]] == ["S24-01", "S24-02", "S24-03"]
    assert results["b"][0] == ToyRecord(config="b", id="S24-01", k=10, rerank=False)
    assert len(task.calls) == 6


def test_records_round_trip_through_the_files(tmp_path: Path) -> None:
    results = run(FakeTask(), tmp_path)
    for name in CONFIGS:
        assert read_jsonl(record_path(tmp_path, name), ToyRecord) == results[name]


def test_rerun_skips_every_done_pair(tmp_path: Path) -> None:
    first = run(FakeTask(), tmp_path)
    task = FakeTask()
    assert run(task, tmp_path) == first
    assert task.calls == []
    assert len(lines(tmp_path / "a.jsonl")) == 3


def test_interrupted_run_resumes_without_recomputing(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        run(FakeTask(fail_after=4), tmp_path)  # a: 3 done, b: 1 done, then the quota stops it
    assert len(lines(tmp_path / "a.jsonl")) == 3
    assert len(lines(tmp_path / "b.jsonl")) == 1
    task = FakeTask()
    results = run(task, tmp_path)
    assert task.calls == [("b", "S24-02"), ("b", "S24-03")]
    assert [r.id for r in results["b"]] == ["S24-01", "S24-02", "S24-03"]
    assert len(lines(tmp_path / "b.jsonl")) == 3


def test_new_items_are_appended(tmp_path: Path) -> None:
    run(FakeTask(), tmp_path, n=2)
    task = FakeTask()
    run(task, tmp_path, n=3)
    assert task.calls == [("a", "S24-03"), ("b", "S24-03")]


def test_returns_only_the_requested_items(tmp_path: Path) -> None:
    run(FakeTask(), tmp_path, n=3)
    results = run(FakeTask(), tmp_path, n=2)
    assert [r.id for r in results["a"]] == ["S24-01", "S24-02"]
    assert len(lines(tmp_path / "a.jsonl")) == 3  # stored records are kept


def test_force_recomputes_and_rewrites(tmp_path: Path) -> None:
    run(FakeTask(), tmp_path)
    task = FakeTask()
    run(task, tmp_path, force=True)
    assert len(task.calls) == 6
    assert len(lines(tmp_path / "a.jsonl")) == 3


def test_load_records_of_a_missing_file_is_empty(tmp_path: Path) -> None:
    assert load_records(tmp_path / "none.jsonl", ToyRecord) == {}


def test_retrieval_records_round_trip(tmp_path: Path) -> None:
    def task(name: str, item: TestItem, cfg: PipelineConfig) -> RetrievalRecord:
        result = RetrievalResult(hits=[], route=None, sub_queries=[item.question])
        return RetrievalRecord.from_result(name, item, result)

    results = run_experiment(CONFIGS, items(2), task, tmp_path, record_type=RetrievalRecord)
    loaded = load_records(record_path(tmp_path, "a"), RetrievalRecord)
    assert list(loaded.values()) == results["a"]
    assert loaded["S24-01"].recall == {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0}  # int keys survive json
