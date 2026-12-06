"""T14 judges: driver resume, record contract, isolation and the comparison report.

No judge framework (ragas) and no network: a fake `Judge`, fake clocks and fake responses.
"""

import ast
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from evaluation.judges import base
from evaluation.judges import env as env_module
from evaluation.judges.base import (
    JudgeRecord,
    JudgeScore,
    QuotaExhausted,
    is_daily_limit,
    judged,
    load_records,
    load_scores,
    scores_path,
)
from evaluation.judges.env import judge_env
from evaluation.judges.ragas_judge import to_ragas_row
from evaluation.judges.run import parse_args, run_judge
from evaluation.records import AnswerRecord, ContextPassage
from spec_rag.schemas import REFUSAL

JUDGES_DIR = Path(base.__file__).parent


def answer(config: str, item_id: str, kind: str = "simple", refused: bool = False) -> AnswerRecord:
    return AnswerRecord(
        config=config,
        id=item_id,
        type=kind,
        specs=["24.501"],
        question=f"question {item_id}?",
        reference_answer=REFUSAL if kind == "ooc" else f"reference {item_id}",
        gold_sections=[] if kind == "ooc" else ["24.501:A"],
        answer=REFUSAL if refused else f"answer {item_id} [TS 24.501 §A].",
        refused=refused,
        citations=[],
        invalid_citations=[],
        route=None,
        sub_queries=[],
        contexts=[
            ContextPassage(label="[TS 24.501 §A]", section_id="24.501:A", text="[TS 24.501 §A] A"),
            ContextPassage(label="[TS 24.501 §B]", section_id="24.501:B", text="[TS 24.501 §B] B"),
        ],
    )


def write_answers(
    answers_dir: Path, config: str, ids: Sequence[str] = ("S-1", "S-2", "S-3")
) -> None:
    answers_dir.mkdir(parents=True, exist_ok=True)
    rows = [answer(config, i) for i in ids] + [answer(config, "O-1", "ooc", refused=True)]
    text = "".join(r.model_dump_json() + "\n" for r in rows)
    (answers_dir / f"{config}.jsonl").write_text(text, encoding="utf-8")


class FakeJudge:
    """Scores 0.5 per item; raises QuotaExhausted once it has scored `quota` items."""

    name = "fake"
    info = {"framework": "fake 1.0", "model": "m", "llm_client": "none"}

    def __init__(self, quota: int | None = None) -> None:
        self.scored: list[str] = []
        self.quota = quota

    def score(self, records: Sequence[JudgeRecord]) -> list[JudgeScore]:
        out = []
        for r in records:
            if self.quota is not None and len(self.scored) >= self.quota:
                raise QuotaExhausted("Limit 200000, Used 199990: tokens per day (TPD)")
            self.scored.append(r.id)
            out.append(JudgeScore(id=r.id, metrics={"m": 0.5}, calls=3, seconds=1.0))
        return out


def run(judge: FakeJudge, tmp: Path, **kwargs: object) -> list[JudgeScore]:
    return run_judge(
        judge, "full", answers_dir=tmp / "answers", scores_dir=tmp / "scores", **kwargs
    )


# --- records contract ---------------------------------------------------------------------


def test_every_answer_record_parses_as_a_judge_record(tmp_path: Path) -> None:
    write_answers(tmp_path, "full")
    records = load_records(tmp_path / "full.jsonl")
    assert [r.id for r in records] == ["S-1", "S-2", "S-3", "O-1"]
    assert records[0].contexts[1].label == "[TS 24.501 §B]"
    assert [r.id for r in judged(records)] == ["S-1", "S-2", "S-3"]  # out-of-corpus left out


def test_framework_mappings_use_the_record_fields() -> None:
    record = JudgeRecord.model_validate_json(answer("full", "S-1").model_dump_json())
    assert to_ragas_row(record) == {
        "user_input": "question S-1?",
        "response": "answer S-1 [TS 24.501 §A].",
        "retrieved_contexts": ["[TS 24.501 §A] A", "[TS 24.501 §B] B"],
        "reference": "reference S-1",
    }


@pytest.mark.parametrize("module", ["base", "env", "run", "ragas_judge"])
def test_judge_modules_never_import_the_pipeline_or_spec_rag(module: str) -> None:
    tree = ast.parse((JUDGES_DIR / f"{module}.py").read_text(encoding="utf-8"))
    imported = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    for name in imported:
        assert not name.startswith("spec_rag")
        assert not name.startswith("evaluation.") or name.startswith("evaluation.judges")


# --- driver -------------------------------------------------------------------------------


def test_run_scores_in_corpus_items_and_rerun_makes_no_call(tmp_path: Path) -> None:
    write_answers(tmp_path / "answers", "full")
    first = run(FakeJudge(), tmp_path)
    assert [s.id for s in first] == ["S-1", "S-2", "S-3"]
    again = FakeJudge()
    assert run(again, tmp_path) == first
    assert again.scored == []


def test_quota_stop_keeps_scored_items_and_resume_finishes(tmp_path: Path) -> None:
    write_answers(tmp_path / "answers", "full")
    with pytest.raises(QuotaExhausted):
        run(FakeJudge(quota=2), tmp_path)
    stored = load_scores(scores_path("fake", "full", tmp_path / "scores"))
    assert sorted(stored) == ["S-1", "S-2"]  # nothing filled in for S-3
    resumed = FakeJudge()
    assert [s.id for s in run(resumed, tmp_path)] == ["S-1", "S-2", "S-3"]
    assert resumed.scored == ["S-3"]


def test_force_rescores_and_batches_are_written(tmp_path: Path) -> None:
    write_answers(tmp_path / "answers", "full")
    run(FakeJudge(), tmp_path)
    judge = FakeJudge()
    run(judge, tmp_path, force=True, batch_size=2)
    assert judge.scored == ["S-1", "S-2", "S-3"]
    lines = scores_path("fake", "full", tmp_path / "scores").read_text().splitlines()
    assert len(lines) == 3


def test_scores_for_the_wrong_items_are_rejected(tmp_path: Path) -> None:
    write_answers(tmp_path / "answers", "full")

    class Wrong(FakeJudge):
        def score(self, records: Sequence[JudgeRecord]) -> list[JudgeScore]:
            return [JudgeScore(id="X", metrics={})]

    with pytest.raises(ValueError):
        run(Wrong(), tmp_path)
    assert not scores_path("fake", "full", tmp_path / "scores").exists()


def test_parse_args_orders_configs_and_rejects_unknown() -> None:
    assert parse_args("d", ["--only", "cap1,full"]).configs == ["full", "cap1"]
    assert parse_args("d", ["--config", "full"]).configs == ["full"]
    assert parse_args("d", [], default=["full"]).configs == ["full"]
    assert parse_args("d", []).configs[:4] == ["full", "no_hybrid", "no_rerank", "no_routing"]
    with pytest.raises(SystemExit):
        parse_args("d", ["--only", "nope"])


def test_parse_args_selects_the_judge() -> None:
    assert parse_args("d", []).judge == "gemini-3.1-flash-lite"
    assert parse_args("d", ["--judge", "groq"]).judge == "groq"
    assert parse_args("d", ["--judge", "gemini-3-flash"]).judge == "gemini-3-flash"
    with pytest.raises(SystemExit):
        parse_args("d", ["--judge", "other"])


def test_judge_presets_read_their_own_keys(monkeypatch) -> None:
    monkeypatch.setattr(env_module, "load_dotenv", lambda path: None)
    monkeypatch.setenv("JUDGE_API_KEY", "groq-key")
    monkeypatch.setenv("LLM_API_KEY", "gemini-key")
    gemini, groq = judge_env("gemini-3.1-flash-lite"), judge_env("groq")
    flash = judge_env("gemini-3-flash")
    assert (flash.model, flash.reasoning_effort, flash.api_key) == (
        "gemini-3-flash-preview",
        "low",
        "gemini-key",
    )
    generator = judge_env("gemini-3.5-flash-lite")  # self-evaluation, allowed by the user
    assert (generator.model, generator.reasoning_effort) == ("gemini-3.5-flash-lite", None)
    with pytest.raises(SystemExit):
        judge_env("gemini-9-unknown")
    assert (gemini.api_key, gemini.model, gemini.reasoning_effort) == (
        "gemini-key",
        "gemini-3.1-flash-lite",
        None,
    )
    assert (groq.api_key, groq.reasoning_effort) == ("groq-key", "low")
    assert "key" not in repr(gemini)
    monkeypatch.setenv("LLM_API_KEY", "")
    with pytest.raises(SystemExit):
        judge_env("gemini-3.1-flash-lite")


def test_daily_limit_detection() -> None:
    assert is_daily_limit(RuntimeError("Rate limit reached ... tokens per day (TPD): Limit 200000"))
    assert is_daily_limit(RuntimeError("requests per day (RPD)"))
    gemini_daily = "Quota exceeded for metric ... GenerateRequestsPerDayPerProjectPerModel-FreeTier"
    assert is_daily_limit(RuntimeError(gemini_daily))
    assert not is_daily_limit(RuntimeError("tokens per minute (TPM): Limit 8000"))
    assert not is_daily_limit(RuntimeError("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"))
    per_minute_body = (
        '{"error": {"code": 429, "message": "Quota exceeded... see per day limits", "details": '
        '[{"violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]}]}}'
    )
    assert not is_daily_limit(RuntimeError(per_minute_body))  # judged by the quota ids only
    daily_body = '"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]'
    assert is_daily_limit(RuntimeError(daily_body))


def test_a_daily_429_trips_the_ragas_limiter_but_a_per_minute_one_does_not() -> None:
    import asyncio

    from evaluation.judges.ragas_judge import RagasJudge

    def respond(body: str) -> httpx.Response:
        request = httpx.Request("POST", "https://judge.test/v1/chat/completions")
        return httpx.Response(429, request=request, text=body)

    judge = SimpleNamespace(limiter=base.RequestLimiter())
    minute = '"violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]'
    asyncio.run(RagasJudge._after_response(judge, respond(minute)))  # type: ignore[arg-type]
    assert not judge.limiter.exhausted
    day = "limit: 20, model: gemini-3-flash, description: Generate content requests per day"
    asyncio.run(RagasJudge._after_response(judge, respond(day)))  # type: ignore[arg-type]
    assert judge.limiter.exhausted


def test_ragas_token_count_survives_an_all_cached_item() -> None:
    from evaluation.judges.ragas_judge import _tokens

    class Empty:
        def total_tokens(self) -> object:
            raise IndexError("list index out of range")  # ragas with no usage recorded

    class Used:
        def total_tokens(self) -> object:
            return SimpleNamespace(input_tokens=90, output_tokens=10)

    assert _tokens(Empty()) is None
    assert _tokens(Used()) == 100


def test_request_limiter_paces_and_stops_at_the_budget(monkeypatch) -> None:
    now = [100.0]
    slept: list[float] = []
    monkeypatch.setattr(
        base.time, "sleep", lambda s: (slept.append(s), now.__setitem__(0, now[0] + s))
    )
    limiter = base.RequestLimiter(budget=3, min_interval=4.0, clock=lambda: now[0])
    limiter.acquire()
    now[0] += 1.0  # the caller spent 1 s before the next request
    limiter.acquire()
    limiter.acquire()
    assert slept == [0.0, 3.0, 4.0] and limiter.used == 3 and limiter.exhausted
    with pytest.raises(QuotaExhausted):
        limiter.acquire()
    assert limiter.used == 3  # a refused request is not counted


def test_request_limiter_async_counts_every_request() -> None:
    import asyncio

    limiter = base.RequestLimiter(budget=2)

    async def send_three() -> None:
        await limiter.aacquire()
        await limiter.aacquire()
        await limiter.aacquire()

    with pytest.raises(QuotaExhausted):
        asyncio.run(send_three())
    assert limiter.used == 2


def test_request_limiter_trip_refuses_every_further_request() -> None:
    limiter = base.RequestLimiter(budget=None)
    limiter.acquire()
    limiter.trip()  # e.g. a per-day 429
    assert limiter.exhausted
    with pytest.raises(QuotaExhausted):
        limiter.acquire()


def test_fill_missing_skips_items_another_judge_scored(tmp_path: Path) -> None:
    write_answers(tmp_path / "answers", "full")
    other = scores_path("ragas_other", "full", tmp_path / "scores")
    base.append_scores(other, [JudgeScore(id="S-2", metrics={"m": 1.0})])
    judge = FakeJudge()
    judge.name = "ragas_fake"
    scores = run(judge, tmp_path, fill_missing=True)
    assert judge.scored == ["S-1", "S-3"]  # S-2 is not re-scored
    assert [s.id for s in scores] == ["S-1", "S-3"]


def test_keep_going_skips_unscorable_items_and_scores_the_rest(tmp_path: Path) -> None:
    write_answers(tmp_path / "answers", "full")

    class CachedOnly(FakeJudge):
        """S-2 would need a judge call (refused); S-1 and S-3 are 'cached'."""

        def score(self, records: Sequence[JudgeRecord]) -> list[JudgeScore]:
            if records[0].id == "S-2":
                raise QuotaExhausted("request budget of 0 reached")
            return super().score(records)

    judge = CachedOnly()
    assert [s.id for s in run(judge, tmp_path, keep_going=True)] == ["S-1", "S-3"]
    with pytest.raises(QuotaExhausted):
        run(CachedOnly(), tmp_path, force=True)  # without keep_going the run stops
