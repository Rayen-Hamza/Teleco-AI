"""The judge contract: `JudgeRecord` in, `JudgeScore` out, behind the `Judge` protocol.

`JudgeRecord` is the judges' read-only view of `evaluation.records.AnswerRecord` (the T13 jsonl
contract): the same field names, only the ones a judge needs. It is declared here rather than
imported so the judges stay independent of `spec_rag` (`evaluation.records` imports it);
`tests/test_judges.py` checks that every `AnswerRecord` parses as a `JudgeRecord`.
"""

import asyncio
import re
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "results"
ANSWERS_DIR = RESULTS_DIR / "answers"  # T13's AnswerRecord files, <config>.jsonl
SCORES_DIR = RESULTS_DIR / "judges"  # per-item judge scores, <judge>_<config>.jsonl
CACHE_DIR = REPO_ROOT / "data" / "cache" / "judges"  # LLM-call caches (gitignored)

OUT_OF_CORPUS = "ooc"  # TestItem.type of the questions that expect the refusal

# Generation configs, required ones first (the order the judges run and the reports list them).
REQUIRED_CONFIGS = ("full", "no_hybrid", "no_rerank", "no_routing")
EXTRA_CONFIGS = ("cap1", "paper_prompt", "decompose")
CONFIGS = REQUIRED_CONFIGS + EXTRA_CONFIGS


class JudgeContext(BaseModel):
    """One passage the generator read (`evaluation.records.ContextPassage`)."""

    label: str  # "[TS 24.501 §5.5.1.2.4]"
    text: str  # the exact block the generator read


class JudgeRecord(BaseModel):
    """The fields of an `AnswerRecord` the judges use (extra fields are ignored)."""

    config: str
    id: str
    type: str
    question: str
    reference_answer: str
    answer: str
    refused: bool
    contexts: list[JudgeContext]


class JudgeScore(BaseModel):
    """One item's scores from one judge. A metric is None when the framework found it undefined
    (e.g. RAGAS faithfulness of an answer with no statements); errors never become scores."""

    id: str
    metrics: dict[str, float | None]
    calls: int | None = None  # HTTP requests to the judge LLM for this item (None: not measured)
    tokens: int | None = None  # prompt + completion tokens of those requests (None: not measured)
    seconds: float | None = None  # wall-clock time of this item


class Judge(Protocol):
    """An LLM-judge framework adapter."""

    name: str  # "<framework>_<judge>", e.g. "ragas_gemini-3.1-flash-lite"
    info: dict[str, str]  # framework version and judge model, written next to the scores

    def score(self, records: Sequence[JudgeRecord]) -> list[JudgeScore]:
        """Score each record (same order). Raises `QuotaExhausted` when the judge API is out."""
        ...


class QuotaExhausted(RuntimeError):
    """The judge API refuses further calls (daily limit); the run stops cleanly and can resume."""


class RequestLimiter:
    """Paces judge HTTP requests (at least `min_interval` s apart) and stops at a request budget.

    Every request is counted, retries included. `acquire` (sync) and `aacquire` (async) wait for
    the next slot, or raise `QuotaExhausted` once `budget` requests were sent in this run.
    """

    def __init__(
        self,
        budget: int | None = None,
        min_interval: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.budget = budget
        self.min_interval = min_interval
        self.clock = clock
        self.used = 0
        self._next = 0.0  # clock time of the next free slot
        self._lock: asyncio.Lock | None = None

    @property
    def exhausted(self) -> bool:
        return self.budget is not None and self.used >= self.budget

    def trip(self) -> None:
        """The provider refused for the day: refuse every further request of this run."""
        self.budget = self.used

    def _reserve(self) -> float:
        """Count one request; return how long to wait before sending it."""
        if self.exhausted:
            raise QuotaExhausted(f"request budget of {self.budget} reached (per day margin)")
        self.used += 1
        now = self.clock()
        wait = max(0.0, self._next - now)
        self._next = now + wait + self.min_interval
        return wait

    def acquire(self) -> None:
        time.sleep(self._reserve())

    async def aacquire(self) -> None:
        self._lock = self._lock or asyncio.Lock()
        async with self._lock:
            await asyncio.sleep(self._reserve())


def is_daily_limit(error: BaseException) -> bool:
    """True for per-day 429s: Groq's "tokens per day (TPD)" / "requests per day (RPD)", or a
    Gemini body whose violated `quotaId`s include a "...PerDay..." one. Per-minute limits are
    retried instead. A Gemini body is judged by its quota ids only: its free text can mention
    other quotas, which made a per-minute 429 look daily."""
    text = str(error)
    quota_ids = re.findall(r"quotaId\W+([\w-]+)", text)
    if quota_ids:
        return any("perday" in q.lower() for q in quota_ids)
    lowered = text.lower()
    return any(mark in lowered for mark in ("per day", "perday", "(tpd)", "(rpd)"))


def answers_path(config: str, answers_dir: Path = ANSWERS_DIR) -> Path:
    return answers_dir / f"{config}.jsonl"


def scores_path(judge: str, config: str, scores_dir: Path = SCORES_DIR) -> Path:
    return scores_dir / f"{judge}_{config}.jsonl"


def meta_path(judge: str, scores_dir: Path = SCORES_DIR) -> Path:
    return scores_dir / f"{judge}.meta.json"


def load_records(path: Path) -> list[JudgeRecord]:
    """Every record of one config's answer file, in file (test-set) order."""
    with path.open(encoding="utf-8") as f:
        return [JudgeRecord.model_validate_json(line) for line in f if line.strip()]


def judged(records: Iterable[JudgeRecord]) -> list[JudgeRecord]:
    """The records the judges score: in-corpus items only (out-of-corpus ones expect the refusal,
    so faithfulness and correctness are undefined there; T13's refusal accuracy covers them)."""
    return [r for r in records if r.type != OUT_OF_CORPUS]


def load_scores(path: Path) -> dict[str, JudgeScore]:
    """Scores already stored in `path`, by item id (empty if the file does not exist)."""
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        scores = [JudgeScore.model_validate_json(line) for line in f if line.strip()]
    return {s.id: s for s in scores}


def append_scores(path: Path, scores: Iterable[JudgeScore]) -> None:
    """Append scores (one json line each) and flush, so an interrupted run loses nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for score in scores:
            f.write(score.model_dump_json() + "\n")
        f.flush()
