"""RAGAS judge: Faithfulness, FactualCorrectness (F1) and LLMContextRecall on the answer records.

Pinned/tested with ragas 0.4.4 + langchain-openai 1.8.7 (uv group `eval`). It uses ragas' legacy
evaluation API (`aevaluate`, `ragas.metrics` classes, `LangchainLLMWrapper`), which 0.4 still ships
with deprecation warnings; none of the three metrics needs embeddings. All items run on one event
loop: `evaluate()` opens a new loop per call and the pooled HTTP connections of the first one then
fail with "Event loop is closed".

Judge LLM: `ChatOpenAI` on the OpenAI-compatible endpoint of the `--judge` preset
(`judges/env.py`: gemini-3.1-flash-lite by default, other Gemini Flash models, or groq). Every HTTP
request, retries included, goes through a `RequestLimiter` (an httpx event hook): paced to the
provider's per-minute limit, stopped at `--max-requests`, and tripped by a per-day 429 so no retry
is spent on a quota that is gone. Ragas' own JSON-fix retry handles malformed outputs. Every LLM
call is cached on disk per judge (`data/cache/judges/ragas_<judge>`), and `run_judge` skips scored
items; scores go to `results/judges/ragas_<judge>_<config>.jsonl`.

Run (from backend/):
    uv run --group eval python -m evaluation.judges.ragas_judge [--judge gemini-3.1-flash-lite]
        [--only full,no_rerank] [--max-requests 480] [--force]
"""

import asyncio
import logging
import math
import os
import time
from collections.abc import Sequence
from typing import Any

from evaluation.judges.base import (
    CACHE_DIR,
    JudgeRecord,
    JudgeScore,
    QuotaExhausted,
    RequestLimiter,
    is_daily_limit,
)
from evaluation.judges.env import JudgeEnv, judge_env
from evaluation.judges.run import parse_args, run_configs

log = logging.getLogger(__name__)

# ragas column name -> our metric name (stable across ragas versions in the stored scores)
METRICS = {
    "faithfulness": "faithfulness",
    "factual_correctness(mode=f1)": "factual_correctness_f1",
    "context_recall": "context_recall",
}


def to_ragas_row(record: JudgeRecord) -> dict[str, Any]:
    """One `AnswerRecord` as a ragas single-turn sample."""
    return {
        "user_input": record.question,
        "response": record.answer,
        "retrieved_contexts": [c.text for c in record.contexts],
        "reference": record.reference_answer,
    }


def _value(raw: Any) -> float | None:
    """A ragas score as a float; NaN (metric undefined for this sample) becomes None."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    return float(raw)


def _version(package: str) -> str:
    from importlib.metadata import version

    return version(package)


class _CallCounter:
    """LangChain callback counting the chat-model calls ragas makes (cache hits excluded)."""

    def __init__(self) -> None:
        from langchain_core.callbacks import BaseCallbackHandler

        counter = self

        class Handler(BaseCallbackHandler):
            def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
                counter.calls += 1

        self.calls = 0
        self.handler = Handler()


class RagasJudge:
    """`Judge` adapter for RAGAS (one `evaluate` per item, so resume is per item)."""

    def __init__(
        self,
        env: JudgeEnv,
        max_workers: int = 2,
        limiter: RequestLimiter | None = None,
        max_retries: int = 6,
    ) -> None:
        self.name = f"ragas_{env.name}"
        self.limiter = limiter or RequestLimiter(min_interval=env.min_interval)
        os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage telemetry
        import httpx
        from langchain_openai import ChatOpenAI
        from ragas import RunConfig
        from ragas.cache import DiskCacheBackend
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import FactualCorrectness, Faithfulness, LLMContextRecall

        self.info = {
            "framework": f"ragas {_version('ragas')}, "
            f"langchain-openai {_version('langchain-openai')}",
            "model": env.model,
            "llm_client": f"ChatOpenAI, temperature=0, reasoning_effort={env.reasoning_effort}",
        }

        chat = ChatOpenAI(
            model=env.model,
            base_url=env.base_url,
            api_key=env.api_key,
            temperature=0,
            reasoning_effort=env.reasoning_effort,
            max_retries=max_retries,  # the openai client honours retry-after on 429s
            # every HTTP request (retries included) waits for the limiter: pacing + budget
            http_async_client=httpx.AsyncClient(
                event_hooks={"request": [self._before_request], "response": [self._after_response]},
                timeout=180,
            ),
        )
        # Per-minute 429s that outlive the client's retries are retried here (up to 60 s apart);
        # the timeout bounds one metric of one item, backoff included (180 s ran out on Gemini).
        self.run_config = RunConfig(max_workers=max_workers, max_retries=10, timeout=600)
        cache = DiskCacheBackend(cache_dir=str(CACHE_DIR / self.name))
        self.llm = LangchainLLMWrapper(chat, run_config=self.run_config, cache=cache, bypass_n=True)
        self.metrics = [Faithfulness(), FactualCorrectness(mode="f1"), LLMContextRecall()]
        # One loop for every item: the HTTP clients' pooled connections are bound to it, so
        # `evaluate()` (a fresh loop per call) fails with "Event loop is closed" on the 2nd item.
        self.loop = asyncio.new_event_loop()

    async def _before_request(self, request: Any) -> None:
        await self.limiter.aacquire()

    async def _after_response(self, response: Any) -> None:
        """A per-day 429 trips the limiter, so no retry is sent for a quota that is gone."""
        if response.status_code == 429:
            await response.aread()
            daily = is_daily_limit(RuntimeError(response.text))
            log.warning("429 (%s): %s", "daily" if daily else "retry", response.text[:600])
            if daily:
                self.limiter.trip()

    def score(self, records: Sequence[JudgeRecord]) -> list[JudgeScore]:
        return [self._score_one(record) for record in records]

    def _score_one(self, record: JudgeRecord) -> JudgeScore:
        from ragas import EvaluationDataset, aevaluate
        from ragas.cost import get_token_usage_for_openai

        counter = _CallCounter()
        start = time.perf_counter()
        try:
            result = self.loop.run_until_complete(
                aevaluate(
                    EvaluationDataset.from_list([to_ragas_row(record)]),
                    metrics=self.metrics,
                    llm=self.llm,
                    run_config=self.run_config,
                    callbacks=[counter.handler],
                    token_usage_parser=get_token_usage_for_openai,
                    raise_exceptions=True,  # an error must stop the item, never become a score
                    show_progress=False,
                )
            )
        except Exception as error:
            if is_daily_limit(error) or self.limiter.exhausted:
                raise QuotaExhausted(str(error)) from error
            raise
        row = result.to_pandas().iloc[0]
        return JudgeScore(
            id=record.id,
            metrics={ours: _value(row.get(theirs)) for theirs, ours in METRICS.items()},
            calls=counter.calls,
            tokens=_tokens(result) if counter.calls else 0,  # all cached: no usage recorded
            seconds=round(time.perf_counter() - start, 1),
        )


def _tokens(result: Any) -> int | None:
    """Prompt + completion tokens of an evaluation (None when ragas recorded no usage)."""
    try:
        usage = result.total_tokens()
    except IndexError:  # ragas raises on an empty usage list
        return None
    return usage.input_tokens + usage.output_tokens


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args("Score the answer records with RAGAS (T14).", argv)
    env = judge_env(args.judge)
    budget = 0 if args.cache_only else args.max_requests
    limiter = RequestLimiter(budget, env.min_interval)
    judge = RagasJudge(env, limiter=limiter, max_retries=0 if args.cache_only else 6)
    done = run_configs(
        judge,
        args.configs,
        force=args.force,
        fill_missing=args.fill_missing,
        keep_going=args.cache_only,
    )
    log.info("judge HTTP requests sent in this run: %d", limiter.used)
    if not done:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
