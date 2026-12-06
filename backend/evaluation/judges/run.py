"""Shared, resumable judge driver: both judges go through `run_judge` (DRY).

Scores are appended per batch to `results/judges/<judge>_<config>.jsonl`; items already there are
skipped, so a rerun makes no judge call and an interrupted run (quota, crash) resumes where it
stopped. Missing scores are never filled in: an item is stored only once the judge scored it.
"""

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from evaluation.judges.base import (
    ANSWERS_DIR,
    CONFIGS,
    SCORES_DIR,
    Judge,
    JudgeScore,
    QuotaExhausted,
    answers_path,
    append_scores,
    judged,
    load_records,
    load_scores,
    meta_path,
    scores_path,
)
from evaluation.judges.env import PRESETS

log = logging.getLogger(__name__)


def run_judge(
    judge: Judge,
    config: str,
    *,
    force: bool = False,
    fill_missing: bool = False,
    keep_going: bool = False,
    batch_size: int = 1,
    answers_dir: Path = ANSWERS_DIR,
    scores_dir: Path = SCORES_DIR,
) -> list[JudgeScore]:
    """Score the missing in-corpus items of one config; return its stored scores in item order.

    `force` deletes the config's score file first. `fill_missing` also skips the items another
    judge of the same framework already scored for this config (no re-scoring, judges mixed per
    item). `QuotaExhausted` propagates after every batch scored so far has been written, unless
    `keep_going`: then that batch is skipped (nothing stored) and the next one is tried, which
    scores the items whose judge calls are all cached (`--cache-only`).
    """
    records = judged(load_records(answers_path(config, answers_dir)))
    path = scores_path(judge.name, config, scores_dir)
    if force:
        path.unlink(missing_ok=True)
    done = load_scores(path)
    skip = set(done) | (scored_by_any(judge.name, config, scores_dir) if fill_missing else set())
    todo = [r for r in records if r.id not in skip]
    log.info("%s/%s: %d scored, %d to score", judge.name, config, len(done), len(todo))
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        try:
            scores = judge.score(batch)
        except QuotaExhausted:
            if not keep_going:
                raise
            log.info("%s/%s: %s skipped (needs judge calls)", judge.name, config, batch[-1].id)
            continue
        if [s.id for s in scores] != [r.id for r in batch]:
            raise ValueError(f"{judge.name} returned scores for the wrong items")
        append_scores(path, scores)
        done.update((s.id, s) for s in scores)
        progress = f"{start + len(batch)}/{len(todo)}"
        log.info("%s/%s [%s] %s", judge.name, config, progress, batch[-1].id)
    return [done[r.id] for r in records if r.id in done]


def scored_by_any(name: str, config: str, scores_dir: Path = SCORES_DIR) -> set[str]:
    """Item ids of `config` scored by any judge of the framework of `name` ("ragas_<judge>")."""
    framework = name.split("_", 1)[0]
    ids: set[str] = set()
    for path in scores_dir.glob(f"{framework}_*_{config}.jsonl"):
        ids |= set(load_scores(path))
    return ids


def run_configs(
    judge: Judge,
    configs: Sequence[str],
    *,
    force: bool = False,
    fill_missing: bool = False,
    keep_going: bool = False,
) -> bool:
    """Run `judge` over `configs` in order; on `QuotaExhausted` stop cleanly and report.

    Returns True when every config is fully scored.
    """
    path = meta_path(judge.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(judge.info, indent=2) + "\n", encoding="utf-8")
    for config in configs:
        try:
            run_judge(judge, config, force=force, fill_missing=fill_missing, keep_going=keep_going)
        except QuotaExhausted as error:
            log.error("judge quota exhausted during %s: %s", config, error)
            report_progress(judge.name, configs)
            return False
    report_progress(judge.name, configs)
    return True


def report_progress(judge: str, configs: Sequence[str]) -> None:
    """Log how many in-corpus items of each config this judge (and any judge) has scored."""
    for config in configs:
        total = len(judged(load_records(answers_path(config))))
        scored = len(load_scores(scores_path(judge, config)))
        anyone = len(scored_by_any(judge, config))
        log.info(
            "%s/%s: %d/%d items scored (%d by any judge)", judge, config, scored, total, anyone
        )


def parse_args(
    description: str, argv: Sequence[str] | None = None, default: Sequence[str] = CONFIGS
) -> argparse.Namespace:
    """The judge scripts' flags: --judge, --only/--config a,b (default: `default`), --force."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--judge", choices=PRESETS, default=PRESETS[0], help="judge LLM preset")
    parser.add_argument("--only", "--config", dest="only", help="comma-separated config names")
    parser.add_argument("--force", action="store_true", help="re-score the selected configs")
    parser.add_argument(
        "--fill-missing",
        action="store_true",
        help="skip items any judge already scored for the config (mixes judges per item)",
    )
    parser.add_argument(
        "--cache-only",
        action="store_true",
        help="send no request: score only the items whose judge calls are all cached",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        help="stop cleanly after this many judge HTTP requests (retries included)",
    )
    args = parser.parse_args(argv)
    names = args.only.split(",") if args.only else list(default)
    unknown = set(names) - set(CONFIGS)
    if unknown:
        raise SystemExit(f"unknown configs {sorted(unknown)}; known: {list(CONFIGS)}")
    args.configs = [c for c in CONFIGS if c in names]
    return args
