"""Experiment runner (Template Method as a function): the resumable loop over configs × items.

The per-item work is injected as a task, so the retrieval (T12) and generation (T13) runs share
the loop, the resume logic and the output files. Each record is appended (and flushed) as soon as
it is computed: an interrupted run, e.g. on an exhausted API quota, resumes where it stopped.
"""

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from evaluation.testset import TestItem
from spec_rag.jsonl import read_jsonl
from spec_rag.schemas import PipelineConfig

log = logging.getLogger(__name__)


R = TypeVar("R", bound=BaseModel)  # a record model with an `id` field (the item id)

Task = Callable[[str, TestItem, PipelineConfig], R]


def record_path(out_dir: Path, config: str) -> Path:
    """The jsonl file holding one config's records."""
    return out_dir / f"{config}.jsonl"


def load_records(path: Path, record_type: type[R]) -> dict[str, R]:
    """Records already in `path`, by item id (empty if the file does not exist)."""
    if not path.exists():
        return {}
    return {record.id: record for record in read_jsonl(path, record_type)}


def _run_config(
    name: str,
    cfg: PipelineConfig,
    items: Sequence[TestItem],
    task: Task[R],
    path: Path,
    record_type: type[R],
) -> list[R]:
    """Compute the missing records of one config, appending each to `path` at once."""
    done = load_records(path, record_type)
    todo = [item for item in items if item.id not in done]
    log.info("%s: %d done, %d to run", name, len(items) - len(todo), len(todo))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for i, item in enumerate(todo, start=1):
            record = task(name, item, cfg)
            f.write(record.model_dump_json() + "\n")
            f.flush()
            done[item.id] = record
            log.info("%s [%d/%d] %s", name, i, len(todo), item.id)
    return [done[item.id] for item in items]


def run_experiment(
    configs: Mapping[str, PipelineConfig],
    items: Sequence[TestItem],
    task: Task[R],
    out_dir: Path,
    *,
    record_type: type[R],
    force: bool = False,
) -> dict[str, list[R]]:
    """Resumable loop over configs × items; appends records to out_dir/<config>.jsonl.

    (config, item id) pairs already in the file are skipped; `force` deletes the file first.
    Returns each config's records in `items` order.
    """
    results: dict[str, list[R]] = {}
    for name, cfg in configs.items():
        path = record_path(out_dir, name)
        if force:
            path.unlink(missing_ok=True)
        results[name] = _run_config(name, cfg, items, task, path, record_type)
    return results


# --- Shared plumbing of the run scripts (run_retrieval, run_generation) ----------------------


def select_configs(
    configs: Mapping[str, PipelineConfig], only: str | None, skip_extra: bool, extra: set[str]
) -> dict[str, PipelineConfig]:
    """The configs to run, in `configs` order (required first, then the extras)."""
    names = set(only.split(",")) if only else set(configs)
    unknown = names - set(configs)
    if unknown:
        raise SystemExit(f"unknown configs {sorted(unknown)}; known: {list(configs)}")
    if skip_extra:
        names -= extra
    return {name: cfg for name, cfg in configs.items() if name in names}


def load_results(
    out_dir: Path, names: Sequence[str], items: Sequence[TestItem], record_type: type[R]
) -> list[R]:
    """Every stored record of the named configs, for the given items (configs in `names` order)."""
    ids = [item.id for item in items]
    records: list[R] = []
    for name in names:
        stored = load_records(record_path(out_dir, name), record_type)
        records.extend(stored[i] for i in ids if i in stored)
    return records


def parse_args(description: str, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The run scripts' flags: --only a,b, --skip-extra, --force."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--only", help="comma-separated config names to run")
    parser.add_argument("--skip-extra", action="store_true", help="run the required configs only")
    parser.add_argument("--force", action="store_true", help="recompute the selected configs")
    return parser.parse_args(argv)
