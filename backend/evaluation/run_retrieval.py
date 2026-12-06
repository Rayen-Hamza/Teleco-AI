"""Retrieval evaluation (T12): recall@k, MRR and routing accuracy for every retrieval config.

Runs `RETRIEVAL_CONFIGS` on the in-corpus test items (resumable), then writes
`results/retrieval/<config>.jsonl`, `results/retrieval.csv` and `results/retrieval.md`.

    uv run --group eval python -m evaluation.run_retrieval [--only a,b] [--skip-extra] [--force]
"""

import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas

from evaluation.configs import EXTRA, MINUS_ONE, RETRIEVAL_CONFIGS, RETRIEVAL_K
from evaluation.metrics import ALL, RECALL_KS, routing_covers, summarise
from evaluation.records import RetrievalRecord
from evaluation.runner import load_records, record_path, run_experiment
from evaluation.tables import markdown_table
from evaluation.testset import TestItem, load_testset
from spec_rag.pipeline import RAGPipeline
from spec_rag.schemas import PipelineConfig

METRICS = [f"R@{k}" for k in RECALL_KS] + ["MRR"]
TYPES = ("simple", "cross")
KEYWORD_ROUTER, LLM_ROUTER = "full", "full+llm_router"  # same pipeline, only the router differs


def retrieval_task(
    pipeline: RAGPipeline,
) -> Callable[[str, TestItem, PipelineConfig], RetrievalRecord]:
    """The per-item task: retrieve with the config, score against the gold sections."""

    def task(name: str, item: TestItem, cfg: PipelineConfig) -> RetrievalRecord:
        return RetrievalRecord.from_result(name, item, pipeline.retrieve(item.question, cfg))

    return task


def select_configs(only: str | None, skip_extra: bool) -> dict[str, PipelineConfig]:
    """The configs to run, in RETRIEVAL_CONFIGS order (required first, then the extras)."""
    names = set(only.split(",")) if only else set(RETRIEVAL_CONFIGS)
    unknown = names - set(RETRIEVAL_CONFIGS)
    if unknown:
        raise SystemExit(f"unknown configs {sorted(unknown)}; known: {list(RETRIEVAL_CONFIGS)}")
    if skip_extra:
        names -= EXTRA
    return {name: cfg for name, cfg in RETRIEVAL_CONFIGS.items() if name in names}


def load_results(out_dir: Path, items: Sequence[TestItem]) -> list[RetrievalRecord]:
    """Every stored record of the known configs, for the given items (configs in table order)."""
    ids = [item.id for item in items]
    records: list[RetrievalRecord] = []
    for name in RETRIEVAL_CONFIGS:
        stored = load_records(record_path(out_dir, name), RetrievalRecord)
        records.extend(stored[i] for i in ids if i in stored)
    return records


# --- Report -----------------------------------------------------------------------------------


def describe(cfg: PipelineConfig) -> dict[str, str]:
    """The ablation columns of a config."""
    extra = [
        flag
        for flag, on in [
            ("decompose", cfg.decompose),
            ("parents", cfg.expand_parents),
            (f"cap {cfg.max_per_section}", cfg.max_per_section is not None),
        ]
        if on
    ]
    return {
        "search": cfg.search,
        "rerank": "✓" if cfg.rerank else "✗",
        "router": cfg.router,
        "extra": ", ".join(extra),
    }


def with_descriptions(summary: pandas.DataFrame) -> pandas.DataFrame:
    """The summary with the ablation columns inserted after the config name."""
    described = pandas.DataFrame([describe(RETRIEVAL_CONFIGS[c]) for c in summary["config"]])
    return pandas.concat(
        [summary[["config"]], described, summary.drop(columns="config")], axis=1
    ).reset_index(drop=True)


def _rows(summary: pandas.DataFrame, kind: str) -> pandas.DataFrame:
    return summary[summary["type"] == kind].drop(columns="type").reset_index(drop=True)


def _metric(summary: pandas.DataFrame, config: str, kind: str, column: str) -> float:
    row = summary[(summary["config"] == config) & (summary["type"] == kind)]
    return float(row[column].iloc[0]) if len(row) else float("nan")


def deltas(summary: pandas.DataFrame) -> pandas.DataFrame:
    """full minus each "minus one" config: positive = the removed component helps."""
    rows = []
    for config, component in MINUS_ONE.items():
        row: dict[str, object] = {"component": component, "full vs": config}
        for column, kind in [("R@5", ALL), ("R@5", "simple"), ("R@5", "cross"), ("R@10", ALL)]:
            diff = _metric(summary, "full", kind, column) - _metric(summary, config, kind, column)
            row[f"Δ{column} {kind}"] = f"{diff:+.3f}"
        for kind in (ALL, "simple", "cross"):
            diff = _metric(summary, "full", kind, "MRR") - _metric(summary, config, kind, "MRR")
            row[f"ΔMRR {kind}"] = f"{diff:+.3f}"
        rows.append(row)
    return pandas.DataFrame(rows)


def routing_table(records: Sequence[RetrievalRecord]) -> pandas.DataFrame:
    """Keyword vs LLM router: exact accuracy per type, coverage, and the misrouted items."""
    rows = []
    for router, config in [("keyword", KEYWORD_ROUTER), ("llm", LLM_ROUTER)]:
        group = [r for r in records if r.config == config]
        if not group:
            continue
        row: dict[str, object] = {"router": router}
        for kind in (ALL, *TYPES):
            sub = [r for r in group if kind in (ALL, r.type)]
            row[f"exact {kind}"] = f"{sum(bool(r.routing_correct) for r in sub)}/{len(sub)}"
        covered = [r for r in group if routing_covers(r.route, r.specs)]
        row["keeps the item's specs"] = f"{len(covered)}/{len(group)}"
        row["over-routed (both specs, simple item)"] = ", ".join(
            r.id for r in covered if r.routing_correct is False
        )
        row["dropped a needed spec (→ route)"] = ", ".join(
            f"{r.id} (→ {'+'.join(r.route or [])})" for r in group if r not in covered
        )
        rows.append(row)
    return pandas.DataFrame(rows)


def misses(
    records: Sequence[RetrievalRecord], config: str = "full", k: int = 5
) -> pandas.DataFrame:
    """Items whose gold sections are not all in the config's top k sections."""
    return pandas.DataFrame(
        [
            {
                "id": r.id,
                "type": r.type,
                f"R@{k}": f"{r.recall[k]:.2f}",
                "gold": ", ".join(r.gold_sections),
                f"top {k} sections": ", ".join(r.ranked_sections[:k]),
                "route": "+".join(r.route) if r.route else "none",
            }
            for r in records
            if r.config == config and r.recall[k] < 1
        ]
    )


def render_report(records: Sequence[RetrievalRecord]) -> str:
    """retrieval.md: overall table, per-type tables, Δ vs minus-one, routing, full's misses."""
    summary = summarise(records)
    best = [*METRICS, "routing"]
    n_items = _rows(summary, ALL)["n"].max()
    parts = [
        "# Retrieval evaluation (T12)",
        "",
        f"Generated by `uv run --group eval python -m evaluation.run_retrieval`. {n_items} "
        f"in-corpus test items, top {RETRIEVAL_K} hits per question. Metrics are section-level: "
        "the hits' section ids are deduplicated in rank order, and a retrieved section matches a "
        "gold section if it is the same section or a descendant of it in the same spec. R@k = "
        "share of the gold sections found in the first k distinct sections (fractional for items "
        "with several gold sections). Counting the first k hits instead would score lower "
        "whenever one section fills several hits (the T07 hand table counted hits). "
        "MRR@10 = 1 / rank of the first matching section; routing = "
        "share of items whose route is exactly the item's spec set (– without a router). "
        "Best value per column in **bold**. The rows after `full` are extra configs, not "
        "required by the brief.",
        "",
        "## All in-corpus items",
        "",
        markdown_table(with_descriptions(_rows(summary, ALL)), best=best),
    ]
    for kind in TYPES:
        rows = _rows(summary, kind)
        parts += ["", f"## {kind.capitalize()} questions (n = {rows['n'].max()})", ""]
        parts.append(markdown_table(rows, best=best))
    parts += [
        "",
        '## Required comparisons: `full` minus each "minus one" config',
        "",
        "Positive Δ = `full` is better, i.e. the component helps.",
        "",
        deltas(summary).to_markdown(index=False, disable_numparse=True),
    ]
    routing = routing_table(records)
    if len(routing):
        parts += [
            "",
            "## Routing accuracy: keyword vs LLM router",
            "",
            "Exact = the route equals the item's spec set (cross items need both specs). "
            "Keeps = the route includes every spec of the item: routing a simple item to both "
            "specs never drops its spec, but balancing then gives half of the top k to the other.",
            "",
            routing.to_markdown(index=False, disable_numparse=True),
        ]
    missed = misses(records)
    if len(missed):
        parts += ["", "## `full`: items not fully found in the top 5 sections", ""]
        parts.append(missed.to_markdown(index=False, disable_numparse=True))
    return "\n".join(parts) + "\n"


def write_reports(records: Sequence[RetrievalRecord], results_dir: Path) -> None:
    """retrieval.csv (all summary rows) and retrieval.md, then the Δ and routing tables."""
    summary = summarise(records)
    with_descriptions(summary).to_csv(results_dir / "retrieval.csv", index=False)
    (results_dir / "retrieval.md").write_text(render_report(records), encoding="utf-8")
    print(deltas(summary).to_string(index=False))
    print(routing_table(records).to_string(index=False))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Command-line flags."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", help="comma-separated config names to run")
    parser.add_argument("--skip-extra", action="store_true", help="run the required configs only")
    parser.add_argument("--force", action="store_true", help="recompute the selected configs")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the selected configs, then rebuild the reports from every stored record."""
    from spec_rag.container import build_pipeline
    from spec_rag.settings import get_settings

    sys.stdout.reconfigure(encoding="utf-8")  # the tables print Δ and → (cp1252 consoles)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    configs = select_configs(args.only, args.skip_extra)
    items = [item for item in load_testset() if item.type != "ooc"]
    results_dir = get_settings().results_dir
    out_dir = results_dir / "retrieval"
    pipeline = build_pipeline()
    task = retrieval_task(pipeline)
    run_experiment(configs, items, task, out_dir, record_type=RetrievalRecord, force=args.force)
    write_reports(load_results(out_dir, items), results_dir)


if __name__ == "__main__":
    main()
