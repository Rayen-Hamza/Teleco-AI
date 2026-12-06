"""Generation evaluation (T13): answers + deterministic citation and refusal metrics per config.

Answers all 30 test items with every `GENERATION_CONFIGS` entry on the shared, resumable runner,
then writes `results/answers/<config>.jsonl` (the `AnswerRecord`s the T14 judges read),
`results/generation.csv` and `results/generation.md`. If the generator's quota runs out, the run
stops cleanly after writing the reports from the stored answers; rerun it to resume.

    uv run --group eval python -m evaluation.run_generation [--only a,b] [--skip-extra] [--force]
"""

import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas

from evaluation import runner, tables
from evaluation.configs import EXTRA, GENERATION_CONFIGS, GENERATION_K, GENERATION_MINUS_ONE
from evaluation.metrics import (
    ALL,
    OOC,
    citation_accuracy,
    citation_coverage,
    summarise_generation,
    valid_citations,
)
from evaluation.records import AnswerRecord
from evaluation.runner import run_experiment
from evaluation.tables import markdown_table
from evaluation.testset import TestItem, load_testset
from spec_rag.pipeline import RAGPipeline
from spec_rag.schemas import PipelineConfig

log = logging.getLogger(__name__)

BEST = ["validity", "accuracy", "coverage", "refusal acc"]  # higher is better
LOWEST = ["any invalid", "false refusal"]  # lower is better
TYPES = ("simple", "cross", OOC)
DELTA_METRICS = ["accuracy", "validity", "coverage", "false refusal"]


def generation_task(
    pipeline: RAGPipeline,
) -> Callable[[str, TestItem, PipelineConfig], AnswerRecord]:
    """The per-item task: answer with the config, keep everything the metrics and judges need."""

    def task(name: str, item: TestItem, cfg: PipelineConfig) -> AnswerRecord:
        return AnswerRecord.from_result(name, item, pipeline.answer(item.question, cfg))

    return task


def select_configs(only: str | None, skip_extra: bool) -> dict[str, PipelineConfig]:
    """The generation configs to run, in GENERATION_CONFIGS order (required, then extras)."""
    return runner.select_configs(GENERATION_CONFIGS, only, skip_extra, EXTRA)


def load_results(out_dir: Path, items: Sequence[TestItem]) -> list[AnswerRecord]:
    """Every stored answer record, for the given items (configs in table order)."""
    return runner.load_results(out_dir, list(GENERATION_CONFIGS), items, AnswerRecord)


# --- Report -----------------------------------------------------------------------------------


def _rows(summary: pandas.DataFrame, kind: str) -> pandas.DataFrame:
    return summary[summary["type"] == kind].drop(columns="type").reset_index(drop=True)


def _metric(summary: pandas.DataFrame, config: str, column: str) -> float:
    row = summary[(summary["config"] == config) & (summary["type"] == ALL)]
    value = row[column].iloc[0] if len(row) else None
    return float("nan") if value is None else float(value)


def deltas(summary: pandas.DataFrame) -> pandas.DataFrame:
    """full minus each "minus one" config (false refusal: positive = full refuses more)."""
    rows = []
    for config, component in GENERATION_MINUS_ONE.items():
        row: dict[str, object] = {"component": component, "full vs": config}
        for column in DELTA_METRICS:
            diff = _metric(summary, "full", column) - _metric(summary, config, column)
            row[f"Δ{column}"] = f"{diff:+.3f}"
        rows.append(row)
    return pandas.DataFrame(rows)


def refusal_table(records: Sequence[AnswerRecord]) -> pandas.DataFrame:
    """Per config: ooc refused (k/n), in-corpus refused (k/n), and the item ids behind them."""
    rows = []
    for config in dict.fromkeys(r.config for r in records):
        group = [r for r in records if r.config == config]
        ooc = [r for r in group if r.type == OOC]
        in_corpus = [r for r in group if r.type != OOC]
        false_refused = [r.id for r in in_corpus if r.refused]
        rows.append(
            {
                "config": config,
                "ooc refused": f"{sum(r.refused for r in ooc)}/{len(ooc)}",
                "ooc answered (ids)": ", ".join(r.id for r in ooc if not r.refused),
                "in-corpus refused": f"{len(false_refused)}/{len(in_corpus)}",
                "false refusals (ids)": ", ".join(false_refused),
            }
        )
    return pandas.DataFrame(rows)


def pick_examples(records: Sequence[AnswerRecord], config: str = "full") -> list[AnswerRecord]:
    """One simple and one cross answer of `config` for the slides: answered, all citations valid,
    best gold coverage (first item on ties)."""
    examples = []
    for kind in ("simple", "cross"):
        candidates = [
            r
            for r in records
            if r.config == config and r.type == kind and not r.refused and not r.invalid_citations
        ]
        good = [r for r in candidates if citation_accuracy(r.citations, r.gold_sections)]
        if good:
            examples.append(
                max(good, key=lambda r: citation_coverage(r.citations, r.gold_sections))
            )
    return examples


def format_example(record: AnswerRecord) -> str:
    """A markdown block: question, answer, citations, gold sections."""
    valid = valid_citations(record.citations, record.invalid_citations)
    return "\n".join(
        [
            f"### {record.id} ({record.type})",
            "",
            f"**Question.** {record.question}",
            "",
            *(f"> {line}" if line else ">" for line in record.answer.splitlines()),
            "",
            f"Citations: {', '.join(record.citations)} ({len(valid)}/{len(record.citations)} "
            f"valid). Gold: {', '.join(record.gold_sections)}. "
            f"Route: {'+'.join(record.route) if record.route else 'none'}.",
        ]
    )


def render_report(records: Sequence[AnswerRecord]) -> str:
    """generation.md: overall table, refusals, Δ vs minus-one, per-type tables, examples."""
    summary = summarise_generation(records)
    overall = tables.with_descriptions(_rows(summary, ALL), GENERATION_CONFIGS)
    parts = [
        "# Generation evaluation (T13): citations and refusals",
        "",
        f"Generated by `uv run --group eval python -m evaluation.run_generation`. Each config "
        f"answers all {overall['n'].max()} test items (simple, cross, out-of-corpus) with the top "
        f"{GENERATION_K} passages; generator Gemini at temperature 0. Deterministic metrics only "
        "(LLM-judged faithfulness and correctness are T14). A cited section is valid when it is "
        "one of the passages given to the generator (exact section id); only valid citations "
        "count for accuracy and coverage, so a citation outside the passages is always wrong. "
        "Cited sections match gold sections by the section-match rule (same section or a "
        "descendant).",
        "",
        "- **validity**: share of an answer's citations that are valid, mean over the answers "
        "that cite something;",
        "- **any invalid**: share of answers with at least one invalid citation;",
        "- **accuracy**: share of in-corpus items with a valid citation of a gold section "
        "(a refusal counts as a miss);",
        "- **coverage**: share of the gold sections validly cited, mean over cross items;",
        "- **refusal acc**: share of out-of-corpus items answered with the exact refusal;",
        "- **false refusal**: share of in-corpus items answered with the refusal;",
        "- **words**: mean length of the non-refused answers.",
        "",
        "Best value per column in **bold** (lowest for *any invalid* and *false refusal*). "
        "`full` uses the LLM router (the default since T12). The rows after `no_routing` are "
        "extra configs, not required by the brief.",
        "",
        "## All test items",
        "",
        markdown_table(overall, best=BEST, lowest=LOWEST),
        "",
        "## Refusals",
        "",
        refusal_table(records).to_markdown(index=False, disable_numparse=True),
        "",
        '## Required comparisons: `full` minus each "minus one" config',
        "",
        "Positive Δ = `full` is higher (better, except for false refusal).",
        "",
        deltas(summary).to_markdown(index=False, disable_numparse=True),
    ]
    for kind in TYPES:
        rows = _rows(summary, kind)
        if len(rows):
            parts += ["", f"## Type {kind} (n = {rows['n'].max()})", ""]
            parts.append(markdown_table(rows, best=BEST, lowest=LOWEST))
    examples = pick_examples(records)
    if examples:
        parts += ["", "## Example answers (`full`)", ""]
        parts.append("\n\n".join(format_example(r) for r in examples))
    return "\n".join(parts) + "\n"


def write_reports(records: Sequence[AnswerRecord], results_dir: Path) -> None:
    """generation.csv (all summary rows) and generation.md, then print the key tables."""
    summary = summarise_generation(records)
    tables.with_descriptions(summary, GENERATION_CONFIGS).to_csv(
        results_dir / "generation.csv", index=False
    )
    (results_dir / "generation.md").write_text(render_report(records), encoding="utf-8")
    print(_rows(summary, ALL).to_string(index=False))
    print(refusal_table(records).to_string(index=False))
    print(deltas(summary).to_string(index=False))
    for record in pick_examples(records):
        print("\n" + format_example(record))


def main(argv: Sequence[str] | None = None) -> None:
    """Run the selected configs, then rebuild the reports from every stored record."""
    from spec_rag.clients.retry import TransientError
    from spec_rag.container import build_pipeline
    from spec_rag.settings import get_settings

    sys.stdout.reconfigure(encoding="utf-8")  # the tables print Δ and ✓ (cp1252 consoles)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = runner.parse_args(__doc__.splitlines()[0], argv)
    configs = select_configs(args.only, args.skip_extra)
    items = load_testset()
    results_dir = get_settings().results_dir
    out_dir = results_dir / "answers"
    task = generation_task(build_pipeline())
    stopped: TransientError | None = None
    try:
        run_experiment(configs, items, task, out_dir, record_type=AnswerRecord, force=args.force)
    except TransientError as exc:  # quota exhausted after the retries: keep what is stored
        stopped = exc
        log.error("stopped: %s. The stored answers are kept; rerun to resume.", exc)
    records = load_results(out_dir, items)
    if records:
        write_reports(records, results_dir)
    if stopped is not None:
        raise SystemExit("incomplete run (see the n column); rerun to resume")


if __name__ == "__main__":
    main()
