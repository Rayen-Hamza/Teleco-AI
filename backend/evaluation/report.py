"""Consolidated results report (T15): `results/REPORT.md` from the stored result files.

A pure presenter. The loaders read what T12-T14 wrote (`retrieval.csv`, `generation.csv`, the
per-item retrieval and answer records, the per-item judge scores), and
`render_report` turns them into markdown. No pipeline, no API call, no metric recomputed: the
means come from the CSVs, and the RAGAS tables reuse `evaluation.judges.compare` (the same
functions that wrote `ragas.csv` and `judge_comparison.md`, unrounded). Beyond that the report only
counts, groups and pairs stored per-item values (refusal ids, judge means per question type).

Judge scope (6 Dec, user decision, frozen): the main RAGAS table holds only the configs that one
judge scored completely (`full`, `no_hybrid`, `no_rerank`, all by gemini-3.1-flash-lite), and
rendering fails if the judge mix says otherwise. Mixed-judge rows only appear in the appendix, with
their judge mix.

Run (from backend/): uv run --group eval python -m evaluation.report
"""

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas

from evaluation.configs import EXTRA, GENERATION_MINUS_ONE, MINUS_ONE
from evaluation.judges.base import RESULTS_DIR
from evaluation.judges.compare import (
    RAGAS_LABELS,
    RAGAS_METRICS,
    agreement,
    find_judges,
    judge_mix,
    load_all_records,
    merged,
    paired,
    score_frame,
)
from evaluation.records import AnswerRecord, RetrievalRecord
from evaluation.tables import markdown_table
from spec_rag.jsonl import read_jsonl

MAIN_JUDGE = "gemini-3.1-flash-lite"
CHECK_JUDGE = "groq"  # openai/gpt-oss-120b: the non-Gemini judge of the cross-check
SINGLE_JUDGE_CONFIGS = ("full", "no_hybrid", "no_rerank")
MIXED_JUDGE_CONFIGS = ("no_routing", "cap1", "decompose")
GENERATION_ORDER = (
    "full",
    "no_hybrid",
    "no_rerank",
    "no_routing",
    "paper_prompt",
    "decompose",
    "cap1",
)
DEFAULT_RETRIEVAL = "full+llm_router"  # the default pipeline in the retrieval grid (LLM router)
ROUTERS = {"none": "hybrid+rerank", "keyword": "full", "llm": DEFAULT_RETRIEVAL}
RECALL = ("R@1", "R@3", "R@5", "R@10", "MRR")


@dataclass(frozen=True)
class ReportData:
    """Everything the report shows, as read from `results/`."""

    retrieval: pandas.DataFrame  # retrieval.csv: config × type means
    routes: pandas.DataFrame  # per-item retrieval records of the ROUTERS configs
    generation: pandas.DataFrame  # generation.csv: config × type means
    answers: pandas.DataFrame  # one row per (config, item): type, refused, citation counts
    judge: pandas.DataFrame  # MAIN_JUDGE per-item RAGAS scores + type and refused
    check: pandas.DataFrame  # CHECK_JUDGE per-item RAGAS scores on `full`
    ragas: pandas.DataFrame  # the ragas.csv table (judge_mix), unrounded: one row per config


# --- loading ------------------------------------------------------------------------------


def _csv(path: Path) -> pandas.DataFrame:
    frame = pandas.read_csv(path, encoding="utf-8")
    if "extra" in frame:
        frame["extra"] = frame["extra"].fillna("")
    return frame


def load_answers(answers_dir: Path) -> pandas.DataFrame:
    """One row per stored answer: config, id, type, refused, citations, invalid citations."""
    rows = [
        {
            "config": config,
            "id": r.id,
            "type": r.type,
            "refused": r.refused,
            "citations": len(r.citations),
            "invalid": len(r.invalid_citations),
        }
        for config in GENERATION_ORDER
        for r in read_jsonl(answers_dir / f"{config}.jsonl", AnswerRecord)
    ]
    return pandas.DataFrame(rows)


def load_routes(retrieval_dir: Path, configs: Sequence[str]) -> pandas.DataFrame:
    """One row per stored retrieval item of `configs`: specs, route, recall@5, top sections."""
    rows = [
        {
            "config": config,
            "id": r.id,
            "type": r.type,
            "specs": set(r.specs),
            "route": set(r.route) if r.route else None,
            "R@5": r.recall[5],
            "gold": ", ".join(r.gold_sections),
            "top 5 sections": ", ".join(r.ranked_sections[:5]),
        }
        for config in configs
        for r in read_jsonl(retrieval_dir / f"{config}.jsonl", RetrievalRecord)
    ]
    return pandas.DataFrame(rows)


def load_report_data(results_dir: Path = RESULTS_DIR) -> ReportData:
    """Read every result file the report uses."""
    answers = load_answers(results_dir / "answers")
    scores_dir = results_dir / "judges"
    records = load_all_records(results_dir / "answers")
    frames = {
        j: score_frame(f"ragas_{j}", list(records), scores_dir) for j in find_judges(scores_dir)
    }
    main = frames[MAIN_JUDGE]
    judge = main[main["config"].isin(SINGLE_JUDGE_CONFIGS)].merge(
        answers[["config", "id", "type", "refused"]], on=["config", "id"]
    )
    return ReportData(
        retrieval=_csv(results_dir / "retrieval.csv"),
        routes=load_routes(results_dir / "retrieval", list(ROUTERS.values())),
        generation=_csv(results_dir / "generation.csv"),
        answers=answers,
        judge=judge,
        check=frames[CHECK_JUDGE],
        ragas=judge_mix(merged(frames), records),  # as compare.py builds ragas.csv
    )


# --- small helpers ------------------------------------------------------------------------


def value(frame: pandas.DataFrame, config: str, column: str, kind: str = "all") -> float:
    """One cell of a config × type summary (retrieval.csv or generation.csv)."""
    row = frame[(frame["config"] == config) & (frame["type"] == kind)]
    if len(row) != 1:
        raise KeyError(f"no single {config!r}/{kind!r} row in the results")
    return float(row.iloc[0][column])


def count(share: float, n: int) -> str:
    """A share of `n` items as "k/n" (the shares in the CSVs are exact fractions of n)."""
    return f"{round(share * n)}/{n}"


def f3(x: float) -> str:
    return f"{x:.3f}"


def d3(x: float) -> str:
    return f"{x:+.3f}"


def _ids(frame: pandas.DataFrame) -> str:
    return ", ".join(sorted(frame["id"]))


# --- retrieval (T12) ----------------------------------------------------------------------


def retrieval_grid(data: ReportData) -> pandas.DataFrame:
    """Every retrieval config on all items, with R@5 per question type and exact routing."""
    frame = data.retrieval
    rows = []
    for config in frame["config"].unique():
        row = frame[(frame["config"] == config) & (frame["type"] == "all")].iloc[0]
        routing = row["routing"]
        rows.append(
            {
                "config": config,
                "set": "extra" if config in EXTRA else "required",
                **{c: row[c] for c in ("search", "rerank", "router", "extra")},
                **{c: row[c] for c in RECALL},
                "R@5 simple": value(frame, config, "R@5", "simple"),
                "R@5 cross": value(frame, config, "R@5", "cross"),
                "routing exact": "–" if pandas.isna(routing) else count(routing, int(row["n"])),
            }
        )
    return pandas.DataFrame(rows)


def retrieval_deltas(data: ReportData) -> pandas.DataFrame:
    """`full` minus each required minus-one config, plus the LLM router vs the keyword router."""
    pairs = [("full", other, component) for other, component in MINUS_ONE.items()]
    pairs.append((DEFAULT_RETRIEVAL, "full", "LLM router instead of keyword (extra)"))
    rows = []
    for better, other, component in pairs:
        row: dict[str, object] = {"component": component, "compared": f"{better} − {other}"}
        for column, kind in [("R@5", "all"), ("R@5", "simple"), ("R@5", "cross"), ("R@10", "all")]:
            delta = value(data.retrieval, better, column, kind) - value(
                data.retrieval, other, column, kind
            )
            row[f"Δ{column} {kind}"] = d3(delta)
        for kind in ("all", "simple", "cross"):
            delta = value(data.retrieval, better, "MRR", kind) - value(
                data.retrieval, other, "MRR", kind
            )
            row[f"ΔMRR {kind}"] = d3(delta)
        rows.append(row)
    return pandas.DataFrame(rows)


def over_routed(data: ReportData, config: str) -> pandas.DataFrame:
    """Single-spec items that `config` routed to more specs than they need."""
    items = data.routes[(data.routes["config"] == config) & data.routes["route"].notna()]
    return items[[len(r) > len(s) for r, s in zip(items["route"], items["specs"], strict=True)]]


def dropped_spec(data: ReportData, config: str) -> pandas.DataFrame:
    """Items whose route left out a spec they need."""
    items = data.routes[(data.routes["config"] == config) & data.routes["route"].notna()]
    return items[[not s <= r for r, s in zip(items["route"], items["specs"], strict=True)]]


def routing_table(data: ReportData) -> pandas.DataFrame:
    """The three routers, all else equal (hybrid + rerank): exact routes, errors and recall."""
    rows = []
    for router, config in ROUTERS.items():
        row: dict[str, object] = {"router": router, "config": config}
        for kind, n in [("all", 27), ("simple", 20), ("cross", 7)]:
            share = value(data.retrieval, config, "routing", kind)
            row[f"exact {kind}"] = "–" if pandas.isna(share) else count(share, n)
        routed = router != "none"
        row["over-routed simple"] = len(over_routed(data, config)) if routed else "–"
        row["dropped a spec (ids)"] = _ids(dropped_spec(data, config)) if routed else "–"
        for kind in ("all", "simple", "cross"):
            row[f"R@5 {kind}"] = value(data.retrieval, config, "R@5", kind)
        rows.append(row)
    return pandas.DataFrame(rows)


def misses(data: ReportData, config: str = DEFAULT_RETRIEVAL) -> pandas.DataFrame:
    """Items of `config` whose gold sections are not all in the top 5 distinct sections."""
    items = data.routes[(data.routes["config"] == config) & (data.routes["R@5"] < 1)]
    return items.assign(route=["+".join(sorted(r)) for r in items["route"]])[
        ["id", "type", "R@5", "gold", "top 5 sections", "route"]
    ]


def retrieval_section(data: ReportData) -> str:
    grid = markdown_table(retrieval_grid(data), best=[*RECALL, "R@5 simple", "R@5 cross"])
    return "\n\n".join(
        [
            "## 2. Retrieval (T12)",
            RETRIEVAL_METHOD,
            "### 2.1 Grid (27 in-corpus items, k = 10)",
            grid,
            "### 2.2 With / without each component (Δ = first − second; positive = it helps)",
            "`full` in this grid uses the keyword router (see above). The last row is the change "
            "that made the LLM router the default.",
            markdown_table(retrieval_deltas(data)),
            "### 2.3 Routing accuracy (hybrid + rerank, only the router changes)",
            "*Exact* = the route equals the item's spec set (cross items need both specs).",
            markdown_table(routing_table(data), best=["R@5 all", "R@5 simple", "R@5 cross"]),
            routing_note(data),
            f"### 2.4 Default pipeline (`{DEFAULT_RETRIEVAL}`): items not fully found in the "
            "top 5 sections",
            markdown_table(misses(data), digits=2),
        ]
    )


# --- generation (T13) ---------------------------------------------------------------------


def generation_table(data: ReportData) -> pandas.DataFrame:
    """Every generation config on all 30 items, with its citation counts."""
    summary = data.generation[data.generation["type"] == "all"].drop(columns=["type", "n"])
    totals = data.answers.groupby("config")[["citations", "invalid"]].sum()
    summary = summary.assign(
        citations=summary["config"].map(totals["citations"]),
        invalid=summary["config"].map(totals["invalid"]),
    )
    order = {c: i for i, c in enumerate(GENERATION_ORDER)}
    return summary.sort_values("config", key=lambda s: s.map(order)).reset_index(drop=True)


def refusal_table(data: ReportData) -> pandas.DataFrame:
    """Per config: exact refusals on out-of-corpus items and false refusals (with ids)."""
    rows = []
    for config in GENERATION_ORDER:
        mine = data.answers[data.answers["config"] == config]
        ooc, inside = mine[mine["type"] == "ooc"], mine[mine["type"] != "ooc"]
        wrong = inside[inside["refused"]]
        rows.append(
            {
                "config": config,
                "ooc refused (exact sentence)": f"{int(ooc['refused'].sum())}/{len(ooc)}",
                "in-corpus refused": f"{len(wrong)}/{len(inside)}",
                "false refusals (ids)": _ids(wrong),
            }
        )
    return pandas.DataFrame(rows)


def generation_deltas(data: ReportData) -> pandas.DataFrame:
    """`full` minus each required minus-one generation config."""
    rows = []
    for other, component in GENERATION_MINUS_ONE.items():
        row: dict[str, object] = {"component": component, "compared": f"full − {other}"}
        for column, kind in [
            ("accuracy", "all"),
            ("accuracy", "cross"),
            ("coverage", "all"),
            ("validity", "all"),
            ("false refusal", "all"),
        ]:
            delta = value(data.generation, "full", column, kind) - value(
                data.generation, other, column, kind
            )
            row[f"Δ{column}" + ("" if kind == "all" else f" {kind}")] = d3(delta)
        rows.append(row)
    return pandas.DataFrame(rows)


def generation_section(data: ReportData) -> str:
    table = markdown_table(
        generation_table(data),
        best=["validity", "accuracy", "coverage", "refusal acc"],
        lowest=["any invalid", "false refusal"],
    )
    return "\n\n".join(
        [
            "## 3. Generation: citations and refusals (T13)",
            GENERATION_METHOD,
            "### 3.1 All 30 items, k = 6 passages",
            table,
            "### 3.2 Refusals",
            markdown_table(refusal_table(data)),
            "### 3.3 With / without each component (Δ = full − other)",
            "Positive Δ = `full` is higher (better, except for false refusal).",
            markdown_table(generation_deltas(data)),
        ]
    )


# --- RAGAS (T14) --------------------------------------------------------------------------


def single_judge_table(data: ReportData) -> pandas.DataFrame:
    """The main RAGAS table: the configs MAIN_JUDGE scored completely, and nothing else."""
    rows = data.ragas[data.ragas["config"].isin(SINGLE_JUDGE_CONFIGS)].reset_index(drop=True)
    for row in rows.itertuples():
        scored, total = str(row.n).split("/")
        if scored != total or row.judges != f"{MAIN_JUDGE} {scored}":
            raise ValueError(f"{row.config} is not single-judge by {MAIN_JUDGE}: {row.judges}")
    if sorted(rows["config"]) != sorted(SINGLE_JUDGE_CONFIGS):
        raise ValueError("ragas.csv lacks a single-judge config")
    return rows.rename(columns=RAGAS_LABELS).rename(columns={"judges": "judge (items)"})


def judge_by_type(data: ReportData) -> pandas.DataFrame:
    """MAIN_JUDGE means per config and question type, plus faithfulness on answered items."""
    rows = []
    for config in SINGLE_JUDGE_CONFIGS:
        mine = data.judge[data.judge["config"] == config]
        for kind in ("simple", "cross"):
            part = mine[mine["type"] == kind]
            row: dict[str, object] = {"config": config, "type": kind, "n": len(part)}
            row |= {RAGAS_LABELS[m]: part[m].mean() for m in RAGAS_METRICS}
            rows.append(row)
        answered = mine[~mine["refused"]]
        rows.append(
            {
                "config": config,
                "type": "answered only",
                "n": len(answered),
                RAGAS_LABELS["faithfulness"]: answered["faithfulness"].mean(),
            }
        )
    return pandas.DataFrame(rows)


def judge_paired(data: ReportData) -> pandas.DataFrame:
    """`full` vs `no_hybrid` / `no_rerank` on the same items, same judge (compare.paired)."""
    rows = []
    for other in ("no_hybrid", "no_rerank"):
        table = paired(data.judge, "full", other, RAGAS_METRICS)
        for row in table.to_dict("records"):
            rows.append(
                {
                    "component": GENERATION_MINUS_ONE[other],
                    "metric": RAGAS_LABELS[row["metric"]],
                    "n": row["n"],
                    "full": row["full"],
                    "without": row[other],
                    "Δ (full − without)": d3(row["Δ"]),
                    "full better": row["full better"],
                    "without better": row[f"{other} better"],
                    "tie": row["tie"],
                }
            )
    return pandas.DataFrame(rows)


def judge_check(data: ReportData) -> pandas.DataFrame:
    """MAIN_JUDGE vs CHECK_JUDGE on the `full` items both scored (compare.agreement)."""
    pairs = [(RAGAS_LABELS[m], m, m) for m in RAGAS_METRICS]
    full = data.judge[data.judge["config"] == "full"]
    table = agreement(full, data.check, "full", pairs, (MAIN_JUDGE, CHECK_JUDGE))
    return table.drop(columns=["spearman"])


def judge_section(data: ReportData) -> str:
    return "\n\n".join(
        [
            "## 4. Answer quality: RAGAS with an LLM judge (T14)",
            JUDGE_METHOD,
            f"### 4.1 Main table: single judge (`{MAIN_JUDGE}`), 27/27 items per config",
            markdown_table(single_judge_table(data)),
            "### 4.2 Same judge, per question type",
            "*answered only* leaves out the in-corpus refusals (a RAGAS faithfulness score of a "
            "refusal is arbitrary: on `full` the judge gave S23-06's refusal 1.0 and S24-10's "
            "0.0).",
            markdown_table(judge_by_type(data)),
            "### 4.3 With / without hybrid search and reranker (paired, same items, same judge)",
            markdown_table(judge_paired(data)),
            "### 4.4 Judge cross-check on `full` (a non-Gemini judge on the same answers)",
            f"`{CHECK_JUDGE}` is `openai/gpt-oss-120b` on Groq; its free daily token quota "
            "allowed 17 `full` items (all simple questions).",
            markdown_table(judge_check(data)),
            ROUTING_JUDGE_NOTE,
        ]
    )


# --- analysis -----------------------------------------------------------------------------


def _paired_row(table: pandas.DataFrame, component: str, metric: str) -> pandas.Series:
    return table[(table["component"] == component) & (table["metric"] == metric)].iloc[0]


def headline(data: ReportData) -> pandas.DataFrame:
    """The default pipeline's key numbers, each with the file it comes from."""
    r, g, j = data.retrieval, data.generation, single_judge_table(data).set_index("config")
    answers = data.answers
    rows = [
        ("Retrieval recall@5 (section level)", f3(value(r, DEFAULT_RETRIEVAL, "R@5")), "T12"),
        ("Retrieval MRR@10", f3(value(r, DEFAULT_RETRIEVAL, "MRR")), "T12"),
        (
            "Exact spec routes (LLM router)",
            count(value(r, DEFAULT_RETRIEVAL, "routing"), 27),
            "T12",
        ),
        ("Citation validity (cited ⊆ given passages)", f3(value(g, "full", "validity")), "T13"),
        (
            "Invalid citations, all 7 configs",
            f"{int(answers['invalid'].sum())} of {int(answers['citations'].sum())} "
            f"in {len(answers)} answers",
            "T13",
        ),
        ("Citation accuracy (a gold section cited)", f3(value(g, "full", "accuracy")), "T13"),
        (
            "Exact refusal on out-of-corpus questions",
            count(value(g, "full", "refusal acc", "ooc"), 3),
            "T13",
        ),
        ("False refusals (in-corpus)", count(value(g, "full", "false refusal"), 27), "T13"),
        ("RAGAS faithfulness", f3(j.loc["full", "faithfulness"]), "T14"),
        ("RAGAS factual correctness F1", f3(j.loc["full", "factual corr. F1"]), "T14"),
        ("RAGAS context recall", f3(j.loc["full", "context recall"]), "T14"),
    ]
    return pandas.DataFrame(rows, columns=["metric", "value", "from"])


def _rv(data: ReportData, config: str, column: str, kind: str = "all") -> float:
    return value(data.retrieval, config, column, kind)


def _gv(data: ReportData, config: str, column: str, kind: str = "all") -> float:
    return value(data.generation, config, column, kind)


def _false_refusals(data: ReportData, config: str) -> set[str]:
    a = data.answers
    return set(a[(a["config"] == config) & (a["type"] != "ooc") & a["refused"]]["id"])


def _what_works(data: ReportData) -> list[str]:
    answers, faith = data.answers, single_judge_table(data)["faithfulness"]
    full_judge = data.judge[data.judge["config"] == "full"]
    answered = judge_by_type(data).set_index(["config", "type"])
    return [
        "### What works",
        f"1. **Citations are always grounded.** Every config has citation validity "
        f"{f3(_gv(data, 'full', 'validity'))}: {int(answers['invalid'].sum())} invalid citations "
        f"among {int(answers['citations'].sum())} citations in {len(answers)} answers. The brief "
        "penalises wrong citations: the generator sees every passage with its `[TS … §…]` label, "
        "and the code checks each cited label against the passages it was given.",
        f"2. **The refusal is explicit and exact.** With the strict prompt, `full` answers "
        f"{count(_gv(data, 'full', 'refusal acc', 'ooc'), 3)} out-of-corpus questions with the "
        "exact sentence *I could not find this information in the documents.* The paper prompt "
        f"(no fixed sentence) gets {count(_gv(data, 'paper_prompt', 'refusal acc', 'ooc'), 3)}: "
        "it declines in its own words, which fails the brief's rule. The strict prompt is the "
        "default.",
        f"3. **Answers stay close to their passages.** RAGAS faithfulness is "
        f"{f3(faith.min())}–{f3(faith.max())} across the three single-judge configs; on `full`, "
        f"{int((full_judge['faithfulness'] == 1).sum())}/27 items score 1.0, and the "
        f"{int((~full_judge['refused']).sum())} answered items average "
        f"{f3(answered.loc[('full', 'answered only'), 'faithfulness'])}.",
        f"4. **The LLM router is the best single change.** Against the keyword rules it raises "
        f"exact routes from {count(_rv(data, 'full', 'routing'), 27)} to "
        f"{count(_rv(data, DEFAULT_RETRIEVAL, 'routing'), 27)}, recall@5 from "
        f"{f3(_rv(data, 'full', 'R@5'))} to {f3(_rv(data, DEFAULT_RETRIEVAL, 'R@5'))} and cross "
        f"recall@10 from {f3(_rv(data, 'full', 'R@10', 'cross'))} to "
        f"{f3(_rv(data, DEFAULT_RETRIEVAL, 'R@10', 'cross'))}. It is the default since 6 Dec "
        "(one cached Gemini call per question, with the keyword router as fallback).",
        _routing_finding(data),
        f"6. **The reranker is the most useful required retrieval component:** "
        f"{d3(_rv(data, 'full', 'R@5') - _rv(data, 'hybrid+route', 'R@5'))} recall@5 and "
        f"{d3(_rv(data, 'full', 'MRR') - _rv(data, 'hybrid+route', 'MRR'))} MRR overall "
        f"({d3(_rv(data, 'full', 'MRR', 'simple') - _rv(data, 'hybrid+route', 'MRR', 'simple'))}"
        " MRR on simple questions).",
    ]


def _routing_finding(data: ReportData) -> str:
    cross_r5 = _rv(data, "full", "R@5", "cross") - _rv(data, "hybrid+rerank", "R@5", "cross")
    simple_r5 = _rv(data, "full", "R@5", "simple") - _rv(data, "hybrid+rerank", "R@5", "simple")
    coverage = _gv(data, "full", "coverage", "cross"), _gv(data, "no_routing", "coverage", "cross")
    return (
        f"5. **Routing helps the cross-spec questions** (judge-free, all items). Keyword routing "
        f"adds {d3(cross_r5)} cross recall@5 (T12), and with the LLM router the answers cover "
        f"{f3(coverage[0] - coverage[1])} more of the cross items' gold sections "
        f"({f3(coverage[0])} vs {f3(coverage[1])}, T13) at equal citation accuracy "
        f"({f3(_gv(data, 'full', 'accuracy'))}). The keyword rules cost {d3(simple_r5)} simple "
        f"recall@5: they send {len(over_routed(data, 'full'))} of 20 single-spec questions to "
        "both specs, and the per-spec balancing then gives half of the top k to the wrong spec."
    )


def _negative(data: ReportData) -> list[str]:
    paired_table = judge_paired(data)
    largest = paired_table["Δ (full − without)"].map(lambda s: abs(float(s))).max()
    gap = judge_check(data).set_index("metric").loc["factual corr. F1", "mean |Δ|"]
    by_type = judge_by_type(data).set_index(["config", "type"])
    reranker_items = ", ".join(
        sorted(_false_refusals(data, "full") - _false_refusals(data, "no_rerank"))
    )
    x01 = misses(data).set_index("id").loc["X-01", "R@5"]
    hybrid_r5 = _rv(data, "full", "R@5") - _rv(data, "dense+rerank+route", "R@5")
    hybrid_r10 = _rv(data, "full", "R@10") - _rv(data, "dense+rerank+route", "R@10")
    return [
        "### Negative findings",
        f"7. **Hybrid search adds {d3(hybrid_r5)} recall@5 once the reranker is on** "
        f"({f3(_rv(data, 'full', 'R@5'))} with and without BM25; {d3(hybrid_r10)} recall@10)."
        f" It only helps without the reranker (hybrid {f3(_rv(data, 'hybrid', 'R@5'))}"
        f" vs dense {f3(_rv(data, 'dense', 'R@5'))} recall@5). In the answers, dense-only has the"
        f" same citation accuracy ({f3(_gv(data, 'no_hybrid', 'accuracy'))}) and a higher cross "
        f"coverage ({f3(_gv(data, 'no_hybrid', 'coverage', 'cross'))} vs "
        f"{f3(_gv(data, 'full', 'coverage', 'cross'))}).",
        f"8. **The reranker barely changes the answers.** Without it, citation accuracy is "
        f"{f3(_gv(data, 'no_rerank', 'accuracy'))} vs {f3(_gv(data, 'full', 'accuracy'))} (one "
        f"item, {reranker_items}, which `full` refuses), and its cross MRR in retrieval is "
        f"{d3(_rv(data, 'full', 'MRR', 'cross') - _rv(data, 'hybrid+route', 'MRR', 'cross'))}. "
        "On RAGAS, removing hybrid search or the reranker moves no mean by more than "
        f"{largest:.3f} (paired, 27 items), less than the mean per-item gap between two judges "
        f"on the same answers ({gap:.3f} on F1, section 4.4).",
        f"9. **Cross-spec questions are the weak spot.** Default pipeline recall@5: "
        f"{f3(_rv(data, DEFAULT_RETRIEVAL, 'R@5', 'cross'))} cross vs "
        f"{f3(_rv(data, DEFAULT_RETRIEVAL, 'R@5', 'simple'))} simple; cross coverage "
        f"{f3(_gv(data, 'full', 'coverage', 'cross'))}; RAGAS context recall "
        f"{f3(by_type.loc[('full', 'cross'), 'context recall'])} cross vs "
        f"{f3(by_type.loc[('full', 'simple'), 'context recall'])} simple. X-01, the brief's own "
        f"registration example, has recall@5 {x01:.2f} (neither gold section in the top 5); the "
        "end-to-end registration call flow is specified in TS 23.502, which is not in the corpus.",
        f"10. **False refusals come from table-heavy sections.** `full` refuses "
        f"{', '.join(sorted(_false_refusals(data, 'full')))}: S23-06 asks for a row of the 5QI "
        "table (TS 23.501 §5.7.4), which is split over many chunks, and the 5QI 1 row is not "
        "among the 6 passages; S24-10 needs the information-element table of TS 24.501 §8.2.6.1, "
        "which is never retrieved. The generator refuses rather than guess, which the brief "
        "prefers to an invented answer, but retrieving table rows is the main gap.",
        _correctness_finding(data),
    ]


def _correctness_finding(data: ReportData) -> str:
    full_judge = data.judge[data.judge["config"] == "full"]
    zero = full_judge[full_judge["factual_correctness_f1"] == 0]
    f1 = single_judge_table(data).set_index("config").loc["full", "factual corr. F1"]
    return (
        f"11. **Correctness is weaker than faithfulness.** Factual correctness F1 is {f3(f1)} on "
        f"`full`; {len(zero)}/27 items score 0 ({_ids(zero)}), and "
        f"{int((zero['context_recall'] == 0).sum())} of them also have context recall 0: when the"
        " passages lack the reference facts, the answer is faithful but incomplete."
    )


def _extras(data: ReportData) -> list[str]:
    extra_refusals = _false_refusals(data, "cap1") - _false_refusals(data, "full")
    return [
        "### Extra configs (not required)",
        f"12. Query decomposition and parent expansion change nothing that matters (recall@5 "
        f"{f3(_rv(data, 'full+decompose', 'R@5'))} and {f3(_rv(data, 'full+parents', 'R@5'))}, "
        f"the same as `full`'s {f3(_rv(data, 'full', 'R@5'))}; decomposition keeps `full`'s "
        "citation accuracy, "
        f"{f3(_gv(data, 'decompose', 'accuracy'))}). One chunk per section (`cap1`) gives the "
        f"best citation accuracy, {f3(_gv(data, 'cap1', 'accuracy'))}, but one more false refusal"
        f" ({', '.join(sorted(extra_refusals))}). It stays off by default: its judged scores are "
        "mixed-judge (appendix A) and settle nothing.",
    ]


def analysis(data: ReportData) -> str:
    """The findings; every number is read from the data."""
    return "\n\n".join(["## 5. Analysis", *_what_works(data), *_negative(data), *_extras(data)])


def routing_note(data: ReportData) -> str:
    """The routers' error pattern, from the per-item routes."""
    return (
        f"The keyword router's errors are mostly over-routing: it sends "
        f"{len(over_routed(data, 'full'))} of the 20 single-spec questions to both specs (it never "
        "drops their spec, but balancing then gives half of the top k to the other spec), and it "
        f"drops a needed spec on {len(dropped_spec(data, 'full'))} cross items. The LLM router "
        f"drops no spec and over-routes {len(over_routed(data, DEFAULT_RETRIEVAL))} simple items."
    )


# --- report -------------------------------------------------------------------------------

INTRO = """# Results report: 3GPP 5G RAG chatbot

Generated by `uv run --group eval python -m evaluation.report` from the stored result files in
`results/` (no pipeline run, no API call). Every number below is read from those files:
`retrieval.csv` and `retrieval/*.jsonl` (T12), `generation.csv` and `answers/*.jsonl` (T13),
`ragas.csv` and `judges/*.jsonl` (T14). The per-step reports `retrieval.md`, `generation.md`
and `judge_comparison.md` hold the full detail.

## 1. Setup

- **Corpus:** 3GPP TS 23.501 V18.12.0 and TS 24.501 V18.14.0 (Release 18), 2,449 sections,
  7,689 chunks of at most 200 words.
- **Test set:** 30 English questions: 20 simple (10 per spec), 7 cross-spec, 3 out-of-corpus.
  Each in-corpus item has gold sections and a reference answer.
- **Default pipeline (`full`):** LLM spec router (Gemini), hybrid search (bge-m3 dense via
  Cloudflare Workers AI + BM25, fused by RRF k = 60, 30 candidates), bge-reranker-base
  cross-encoder, per-spec balancing, top 6 passages, strict prompt, generator
  `gemini-3.5-flash-lite` at temperature 0.
- **Ablations:** each required comparison removes one component from `full` (hybrid search,
  reranker, routing); the extra configs change one more option.

Headline numbers of the default pipeline:"""

RETRIEVAL_METHOD = (
    "Section-level metrics over the 27 in-corpus items (the out-of-corpus items have no gold "
    "section). The hits' section ids are deduplicated in rank order; a retrieved section matches "
    "a gold one if it is the same section or a descendant of it in the same spec. R@k = share of "
    "the gold sections found in the first k distinct sections (fractional for items with several "
    "gold sections); MRR@10 = 1 / rank of the first match. The grid was measured with the "
    "**keyword** router as its *route* setting, before the LLM router became the default; "
    "`full+llm_router` is the default pipeline. Best value per column in **bold**."
)

GENERATION_METHOD = (
    "Deterministic metrics, no LLM judge. A citation is **valid** when the cited section is one "
    "of the passages given to the generator; only valid citations count. **Accuracy** = share of "
    "the 27 in-corpus items with a valid citation of a gold section (a refusal is a miss); "
    "**coverage** = share of a cross item's gold sections validly cited (mean over the 7 cross "
    "items); **refusal acc** = share of the 3 out-of-corpus items answered with the exact "
    "refusal sentence; **false refusal** = share of in-corpus items refused; **words** = mean "
    "length of the non-refused answers; *citations* / *invalid* = totals over the 30 answers. "
    "`full` uses the LLM router. Best value per column in **bold**."
)

JUDGE_METHOD = (
    "RAGAS 0.4.4 metrics: **faithfulness** (share of the answer's claims supported by the "
    "passages), **factual correctness F1** (claims of the answer vs the reference answer) and "
    "**context recall** (share of the reference answer supported by the passages). Judge "
    f"`{MAIN_JUDGE}` at temperature 0 on the 27 in-corpus answers of each config; the 3 "
    "out-of-corpus items are scored by refusal accuracy only (section 3). In-corpus refusals are "
    "judged like any answer. The judge is a Gemini model, like the generator, so it may favour "
    "the generator's style; section 4.4 checks it against a judge from another model family."
)

ROUTING_JUDGE_NOTE = (
    "**Routing is not in the judged comparison.** The free daily judge quotas ran out before "
    f"`{MAIN_JUDGE}` could score `no_routing` completely, and the rest of its items were scored "
    "by other models, including the generator itself. Routing is therefore argued with the "
    "judge-free metrics on all items (sections 2 and 3, finding 5); the mixed-judge rows are in "
    "appendix A."
)

LIMITATIONS = """## 6. Limitations

- **Small test set.** 27 in-corpus items, 7 cross, 3 out-of-corpus: one item moves citation
  accuracy by 0.037 and a cross-only metric by 0.143. Most differences between configs are one or
  two items; no significance test was run.
- **One LLM judge, same family as the generator.** The main RAGAS table is judged by
  `gemini-3.1-flash-lite`; the generator is `gemini-3.5-flash-lite`. The non-Gemini cross-check
  (Groq `openai/gpt-oss-120b`) covers only 17 simple `full` items; the two judges agree on
  correctness and context recall but not item by item on faithfulness.
- **Incomplete judged ablations.** Free-tier quotas stopped the judge before `no_routing`,
  `cap1`, `decompose` and `paper_prompt` were scored by one model; those rows are mixed-judge
  (appendix A) or missing.
- **Gold labels by the authors.** The test set, gold sections and reference answers were written
  for this project by one team; the section-match rule credits descendants of a gold section but
  not its parent.
- **Tables.** pandoc flattens the specs' tables into text and long tables are split across
  chunks, so table-row questions (5QI values, message contents) are retrieved badly.
- **No TS 23.502.** End-to-end call flows are not in the corpus, which limits the cross-spec
  procedure questions (X-01).
- **The retrieval grid uses the keyword router.** It was measured before the LLM router became
  the default; the default pipeline appears as the `full+llm_router` row.
- **Embedding model.** bge-m3 is multilingual, not the English-only model the brief names
  (section 3.3 of the brief); it was kept because it is the cheapest embedding model per token on
  the Cloudflare free tier and the brief's own reference for embeddings.
- **Cloud models and free tiers.** Every model call goes to Cloudflare, Gemini or Groq; results
  are reproducible from the local disk cache, and a fresh run depends on the quotas of the day."""

REPRODUCE = """## Appendix B. Reproduce

From `backend/`, with the corpus built and indexed (see the README). Every script resumes and
every model call is cached under `data/cache/`, so a rerun costs nothing.

```powershell
uv run --group eval python -m evaluation.run_retrieval    # T12 -> results/retrieval.md, .csv
uv run --group eval python -m evaluation.run_generation   # T13 -> results/generation.md, .csv
uv run --group eval python -m evaluation.judges.ragas_judge --judge gemini-3.1-flash-lite `
  --fill-missing --max-requests 480                       # T14 (needs JUDGE keys, resumable)
uv run --group eval python -m evaluation.judges.compare   # T14 -> results/judge_comparison.md
uv run --group eval python -m evaluation.report           # T15 -> results/REPORT.md
```"""


def appendix(data: ReportData) -> str:
    """The mixed-judge RAGAS rows, with their judge mix (never presented as single-judge)."""
    rows = data.ragas[data.ragas["config"].isin(MIXED_JUDGE_CONFIGS)].rename(columns=RAGAS_LABELS)
    return "\n\n".join(
        [
            "## Appendix A. Mixed-judge RAGAS rows (not comparable)",
            "These configs were judged by **different models per item**, including "
            "`gemini-3.5-flash-lite`, the generator itself (*self-eval*: the strongest form of "
            "self-preference bias). `decompose` is also incomplete. Their means mix judges and "
            "item subsets, so they are **not** compared with the main table and support no "
            "conclusion; `paper_prompt` was not judged.",
            markdown_table(rows.rename(columns={"judges": "judges (items)"})),
        ]
    )


def render_report(data: ReportData) -> str:
    """The whole REPORT.md."""
    sections: Sequence[Callable[[ReportData], str] | str] = [
        INTRO,
        lambda d: markdown_table(headline(d)),
        retrieval_section,
        generation_section,
        judge_section,
        analysis,
        LIMITATIONS,
        appendix,
        REPRODUCE,
    ]
    return "\n\n".join(s if isinstance(s, str) else s(data) for s in sections) + "\n"


def main() -> None:
    """Write results/REPORT.md from the stored results."""
    sys.stdout.reconfigure(encoding="utf-8")
    text = render_report(load_report_data(RESULTS_DIR))
    path = RESULTS_DIR / "REPORT.md"
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
