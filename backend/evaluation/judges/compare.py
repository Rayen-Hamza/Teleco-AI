"""Judge report (T14): RAGAS per judge LLM and how far the judges agree.

Works only on stored `JudgeScore`s (framework-agnostic) and makes no judge call. Score files are
`results/judges/ragas_<judge>_<config>.jsonl`; every judge found there gets its own subsection.
Rule: every comparison between configs is computed with ONE judge; judges are only compared with
each other on the same answers (section 2). Writes `results/ragas.csv` (one row per judge ×
config) and `results/judge_comparison.md`. RAGChecker is out of scope (user decision, 6 Dec).

Run (from backend/): uv run --group eval python -m evaluation.judges.compare
"""

import json
import sys
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path

import pandas

from evaluation.judges.base import (
    ANSWERS_DIR,
    CONFIGS,
    RESULTS_DIR,
    SCORES_DIR,
    JudgeRecord,
    answers_path,
    judged,
    load_records,
    load_scores,
    meta_path,
    scores_path,
)
from evaluation.judges.env import GENERATOR_JUDGES, PRESETS
from evaluation.tables import markdown_table

Records = Mapping[str, Sequence[JudgeRecord]]

RAGAS_METRICS = ("faithfulness", "factual_correctness_f1", "context_recall")
RAGAS_LABELS = {
    "faithfulness": "faithfulness",
    "factual_correctness_f1": "factual corr. F1",
    "context_recall": "context recall",
}
SAME_METRICS = tuple((RAGAS_LABELS[m], m, m) for m in RAGAS_METRICS)
COMPONENT = {"no_hybrid": "hybrid search", "no_rerank": "reranker", "no_routing": "routing"}


# --- loading ------------------------------------------------------------------------------


def score_frame(
    run: str, configs: Sequence[str], scores_dir: Path = SCORES_DIR
) -> pandas.DataFrame:
    """One row per stored score of `run` (e.g. "ragas_groq"): config, id, cost, metrics."""
    rows = [
        {"config": c, "id": s.id, "calls": s.calls, "tokens": s.tokens, "seconds": s.seconds}
        | s.metrics
        for c in configs
        for s in load_scores(scores_path(run, c, scores_dir)).values()
    ]
    return pandas.DataFrame(rows or None, columns=None if rows else ["config", "id", "calls"])


def find_judges(scores_dir: Path = SCORES_DIR) -> list[str]:
    """Judges with at least one `ragas_<judge>_<config>.jsonl`, presets order first."""
    found = set()
    for path in scores_dir.glob("ragas_*.jsonl"):
        stem = path.stem[len("ragas_") :]
        for config in CONFIGS:
            if stem.endswith(f"_{config}") and path.stat().st_size:
                found.add(stem[: -len(config) - 1])
    order = {name: i for i, name in enumerate(PRESETS)}
    return sorted(found, key=lambda j: (order.get(j, len(order)), j))


def load_all_records(answers_dir: Path = ANSWERS_DIR) -> dict[str, list[JudgeRecord]]:
    """The judged (in-corpus) records of every generation config that has an answer file."""
    return {
        config: judged(load_records(answers_path(config, answers_dir)))
        for config in CONFIGS
        if answers_path(config, answers_dir).exists()
    }


# --- tables -------------------------------------------------------------------------------


def summarise(
    frame: pandas.DataFrame, metrics: Sequence[str], records: Records
) -> pandas.DataFrame:
    """Per config: items scored / in-corpus items, metric means (over defined values), refusals."""
    rows = []
    for config, recs in records.items():
        scored = frame[frame["config"] == config] if len(frame) else frame
        if not len(scored):
            continue
        ids = set(scored["id"])
        row: dict[str, object] = {"config": config, "n": f"{len(scored)}/{len(recs)}"}
        row |= {m: scored[m].mean() if m in scored else None for m in metrics}
        row["refused"] = sum(r.refused for r in recs if r.id in ids)
        rows.append(row)
    return pandas.DataFrame(rows)


def paired(frame: pandas.DataFrame, a: str, b: str, metrics: Sequence[str]) -> pandas.DataFrame:
    """Config `a` vs `b` on the items both have scored: means, Δ (a − b), wins/losses/ties of a."""
    left = frame[frame["config"] == a].set_index("id")
    right = frame[frame["config"] == b].set_index("id")
    rows = []
    for metric in metrics:
        both = pandas.concat([left[metric], right[metric]], axis=1, keys=[a, b]).dropna()
        diff = both[a] - both[b]
        rows.append(
            {
                "metric": metric,
                "n": len(both),
                a: both[a].mean(),
                b: both[b].mean(),
                "Δ": diff.mean(),
                f"{a} better": int((diff > 1e-9).sum()),
                f"{b} better": int((diff < -1e-9).sum()),
                "tie": int((diff.abs() <= 1e-9).sum()),
            }
        )
    return pandas.DataFrame(rows)


def _joined(a: pandas.DataFrame, b: pandas.DataFrame, config: str) -> pandas.DataFrame:
    """Items of `config` scored in both frames; columns prefixed "a_" and "b_"."""
    if not len(a) or not len(b):
        return pandas.DataFrame()
    left = a[a["config"] == config].set_index("id").add_prefix("a_")
    right = b[b["config"] == config].set_index("id").add_prefix("b_")
    return left.join(right, how="inner")


def agreement(
    a: pandas.DataFrame,
    b: pandas.DataFrame,
    config: str,
    pairs: Sequence[tuple[str, str, str]],
    labels: tuple[str, str],
) -> pandas.DataFrame:
    """Per metric pair: n, both means, mean Δ (b − a), mean |Δ|, Pearson and Spearman per item."""
    joined = _joined(a, b, config)
    rows = []
    for label, metric_a, metric_b in pairs:
        if f"a_{metric_a}" not in joined or f"b_{metric_b}" not in joined:
            continue
        pair = joined[[f"a_{metric_a}", f"b_{metric_b}"]].dropna()
        x, y = pair.iloc[:, 0], pair.iloc[:, 1]
        rows.append(
            {
                "metric": label,
                "n": len(pair),
                f"{labels[0]} mean": x.mean(),
                f"{labels[1]} mean": y.mean(),
                f"mean Δ ({labels[1]} − {labels[0]})": (y - x).mean(),
                "mean |Δ|": (y - x).abs().mean(),
                "pearson": x.corr(y) if len(pair) > 2 else None,
                "spearman": x.rank().corr(y.rank()) if len(pair) > 2 else None,
            }
        )
    return pandas.DataFrame(rows)


def judge_agreement(
    frames: Mapping[str, pandas.DataFrame], config: str = "full"
) -> pandas.DataFrame:
    """Every pair of judges on the `config` items both scored: per metric n, mean Δ, |Δ|, r."""
    rows = []
    for a, b in combinations(frames, 2):
        table = agreement(frames[a], frames[b], config, SAME_METRICS, (a, b))
        for row in table.to_dict("records"):
            rows.append(
                {
                    "judge A": a,
                    "judge B": b,
                    "metric": row["metric"],
                    "n": row["n"],
                    "A mean": row[f"{a} mean"],
                    "B mean": row[f"{b} mean"],
                    "mean Δ (B − A)": row[f"mean Δ ({b} − {a})"],
                    "mean |Δ|": row["mean |Δ|"],
                    "pearson": row["pearson"],
                }
            )
    return pandas.DataFrame(rows)


def disagreements(
    a: pandas.DataFrame,
    b: pandas.DataFrame,
    config: str,
    records: Sequence[JudgeRecord],
    labels: tuple[str, str],
    top: int = 3,
) -> pandas.DataFrame:
    """The `top` (item, metric) pairs where two judges' RAGAS scores differ most."""
    joined = _joined(a, b, config)
    by_id = {r.id: r for r in records}
    rows = []
    for label, metric_a, metric_b in SAME_METRICS:
        for item_id, row in joined.iterrows():
            x, y = row.get(f"a_{metric_a}"), row.get(f"b_{metric_b}")
            if pandas.notna(x) and pandas.notna(y):
                rec = by_id[item_id]
                rows.append(
                    {
                        "id": item_id,
                        "metric": label,
                        labels[0]: x,
                        labels[1]: y,
                        "|Δ|": abs(x - y),
                        "refused": "✓" if rec.refused else "",
                        "question": _short(rec.question),
                    }
                )
    frame = pandas.DataFrame(rows)
    if not len(frame):
        return frame
    return frame.sort_values(["|Δ|", "id"], ascending=[False, True]).head(top)


def cost(frames: Mapping[str, pandas.DataFrame]) -> pandas.DataFrame:
    """Measured cost per judge run: items, calls and tokens per item (uncached items), runtime."""
    rows = []
    for name, frame in frames.items():
        if not len(frame):
            continue
        fresh = frame[frame["calls"].fillna(0) > 0]
        tokens = fresh["tokens"].dropna() if "tokens" in fresh else pandas.Series(dtype=float)
        rows.append(
            {
                "judge run": name,
                "items scored": len(frame),
                "calls / item": fresh["calls"].mean() if len(fresh) else None,
                "tokens / item": tokens.mean() if len(tokens) else None,
                "s / item": fresh["seconds"].mean() if len(fresh) else None,
                "total calls": int(frame["calls"].fillna(0).sum()),
                "total tokens": int(tokens.sum()) if len(tokens) else None,
                "total runtime (min)": frame["seconds"].fillna(0).sum() / 60,
            }
        )
    return pandas.DataFrame(rows)


def coverage(frames: Mapping[str, pandas.DataFrame], records: Records) -> pandas.DataFrame:
    """Config × judge: items each judge scored, and items scored by any judge ("–" when none)."""
    rows = []
    for config, recs in records.items():
        row: dict[str, object] = {"config": config}
        scored: set[str] = set()
        for judge, frame in frames.items():
            ids = set(frame.loc[frame["config"] == config, "id"]) if len(frame) else set()
            row[judge] = len(ids) or "–"
            scored |= ids
        row["any judge"] = f"{len(scored)}/{len(recs)}"
        rows.append(row)
    return pandas.DataFrame(rows)


def merged(frames: Mapping[str, pandas.DataFrame]) -> pandas.DataFrame:
    """One score per (config, item): the first judge in `frames` order that scored it."""
    parts = [f.assign(judge=j) for j, f in frames.items() if len(f)]
    if not parts:
        return pandas.DataFrame(columns=["config", "id", "judge"])
    return pandas.concat(parts).drop_duplicates(["config", "id"], keep="first")


def judge_mix(frame: pandas.DataFrame, records: Records) -> pandas.DataFrame:
    """The merged summary per config plus which judges produced its items."""
    summary = summarise(frame, RAGAS_METRICS, records)
    if not len(summary):
        return summary
    mix = {
        config: ", ".join(f"{_label(j)} {n}" for j, n in group["judge"].value_counts().items())
        for config, group in frame.groupby("config")
    }
    return summary.assign(judges=summary["config"].map(mix))


def _label(judge: str) -> str:
    """The judge name, flagged when it is the generator judging its own answers."""
    return f"{judge} (self-eval)" if judge in GENERATOR_JUDGES else judge


def _short(text: str, limit: int = 70) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _meta(run: str, scores_dir: Path) -> str:
    path = meta_path(run, scores_dir)
    if not path.exists():
        return f"`{run}`: no meta"
    info = json.loads(path.read_text(encoding="utf-8"))
    return f"`{run}`: {info['framework']}; judge `{info['model']}` ({info['llm_client']})"


def _complete(frames: Mapping[str, pandas.DataFrame], records: Records) -> bool:
    """True when some judge scored every config completely."""
    for frame in frames.values():
        counts = frame["config"].value_counts() if len(frame) else {}
        if all(counts.get(c, 0) == len(r) for c, r in records.items()):
            return True
    return False


# --- report -------------------------------------------------------------------------------

INTRO = (
    "Generated by `uv run --group eval python -m evaluation.judges.compare` from the per-item "
    "scores in `results/judges/` (no judge call). The judges score the 27 in-corpus items of each "
    "config's `AnswerRecord`s. The 3 out-of-corpus items expect the refusal sentence, so "
    "faithfulness and correctness are undefined for them: they are scored only by refusal accuracy "
    "(T13, `results/generation.md`). In-corpus refusals are scored like any other answer (column "
    "*refused*). A metric undefined for an item (NaN) is left out of its mean; a missing score is "
    "never filled in. RAGChecker is out of scope (user decision); every table is RAGAS.\n\n"
    "**Which judge scored what.** The free daily quotas of the judge models ran out at different "
    "points, so §0 combines judges: each (config, item) is scored once, by the first judge in "
    "this order that scored it: " + ", ".join(f"`{p}`" for p in PRESETS) + ". "
    "**The §0 means mix judges for the configs completed today, which the user accepted to "
    "finish the evaluation within quota;** the *judges* column and the coverage table say which "
    "judge scored how many items. §1 keeps one judge per table (config comparisons within one "
    "judge only), and §2 compares the judges with each other on the same `full` answers."
)
SELF_PREFERENCE_NOTE = (
    "**Judge bias.** The generator is `gemini-3.5-flash-lite`. Every judge here except Groq's "
    "`openai/gpt-oss-120b` is a Gemini model of the same family, so it may prefer answers in its "
    "own style (self-preference). Items marked *(self-eval)* were judged by the generator itself, "
    "on the user's instruction, to finish the evaluation within quota: the strongest form of "
    "this bias. §2 shows how far the Gemini judges depart from the non-Gemini one on the same "
    "answers."
)
QUOTA_NOTE = (
    "**Partial run.** The judges' free-tier quotas ran out before every planned item was scored "
    "(see the coverage table). Unscored items resume with the same commands at no extra cost: "
    "scored items are skipped and every LLM call already made is cached (`data/cache/judges/`)."
)


def _paired_tables(frame: pandas.DataFrame) -> list[str]:
    """`full` vs every other config this judge scored (Δ = full − other)."""
    lines = []
    scored = set(frame["config"])
    for other in [c for c in CONFIGS if c != "full" and c in scored and "full" in scored]:
        what = COMPONENT.get(other, "extra config")
        title = f"#### `full` vs `{other}` ({what}; same items; Δ = full − {other})"
        lines += [title, "", markdown_table(paired(frame, "full", other, RAGAS_METRICS)), ""]
    return lines


def _merged_section(frames: Mapping[str, pandas.DataFrame], records: Records) -> list[str]:
    frame = merged(frames)
    lines = ["## 0. Final RAGAS table (judges mixed per item, see the *judges* column)", ""]
    if not len(frame):
        return lines + ["No RAGAS score is stored.", ""]
    table = judge_mix(frame, records).rename(columns=RAGAS_LABELS)
    lines += [markdown_table(table, best=list(RAGAS_LABELS.values())), ""]
    for other in [c for c in COMPONENT if c in set(frame["config"])]:
        title = (
            f"#### `full` vs `{other}` ({COMPONENT[other]}; items both have; Δ = full − {other})"
        )
        lines += [title, "", markdown_table(paired(frame, "full", other, RAGAS_METRICS)), ""]
    return lines


def _ragas_section(frames: Mapping[str, pandas.DataFrame], records: Records) -> list[str]:
    lines = ["## 1. RAGAS per judge and config", ""]
    for judge, frame in frames.items():
        summary = summarise(frame, RAGAS_METRICS, records).rename(columns=RAGAS_LABELS)
        lines += [
            f"### Judge `{judge}`",
            "",
            markdown_table(summary, best=list(RAGAS_LABELS.values())),
            "",
        ]
        lines += _paired_tables(frame)
    return lines if frames else lines + ["No RAGAS score is stored.", ""]


def _judges_section(frames: Mapping[str, pandas.DataFrame], records: Records) -> list[str]:
    lines = ["## 2. Judge agreement on `full` (RAGAS, same answers)", ""]
    on_full = {j: f for j, f in frames.items() if len(f) and "full" in set(f["config"])}
    if len(on_full) < 2:
        return lines + ["Not available: fewer than two judges scored `full`.", ""]
    lines += [
        "Each judge's means over the `full` items it scored:",
        "",
        markdown_table(summarise_judges(on_full, records["full"])),
        "",
        "Every pair of judges on the items both scored (Δ = B − A):",
        "",
        markdown_table(judge_agreement(on_full)),
        "",
    ]
    for (a, fa), (b, fb) in combinations(on_full.items(), 2):
        top = disagreements(fa, fb, "full", records["full"], (a, b))
        if len(_joined(fa, fb, "full")) > 2 and len(top):
            lines += [f"Largest `{a}` vs `{b}` disagreements:", "", markdown_table(top), ""]
    return lines


def summarise_judges(
    frames: Mapping[str, pandas.DataFrame], records: Sequence[JudgeRecord]
) -> pandas.DataFrame:
    """One row per judge: n scored on `full` and its RAGAS means there."""
    rows = []
    for judge, frame in frames.items():
        full = frame[frame["config"] == "full"]
        rows.append(
            {"judge": judge, "n": f"{len(full)}/{len(records)}"}
            | {RAGAS_LABELS[m]: full[m].mean() for m in RAGAS_METRICS}
        )
    return pandas.DataFrame(rows)


def render_report(records: Records, scores_dir: Path = SCORES_DIR) -> tuple[str, pandas.DataFrame]:
    """The markdown report plus the final (merged-judge) RAGAS summary per config (csv)."""
    configs = list(records)
    frames = {j: score_frame(f"ragas_{j}", configs, scores_dir) for j in find_judges(scores_dir)}
    runs = {f"ragas_{j}": frame for j, frame in frames.items()}
    lines = [
        "# LLM-judge evaluation (T14): RAGAS with several judge LLMs",
        "",
        INTRO,
        "",
        *(f"- {_meta(run, scores_dir)}" for run in runs),
        "",
        SELF_PREFERENCE_NOTE,
        "",
        *([] if _complete(runs, records) else [QUOTA_NOTE, ""]),
        "## Coverage (items scored per config and judge)",
        "",
        markdown_table(coverage(frames, records)) if frames else "No judge run yet.",
        "",
        *_merged_section(frames, records),
        *_ragas_section(frames, records),
        *_judges_section(frames, records),
        "## 3. Cost (measured; calls and tokens per item over uncached items)",
        "",
        markdown_table(cost(runs), digits=1) if runs else "No judge run yet.",
        "",
    ]
    summary = judge_mix(merged(frames), records) if frames else pandas.DataFrame()
    return "\n".join(lines), summary


def main() -> None:
    report, summary = render_report(load_all_records())
    (RESULTS_DIR / "judge_comparison.md").write_text(report, encoding="utf-8")
    path = RESULTS_DIR / "ragas.csv"
    if len(summary):  # the final (merged) table, with the judges of each config
        summary.to_csv(path, index=False, float_format="%.4f")
    else:
        path.unlink(missing_ok=True)
    (RESULTS_DIR / "ragchecker.csv").unlink(missing_ok=True)  # RAGChecker is out of scope
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles: cp1252, no Δ
    print(report)


if __name__ == "__main__":
    main()
