"""Evaluation metrics: pure functions (no I/O, no pipeline), plus separate aggregation steps.

Retrieval metrics are section-level: a retrieved section matches a gold section when it is the
same section or a descendant of it in the same spec (`schemas.section_matches`). The citation
metrics of the generation evaluation use the same rule for cited sections.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from spec_rag.schemas import Hit, section_matches

if TYPE_CHECKING:
    import pandas

    from evaluation.records import AnswerRecord, RetrievalRecord

Rec = TypeVar("Rec", bound=Any)  # RetrievalRecord or AnswerRecord (fields: config, type)

RECALL_KS: tuple[int, ...] = (1, 3, 5, 10)
MRR_CUTOFF = 10
ALL = "all"  # the `type` value of the overall rows in `summarise`


def ranked_sections(hits: Sequence[Hit]) -> list[str]:
    """Section ids of the hits in rank order, each kept once (at its best rank)."""
    ordered = sorted(hits, key=lambda hit: hit.rank)
    return list(dict.fromkeys(hit.chunk.section_id for hit in ordered))


def _found(ranked: Sequence[str], gold: str) -> bool:
    return any(section_matches(section, gold) for section in ranked)


def recall_at_k(ranked: Sequence[str], gold: Sequence[str], k: int) -> float:
    """Share of the gold sections matched by one of the first k ranked sections."""
    if not gold:
        raise ValueError("recall is undefined without gold sections")
    top = ranked[:k]
    return sum(_found(top, g) for g in gold) / len(gold)


def reciprocal_rank(ranked: Sequence[str], gold: Sequence[str], cutoff: int = MRR_CUTOFF) -> float:
    """1 / rank of the first ranked section matching any gold section (0 beyond the cutoff)."""
    for rank, section in enumerate(ranked[:cutoff], start=1):
        if any(section_matches(section, g) for g in gold):
            return 1 / rank
    return 0.0


def routing_correct(route: Sequence[str] | None, specs: Sequence[str]) -> bool | None:
    """Whether the router picked exactly the item's specs; None when no router ran."""
    if route is None:
        return None
    return set(route) == set(specs)


def routing_covers(route: Sequence[str] | None, specs: Sequence[str]) -> bool:
    """Whether the search kept every spec of the item (no router = every spec kept)."""
    return route is None or set(specs) <= set(route)


def _row(config: str, kind: str, records: Sequence[RetrievalRecord]) -> dict[str, object]:
    routed = [r.routing_correct for r in records if r.routing_correct is not None]
    row: dict[str, object] = {"config": config, "type": kind, "n": len(records)}
    for k in RECALL_KS:
        row[f"R@{k}"] = sum(r.recall[k] for r in records) / len(records)
    row["MRR"] = sum(r.rr for r in records) / len(records)
    row["routing"] = sum(routed) / len(routed) if routed else None
    return row


def _per_config(
    records: Sequence[Rec], row: Callable[[str, str, Sequence[Rec]], dict[str, object]]
) -> pandas.DataFrame:
    """One overall row (type "all") per config, then one per question type, in input order."""
    import pandas  # eval dependency group; the metric functions don't need it

    by_config: dict[str, list[Rec]] = {}
    for record in records:
        by_config.setdefault(record.config, []).append(record)
    rows = []
    for config, group in by_config.items():
        rows.append(row(config, ALL, group))
        for kind in dict.fromkeys(r.type for r in group):
            rows.append(row(config, kind, [r for r in group if r.type == kind]))
    return pandas.DataFrame(rows)


def summarise(records: Sequence[RetrievalRecord]) -> pandas.DataFrame:
    """Mean metrics per config: one overall row (type "all"), then one row per question type."""
    return _per_config(records, _row)


# --- Generation (T13): deterministic citation and refusal metrics -----------------------------

OOC = "ooc"  # the `type` of out-of-corpus items (expected answer: the refusal)


def citation_validity(citations: Sequence[str], invalid: Sequence[str]) -> float | None:
    """Share of the cited sections that were among the provided passages; None if none cited."""
    if not citations:
        return None
    return 1 - len(invalid) / len(citations)


def valid_citations(citations: Sequence[str], invalid: Sequence[str]) -> list[str]:
    """The cited sections that were among the provided passages, in citation order."""
    return [c for c in citations if c not in set(invalid)]


def citation_accuracy(citations: Sequence[str], gold: Sequence[str]) -> bool:
    """Whether at least one cited section matches a gold section (descendants count)."""
    return any(_found(citations, g) for g in gold)


def citation_coverage(citations: Sequence[str], gold: Sequence[str]) -> float:
    """Share of the gold sections matched by at least one cited section."""
    if not gold:
        raise ValueError("coverage is undefined without gold sections")
    return sum(_found(citations, g) for g in gold) / len(gold)


def answer_words(answer: str) -> int:
    """Answer length in whitespace-separated words."""
    return len(answer.split())


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _generation_row(config: str, kind: str, records: Sequence[AnswerRecord]) -> dict[str, object]:
    """Citation metrics use only the valid citations: a citation outside the passages is wrong."""
    in_corpus = [r for r in records if r.type != OOC]
    cross = [r for r in in_corpus if r.type == "cross"]
    ooc = [r for r in records if r.type == OOC]
    answered = [r for r in records if not r.refused]
    valid = {r.id: valid_citations(r.citations, r.invalid_citations) for r in records}
    validity = [citation_validity(r.citations, r.invalid_citations) for r in records]
    return {
        "config": config,
        "type": kind,
        "n": len(records),
        "validity": _mean([v for v in validity if v is not None]),
        "any invalid": _mean([bool(r.invalid_citations) for r in records]),
        "accuracy": _mean([citation_accuracy(valid[r.id], r.gold_sections) for r in in_corpus]),
        "coverage": _mean([citation_coverage(valid[r.id], r.gold_sections) for r in cross]),
        "refusal acc": _mean([r.refused for r in ooc]),
        "false refusal": _mean([r.refused for r in in_corpus]),
        "words": _mean([answer_words(r.answer) for r in answered]),
    }


def summarise_generation(records: Sequence[AnswerRecord]) -> pandas.DataFrame:
    """Generation metrics per config: one overall row (type "all"), then one per question type.

    validity: mean over the answers that cite something; any invalid: share of answers with
    at least one invalid citation; accuracy: share of in-corpus items with a valid citation of a
    gold section (refusals count as misses); coverage: mean share of gold sections validly cited
    (cross items); refusal acc: share of ooc items refused; false refusal: share of in-corpus
    items refused; words: mean length of the non-refused answers. None = no item to average.
    """
    return _per_config(records, _generation_row)
