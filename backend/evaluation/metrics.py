"""Evaluation metrics: pure functions (no I/O, no pipeline), plus a separate aggregation step.

Retrieval metrics are section-level: a retrieved section matches a gold section when it is the
same section or a descendant of it in the same spec (`schemas.section_matches`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from spec_rag.schemas import Hit, section_matches

if TYPE_CHECKING:
    import pandas

    from evaluation.records import RetrievalRecord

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


def summarise(records: Sequence[RetrievalRecord]) -> pandas.DataFrame:
    """Mean metrics per config: one overall row (type "all"), then one row per question type."""
    import pandas  # eval dependency group; the metric functions above don't need it

    by_config: dict[str, list[RetrievalRecord]] = {}
    for record in records:
        by_config.setdefault(record.config, []).append(record)
    rows = []
    for config, group in by_config.items():
        rows.append(_row(config, ALL, group))
        for kind in dict.fromkeys(r.type for r in group):
            rows.append(_row(config, kind, [r for r in group if r.type == kind]))
    return pandas.DataFrame(rows)
