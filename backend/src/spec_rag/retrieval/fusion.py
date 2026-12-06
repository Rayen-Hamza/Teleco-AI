"""Rank fusion of several candidate rankings."""

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(id) = Σ 1/(k + rank). Best first; ties keep first-seen order.

    Replaces the weighted sum of normalised scores used in Teleco-HIRAG's hybrid retriever.
    BM25 scores (raw Okapi, ~10-14) and cosine similarities (~0.6) live on unrelated scales,
    so any score-based weighting needs per-query normalisation and a tuned weight. RRF uses
    ranks only: no normalisation, no weight to tune, and it fuses any number of lists the same
    way (sources × spec groups × sub-queries). k=60 is the value from Cormack et al. (2009).
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


def round_robin(groups: Sequence[Sequence[T]]) -> list[T]:
    """Interleave lists: the first of each, then the second of each, …; short lists drop out."""
    return [
        group[i]
        for i in range(max(map(len, groups), default=0))
        for group in groups
        if i < len(group)
    ]


def cap_per_group(items: Sequence[T], key: Callable[[T], str], cap: int | None) -> list[T]:
    """Keep at most `cap` items per key, in order (the best ones when `items` is ranked).

    `cap=None` keeps everything. Used to cap chunks per section so a long section matching the
    question's wording cannot fill the whole top k.
    """
    if cap is None:
        return list(items)
    seen: dict[str, int] = {}
    kept = []
    for item in items:
        group = key(item)
        if seen.get(group, 0) < cap:
            seen[group] = seen.get(group, 0) + 1
            kept.append(item)
    return kept
