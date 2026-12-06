"""Experiment records: the jsonl contracts that reports and judges read (never the pipeline)."""

from typing import Self

from pydantic import BaseModel

from evaluation.metrics import (
    MRR_CUTOFF,
    RECALL_KS,
    ranked_sections,
    recall_at_k,
    reciprocal_rank,
    routing_correct,
)
from evaluation.testset import TestItem
from spec_rag.schemas import RetrievalResult, Spec


class RetrievalRecord(BaseModel):
    """One (config, item) retrieval outcome with its section-level metrics."""

    config: str
    id: str
    type: str
    specs: list[Spec]
    gold_sections: list[str]
    ranked_sections: list[str]  # deduped section ids, rank order
    route: list[Spec] | None
    sub_queries: list[str]
    recall: dict[int, float]  # k -> recall@k, for k in RECALL_KS
    rr: float  # reciprocal rank, cutoff MRR_CUTOFF
    routing_correct: bool | None  # None when no router ran

    @classmethod
    def from_result(cls, config: str, item: TestItem, result: RetrievalResult) -> Self:
        """Score one retrieval result against the item's gold sections."""
        ranked = ranked_sections(result.hits)
        return cls(
            config=config,
            id=item.id,
            type=item.type,
            specs=item.specs,
            gold_sections=item.gold_sections,
            ranked_sections=ranked,
            route=result.route,
            sub_queries=result.sub_queries,
            recall={k: recall_at_k(ranked, item.gold_sections, k) for k in RECALL_KS},
            rr=reciprocal_rank(ranked, item.gold_sections, MRR_CUTOFF),
            routing_correct=routing_correct(result.route, item.specs),
        )
