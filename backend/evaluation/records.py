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
from spec_rag.schemas import AnswerResult, Chunk, RetrievalResult, Spec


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


class ContextPassage(BaseModel):
    """One passage the generator read, as the judges see it."""

    label: str  # citation label, e.g. "[TS 24.501 §5.5.1.2.4]"
    section_id: str  # "24.501:5.5.1.2.4"
    text: str  # the exact block given to the LLM: label, title, breadcrumb, body


def _passage(chunk: Chunk) -> ContextPassage:
    return ContextPassage(label=chunk.label, section_id=chunk.section_id, text=chunk.embed_text)


class AnswerRecord(BaseModel):
    """One (config, item) answer: everything the deterministic metrics and the judges need.

    The judges (T14) read these records only, so they never import or call the pipeline.
    """

    config: str
    id: str
    type: str
    specs: list[Spec]
    question: str
    reference_answer: str
    gold_sections: list[str]
    answer: str
    refused: bool
    citations: list[str]  # normalised section ids, first-appearance order
    invalid_citations: list[str]  # cited but not among the provided passages
    route: list[Spec] | None
    sub_queries: list[str]
    contexts: list[ContextPassage]  # the passages in rank order (the hits' order, never re-sorted)

    @classmethod
    def from_result(cls, config: str, item: TestItem, result: AnswerResult) -> Self:
        """Pair one pipeline answer with its test item."""
        return cls(
            config=config,
            id=item.id,
            type=item.type,
            specs=item.specs,
            question=item.question,
            reference_answer=item.reference_answer,
            gold_sections=item.gold_sections,
            answer=result.answer,
            refused=result.refused,
            citations=result.citations,
            invalid_citations=result.invalid_citations,
            route=result.route,
            sub_queries=result.sub_queries,
            contexts=[_passage(hit.chunk) for hit in result.hits],
        )
