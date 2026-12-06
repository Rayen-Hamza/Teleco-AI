"""Retriever: sequences the retrieval stages; every variant is a strategy picked by key."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from spec_rag.ports import Ranking, Reranker
from spec_rag.retrieval.expander import ChunkLookup, expand_parents
from spec_rag.retrieval.fusion import cap_per_group, round_robin, rrf
from spec_rag.retrieval.rewriters import QueryRewriter
from spec_rag.retrieval.routers import Router
from spec_rag.retrieval.sources import CandidateSource, SourceName
from spec_rag.schemas import Hit, PipelineConfig, RetrievalResult, RouterName, SearchMode, Spec

Stage = Literal["dense", "bm25", "fused", "rerank", "parent"]


@dataclass(frozen=True)
class _SourceRanking:
    """One source's ranking for one (sub-query, spec group) pair."""

    source: SourceName
    ranking: Ranking


@dataclass(frozen=True)
class _Candidate:
    """A chunk id with the score and stage that currently place it."""

    chunk_id: str
    score: float
    stage: Stage


class Retriever:
    """Rewrite → route → search → fuse → (expand) → (rerank) → (cap/section) → balance → top-k."""

    def __init__(
        self,
        store: ChunkLookup,
        sources: Mapping[SearchMode, Sequence[CandidateSource]],
        routers: Mapping[RouterName, Router],
        rewriters: Mapping[bool, QueryRewriter],
        reranker: Reranker,
    ) -> None:
        self._store = store
        self._sources = sources
        self._routers = routers
        self._rewriters = rewriters
        self._reranker = reranker

    def retrieve(self, question: str, cfg: PipelineConfig) -> RetrievalResult:
        """Return the top `cfg.k` hits for the question, with its route and sub-queries."""
        sub_queries = self._rewrite(question, cfg)
        route = self._route(question, cfg)
        rankings = self._collect_rankings(sub_queries, route, cfg)
        candidates = self._fuse(rankings, cfg)
        candidates = self._expand(candidates, cfg)
        candidates = self._rerank(question, candidates, cfg)
        candidates = self._cap(candidates, cfg)
        candidates = self._balance(candidates, route)
        return RetrievalResult(
            hits=self._to_hits(candidates, cfg), route=route, sub_queries=sub_queries
        )

    def _rewrite(self, question: str, cfg: PipelineConfig) -> list[str]:
        return self._rewriters[cfg.decompose].rewrite(question)

    def _route(self, question: str, cfg: PipelineConfig) -> list[Spec] | None:
        return self._routers[cfg.router].route(question)

    def _collect_rankings(
        self, sub_queries: Sequence[str], route: list[Spec] | None, cfg: PipelineConfig
    ) -> list[_SourceRanking]:
        """One ranking per sub-query × spec group × source; a route gives one group per spec."""
        groups: list[list[Spec] | None] = [[spec] for spec in route] if route else [None]
        return [
            _SourceRanking(source.name, source.search(query, cfg.candidates, group))
            for query in sub_queries
            for group in groups
            for source in self._sources[cfg.search]
        ]

    def _fuse(self, rankings: Sequence[_SourceRanking], cfg: PipelineConfig) -> list[_Candidate]:
        """RRF over several rankings; a single ranking keeps its source's own scores."""
        if len(rankings) == 1:
            [only] = rankings
            pairs, stage = only.ranking, only.source
        else:
            pairs, stage = rrf([[cid for cid, _ in r.ranking] for r in rankings]), "fused"
        return [_Candidate(cid, score, stage) for cid, score in pairs[: cfg.candidates]]

    def _expand(self, candidates: list[_Candidate], cfg: PipelineConfig) -> list[_Candidate]:
        """Insert parent chunks after their children; a parent takes its child's score."""
        if not cfg.expand_parents:
            return candidates
        by_id = {c.chunk_id: c for c in candidates}
        expanded: list[_Candidate] = []
        for chunk_id in expand_parents(list(by_id), self._store):  # starts with a child
            expanded.append(
                by_id.get(chunk_id) or _Candidate(chunk_id, expanded[-1].score, "parent")
            )
        return expanded

    def _rerank(
        self, question: str, candidates: list[_Candidate], cfg: PipelineConfig
    ) -> list[_Candidate]:
        """Score each candidate against the original question; stable sort, best first."""
        if not cfg.rerank or not candidates:
            return candidates
        texts = [self._store.get(c.chunk_id).embed_text for c in candidates]
        scores = self._reranker.score(question, texts)
        reranked = [
            _Candidate(c.chunk_id, s, "rerank") for c, s in zip(candidates, scores, strict=True)
        ]
        return sorted(reranked, key=lambda c: -c.score)

    def _cap(self, candidates: list[_Candidate], cfg: PipelineConfig) -> list[_Candidate]:
        """At most `cfg.max_per_section` chunks per section (None: no cap), best first."""
        return cap_per_group(
            candidates, lambda c: self._store.get(c.chunk_id).section_id, cfg.max_per_section
        )

    def _balance(self, candidates: list[_Candidate], route: list[Spec] | None) -> list[_Candidate]:
        """Interleave the routed specs: the router sets the spec mix, earlier stages the order.

        Without it the reranker undoes routing: for the cross-spec registration question it
        fills the top 6 with one 24.501 section. Unrouted searches (None) are left as ranked.
        """
        if route is None:
            return candidates
        by_spec: dict[Spec, list[_Candidate]] = {spec: [] for spec in route}
        for candidate in candidates:
            by_spec.setdefault(self._store.get(candidate.chunk_id).spec, []).append(candidate)
        return round_robin(list(by_spec.values()))

    def _to_hits(self, candidates: Sequence[_Candidate], cfg: PipelineConfig) -> list[Hit]:
        return [
            Hit(chunk=self._store.get(c.chunk_id), score=c.score, rank=rank, stage=c.stage)
            for rank, c in enumerate(candidates[: cfg.k], start=1)
        ]
