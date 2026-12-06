"""Retriever: stage sequencing, strategy selection by key, and the architecture rules."""

import ast
import json
from pathlib import Path

import pytest
from fakes import FakeChatModel, FakeReranker, FakeSource, make_chunk

from spec_rag.indexing.chunk_store import ChunkStore
from spec_rag.retrieval.retriever import Retriever
from spec_rag.retrieval.rewriters import IdentityRewriter, LLMDecomposer
from spec_rag.retrieval.routers import KeywordRouter, LLMRouter, NoRouter
from spec_rag.schemas import PipelineConfig

CHUNKS = [
    make_chunk("23.501:5.15:0", "network slicing overview"),
    make_chunk("23.501:5.15.2:0", "s-nssai selection details", parent="5.15"),
    make_chunk("23.501:6.2.1:0", "amf functions registration management"),
    make_chunk("23.501:6.2.3:0", "upf user plane forwarding"),
    make_chunk("24.501:5.5:0", "registration procedures general"),
    make_chunk("24.501:5.5.1:0", "registration request initiation", parent="5.5"),
    make_chunk("24.501:9.11.3.2:0", "5gmm cause information element encoding"),
    make_chunk("24.501:A.1:0", "cause 9 meaning ue identity cannot be derived", parent="A"),
]
DENSE_IDS = [
    "24.501:9.11.3.2:0",
    "23.501:6.2.1:0",
    "24.501:5.5.1:0",
    "23.501:5.15.2:0",
    "24.501:A.1:0",
]
LEXICAL_IDS = ["24.501:5.5.1:0", "24.501:A.1:0", "23.501:6.2.3:0", "24.501:9.11.3.2:0"]
CAUSE_Q = "Which ue identity does cause 9 mean?"
SUB_QUERIES = ["sub one", "sub two", "sub three"]
NO_RERANK = {"rerank": False}


class Rig:
    """A retriever over fake sources, with handles on every fake."""

    def __init__(self) -> None:
        self.dense = FakeSource("dense", DENSE_IDS)
        self.bm25 = FakeSource("bm25", LEXICAL_IDS)
        self.reranker = FakeReranker()
        both = FakeChatModel(default=json.dumps({"specs": ["23.501", "24.501"]}))
        decompose = FakeChatModel(default=json.dumps({"sub_queries": SUB_QUERIES}))
        self.retriever = Retriever(
            store=ChunkStore(CHUNKS),
            sources={
                "hybrid": (self.dense, self.bm25),
                "dense": (self.dense,),
                "bm25": (self.bm25,),
            },
            routers={"keyword": KeywordRouter(), "llm": LLMRouter(both), "none": NoRouter()},
            rewriters={False: IdentityRewriter(), True: LLMDecomposer(decompose)},
            reranker=self.reranker,
        )

    def ids(self, question: str = CAUSE_Q, **cfg: object) -> list[str]:
        return [hit.chunk.chunk_id for hit in self.run(question, **cfg).hits]

    def run(self, question: str = CAUSE_Q, **cfg: object):
        return self.retriever.retrieve(question, PipelineConfig(**cfg))


@pytest.fixture
def rig() -> Rig:
    return Rig()


def test_two_routed_specs_give_one_ranking_per_spec_per_source(rig: Rig) -> None:
    result = rig.run(router="llm", search="hybrid", candidates=10)
    assert result.route == ["23.501", "24.501"]
    for source in (rig.dense, rig.bm25):
        assert [specs for _, _, specs in source.calls] == [["23.501"], ["24.501"]]
        assert all(k == 10 for _, k, _ in source.calls)


def test_routed_specs_are_interleaved_so_both_are_represented(rig: Rig) -> None:
    ids = rig.ids(router="llm", search="dense", k=2, **NO_RERANK)
    assert {cid.split(":")[0] for cid in ids} == {"23.501", "24.501"}


def test_bm25_mode_uses_only_the_lexical_source(rig: Rig) -> None:
    result = rig.run(search="bm25", router="keyword", **NO_RERANK)
    assert rig.dense.calls == []
    assert rig.bm25.calls == [(CAUSE_Q, 30, ["24.501"])]
    assert result.route == ["24.501"]
    assert [hit.stage for hit in result.hits] == ["bm25"] * 3
    assert [hit.chunk.chunk_id for hit in result.hits] == [
        "24.501:5.5.1:0",
        "24.501:A.1:0",
        "24.501:9.11.3.2:0",
    ]


def test_single_ranking_keeps_its_source_scores(rig: Rig) -> None:
    hits = rig.run(search="dense", router="none", **NO_RERANK).hits
    assert [hit.score for hit in hits[:2]] == [1.0, 0.5]
    assert {hit.stage for hit in hits} == {"dense"}


def test_router_none_searches_unfiltered_and_returns_no_route(rig: Rig) -> None:
    result = rig.run(router="none", search="hybrid", **NO_RERANK)
    assert result.route is None
    assert [specs for _, _, specs in rig.dense.calls + rig.bm25.calls] == [None, None]
    assert {hit.stage for hit in result.hits} == {"fused"}
    assert result.hits[0].chunk.chunk_id == "24.501:5.5.1:0"  # rank 3 + rank 1 beats 1 + 4


def test_rerank_reorders_with_the_original_question(rig: Rig) -> None:
    before = rig.ids(router="none", **NO_RERANK)
    result = rig.run(router="none", decompose=True)
    after = [hit.chunk.chunk_id for hit in result.hits]
    assert after[0] == "24.501:A.1:0" != before[0]
    assert sorted(after) == sorted(before)
    assert {hit.stage for hit in result.hits} == {"rerank"}
    assert [hit.score for hit in result.hits] == sorted(
        (hit.score for hit in result.hits), reverse=True
    )
    assert [query for query, _ in rig.reranker.calls] == [CAUSE_Q]


def test_rerank_keeps_the_routed_spec_mix(rig: Rig) -> None:
    # Unrouted, the reranker puts the 24.501 chunks first; routed to both specs, the specs
    # alternate and each spec keeps its reranked order.
    unrouted = rig.ids(router="none", search="dense")
    assert [cid.split(":")[0] for cid in unrouted[:2]] == ["24.501", "24.501"]
    hits = rig.run(router="llm", search="dense").hits
    specs = [hit.chunk.spec for hit in hits]
    assert specs[:4] == ["23.501", "24.501", "23.501", "24.501"]
    for spec in ("23.501", "24.501"):
        mine = [hit.score for hit in hits if hit.chunk.spec == spec]
        assert mine == sorted(mine, reverse=True)


def test_rerank_sees_at_most_candidates_texts(rig: Rig) -> None:
    rig.run(router="none", candidates=5)
    assert len(rig.reranker.calls[0][1]) == 5


def test_k_truncates_and_ranks_are_one_based(rig: Rig) -> None:
    hits = rig.run(router="none", k=2).hits
    assert [hit.rank for hit in hits] == [1, 2]


def test_decompose_runs_sub_queries_times_groups_times_sources(rig: Rig) -> None:
    result = rig.run(decompose=True, router="llm", search="hybrid")
    assert result.sub_queries == SUB_QUERIES
    for source in (rig.dense, rig.bm25):
        assert len(source.calls) == 3 * 2
        assert {query for query, _, _ in source.calls} == set(SUB_QUERIES)


def test_identity_rewriter_reports_the_question_as_sub_query(rig: Rig) -> None:
    assert rig.run().sub_queries == [CAUSE_Q]


def test_parent_inserted_after_its_child_without_duplicates(rig: Rig) -> None:
    hits = rig.run(search="dense", router="none", expand_parents=True, k=10, **NO_RERANK).hits
    ids = [hit.chunk.chunk_id for hit in hits]
    assert ids == [
        "24.501:9.11.3.2:0",
        "23.501:6.2.1:0",
        "24.501:5.5.1:0",
        "24.501:5.5:0",
        "23.501:5.15.2:0",
        "23.501:5.15:0",
        "24.501:A.1:0",  # parent "A" has no chunk
    ]
    assert len(ids) == len(set(ids))
    parent = hits[3]
    assert (parent.stage, parent.score) == ("parent", hits[2].score)


def test_parents_are_reranked_like_any_candidate(rig: Rig) -> None:
    hits = rig.run(search="dense", router="none", expand_parents=True, k=10).hits
    assert len(hits) == 7
    assert {hit.stage for hit in hits} == {"rerank"}


def test_no_candidates_gives_no_hits(rig: Rig) -> None:
    rig.bm25.chunk_ids = []
    result = rig.run(search="bm25")
    assert result.hits == []
    assert rig.reranker.calls == []


# --- Architecture rules (ARCHITECTURE §3.1, §4.1) ----------------------------------------------

RETRIEVAL = Path(__file__).parents[1] / "src" / "spec_rag" / "retrieval"
ALLOWED = {"spec_rag.ports", "spec_rag.schemas", "spec_rag.prompts", "spec_rag.llm_json"}


@pytest.mark.parametrize("path", sorted(RETRIEVAL.glob("*.py")), ids=lambda p: p.name)
def test_retrieval_imports_only_ports_schemas_prompts_and_itself(path: Path) -> None:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module.startswith("spec_rag"):
            assert node.module in ALLOWED or node.module.startswith("spec_rag.retrieval.")
        if isinstance(node, ast.Import):
            assert not any(alias.name.startswith("spec_rag") for alias in node.names)


@pytest.mark.parametrize("path", sorted(RETRIEVAL.glob("*.py")), ids=lambda p: p.name)
def test_retrieval_never_compares_config_strategy_names(path: Path) -> None:
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Compare):
            for side in (node.left, *node.comparators):
                assert not (isinstance(side, ast.Attribute) and side.attr in {"router", "search"})


def test_max_per_section_caps_chunks_of_one_section_in_the_top_k() -> None:
    ids = ["24.501:4.4.2.5:0", "24.501:4.4.2.5:2", "24.501:4.4.2.5:4", "24.501:5.5.1.2:0"]
    retriever = Retriever(
        store=ChunkStore([make_chunk(cid, f"text {cid}") for cid in ids]),
        sources={"dense": (FakeSource("dense", ids),)},
        routers={"none": NoRouter()},
        rewriters={False: IdentityRewriter()},
        reranker=FakeReranker(),
    )
    cfg = {"search": "dense", "router": "none", "rerank": False, "k": 3}

    def run(**extra: object) -> list[str]:
        result = retriever.retrieve("q", PipelineConfig(**cfg, **extra))
        return [hit.chunk.chunk_id for hit in result.hits]

    assert run(max_per_section=None) == ids[:3]
    assert run(max_per_section=1) == ["24.501:4.4.2.5:0", "24.501:5.5.1.2:0"]
    assert run(max_per_section=2) == ["24.501:4.4.2.5:0", "24.501:4.4.2.5:2", "24.501:5.5.1.2:0"]
