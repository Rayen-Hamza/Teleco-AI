import pytest

from evaluation.configs import EXTRA, MINUS_ONE, RETRIEVAL_CONFIGS, RETRIEVAL_K
from evaluation.metrics import (
    ALL,
    ranked_sections,
    recall_at_k,
    reciprocal_rank,
    routing_correct,
    routing_covers,
    summarise,
)
from evaluation.records import RetrievalRecord
from evaluation.testset import TestItem
from spec_rag.schemas import Chunk, Hit, RetrievalResult


def hit(section_id: str, rank: int, part: int = 0) -> Hit:
    spec, _, section = section_id.partition(":")
    chunk = Chunk(
        chunk_id=f"{section_id}:{part}",
        section_id=section_id,
        spec=spec,
        version="18",
        release="Rel-18",
        section=section,
        title="t",
        path=[section],
        parent=None,
        text="x",
    )
    return Hit(chunk=chunk, score=1 / rank, rank=rank, stage="rerank")


def item(item_id: str = "X-01", kind: str = "cross", gold: list[str] | None = None) -> TestItem:
    return TestItem(
        id=item_id,
        type=kind,
        specs=["23.501", "24.501"] if kind == "cross" else ["24.501"],
        question="q?",
        gold_sections=gold or ["24.501:A", "23.501:5.2"],
        reference_answer="a",
    )


# --- ranked_sections ---------------------------------------------------------------------------


def test_ranked_sections_dedupes_in_rank_order() -> None:
    hits = [hit("24.501:A.2", 3), hit("23.501:5", 1), hit("23.501:5", 2, part=1)]
    assert ranked_sections(hits) == ["23.501:5", "24.501:A.2"]


def test_ranked_sections_empty() -> None:
    assert ranked_sections([]) == []


# --- recall@k ----------------------------------------------------------------------------------


def test_recall_counts_descendants_of_the_gold_section() -> None:
    assert recall_at_k(["24.501:A.2"], ["24.501:A"], 1) == 1.0


def test_recall_rejects_ancestors_other_specs_and_prefix_lookalikes() -> None:
    gold = ["24.501:5.5"]
    assert recall_at_k(["24.501:5"], gold, 5) == 0.0  # ancestor
    assert recall_at_k(["23.501:5.5"], gold, 5) == 0.0  # other spec
    assert recall_at_k(["24.501:5.55"], gold, 5) == 0.0  # not a descendant


def test_recall_is_partial_on_two_gold_sections() -> None:
    ranked = ["24.501:A.1", "24.501:9"]
    assert recall_at_k(ranked, ["24.501:A", "23.501:5.2"], 10) == 0.5


def test_recall_respects_the_k_cutoff() -> None:
    ranked = ["24.501:1", "24.501:2", "24.501:3", "23.501:5.2"]
    gold = ["23.501:5.2"]
    assert recall_at_k(ranked, gold, 3) == 0.0
    assert recall_at_k(ranked, gold, 4) == 1.0


def test_one_retrieved_section_can_match_only_its_own_gold() -> None:
    assert recall_at_k(["24.501:A.1"], ["24.501:A", "24.501:A.1"], 1) == 1.0
    assert recall_at_k(["24.501:A.2"], ["24.501:A", "24.501:A.1"], 1) == 0.5


def test_recall_without_gold_raises() -> None:
    with pytest.raises(ValueError):
        recall_at_k(["24.501:A"], [], 5)


# --- reciprocal rank ---------------------------------------------------------------------------


def test_reciprocal_rank_at_rank_three() -> None:
    ranked = ["24.501:1", "24.501:2", "24.501:A.2", "24.501:A"]
    assert reciprocal_rank(ranked, ["24.501:A"]) == pytest.approx(1 / 3)


def test_reciprocal_rank_uses_the_first_match_of_any_gold() -> None:
    assert reciprocal_rank(["x:1", "23.501:5.2", "24.501:A"], ["24.501:A", "23.501:5"]) == 0.5


def test_reciprocal_rank_none_found_is_zero() -> None:
    assert reciprocal_rank(["24.501:1", "24.501:2"], ["23.501:5"]) == 0.0


def test_reciprocal_rank_beyond_the_cutoff_is_zero() -> None:
    ranked = [f"24.501:{i}" for i in range(1, 12)]
    assert reciprocal_rank(ranked, ["24.501:11"], cutoff=10) == 0.0
    assert reciprocal_rank(ranked, ["24.501:10"], cutoff=10) == 0.1


# --- routing -----------------------------------------------------------------------------------


def test_routing_without_a_router_is_none() -> None:
    assert routing_correct(None, ["24.501"]) is None


def test_routing_needs_exactly_the_item_specs() -> None:
    assert routing_correct(["24.501"], ["24.501"]) is True
    assert routing_correct(["23.501", "24.501"], ["24.501"]) is False  # over-routing
    assert routing_correct(["24.501"], ["23.501", "24.501"]) is False  # cross needs both
    assert routing_correct(["24.501", "23.501"], ["23.501", "24.501"]) is True


def test_routing_covers_when_no_item_spec_is_dropped() -> None:
    assert routing_covers(None, ["24.501"]) is True
    assert routing_covers(["23.501", "24.501"], ["24.501"]) is True
    assert routing_covers(["24.501"], ["23.501", "24.501"]) is False


# --- records and summary -----------------------------------------------------------------------


def test_record_from_result_scores_the_hits() -> None:
    result = RetrievalResult(
        hits=[hit("24.501:9", 1), hit("24.501:A.1", 2), hit("24.501:A.1", 3, part=1)],
        route=["24.501"],
        sub_queries=["q?"],
    )
    record = RetrievalRecord.from_result("full", item(), result)
    assert record.ranked_sections == ["24.501:9", "24.501:A.1"]
    assert record.recall == {1: 0.0, 3: 0.5, 5: 0.5, 10: 0.5}
    assert record.rr == 0.5
    assert record.routing_correct is False
    assert record.route == ["24.501"]


def record(config: str, kind: str, r5: float, rr: float, routed: bool | None) -> RetrievalRecord:
    return RetrievalRecord(
        config=config,
        id=f"{config}-{kind}-{r5}",
        type=kind,
        specs=["24.501"],
        gold_sections=["24.501:A"],
        ranked_sections=[],
        route=None if routed is None else ["24.501"],
        sub_queries=[],
        recall={1: r5, 3: r5, 5: r5, 10: r5},
        rr=rr,
        routing_correct=routed,
    )


def test_summarise_gives_overall_then_per_type_means() -> None:
    pytest.importorskip("pandas")
    records = [
        record("full", "simple", 1.0, 1.0, True),
        record("full", "simple", 0.0, 0.0, False),
        record("full", "cross", 0.5, 0.5, True),
        record("dense", "simple", 1.0, 0.5, None),
    ]
    summary = summarise(records)
    assert list(zip(summary["config"], summary["type"], strict=True)) == [
        ("full", ALL),
        ("full", "simple"),
        ("full", "cross"),
        ("dense", ALL),
        ("dense", "simple"),
    ]
    full = summary.iloc[0]
    assert full["n"] == 3
    assert full["R@5"] == pytest.approx(0.5)
    assert full["MRR"] == pytest.approx(0.5)
    assert full["routing"] == pytest.approx(2 / 3)
    assert summary.iloc[1]["R@5"] == pytest.approx(0.5)
    assert summary.iloc[3]["routing"] != summary.iloc[3]["routing"]  # NaN: no router


# --- configs -----------------------------------------------------------------------------------


def test_retrieval_configs_use_k_10_and_cover_the_required_grid() -> None:
    assert all(cfg.k == RETRIEVAL_K == 10 for cfg in RETRIEVAL_CONFIGS.values())
    required = {name for name in RETRIEVAL_CONFIGS if name not in EXTRA}
    grid = {
        (cfg.search, cfg.rerank, cfg.router)
        for name, cfg in RETRIEVAL_CONFIGS.items()
        if name in required and cfg.search != "bm25"
    }
    assert grid == {
        (search, rerank, router)
        for search in ("dense", "hybrid")
        for rerank in (True, False)
        for router in ("keyword", "none")
    }
    assert "bm25" in required and "full" in required and len(required) == 9


def test_minus_one_configs_differ_from_full_in_one_component() -> None:
    full = RETRIEVAL_CONFIGS["full"].model_dump()
    for name in MINUS_ONE:
        changed = {k for k, v in RETRIEVAL_CONFIGS[name].model_dump().items() if full[k] != v}
        assert len(changed) == 1, (name, changed)
