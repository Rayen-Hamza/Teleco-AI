"""Reciprocal Rank Fusion."""

import pytest

from spec_rag.retrieval.fusion import cap_per_group, round_robin, rrf


def test_scores_are_summed_reciprocal_ranks() -> None:
    fused = dict(rrf([["a", "b"], ["b", "c"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_best_first_and_agreement_wins() -> None:
    assert [cid for cid, _ in rrf([["a", "b", "c"], ["c", "b", "a"], ["b"]])] == ["b", "a", "c"]


def test_ties_keep_first_seen_order() -> None:
    # Two lists interleave: rank-1 items tie, then rank-2 items tie (balanced per spec group).
    assert [cid for cid, _ in rrf([["x1", "x2"], ["y1", "y2"]])] == ["x1", "y1", "x2", "y2"]


def test_single_ranking_keeps_its_order() -> None:
    assert [cid for cid, _ in rrf([["c", "a", "b"]])] == ["c", "a", "b"]


def test_k_changes_scores() -> None:
    assert rrf([["a"]], k=0) == [("a", 1.0)]


def test_empty_inputs() -> None:
    assert rrf([]) == []
    assert rrf([[], []]) == []


def test_round_robin_interleaves_and_drops_exhausted_groups() -> None:
    assert round_robin([["a1", "a2", "a3"], ["b1"], ["c1", "c2"]]) == [
        "a1",
        "b1",
        "c1",
        "a2",
        "c2",
        "a3",
    ]


def test_round_robin_edge_cases() -> None:
    assert round_robin([]) == []
    assert round_robin([[], ["b1"]]) == ["b1"]
    assert round_robin([["a1", "a2"]]) == ["a1", "a2"]


def test_cap_per_group_keeps_the_first_n_of_each_group_in_order() -> None:
    items = ["a:0", "a:1", "b:0", "a:2", "b:1", "c:0"]
    section = lambda cid: cid.split(":")[0]  # noqa: E731
    assert cap_per_group(items, section, 1) == ["a:0", "b:0", "c:0"]
    assert cap_per_group(items, section, 2) == ["a:0", "a:1", "b:0", "b:1", "c:0"]
    assert cap_per_group(items, section, None) == items
