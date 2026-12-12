"""Regression tests for diversification before top-k truncation."""

import sys
from unittest.mock import Mock, patch

import pytest

from rag.reranking import DEFAULT_RERANKER_MODEL
from rag.retrieval import RetrievalResult
from scripts.evaluate_retrieval import fuse_top_k, main, rank_configurations


class OrderedReranker:
    def __init__(self):
        self.calls = 0

    def score(self, query, documents):
        self.calls += 1
        return [float(len(documents) - index) for index in range(len(documents))]


def test_diversification_backfills_from_beyond_top_five():
    sources = ["a", "a", "a", "b", "c", "d", "e"]
    candidates = [
        RetrievalResult(source, source, "runbook", str(i), 0.5, {})
        for i, source in enumerate(sources)
    ]
    reranker = OrderedReranker()

    baseline, reranked, diversified = rank_configurations(
        "query", candidates, reranker, top_k=5, max_per_source=2
    )

    assert [result.source for result in baseline] == sources[:5]
    assert [result.source for result in reranked] == sources[:5]
    assert [result.source for result in diversified] == ["a", "a", "b", "c", "d"]
    assert reranker.calls == 1


def test_one_chunk_per_source_can_fill_five_distinct_documents():
    sources = ["a", "a", "a", "b", "c", "d", "e"]
    candidates = [
        RetrievalResult(source, source, "runbook", str(i), 0.5, {})
        for i, source in enumerate(sources)
    ]
    _, _, diversified = rank_configurations(
        "query", candidates, OrderedReranker(), top_k=5, max_per_source=1
    )
    assert [result.source for result in diversified] == ["a", "b", "c", "d", "e"]


def test_empty_candidate_pool_returns_empty_rankings():
    assert rank_configurations(
        "query", [], OrderedReranker(), top_k=5, max_per_source=2
    ) == ([], [], [])


def test_constrained_fusion_reorders_but_never_replaces_top_five():
    results = {
        name: RetrievalResult(name, name, "runbook", name, 0.5, {"rerank_score": 0.5})
        for name in "abcdex"
    }
    baseline = [results[name] for name in "cadbx"]
    diversified = [results[name] for name in "abxce"]
    fused = fuse_top_k(baseline, diversified)

    assert [item.source for item in fused] == list("acbxe")
    assert {item.chunk_id for item in fused} == {item.chunk_id for item in diversified}
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[-1].score == pytest.approx(1 / 65)
    assert fused[0].metadata["fusion_score"] == fused[0].score
    assert fused[0].metadata["rerank_score"] == 0.5
    assert all(item.score == 0.5 for item in diversified)


def test_constrained_fusion_keeps_ties_stable_and_uses_chunk_identity():
    a = RetrievalResult("a1", "a", "runbook", "a1", 0.5, {})
    b = RetrievalResult("b1", "b", "runbook", "b1", 0.5, {})
    other_a = RetrievalResult("a2", "a", "runbook", "a2", 0.5, {})
    assert [r.chunk_id for r in fuse_top_k([b, a], [a, b])] == ["a1", "b1"]
    assert [r.chunk_id for r in fuse_top_k([other_a, b], [a, b])] == ["b1", "a1"]
    assert fuse_top_k([], []) == []
    assert [r.chunk_id for r in fuse_top_k([], [a, b])] == ["a1", "b1"]


@pytest.mark.parametrize("model_name", [None, "BAAI/bge-reranker-base"])
@pytest.mark.parametrize("use_fusion", [False, True])
def test_evaluator_selects_local_reranker_model(model_name, use_fusion, capsys):
    args = ["evaluate_retrieval", "--summary-only"]
    if model_name is not None:
        args.extend(["--reranker-model", model_name])
    if use_fusion:
        args.append("--top-k-fusion")
    expected = DEFAULT_RERANKER_MODEL if model_name is None else model_name
    retriever = Mock()
    retriever.retrieve.return_value = []
    with (
        patch.object(sys, "argv", args),
        patch("scripts.evaluate_retrieval.build_evaluation_retriever", return_value=retriever),
        patch("rag.reranking.LocalCrossEncoderReranker") as factory,
    ):
        main()
    factory.assert_called_once_with(model_name=expected, device="cpu")
    output = capsys.readouterr().out
    assert f"Loading local cross-encoder reranker: {expected} " in output
    assert (
        "=== Reranked + diversified + constrained RRF Summary ===" in output
    ) == use_fusion
