"""Regression tests for diversification before top-k truncation."""

import json
import sys
from unittest.mock import Mock, patch

import pytest

from rag.reranking import DEFAULT_RERANKER_MODEL
from rag.retrieval import RetrievalResult
from scripts.evaluate_retrieval import (
    filter_adaptive_top_k,
    fuse_top_k,
    main,
    rank_configurations,
    summarize_adaptive,
)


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


def test_adaptive_filter_uses_original_rerank_scores_after_fusion():
    a = RetrievalResult("a", "a", "runbook", "a", 0.5, {"rerank_score": -10.0})
    b = RetrievalResult("b", "b", "runbook", "b", 0.4, {"rerank_score": -8.0})
    c = RetrievalResult("c", "c", "runbook", "c", 0.3, {"rerank_score": 1.0})
    fused = fuse_top_k([a, b, c], [a, b, c])
    assert [r.source for r in filter_adaptive_top_k(fused, -8.0)] == ["b", "c"]
    assert filter_adaptive_top_k(fused, 2.0) == []
    assert filter_adaptive_top_k([], -8.0) == []
    with pytest.raises(ValueError, match="finite"):
        filter_adaptive_top_k(fused, float("nan"))
    with pytest.raises(ValueError, match="rerank_score"):
        filter_adaptive_top_k(
            [RetrievalResult("x", "x", "runbook", "x", 0.4, {})], -8.0
        )


def test_adaptive_summary_reports_actual_precision_and_fixed_k_gates(capsys):
    summarize_adaptive(
        [["a", "b"], []], [{"a", "b"}, {"a"}],
        threshold=-8, framework="native", queries=["q1", "q2"], top_k=5,
    )
    output = capsys.readouterr().out
    assert "Precision@5:        0.200 (20.00%)" in output
    assert "Recall@5:           0.500 (50.00%)" in output
    assert "Returned precision (macro): 50.00%" in output
    assert "Returned precision (micro): 100.00%" in output
    assert "Avg returned results:       1.00" in output
    assert "Empty retrievals:           1/2" in output


def test_adaptive_cli_compares_thresholds_without_additional_inference(tmp_path, capsys):
    dataset = tmp_path / "cases.json"
    dataset.write_text(
        json.dumps([{"id": "q1", "query": "query", "relevant_sources": ["a", "c"]}]),
        encoding="utf-8",
    )
    args = [
        "evaluate_retrieval", "--top-k-fusion",
        "--adaptive-min-score", "-10", "--adaptive-min-score", "-8",
    ]
    retriever = Mock()
    retriever.retrieve.return_value = [
        RetrievalResult(source, source, "runbook", source, 0.5, {})
        for source in "abc"
    ]
    reranker = Mock()
    reranker.score.return_value = [1.0, -9.0, -8.0]
    with (
        patch.object(sys, "argv", args),
        patch("scripts.evaluate_retrieval.CASES_PATH", dataset),
        patch("scripts.evaluate_retrieval.build_evaluation_retriever", return_value=retriever),
        patch("rag.reranking.LocalCrossEncoderReranker", return_value=reranker),
    ):
        main()
    reranker.score.assert_called_once_with("query", list("abc"))
    output = capsys.readouterr().out
    assert "Adaptive (min score=-10): returned=3" in output
    assert "Adaptive (min score=-8): returned=2 | precision=1.000 | recall=1.000" in output
    assert "Returned precision (macro): 100.00%" in output


def test_holdout_selector_uses_only_holdout_queries(tmp_path, capsys):
    dataset = tmp_path / "holdout.json"
    dataset.write_text(
        json.dumps([{"id": "holdout-001", "query": "unseen query", "relevant_sources": ["a"]}]),
        encoding="utf-8",
    )
    retriever = Mock()
    retriever.retrieve.return_value = []
    with (
        patch.object(sys, "argv", ["evaluate_retrieval", "--dataset", "holdout", "--summary-only"]),
        patch("scripts.evaluate_retrieval.CASES_PATH", tmp_path / "must-not-read.json"),
        patch("scripts.evaluate_retrieval.HOLDOUT_CASES_PATH", dataset),
        patch("scripts.evaluate_retrieval.build_evaluation_retriever", return_value=retriever),
        patch("rag.reranking.LocalCrossEncoderReranker"),
    ):
        main()
    retriever.retrieve.assert_called_once_with("unseen query", top_k=10)
    assert "Evaluation dataset: holdout (holdout.json, 1 queries)" in capsys.readouterr().out


@pytest.mark.parametrize("model_name", [None, "BAAI/bge-reranker-base"])
@pytest.mark.parametrize("use_fusion", [False, True])
def test_evaluator_selects_local_reranker_model(model_name, use_fusion, capsys):
    args = ["evaluate_retrieval", "--summary-only"]
    if model_name is not None:
        args.extend(["--reranker-model", model_name])
    if use_fusion:
        args.append("--top-k-fusion")
        args.extend(["--adaptive-min-score", "-10", "--adaptive-min-score", "-8"])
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
    for threshold in (-10, -8):
        assert (
            f"=== Adaptive retrieval (min rerank score={threshold}) Summary ===" in output
        ) == use_fusion
