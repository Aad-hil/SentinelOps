"""Regression tests for diversification before top-k truncation."""

import sys
from unittest.mock import Mock, patch

import pytest

from rag.reranking import DEFAULT_RERANKER_MODEL
from rag.retrieval import RetrievalResult
from scripts.evaluate_retrieval import main, rank_configurations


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


@pytest.mark.parametrize("model_name", [None, "BAAI/bge-reranker-base"])
def test_evaluator_selects_local_reranker_model(model_name, capsys):
    args = ["evaluate_retrieval", "--summary-only"]
    if model_name is not None:
        args.extend(["--reranker-model", model_name])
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
    assert f"Loading local cross-encoder reranker: {expected} " in capsys.readouterr().out
