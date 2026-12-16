"""Offline contracts: the runtime uses the same label-free policy as evaluation."""
import pytest

from rag.context_policy import REDSHIFT_POLICY, select_indices
from rag.redshift_runtime import AdaptiveRedshiftRetriever
from rag.retrieval import RetrievalResult, create_knowledge_retriever_from_env


class Dense:
    def __init__(self, sources):
        self.hits = [
            RetrievalResult(f"text-{i}", source, "runbook", str(i), .9 - i * .1, {})
            for i, source in enumerate(sources)
        ]

    def retrieve(self, query, *, top_k):
        assert query == "incident"
        assert top_k == 20
        return self.hits


class Cross:
    def __init__(self, scores):
        self.scores = scores

    def predict(self, pairs):
        assert all(query == "incident" for query, _ in pairs)
        assert len({text for _, text in pairs}) == len(pairs)
        return self.scores


def test_rescue_and_provenance():
    dense = Dense(["a", "b", "a", "c", "d", "e", "f"])
    # b is within rescue margin and both top-two lists; c is not.
    scores = [10, 6, 5.5, 1, 0]
    retriever = AdaptiveRedshiftRetriever(dense, Cross(scores))
    results = retriever.retrieve("incident")
    assert select_indices(scores, REDSHIFT_POLICY) == [0, 1]
    assert [r.source for r in results] == ["a", "b"]
    assert results[1].chunk_id == "1"
    assert results[1].score == dense.hits[1].score
    p = results[1].metadata["retrieval_provenance"]
    assert (p["candidate_count"], p["retained_count"], p["dense_rank"]) == (5, 2, 2)
    assert p["rerank_score"] == 6
    assert p["policy"] == "redshift-adaptive-v1"
    assert dense.hits[1].metadata == {}


def test_reorder_and_smaller_top_k():
    retriever = AdaptiveRedshiftRetriever(Dense(["a", "b", "c", "d", "e"]),
                                         Cross([1, 2, 10, 9, 0]))
    assert [r.source for r in retriever.retrieve("incident", top_k=1)] == ["c"]
    results = retriever.retrieve("incident")
    assert [r.source for r in results] == ["c", "d"]
    assert results[0].metadata["retrieval_provenance"]["dense_rank"] == 3


@pytest.mark.parametrize("scores", [[1], [1, float("nan")]])
def test_invalid_scores_fail(scores):
    with pytest.raises(ValueError):
        AdaptiveRedshiftRetriever(Dense(["a", "b"]), Cross(scores)).retrieve("incident")


def test_empty_results():
    assert AdaptiveRedshiftRetriever(Dense([]), Cross([])).retrieve("incident") == []


def test_factory_selects_opt_in(monkeypatch):
    import rag.redshift_runtime as runtime
    sentinel = object()
    monkeypatch.setattr(runtime, "create_adaptive_redshift_retriever", lambda: sentinel)
    monkeypatch.setenv("SENTINELOPS_RAG_POLICY", "redshift-adaptive-v1")
    assert create_knowledge_retriever_from_env() is sentinel
    monkeypatch.setenv("SENTINELOPS_RAG_POLICY", "unknown")
    with pytest.raises(ValueError):
        create_knowledge_retriever_from_env()
