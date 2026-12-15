"""Offline checks for context selection and dual-gate calibration."""
from evaluation.redshift_context_filter import evaluate_policy, select_best, select_indices
from evaluation.redshift_rag import capture_scores, retrieval_diagnostics


def test_rank_and_margin_selection():
    scores = [-2., 5., 4.8, -1., 0.]
    assert select_indices(scores, {"order": "dense", "max_contexts": 2, "margin": None}) == [0, 1]
    assert select_indices(scores, {"order": "cross", "max_contexts": 5, "margin": .5}) == [1, 2]
    assert select_indices(scores, {"order": "rrf", "max_contexts": 1, "margin": None}) == [1]


def test_precision_without_recall_cannot_pass():
    rows = [{"case_id": "example", "expected": ["gold"],
             "contexts": [{"source": "other"}, {"source": "gold"}, {"source": "noise"}]}]
    labels = [[True, True, False]]
    scores = [[3., 2., -1.]]
    fail = evaluate_policy(rows, labels, scores, {"order": "cross", "max_contexts": 1, "margin": None})
    assert fail["context_relevance"] == 1.
    assert fail["source_recall"] == 0.
    assert fail["passed"] is False
    assert select_best([fail]) is None
    passed = evaluate_policy(rows, labels, scores, {"order": "cross", "max_contexts": 2, "margin": None})
    assert passed["passed"] is True
    assert select_best([fail, passed]) == passed


def test_filtered_capture_keeps_retrieval_and_retention_separate():
    row = {"expected": ["gold"], "retrieved_sources": ["other", "gold", "c", "d", "e"],
           "contexts": [{"source": "other"}]}
    scores = capture_scores(row)
    assert scores["recall_at_5"] == 1.
    assert scores["mrr_at_5"] == .5
    assert scores["retained_source_recall"] == 0.
    assert scores["nonempty_context"] == 1.
    row["contexts"] = [{"source": "gold"}]
    assert capture_scores(row)["retained_source_recall"] == 1.


def test_context_budget_diagnostics():
    row = {"case_id": "one", "expected": ["gold"],
           "retrieved_sources": ["other", "gold", "c", "d", "e"],
           "contexts": [{"source": "gold"}]}
    result = retrieval_diagnostics([row])
    assert result["candidate_recall"] == {"recall_at_1": 0., "recall_at_2": 1.,
                                          "recall_at_3": 1., "recall_at_5": 1.}
    assert result["retained_source_recall"] == 1.
    assert result["returned_labeled_precision_macro"] == 1.
    assert result["returned_labeled_precision_micro"] == 1.
    assert result["average_returned_contexts"] == 1.
    assert result["context_reduction"] == .8
