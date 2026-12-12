"""Parent candidate and final child selection are independently evaluated."""
import copy
from unittest.mock import MagicMock

import pytest

from evaluation import context_relevance as cr
from rag.hierarchical import child_topics, select_hierarchical_topics
from rag.retrieval import RetrievalResult
from rag.topic_chunking import markdown_topics
from scripts.evaluate_retrieval import fuse_top_k, rank_configurations


def parent(source, text):
    return RetrievalResult(text, source, "runbooks", f"{source}::document", 0.5, {})


def pack_for(case, strategy="hierarchical"):
    return {
        "schema_version": cr.SCHEMA_VERSION, "rubric": cr.RUBRIC,
        "dataset": "development", "scope": "selected",
        "query_ids": [case["id"]], "retrieval_config": cr.configuration(strategy),
        "cases": [case],
    }


def test_child_expansion_preserves_actual_parent_content_and_provenance():
    parents = [
        parent("a", "# Database\n## CPU\nCheck CPU. Check locks."),
        parent("b", "# Requests\nCheck error rates."),
    ]
    children = child_topics(parents)
    assert [item.chunk_id for item in children] == ["a::topic-0", "a::topic-1", "b::topic-0"]
    assert [item.content for item in children] == [
        "# Database\n## CPU\nCheck CPU.",
        "# Database\n## CPU\nCheck locks.",
        "# Requests\nCheck error rates.",
    ]
    assert [item.metadata["parent_rank"] for item in children] == [1, 1, 2]
    assert [item.metadata["parent_chunk_id"] for item in children] == [
        "a::document", "a::document", "b::document",
    ]
    with pytest.raises(ValueError, match="distinct sources"):
        child_topics([parents[0], parents[0]])


def test_quality_threshold_coverage_first_then_additional_detail():
    parents = [
        parent("a", "Best. Second. Third."),
        parent("b", "Useful. Weak."),
        parent("c", "Unrelated."),
    ]
    reranker = MagicMock()
    reranker.score.return_value = [9.0, 8.0, 7.0, -1.0, -4.0, -9.0]
    selected = select_hierarchical_topics("query", parents, reranker, max_contexts=4)
    assert [item.chunk_id for item in selected] == [
        "a::topic-0", "b::topic-0", "a::topic-1", "a::topic-2",
    ]
    assert [item.score for item in selected] == [9, -1, 8, 7]
    assert reranker.score.call_count == 1
    assert select_hierarchical_topics("query", parents, reranker, min_score=10) == []
    assert select_hierarchical_topics("query", [], reranker) == []
    assert len(select_hierarchical_topics("query", parents, reranker, max_contexts=1)) == 1


def test_nonfinite_child_scores_fail_closed():
    reranker = MagicMock()
    reranker.score.return_value = [float("nan")]
    with pytest.raises(ValueError, match="nonfinite child scores"):
        select_hierarchical_topics("query", [parent("a", "Topic.")], reranker)


def test_parent_selection_matches_document_baseline(monkeypatch):
    rows = [parent(f"source-{i}", f"Topic {i}. Additional detail.") for i in range(6)]
    query = cr.load_questions("development")[0]
    parent_scores = [0, 1, 2, 3, 4, 5]
    fixed = MagicMock()
    fixed.score.return_value = parent_scores
    baseline, _, diversified = rank_configurations(query["query"], rows, fixed, top_k=5, max_per_source=1)
    expected = fuse_top_k(baseline, diversified)

    retriever = MagicMock()
    retriever.retrieve.return_value = rows
    factory = MagicMock(return_value=retriever)
    monkeypatch.setattr("scripts.evaluate_retrieval.build_evaluation_retriever", factory)
    reranker = MagicMock()
    reranker.score.side_effect = [parent_scores, list(range(10))]
    monkeypatch.setattr("rag.reranking.LocalCrossEncoderReranker", MagicMock(return_value=reranker))
    pack = cr.capture("development", [query["id"]], strategy="hierarchical")
    case = pack["cases"][0]
    cr.validate_pack(pack)
    assert factory.call_args.kwargs["chunking_strategy"] == "document"
    assert [item["source"] for item in case["parent_contexts"]] == [item.source for item in expected]
    # All ten children qualify: each of the distinct parents ranks before extras.
    assert len(case["contexts"]) == 10
    assert len({item["source"] for item in case["contexts"][:5]}) == 5
    assert all(len(markdown_topics(item["content"])) == 1 for item in case["contexts"])
    assert reranker.score.call_count == 2


def test_parent_recall_is_not_substituted_for_final_child_recall():
    q = cr.load_questions("development")[0]
    parents = [
        parent("runbooks/database-high-cpu.md", "Check CPU. Check locks."),
        parent("runbooks/database-query-latency.md", "Inspect query timings."),
        parent("architecture/database-topology.md", "Compare replicas."),
        parent("incidents/inc-002-summary.md", "Correlate telemetry."),
    ]
    children = child_topics(parents)
    case = cr.make_case(q, children[:2], parents=parents)
    pack = pack_for(case)
    cr.validate_pack(pack)
    case["labels"] = [1, 1]
    result = cr.summarize(pack)
    assert result["parent_source_recall_at_5"] == 1.0
    assert result["source_recall_at_5"] == 0.25
    assert result["final_source_recall_all"] == 0.25
    assert result["parent_source_retention"] == 0.25
    assert not result["source_recall_passed"]
    assert result["mean_relevance"] == 1.0
    assert "Parent Source Recall@5: 100.00%" in cr.format_report(result)
    assert "Final Source Recall@5: 25.00%" in cr.format_report(result)


def test_zero_qualified_children_scores_zero_not_parent_recall():
    q = cr.load_questions("development")[0]
    case = cr.make_case(q, [], parents=[parent("runbooks/database-high-cpu.md", "Check CPU.")])
    case["labels"] = []
    result = cr.summarize(pack_for(case))
    assert result["parent_source_recall_at_5"] == 0.25
    assert result["source_recall_at_5"] == 0
    assert result["mean_relevance"] == 0
    assert result["empty_queries"] == 1
    assert not result["passed"]


def test_parent_and_child_provenance_validation():
    q = cr.load_questions("development")[0]
    parents = [parent("a", "# DB\nCheck CPU. Check locks."), parent("b", "Check requests.")]
    children = child_topics(parents)
    case = cr.make_case(q, [children[0], children[2], children[1]], parents=parents)
    pack = pack_for(case)
    cr.validate_pack(pack)
    changed = copy.deepcopy(pack)
    changed["cases"][0]["parent_contexts"][0]["content"] += "\nAdditional text."
    with pytest.raises(ValueError, match="stale or modified"):
        cr.validate_pack(changed)
    invalid = copy.deepcopy(pack)
    invalid["cases"][0]["contexts"][0]["content"] = "Fabricated child."
    with pytest.raises(ValueError, match="not derived from captured parent"):
        cr.validate_pack(invalid)
    with pytest.raises(ValueError, match="coverage-first"):
        cr.validate_pack(pack_for(cr.make_case(q, children, parents=parents)))
    with pytest.raises(ValueError, match="not derived from captured parent"):
        cr.validate_pack(pack_for(cr.make_case(q, [children[2]], parents=parents[:1])))


def test_previous_document_labels_can_be_reused_for_hierarchical_children():
    q = cr.load_questions("development")[0]
    parents = [parent("a", "# DB\nCheck CPU. Unrelated."), parent("b", "New sentence.")]
    old = cr.make_case(q, parents[:1])
    old["labels"] = [1, 0]
    children = child_topics(parents)
    new = cr.make_case(q, [children[0], children[2], children[1]], parents=parents)
    pack = pack_for(new)
    coverage = cr.reuse_review_labels(pack, pack_for(old, "document"))
    assert new["labels"] == [1, None, 0]
    assert coverage["matched_units"] == 2
    assert coverage["unreviewed_units"] == 1
    assert coverage["reference_positive_unit_retention"] == 1.0
