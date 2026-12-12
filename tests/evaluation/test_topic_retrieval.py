"""Topic chunking, adaptive selection and exact-text review reuse tests."""
from collections import Counter
from unittest.mock import MagicMock

import pytest

from evaluation import context_relevance as cr
from rag.chunking import chunk_documents
from rag.ingestion import load_markdown_documents
from rag.models import Document
from rag.reranking import select_adaptive_topics
from rag.retrieval import RetrievalResult
from rag.topic_chunking import markdown_topics


def result(text, source, index):
    return RetrievalResult(text, source, "runbook", f"{source}::{index}", 0.5, {})


def pack_for(case, strategy="document"):
    return {
        "schema_version": cr.SCHEMA_VERSION, "rubric": cr.RUBRIC,
        "dataset": "development", "scope": "selected",
        "query_ids": [case["id"]], "retrieval_config": cr.configuration(strategy),
        "cases": [case],
    }


def test_topic_chunks_preserve_each_original_review_unit():
    docs = load_markdown_documents(cr.PROJECT_ROOT / "knowledge")
    chunks = chunk_documents(docs, strategy="topic")
    assert len(docs) == 14
    assert len(chunks) == 89
    assert len({chunk.chunk_id for chunk in chunks}) == 89
    for doc in docs:
        expected = Counter((u.heading, u.text) for u in markdown_topics(doc.content))
        actual = Counter(
            (u.heading, u.text)
            for chunk in chunks if chunk.source == doc.source
            for u in markdown_topics(chunk.content)
        )
        assert expected == actual
    assert all(len(markdown_topics(chunk.content)) == 1 for chunk in chunks)
    assert max(len(chunk.content) for chunk in chunks) == 247


def test_rollback_preconditions_and_verification_separate_topics():
    text = "# Rollback\n\n## Preconditions\n- Verify schema safety.\n- Obtain approval.\n\n## Verification\nCheck errors. Confirm baseline recovery."
    chunks = chunk_documents([Document(text, "sample.md", "runbook")], strategy="topic")
    assert [markdown_topics(chunk.content)[0].text for chunk in chunks] == [
        "Verify schema safety.", "Obtain approval.", "Check errors.", "Confirm baseline recovery.",
    ]
    assert chunks[0].content == "# Rollback\n## Preconditions\nVerify schema safety."
    assert chunks[-1].content == "# Rollback\n## Verification\nConfirm baseline recovery."
    assert chunk_documents([Document("# Title\n## Heading", "empty.md", "runbook")], strategy="topic") == []


def test_oversize_statement_is_not_silently_cut():
    with pytest.raises(ValueError, match="topic exceeds chunk_size"):
        chunk_documents([Document("# Title\nA complete statement.", "doc", "docs")],
                        strategy="topic", chunk_size=10)


def test_adaptive_topics_multiple_from_same_source_and_no_weak_backfill():
    chunks = [result(f"Topic {i}.", "runbooks/a.md" if i < 3 else "runbooks/b.md", i)
              for i in range(5)]
    rerank = MagicMock()
    rerank.score.return_value = [5.0, 4.0, -2.0, -3.0, -9.0]
    selected = select_adaptive_topics("query", chunks, rerank, min_score=-2)
    assert [item.chunk_id for item in selected] == [item.chunk_id for item in chunks[:3]]
    assert len({item.source for item in selected}) == 1
    assert select_adaptive_topics("query", chunks, rerank, min_score=6) == []
    assert len(select_adaptive_topics("query", chunks, rerank, top_k=2, min_score=-2)) == 2
    assert select_adaptive_topics("query", [], rerank) == []


def test_nonfinite_scores_and_duplicate_chunks_are_handled():
    a = result("Topic.", "source", 1)
    rerank = MagicMock()
    rerank.score.return_value = [3.0, 2.0]
    assert len(select_adaptive_topics("question", [a, a], rerank)) == 1
    with pytest.raises(ValueError, match="finite"):
        select_adaptive_topics("question", [a], rerank, min_score=float("nan"))
    rerank.score.return_value = [float("inf")]
    with pytest.raises(ValueError, match="nonfinite"):
        select_adaptive_topics("question", [a], rerank)


def test_topic_capture_uses_selected_pipeline_and_reports_recall(monkeypatch):
    source = "runbooks/database-high-cpu.md"
    candidates = [result(f"# Database\nTopic {i}.", source, i) for i in range(4)]
    retriever = MagicMock()
    retriever.retrieve.return_value = candidates
    create_retriever = MagicMock(return_value=retriever)
    monkeypatch.setattr("scripts.evaluate_retrieval.build_evaluation_retriever", create_retriever)
    rerank = MagicMock()
    rerank.score.return_value = [8.0, -1.0, -10.0, -11.0]
    monkeypatch.setattr("rag.reranking.LocalCrossEncoderReranker", MagicMock(return_value=rerank))
    pack = cr.capture("development", ["db-cpu-001"], strategy="topic")
    cr.validate_pack(pack)
    assert pack["retrieval_config"]["adaptive_min_score"] == -2
    assert pack["retrieval_config"]["fusion"] == "none"
    assert create_retriever.call_args.kwargs["chunking_strategy"] == "topic"
    assert len(pack["cases"][0]["contexts"]) == 2
    # Two high-scoring topics of one source still count as only one source.
    recall = cr.source_recall_summary(pack)
    assert recall["source_recall_at_5"] == 0.25
    pack["cases"][0]["labels"] = [1, 1]
    summary = cr.summarize(pack)
    assert summary["mean_relevance"] == 1.0
    assert summary["source_recall_passed"] is False


def test_topic_capture_rejects_more_than_one_review_unit_per_chunk():
    q = cr.load_questions("development")[0]
    case = cr.make_case(q, [result("First. Second.", "runbooks/a.md", 0)])
    with pytest.raises(ValueError, match="exactly one text unit"):
        cr.validate_pack(pack_for(case, "topic"))


def test_exact_reuse_matches_heading_text_and_source_not_chunk_id():
    q = cr.load_questions("development")[0]
    source = "runbooks/a.md"
    reference_case = cr.make_case(q, [result("# DB\n## CPU\nCheck CPU. Check locks.", source, 0)])
    reference_case["labels"] = [1, 0]
    new_case = cr.make_case(q, [
        result("# DB\n## CPU\nCheck CPU.", source, 100),
        result("# DB\n## CPU\nCheck locks.", source, 200),
        result("# DB\n## Other\nCheck CPU.", source, 300),
        result("# DB\n## CPU\nCheck CPU.", "runbooks/b.md", 400),
    ])
    pack = pack_for(new_case, "topic")
    coverage = cr.reuse_review_labels(pack, pack_for(reference_case))
    assert new_case["labels"] == [1, 0, None, None]
    assert coverage["matched_units"] == 2
    assert coverage["unreviewed_units"] == 2
    assert coverage["reference_positive_unit_retention"] == 1.0
    with pytest.raises(ValueError, match="binary integer"):
        cr.summarize(pack)


def test_reuse_does_not_transfer_conflicting_or_other_query_labels():
    q = cr.load_questions("development")[0]
    source = "runbooks/a.md"
    old = cr.make_case(q, [result("Check CPU. Check CPU.", source, 0)])
    old["labels"] = [1, 0]
    new = cr.make_case(q, [result("Check CPU.", source, 1)])
    coverage = cr.reuse_review_labels(pack_for(new, "topic"), pack_for(old))
    assert coverage["unreviewed_units"] == 1
    assert new["labels"] == [None]
    other = cr.make_case(cr.load_questions("development")[1], [result("Check CPU.", source, 1)])
    with pytest.raises(ValueError, match="every selected query"):
        cr.reuse_review_labels(pack_for(other, "topic"), pack_for(old))


def test_old_document_review_still_uses_same_segmentation():
    q = cr.load_questions("development")[0]
    context = "# Database\n## Checks\n- Inspect CPU. Compare replicas."
    case = cr.make_case(q, [result(context, "runbook/a.md", 1)])
    assert [unit["heading"] for unit in case["units"]] == ["Database / Checks"] * 2
    case["labels"] = [1, 0]
    assert cr.summarize(pack_for(case))["mean_relevance"] == 0.5


def test_real_topic_index_with_local_fake_embedding(monkeypatch):
    from rag.embeddings import LocalEmbeddingProvider
    from scripts.evaluate_retrieval import build_evaluation_retriever

    class FakeEmbeddingModel:
        def get_embedding_dimension(self):
            return 3

        def encode(self, texts, **kwargs):
            return [[1.0, 0.0, 0.0] for _ in texts]

    provider = LocalEmbeddingProvider(model=FakeEmbeddingModel())
    monkeypatch.setattr("rag.embeddings.LocalEmbeddingProvider", MagicMock(return_value=provider))
    retriever = build_evaluation_retriever("local", cr.PROJECT_ROOT / "knowledge", chunking_strategy="topic")
    try:
        rows = retriever.retrieve("rollback", top_k=100)
        assert len(rows) == 89
        assert all(len(markdown_topics(row.content)) == 1 for row in rows)
        assert len({row.source for row in rows}) == 14
        assert all("::topic-" in row.chunk_id for row in rows)
    finally:
        retriever.vector_store.client.close()
