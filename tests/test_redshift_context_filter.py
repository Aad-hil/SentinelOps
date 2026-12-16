"""Offline checks for context selection and dual-gate calibration."""
from evaluation.redshift_context_filter import evaluate_policy, select_best, select_indices
from evaluation.redshift_rag import capture_scores, retrieval_diagnostics, generate_row_answer, generation_request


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


def test_replay_generation_preserves_context_and_excludes_gold():
    import json
    from types import SimpleNamespace
    row = {"case_id": "x", "query": "question", "expected": ["gold.md"],
           "contexts": [{"source": "actual.md", "chunk_id": "1", "text": "context"}],
           "answer": "old answer", "scores": {"answer_faithfulness": 1}}
    before = json.dumps(row["contexts"])
    def fake_ask(system, payload, *, max_tokens):
        assert "gold.md" not in payload
        assert "old answer" not in payload
        assert "most specific" in system
        return "Supported advice [actual.md]; invalid [invented.md]."
    generate_row_answer(row, SimpleNamespace(prompt_version="evidence-v2", model="test"), fake_ask)
    assert json.dumps(row["contexts"]) == before
    assert "answer_faithfulness" not in row["scores"]
    assert row["generation"]["invalid_citations"] == ["invented.md"]
    assert row["generation"]["citations"] == ["actual.md", "invented.md"]

def test_dual_rank_rescue_requires_agreement_and_bounded_gap():
    policy = {"order": "cross", "max_contexts": 5, "margin": 2., "rescue_margin": 5.}
    assert select_indices([3., 0., -9., -8., -7.], policy) == [0, 1]
    assert select_indices([3., -9., 0., -8., -7.], policy) == [0]
    assert select_indices([3., -3., -9., -8., -7.], policy) == [0]
    assert select_indices([0., -8., -9., 4., -7.], policy) == [3, 0]


def test_v3_generation_normalizes_only_actual_chunk_ids():
    from types import SimpleNamespace
    row = {"case_id": "x", "query": "question", "expected": ["actual.md"],
           "contexts": [{"source": "actual.md", "chunk_id": "actual.md::chunk-0", "text": "context"}]}
    def ask(system, payload, *, max_tokens):
        assert "BOTH sides" in system
        return "Advice [actual.md::chunk-0] [actual.md::chunk-99] [invented.md]"
    generate_row_answer(row, SimpleNamespace(prompt_version="evidence-v3", model="test"), ask)
    assert row["generation"]["citations"] == ["actual.md", "actual.md::chunk-99", "invented.md"]
    assert row["generation"]["invalid_citations"] == ["actual.md::chunk-99", "invented.md"]

def _validation_fixture():
    from types import SimpleNamespace
    return {"case_id": "x", "query": "question", "expected": ["gold.md"],
            "contexts": [{"source": "actual.md", "chunk_id": "actual.md::chunk-0", "text": "context"}],
            "answer": "Incomplete [actual.md]", "scores": {"answer_relevance": 1},
            "generation": {"model": "test", "prompt_version": "evidence-v3", "provider": "ollama"}}, SimpleNamespace(model="test", prompt_version="evidence-v3")


def test_validation_corrects_once_without_gold_and_resets_scores():
    from evaluation.redshift_rag import validate_row_answer, digest
    row, args = _validation_fixture()
    old_hash = digest(row)
    replies = iter(['{"verdict":"revise","issues":["Missing measure"]}', "Measure [actual.md]",
                    '{"verdict":"pass","issues":[]}'])
    def ask(system, payload, *, max_tokens):
        assert "gold.md" not in payload
        return next(replies)
    validate_row_answer(row, args, ask)
    assert row["answer"] == "Measure [actual.md]"
    assert row["validation"]["draft_sha256"] == old_hash
    assert row["validation"]["status"] == "corrected" and row["validation"]["calls"] == 3
    assert "answer_relevance" not in row["scores"]


def test_validation_keeps_draft_on_bad_recheck():
    from evaluation.redshift_rag import validate_row_answer
    row, args = _validation_fixture()
    replies = iter(['{"verdict":"revise","issues":["Missing measure"]}', "Measure [invented.md]",
                    '{"verdict":"pass","issues":[]}'])
    validate_row_answer(row, args, lambda *a, **k: next(replies))
    assert row["answer"] == "Incomplete [actual.md]"
    assert row["validation"]["status"] == "unresolved"
    assert row["validation"]["calls"] == 3


def test_validation_pass_and_malformed_output():
    from evaluation.redshift_rag import validate_row_answer, parse_validation
    row, args = _validation_fixture()
    validate_row_answer(row, args, lambda *a, **k: '{"verdict":"pass","issues":[]}')
    assert row["validation"]["status"] == "unchanged" and row["validation"]["calls"] == 1
    row, args = _validation_fixture()
    validate_row_answer(row, args, lambda *a, **k: None)
    assert row["validation"]["status"] == "validator_error" and row["validation"]["calls"] == 1
    assert parse_validation('{"verdict":"pass","issues":["problem"]}') is None
    assert parse_validation('{"verdict":"revise","issues":[]}') is None

def test_holdout_dataset_is_distinct_and_balanced():
    from evaluation.redshift_rag import load_dataset
    dev, holdout = load_dataset("development"), load_dataset("holdout")
    assert len(holdout) == len(dev) == 24
    assert not ({r["id"] for r in dev} & {r["id"] for r in holdout})
    assert all(r["review_criteria"] for r in holdout)


def test_holdout_rejects_changed_generation_config():
    from evaluation.redshift_rag import HOLDOUT_CONFIG, HOLDOUT_POLICY, verify_holdout_capture
    row = {"dataset": "holdout", "answer": "test", "context_filter": {"policy": HOLDOUT_POLICY, "model": HOLDOUT_CONFIG["reranker_model"]},
           "retrieval_config": {k: HOLDOUT_CONFIG[k] for k in ("embedding_model", "reranker_model")},
           "generation": {**HOLDOUT_CONFIG, "provider": "ollama"}}
    verify_holdout_capture([row])
    row["generation"]["model"] = "other"
    try:
        verify_holdout_capture([row])
    except ValueError:
        pass
    else:
        raise AssertionError("Modified holdout model accepted")

def test_evidence_first_selects_exact_text_excludes_gold():
    from evaluation.redshift_rag import extractive_row_answer
    row, args = _validation_fixture()
    row["contexts"][0]["text"] = "# Title\n\nFirst check. Second check.\n\nSynthetic SentinelOps training runbook; advisory only, not an AWS production procedure."
    def ask(system, payload, *, max_tokens):
        import json
        data = json.loads(payload)
        assert "gold.md" not in payload and "Incomplete" not in payload
        assert [e["text"] for e in data["evidence"]] == ["First check.", "Second check."]
        return '{"selected_ids":["E2","E1"]}'
    extractive_row_answer(row, args, ask)
    assert row["answer"] == "- Second check. [actual.md]\n- First check. [actual.md]"
    assert row["evidence_first"]["status"] == "extractive"
    assert row["evidence_first"]["calls"] == 1
    assert "answer_relevance" not in row["scores"]


def test_evidence_first_rejects_invented_or_duplicate_evidence_ids():
    from evaluation.redshift_rag import extractive_row_answer, parse_selection
    row, args = _validation_fixture()
    extractive_row_answer(row, args, lambda *a, **k: '{"selected_ids":["E99"]}')
    assert row["answer"] == "Incomplete [actual.md]"
    assert row["evidence_first"]["status"] == "fallback_original"
    assert parse_selection('{"selected_ids":["E1","E1"]}', [{"id":"E1"}]) is None


def test_evidence_first_empty_selection_is_visible():
    from evaluation.redshift_rag import extractive_row_answer
    row, args = _validation_fixture()
    extractive_row_answer(row, args, lambda *a, **k: '{"selected_ids":[]}')
    assert row["evidence_first"]["status"] == "abstained"
    assert row["generation"]["citations"] == []

def test_runbook_first_selects_complete_document_without_gold():
    from evaluation.redshift_rag import runbook_first_row_answer
    row, args = _validation_fixture()
    row["contexts"].append({"source": "second.md", "chunk_id": "2", "text": "# Title\n\nFull first sentence. Full second sentence."})
    def ask(system, payload, *, max_tokens):
        import json
        data = json.loads(payload)
        assert "gold.md" not in payload and "Incomplete" not in payload
        if "runbooks" in data:
            return '{"selected_ids":["R2"]}'
        assert data["contexts"] == [row["contexts"][1]]
        return "Focused answer [second.md]"
    runbook_first_row_answer(row, args, ask)
    assert row["answer"] == "Focused answer [second.md]"
    assert row["runbook_first"]["selected_sources"] == ["second.md"]
    assert row["runbook_first"]["status"] == "synthesized"
    assert row["runbook_first"]["calls"] == 2
    assert "answer_relevance" not in row["scores"]


def test_runbook_first_single_context_skips_selection():
    from evaluation.redshift_rag import runbook_first_row_answer
    row, args = _validation_fixture()
    runbook_first_row_answer(row, args, lambda *a, **k: "Answer [actual.md]")
    assert row["runbook_first"]["calls"] == 1
    assert row["runbook_first"]["status"] == "synthesized"


def test_runbook_first_rejects_citation_to_unselected_source():
    from evaluation.redshift_rag import runbook_first_row_answer
    row, args = _validation_fixture()
    row["contexts"].append({"source": "second.md", "chunk_id": "2", "text": "Another source."})
    replies = iter(['{"selected_ids":["R2"]}', "Unsupported [actual.md]"])
    runbook_first_row_answer(row, args, lambda *a, **k: next(replies))
    assert row["answer"] == "Incomplete [actual.md]"
    assert row["runbook_first"]["status"] == "fallback_original"
    assert row["runbook_first"]["candidate_citations"]["invalid_citations"] == ["actual.md"]


def test_runbook_first_invalid_selection_keeps_original():
    from evaluation.redshift_rag import runbook_first_row_answer
    row, args = _validation_fixture()
    row["contexts"].append({"source": "second.md", "chunk_id": "2", "text": "Another source."})
    runbook_first_row_answer(row, args, lambda *a, **k: '{"selected_ids":["R99"]}')
    assert row["answer"] == "Incomplete [actual.md]"
    assert row["runbook_first"]["status"] == "fallback_original"
    assert row["runbook_first"]["calls"] == 1
