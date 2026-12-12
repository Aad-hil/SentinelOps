"""Test the context-relevance harness without live models or network calls."""
import copy
import io
import json
from unittest.mock import MagicMock

import pytest

from evaluation import context_relevance as cr
from rag.retrieval import RetrievalResult


def result(text, source="runbooks/a.md"):
    return RetrievalResult(text, source, "runbooks", source + "::document", 0.5, {})


def pack_for(cases, scope="selected"):
    return {
        "schema_version": cr.SCHEMA_VERSION, "rubric": cr.RUBRIC,
        "dataset": "development", "scope": scope,
        "query_ids": [case["id"] for case in cases], "retrieval_config": dict(cr.CONFIG),
        "cases": cases,
    }


def test_unit_segmentation_retains_headings_and_actual_text():
    contexts = [{"rank": 1, "content": "# Database\n\n## Checks\n- Inspect CPU. Check locks.\n- Compare replicas.\n"}]
    units = cr.text_units(contexts)
    assert [unit["text"] for unit in units] == ["Inspect CPU.", "Check locks.", "Compare replicas."]
    assert [unit["unit_id"] for unit in units] == [1, 2, 3]
    assert all(unit["heading"] == "Database / Checks" for unit in units)
    assert all(unit["rank"] == 1 for unit in units)


def test_capture_uses_existing_fused_retrieval_and_exports_original_text(monkeypatch):
    candidates = [result(f"Content {i}.", f"source-{i}") for i in range(8)]
    retriever = MagicMock()
    retriever.retrieve.return_value = candidates
    create_retriever = MagicMock(return_value=retriever)
    monkeypatch.setattr("scripts.evaluate_retrieval.build_evaluation_retriever", create_retriever)
    reranker = MagicMock()
    reranker.score.return_value = list(range(8))
    create_reranker = MagicMock(return_value=reranker)
    monkeypatch.setattr("rag.reranking.LocalCrossEncoderReranker", create_reranker)
    pack = cr.capture("development", ["db-cpu-001"])
    cr.validate_pack(pack)
    case = pack["cases"][0]
    retriever.retrieve.assert_called_once_with(case["query"], top_k=20)
    create_retriever.assert_called_once_with(
        "local", cr.PROJECT_ROOT / "knowledge",
        embedding_model=cr.CONFIG["embedding_model"], chunking_strategy="document",
    )
    create_reranker.assert_called_once_with(model_name=cr.CONFIG["reranker_model"], device="cpu")
    assert {item["source"] for item in case["contexts"]} == {f"source-{i}" for i in range(3, 8)}
    for item in case["contexts"]:
        original = next(candidate for candidate in candidates if candidate.source == item["source"])
        assert item["content"] == original.content
    assert case["labels"] is None
    assert "relevant_sources" not in case


def test_score_uses_text_unit_labels_not_source_metadata():
    questions = cr.load_questions("development")
    one = cr.make_case(questions[0], [result("Relevant. Irrelevant.")])
    two = cr.make_case(questions[1], [result("Relevant. Relevant. Relevant.")])
    one["labels"] = [1, 0]
    two["labels"] = [1, 1, 1]
    summary = cr.summarize(pack_for([one, two]))
    assert summary["mean_relevance"] == 0.75
    assert summary["micro_relevance"] == 0.8
    assert not summary["passed"]
    one["labels"] = [1, 1]
    assert cr.summarize(pack_for([one, two]))["passed"]


@pytest.mark.parametrize("labels", [None, [1], [1, 0, 1], [True, False], [1, 2], ["1", "0"]])
def test_incomplete_or_invalid_labels_fail_closed(labels):
    case = cr.make_case(cr.load_questions("development")[0], [result("First. Second.")])
    case["labels"] = labels
    with pytest.raises(ValueError, match="binary integer"):
        cr.summarize(pack_for([case]))


def test_empty_retrieval_cannot_pass():
    case = cr.make_case(cr.load_questions("development")[0], [])
    case["labels"] = []
    summary = cr.summarize(pack_for([case]))
    assert summary["mean_relevance"] == 0.0
    assert summary["empty_queries"] == 1
    assert not summary["passed"]


def test_content_and_scope_guard():
    case = cr.make_case(cr.load_questions("development")[0], [result("Original content.")])
    case["labels"] = [1]
    pack = pack_for([case])
    modified = copy.deepcopy(pack)
    modified["cases"][0]["contexts"][0]["content"] = "Different content."
    with pytest.raises(ValueError, match="stale"):
        cr.summarize(modified)
    modified = copy.deepcopy(pack)
    modified["cases"][0]["units"][0]["text"] = "Different unit."
    with pytest.raises(ValueError, match="stale"):
        cr.summarize(modified)
    with pytest.raises(ValueError, match="scope"):
        cr.summarize(pack_for([case], scope="full"))


def test_calibration_positive_and_negative_and_rejects_all_yes():
    expected = iter(labels for _, _, labels in cr.calibration_cases())
    controls = cr.calibrate(lambda query, units: next(expected))
    assert len(controls) == 3
    assert all(control["passed"] for control in controls)
    with pytest.raises(ValueError, match="calibration failed"):
        cr.calibrate(lambda query, units: [1] * len(units))


def test_judge_real_http_request_shape_with_mocked_response(monkeypatch):
    units = cr.text_units([{"rank": 1, "content": "# Cache\nInspect hit rate. Check disk space."}])
    response_body = {"done": True, "done_reason": "stop", "message": {"content": '{"labels":[1,0]}'}}
    client = MagicMock()
    client.open.return_value = io.BytesIO(json.dumps(response_body).encode())
    monkeypatch.setattr(cr, "build_opener", lambda *_: client)
    labels = cr.judge_ollama("Check cache failure", units, model="qwen2.5:7b", timeout=180)
    assert labels == [1, 0]
    request = client.open.call_args.args[0]
    assert request.full_url == cr.OLLAMA_URL
    payload = json.loads(request.data)
    assert payload["stream"] is False
    assert payload["format"]["properties"]["labels"]["minItems"] == 2
    assert "Inspect hit rate." in payload["messages"][0]["content"]
    assert "relevant_sources" not in payload["messages"][0]["content"]
    assert client.open.call_args.kwargs["timeout"] == 180


def test_truncated_judge_response_cannot_be_scored(monkeypatch):
    client = MagicMock()
    client.open.return_value = io.BytesIO(b'{"done":true,"done_reason":"length","message":{"content":"{}"}}')
    monkeypatch.setattr(cr, "build_opener", lambda *_: client)
    with pytest.raises(ValueError, match="Incomplete"):
        cr.judge_ollama("Question", [{"unit_id": 1, "heading": "", "text": "Content"}], model="local", timeout=1)


def test_offline_cli_reports_review_not_llm_score(tmp_path, monkeypatch):
    case = cr.make_case(cr.load_questions("development")[0], [result("Check production CPU.")])
    case["labels"] = [1]
    inp, out = tmp_path / "capture.json", tmp_path / "review.json"
    cr.write_json(inp, pack_for([case]))
    monkeypatch.setattr("sys.argv", ["context_relevance", "score", "--input", str(inp),
                                    "--export", str(out), "--reviewer", "test reviewer"])
    assert cr.main() == 0
    reviewed = json.loads(out.read_text())
    assert reviewed["review"]["method"] == "saved-review-labels"
    assert reviewed["summary"]["scope"] == "selected"
    assert reviewed["summary"]["passed"]


def test_judge_checkpoint_and_resume_after_timeout(tmp_path, monkeypatch):
    questions = cr.load_questions("development")[:2]
    cases = [cr.make_case(question, [result("Check CPU.")]) for question in questions]
    source = tmp_path / "capture.json"
    partial = tmp_path / "partial.json"
    final = tmp_path / "final.json"
    cr.write_json(source, pack_for(cases))
    monkeypatch.setattr(cr, "calibrate", lambda judge: [{"passed": True}])
    calls = iter(([1], TimeoutError("injected")))

    def fail_second(*args, **kwargs):
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(cr, "judge_ollama", fail_second)
    monkeypatch.setattr("sys.argv", ["context_relevance", "judge", "--input", str(source),
                                    "--export", str(partial)])
    assert cr.main() == 2
    saved = json.loads(partial.read_text())
    assert saved["review"]["status"] == "incomplete"
    assert "summary" not in saved
    assert [case["labels"] for case in saved["cases"]] == [[1], None]

    judge = MagicMock(return_value=[1])
    monkeypatch.setattr(cr, "judge_ollama", judge)
    monkeypatch.setattr("sys.argv", ["context_relevance", "judge", "--input", str(partial),
                                    "--export", str(final), "--resume"])
    assert cr.main() == 0
    assert judge.call_count == 1
    assert judge.call_args.args[0] == questions[1]["query"]
    assert json.loads(final.read_text())["review"]["status"] == "complete"
