"""Offline tests: no local model, network, Qdrant or external judge required."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from evaluation.answer_relevance import (
    answer_units,
    capture_answers,
    format_report,
    generate_ollama,
    make_result,
    prepare_capture,
    request_body,
    resume_capture,
    summarize,
    validate_answer_capture,
)
from evaluation.context_relevance import configuration, load_questions, make_case
from rag.topic_chunking import markdown_topics


def source_capture(strategy="document", text="# Runbook\n## Checks\nInspect database CPU. Examine query latency."):
    questions = load_questions("development")[:2]
    source = "runbooks/database-high-cpu.md"
    parent = SimpleNamespace(source=source, chunk_id=f"{source}::document", content=text)
    child = SimpleNamespace(source=source, chunk_id=f"{source}::topic-0",
                            content=markdown_topics(text)[0].content)
    cases = [
        make_case(q, [parent]) if strategy == "document"
        else make_case(q, [child], parents=[parent]) for q in questions
    ]
    return {
        "schema_version": 1, "rubric": "semantic-text-unit-v1",
        "dataset": "development", "scope": "selected",
        "query_ids": [q["id"] for q in questions],
        "retrieval_config": configuration(strategy, -6),
        "cases": cases,
    }


def generated(case, generation, timeout):
    return {"answer": "Check database CPU. Inspect query latency. Discuss movies.",
            "finish_reason": "stop"}


def label(pack, variant_index, case_index, labels, coverage="complete"):
    result = pack["variants"][variant_index]["answers"][case_index]["result"]
    result.update(labels=labels, coverage=coverage, review_reason="Reviewed against the question.")


class AnswerRelevanceTests(unittest.TestCase):
    def setUp(self):
        self.document = source_capture()
        self.hierarchical = source_capture("hierarchical")
        self.plan = prepare_capture([self.document, self.hierarchical], "qwen2.5:7b")

    def completed(self):
        pack = copy.deepcopy(self.plan)
        for variant in pack["variants"]:
            for case, entry in zip(variant["capture"]["cases"], variant["answers"], strict=True):
                entry["result"] = make_result(case, pack["generation"], generated(case, None, None))
        return pack

    def test_prompt_only_contains_actual_selected_context_and_query(self):
        case = self.plan["variants"][1]["capture"]["cases"][0]
        body = request_body(case, self.plan["generation"])
        payload = json.loads(body["messages"][1]["content"])
        self.assertEqual(payload["question"], case["query"])
        self.assertEqual(payload["retrieved_context"], [
            {"source": c["source"], "text": c["content"]} for c in case["contexts"]
        ])
        self.assertNotIn("parent_contexts", payload)
        self.assertNotIn("relevant_sources", payload)
        self.assertNotIn("labels", payload)
        self.assertNotIn("Examine query latency", body["messages"][1]["content"])

    def test_existing_review_labels_removed(self):
        self.document["cases"][0]["labels"] = [1, 0]
        pack = prepare_capture([self.document], "qwen2.5:7b")
        self.assertIsNone(pack["variants"][0]["capture"]["cases"][0]["labels"])

    def test_scope_and_duplicate_config_rejected(self):
        subset = prepare_capture([self.document, self.hierarchical], "qwen2.5:7b",
                                 [self.document["query_ids"][0]])
        self.assertEqual(len(subset["query_ids"]), 1)
        with self.assertRaises(ValueError):
            prepare_capture([self.document, self.document], "qwen2.5:7b")
        with self.assertRaises(ValueError):
            prepare_capture([self.document], "qwen2.5:7b", ["not-a-query"])
        with self.assertRaises(ValueError):
            prepare_capture([self.document], "cloud-model")

    def test_hierarchy_parent_changed_rejected(self):
        other = source_capture("hierarchical", "# Other\nDifferent text.")
        with self.assertRaisesRegex(ValueError, "parents differ"):
            prepare_capture([other, self.document], "qwen2.5:7b")

    def test_semantic_macro_and_coverage_diagnostics(self):
        pack = self.completed()
        for i in range(2):
            label(pack, 0, i, [1, 1, 1], "partial")
            label(pack, 1, i, [1, 1, 0], "complete")
        summary = summarize(pack)
        doc, hier = summary["variants"]
        self.assertEqual(doc["mean_relevance"], 1)
        self.assertEqual(doc["mean_answer_coverage"], 0.5)
        self.assertTrue(doc["passed"])
        self.assertAlmostEqual(hier["mean_relevance"], 2 / 3)
        self.assertFalse(hier["passed"])
        self.assertIn("not a full-dataset pass", format_report(summary))

    def test_nonanswer_guard_even_if_topical(self):
        pack = self.completed()
        for i in range(2):
            label(pack, 0, i, [1, 1, 1], "none" if i == 0 else "complete")
            label(pack, 1, i, [1, 1, 1])
        s = summarize(pack)["variants"][0]
        self.assertEqual(s["mean_relevance"], 1)
        self.assertEqual(s["unanswered_questions"], 1)
        self.assertFalse(s["passed"])

    def test_empty_answer_penalized_and_length_reported(self):
        pack = self.completed()
        v = pack["variants"][0]
        v["answers"][0]["result"] = make_result(
            v["capture"]["cases"][0], pack["generation"], {"answer": "", "finish_reason": "length"})
        label(pack, 0, 0, [], "none")
        label(pack, 0, 1, [1, 1, 1])
        for i in range(2):
            label(pack, 1, i, [1, 1, 1])
        s = summarize(pack)["variants"][0]
        self.assertEqual(s["mean_relevance"], 0.5)
        self.assertEqual(s["empty_answers"], 1)
        self.assertEqual(s["truncated_answers"], 1)

    def test_incomplete_and_stale_answers_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing generated answer"):
            summarize(self.plan)
        pack = self.completed()
        with self.assertRaises(ValueError):
            summarize(pack)
        pack["variants"][0]["answers"][0]["result"]["answer"] = "Modified"
        with self.assertRaisesRegex(ValueError, "stale"):
            validate_answer_capture(pack)

    def test_zero_relevant_units_cannot_be_complete(self):
        pack = self.completed()
        for i in range(2):
            label(pack, 0, i, [0, 0, 0], "complete")
            label(pack, 1, i, [1, 1, 1])
        with self.assertRaisesRegex(ValueError, "no relevant text"):
            summarize(pack)

    def test_heading_only_answer_is_reviewable(self):
        self.assertEqual(len(answer_units("# Generic heading")), 1)
        self.assertEqual(answer_units(" "), [])

    def test_capture_saves_progress_and_resume_skips_completed(self):
        calls = []
        def interrupt(case, generation, timeout):
            calls.append(case["id"])
            if len(calls) == 2:
                raise TimeoutError("simulated")
            return generated(case, generation, timeout)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "capture.json"
            with self.assertRaises(TimeoutError):
                capture_answers(copy.deepcopy(self.plan), path, 5, interrupt)
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertIsNotNone(saved["variants"][0]["answers"][0]["result"])
            self.assertIsNone(saved["variants"][1]["answers"][0]["result"])
            resumed = resume_capture(saved, self.plan)
            resumed_calls = []
            def finish(case, generation, timeout):
                resumed_calls.append(case["id"])
                return generated(case, generation, timeout)
            capture_answers(resumed, path, 5, finish)
            self.assertEqual(len(resumed_calls), 3)
            complete = json.loads(path.read_text(encoding="utf-8"))
            validate_answer_capture(complete)
            with self.assertRaises(ValueError):
                resume_capture(complete, prepare_capture([self.document, self.hierarchical], "other:3b"))

    @patch("evaluation.answer_relevance.build_opener")
    def test_local_generation_retains_raw_answer(self, opener):
        import io
        response = {"done": True, "model": "qwen2.5:7b",
                    "message": {"content": "  Inspect CPU.\n"}, "done_reason": "stop"}
        cm = MagicMock()
        cm.__enter__.return_value = io.StringIO(json.dumps(response))
        opener.return_value.open.return_value = cm
        case = self.plan["variants"][0]["capture"]["cases"][0]
        actual = generate_ollama(case, self.plan["generation"], 9)
        self.assertEqual(actual["answer"], response["message"]["content"])
        request = opener.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(json.loads(request.data), request_body(case, self.plan["generation"]))


if __name__ == "__main__":
    unittest.main()
