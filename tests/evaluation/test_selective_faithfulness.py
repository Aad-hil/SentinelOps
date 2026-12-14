"""Offline unit and integration tests for final RAG triad evaluation."""
import copy
import json
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from evaluation import answer_faithfulness as af
from evaluation import answer_relevance as ar
from evaluation import context_relevance as cr
from rag import query_decomposition as qd


class SelectiveRoutingTests(unittest.TestCase):
    def test_simple_question_skips_model(self):
        for query in (
            "Which CPU, lock and storage metrics should I check?",
            "How do I investigate rising query latency?",
            "After a release, what should I inspect?",
            "What are the cache and database symptoms?",
        ):
            with self.subTest(query=query), patch.object(qd, "build_opener") as opener:
                self.assertFalse(qd.eligible_for_decomposition(query))
                self.assertEqual(qd.decompose_ollama(
                    query, model=qd.DECOMPOSITION_MODEL, timeout=5, selective=True), [])
                opener.assert_not_called()

    def test_explicit_tasks_use_selective_prompt(self):
        query = "How can I verify a regression, exclude a traffic spike and decide whether rollback is safe?"
        self.assertTrue(qd.eligible_for_decomposition(query))
        with patch.object(qd, "build_opener") as opener:
            cm = MagicMock()
            response = {
                "done": True, "done_reason": "stop", "model": qd.DECOMPOSITION_MODEL,
                "message": {"content": json.dumps({"subqueries": ["How to verify a regression?", "How to exclude a spike?"]})},
            }
            # json.load reads from a stream.
            import io
            cm.__enter__.return_value = io.StringIO(json.dumps(response))
            opener.return_value.open.return_value = cm
            subqueries = qd.decompose_ollama(query, model=qd.DECOMPOSITION_MODEL, timeout=5, selective=True)
            self.assertEqual(len(subqueries), 2)
            request = opener.return_value.open.call_args.args[0]
            body = json.loads(request.data)
            self.assertEqual(body["messages"][0]["content"], qd.SELECTIVE_PROMPT)

    def test_legacy_config_unchanged(self):
        self.assertEqual(qd.decomposition_config()["prompt_version"], "sentinelops-query-decomposition-v1")
        self.assertNotIn("routing", qd.decomposition_config())
        self.assertEqual(cr.configuration("selective")["top_k"], cr.CONFIG["top_k"])
        self.assertEqual(cr.configuration("selective")["parent_index_strategy"], "document")

    def test_ineligible_trace_rejected_and_baseline_preserved(self):
        question = cr.load_questions("development")[0]
        doc = SimpleNamespace(source="source-a", chunk_id="a", content="Check CPU.")
        baseline = cr.make_case(question, [doc])
        trace = {"subqueries": [], "baseline_contexts": baseline["contexts"], "rankings": []}
        case = cr.make_case(question, [doc], decomposition_trace=trace)
        config = cr.configuration("selective")
        cr._validate_decomposition_trace(case, config)
        trace["subqueries"] = ["Check CPU?", "Check locks?"]
        with self.assertRaisesRegex(ValueError, "ineligible"):
            cr._validate_decomposition_trace(case, config)


def captured_answer(answer="Check CPU. Check locks.", finish="stop"):
    question = cr.load_questions("development")[0]
    doc = SimpleNamespace(source="source-a", chunk_id="a", content="Check CPU. Check locks.")
    case = cr.make_case(question, [doc])
    context = {
        "schema_version": cr.SCHEMA_VERSION, "rubric": cr.RUBRIC,
        "dataset": "development", "scope": "selected", "query_ids": [question["id"]],
        "retrieval_config": cr.configuration("document"), "cases": [case],
    }
    pack = ar.prepare_capture([context], "qwen2.5:7b")
    pack["variants"][0]["answers"][0]["result"] = ar.make_result(
        case, pack["generation"], {"answer": answer, "finish_reason": finish})
    return pack


class IdenticalPromptTests(unittest.TestCase):
    def test_identical_baseline_and_selective_prompt_only_generate_once(self):
        doc = captured_answer()["variants"][0]["capture"]
        selective = copy.deepcopy(doc)
        selective["retrieval_config"] = cr.configuration("selective")
        case = doc["cases"][0]
        trace = {"subqueries": [], "baseline_contexts": case["contexts"], "rankings": []}
        result = SimpleNamespace(source="source-a", chunk_id="a", content="Check CPU. Check locks.")
        selective["cases"] = [cr.make_case(case, [result], decomposition_trace=trace)]
        pack = ar.prepare_capture([doc, selective], "qwen2.5:7b")
        gen = MagicMock(return_value={"answer": "Check CPU.", "finish_reason": "stop"})
        with tempfile.TemporaryDirectory() as directory:
            ar.capture_answers(pack, Path(directory) / "answers.json", 10, gen, reuse_identical_prompts=True)
        gen.assert_called_once()
        a, b = [v["answers"][0]["result"] for v in pack["variants"]]
        self.assertEqual(a["answer"], b["answer"])
        self.assertEqual(b["reused_from"]["answer_sha256"], a["answer_sha256"])
        self.assertNotEqual(a["answer_sha256"], b["answer_sha256"])
        ar.validate_answer_capture(pack)


class FaithfulnessTests(unittest.TestCase):
    def test_supported_requires_literal_evidence_and_passes(self):
        pack = af.prepare_review(captured_answer())
        for unit, quote in zip(pack["reviews"][0]["units"], ("Check CPU.", "Check locks."), strict=True):
            unit.update(verdict="supported", reason="Explicit instruction.", evidence=[{"rank": 1, "quote": quote}])
        self.assertTrue(af.summarize(pack)["variants"][0]["passed"])
        tampered = copy.deepcopy(pack)
        tampered["reviews"][0]["units"][0]["evidence"][0]["quote"] = "Invented quote"
        with self.assertRaisesRegex(ValueError, "not present"):
            af.summarize(tampered)

    def test_missing_and_stale_reviews_fail_closed(self):
        p = af.prepare_review(captured_answer())
        with self.assertRaises(ValueError):
            af.summarize(p)
        p["reviews"][0]["answer_sha256"] = "old"
        with self.assertRaisesRegex(ValueError, "stale"):
            af.summarize(p)

    def test_unsupported_penalized(self):
        p = af.prepare_review(captured_answer())
        one, two = p["reviews"][0]["units"]
        one.update(verdict="supported", reason="Explicit.", evidence=[{"rank": 1, "quote": "Check CPU."}])
        two.update(verdict="borderline", reason="Simulated ambiguous evidence")
        summary = af.summarize(p)["variants"][0]
        self.assertEqual(summary["mean_faithfulness"], 0.5)
        self.assertEqual(summary["non_supported_units"], 1)
        self.assertFalse(summary["passed"])

    def test_abstention_and_empty_cannot_fake_perfect_score(self):
        p = af.prepare_review(captured_answer("Not enough information."))
        p["reviews"][0]["units"][0].update(verdict="abstention", reason="Simulated abstention")
        summary = af.summarize(p)["variants"][0]
        self.assertEqual(summary["unscorable_answers"], 1)
        self.assertFalse(summary["passed"])
        self.assertFalse(af.summarize(af.prepare_review(captured_answer("")))["variants"][0]["passed"])

    def test_truncated_answer_cannot_pass(self):
        p = af.prepare_review(captured_answer("Check CPU.", finish="length"))
        p["reviews"][0]["units"][0].update(
            verdict="supported", reason="Explicit.", evidence=[{"rank": 1, "quote": "Check CPU."}])
        self.assertFalse(af.summarize(p)["variants"][0]["passed"])


if __name__ == "__main__":
    unittest.main()
