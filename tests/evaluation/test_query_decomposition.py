"""Offline experiments: validate bounded decomposition and traceable pairing."""
from __future__ import annotations

import io
import json
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from evaluation.answer_relevance import (
    make_result,
    prepare_capture,
    reuse_generated_answers,
    validate_answer_capture,
)
from evaluation.context_relevance import (
    _captured_contexts,
    capture,
    configuration,
    load_questions,
    make_case,
    source_recall_summary,
    validate_pack,
)
from rag.query_decomposition import (
    decompose_ollama,
    normalize_model_subqueries,
    select_sources,
    validate_subqueries,
)

Q = "gold-multihop-001"
ORIGINAL = [
    "deployment/deployment-validation.md", "runbooks/database-high-cpu.md",
    "runbooks/application-error-rate.md", "incidents/inc-002-summary.md",
    "architecture/database-topology.md",
]
SUBQUERIES = [
    "How should release correlation be validated?",
    "How can a traffic spike be excluded?",
    "How should rollback compatibility and safety be checked?",
]
FOCUSED = [
    [ORIGINAL[0], ORIGINAL[1]],
    ["runbooks/traffic-spike.md", ORIGINAL[1]],
    ["runbooks/deployment-rollback.md", ORIGINAL[0]],
]


def docs(sources):
    return [
        SimpleNamespace(source=s, chunk_id=f"{s}::document", content=f"# Runbook\nInvestigate {s}.")
        for s in sources
    ]


def pack(strategy, case):
    return {
        "schema_version": 1, "rubric": "semantic-text-unit-v1", "dataset": "development",
        "scope": "selected", "query_ids": [case["id"]],
        "retrieval_config": configuration(strategy), "cases": [case],
    }


def fixture(subqueries=SUBQUERIES, focused=FOCUSED):
    question = next(q for q in load_questions("development") if q["id"] == Q)
    original = docs(ORIGINAL)
    ranked = [docs(r) for r in focused]
    trace = {
        "subqueries": list(subqueries),
        "baseline_contexts": _captured_contexts(original),
        "rankings": [
            {"query": q, "contexts": _captured_contexts(r)}
            for q, r in zip(subqueries, ranked, strict=True)
        ],
    }
    selected = select_sources(ORIGINAL, focused, top_k=5)
    d = pack("document", make_case(question, original))
    e = pack("decomposed", make_case(question, docs(selected), decomposition_trace=trace))
    return d, e


class DecompositionTests(unittest.TestCase):
    def test_bounded_coverage_and_deduplication(self):
        r = select_sources(ORIGINAL, FOCUSED, top_k=5)
        self.assertEqual(r[:3], [ORIGINAL[0], "runbooks/traffic-spike.md",
                                "runbooks/deployment-rollback.md"])
        self.assertEqual(len(r), len(set(r)))
        self.assertEqual(len(r), 5)
        self.assertEqual(select_sources(ORIGINAL, [], top_k=5), ORIGINAL)
        self.assertEqual(select_sources(["a", "b", "c"], [["a"], ["a", "d"]], top_k=2), ["a", "d"])

    def test_validated_subqueries_no_single_duplicate_or_empty(self):
        self.assertEqual(validate_subqueries("Original?", []), [])
        self.assertEqual(validate_subqueries("Original?", [" A ", "B"]), ["A", "B"])
        for invalid in [["only"], ["x", "X"], ["Original?", "B"],
                        ["", "B"], ["A", "B", "C", "D"], ["A", 2]]:
            with self.assertRaises(ValueError):
                validate_subqueries("Original?", invalid)

    def test_model_output_single_question_uses_original_ranking(self):
        for supplied in ([], ["Single rewritten query?"], ["  Original?  "],
                         ["One?", " one? "], ["Original?", "One?"]):
            with self.subTest(supplied=supplied):
                self.assertEqual(normalize_model_subqueries("Original?", supplied), [])

    def test_model_output_removes_exact_duplicate_and_original_queries(self):
        self.assertEqual(
            normalize_model_subqueries("Original?", ["Original?", " First? ", "Second?"]),
            ["First?", "Second?"],
        )
        self.assertEqual(
            normalize_model_subqueries("Original?", ["A?", " a? ", "B?"]),
            ["A?", "B?"],
        )

    def test_model_output_malformed_still_fails_closed(self):
        for invalid in (None, "A?", {"query": "A?"}, [""], [123],
                        ["A?", "B?", "C?", "D?"], ["x" * 601]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                normalize_model_subqueries("Original?", invalid)

    @patch("rag.query_decomposition.build_opener")
    def test_actual_local_response_single_question_is_normalized(self, opener):
        raw = {
            "done": True, "done_reason": "stop", "model": "qwen2.5:7b",
            "message": {"content": json.dumps({"subqueries": ["One focused question?"]})},
        }
        cm = MagicMock()
        cm.__enter__.return_value = io.StringIO(json.dumps(raw))
        opener.return_value.open.return_value = cm
        self.assertEqual(
            decompose_ollama("A single information need?", model="qwen2.5:7b", timeout=2),
            [],
        )

    @patch("rag.query_decomposition.build_opener")
    def test_local_model_receives_only_question(self, opener):
        raw = {
            "done": True, "done_reason": "stop", "model": "qwen2.5:7b",
            "message": {"content": json.dumps({"subqueries": SUBQUERIES})},
        }
        cm = MagicMock()
        cm.__enter__.return_value = io.StringIO(json.dumps(raw))
        opener.return_value.open.return_value = cm
        self.assertEqual(decompose_ollama("A complex question?", model="qwen2.5:7b", timeout=2),
                         SUBQUERIES)
        req = opener.return_value.open.call_args.args[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:11434/api/chat")
        body = json.loads(req.data)
        self.assertEqual(json.loads(body["messages"][1]["content"]), {"question": "A complex question?"})

    def test_replay_integrity_and_source_recall(self):
        original, decomposed = fixture()
        validate_pack(original)
        validate_pack(decomposed)
        s = source_recall_summary(decomposed)
        self.assertEqual(s["original_source_recall_at_5"], 4 / 8)
        self.assertEqual(s["source_recall_at_5"], 5 / 8)
        self.assertEqual(s["decomposed_queries"], 1)
        self.assertEqual(s["total_subqueries"], 3)
        case = decomposed["cases"][0]
        case["contexts"] = list(reversed(case["contexts"]))
        for i, ctx in enumerate(case["contexts"], 1):
            ctx["rank"] = i
        with self.assertRaisesRegex(ValueError, "selection does not match"):
            validate_pack(decomposed)

    def test_zero_subqueries_exact_baseline(self):
        original, decomposed = fixture([], [])
        validate_pack(decomposed)
        self.assertEqual(original["cases"][0]["contexts"], decomposed["cases"][0]["contexts"])
        self.assertEqual(source_recall_summary(decomposed)["source_recall_gain"], 0)

    def test_pairing_and_baseline_reuse(self):
        original, decomposed = fixture()
        previous = prepare_capture([original], "qwen2.5:7b")
        v = previous["variants"][0]
        v["answers"][0]["result"] = make_result(
            v["capture"]["cases"][0], previous["generation"],
            {"answer": "Check query timing.", "finish_reason": "stop"},
        )
        v["answers"][0]["result"].update(labels=[1], coverage="partial", review_reason="prior")
        planned = prepare_capture([original, decomposed], "qwen2.5:7b")
        self.assertEqual(reuse_generated_answers(planned, previous), 1)
        result = planned["variants"][0]["answers"][0]["result"]
        self.assertEqual(result["answer"], "Check query timing.")
        self.assertIsNone(result["labels"])
        self.assertEqual(result["reused_from"]["answer_sha256"], result["answer_sha256"])
        self.assertIsNone(planned["variants"][1]["answers"][0]["result"])
        validate_answer_capture(planned)
        with self.assertRaises(ValueError):
            reuse_generated_answers(prepare_capture([original], "different:3b"), previous)

    def test_comparison_rejects_different_original_rankings(self):
        original, decomposed = fixture()
        q = {"id": Q, "query": original["cases"][0]["query"]}
        different = pack("document", make_case(q, docs(list(reversed(ORIGINAL)))))
        with self.assertRaisesRegex(ValueError, "baseline differs"):
            prepare_capture([different, decomposed], "qwen2.5:7b")

    def test_trace_hash_binds_even_unselected_rankings(self):
        _, decomposed = fixture()
        case = decomposed["cases"][0]
        case["decomposition_trace"]["subqueries"][0] = "Altered subquery"
        case["decomposition_trace"]["rankings"][0]["query"] = "Altered subquery"
        with self.assertRaisesRegex(ValueError, "stale or modified"):
            validate_pack(decomposed)

    def test_capture_uses_per_query_original_ranker_and_document_index(self):
        fake_hierarchy = ModuleType("rag.hierarchical")
        fake_hierarchy.select_hierarchical_topics = MagicMock()
        fake_reranker = ModuleType("rag.reranking")
        fake_reranker.LocalCrossEncoderReranker = MagicMock()
        fake_reranker.select_adaptive_topics = MagicMock()
        original_query = next(q["query"] for q in load_questions("development") if q["id"] == Q)
        rankings = {original_query: ORIGINAL, **dict(zip(SUBQUERIES, FOCUSED))}
        retriever = MagicMock()
        retriever.retrieve.side_effect = lambda q, top_k: docs(rankings[q])
        with (
            patch.dict(sys.modules, {"rag.hierarchical": fake_hierarchy, "rag.reranking": fake_reranker}),
            patch("rag.query_decomposition.decompose_ollama", return_value=SUBQUERIES) as split,
            patch("scripts.evaluate_retrieval.build_evaluation_retriever", return_value=retriever) as build,
            patch("scripts.evaluate_retrieval.rank_configurations",
                  side_effect=lambda q, candidates, rr, **kw: (candidates, candidates, candidates)) as rank,
            patch("scripts.evaluate_retrieval.fuse_top_k", side_effect=lambda base, div: div),
        ):
            captured = capture("development", [Q], strategy="decomposed")
        validate_pack(captured)
        self.assertEqual(build.call_args.kwargs["chunking_strategy"], "document")
        self.assertEqual(split.call_args.args, (original_query,))
        self.assertEqual(rank.call_count, 4)
        self.assertEqual([call.args[0] for call in retriever.retrieve.call_args_list],
                         [original_query, *SUBQUERIES])
        self.assertTrue(all(call.kwargs["top_k"] == 20 for call in retriever.retrieve.call_args_list))
        self.assertEqual(captured["cases"][0]["contexts"][1]["source"], "runbooks/traffic-spike.md")


if __name__ == "__main__":
    unittest.main()
