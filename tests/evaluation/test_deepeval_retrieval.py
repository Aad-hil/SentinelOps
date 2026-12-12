"""Offline integration tests against the optional DeepEval package."""

import asyncio
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path

from evaluation.retrieval_metrics import mean_precision_at_k
from scripts.evaluate_retrieval import summarize

HAS_DEEPEVAL = find_spec("deepeval") is not None
if HAS_DEEPEVAL:
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
    from deepeval.test_case import LLMTestCase

    from evaluation.deepeval_retrieval import SourcePrecisionMetric, evaluate_precision


@unittest.skipUnless(HAS_DEEPEVAL, "Install the evaluation extra to test DeepEval")
class DeepEvalRetrievalTests(unittest.TestCase):
    def test_sync_and_async_metric(self):
        case = LLMTestCase(
            input="query",
            actual_output="",
            retrieval_context=["a", "a", "x", "b"],
            context=["a", "b"],
        )
        metric = SourcePrecisionMetric(3)
        self.assertEqual(metric.measure(case), 1 / 3)
        self.assertEqual(asyncio.run(metric.a_measure(case)), 1 / 3)
        self.assertTrue(metric.is_successful())
        self.assertIn("1 distinct relevant", metric.reason)
        self.assertEqual(SourcePrecisionMetric(5).measure(case), 0.4)

    def test_missing_context_rejected(self):
        metric = SourcePrecisionMetric(3)
        with self.assertRaises(ValueError):
            metric.measure(LLMTestCase(input="query", actual_output=""))
        self.assertFalse(metric.is_successful())

    def test_macro_parity_with_duplicates_short_and_empty_results(self):
        ranked = [["a", "a", "b", "noise"], [], ["c"], ["x", "y", "z", "d"]]
        relevant = [{"a", "b"}, {"a"}, {"c"}, {"d"}]
        result = evaluate_precision(["q1", "q2", "q3", "q4"], ranked, relevant)
        for k in (3, 5):
            self.assertEqual(result[k], mean_precision_at_k(ranked, relevant, k))

    def test_dataset_ideal_ranking_ceiling(self):
        path = Path(__file__).resolve().parents[2] / "evaluation" / "retrieval_cases.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        ranked = [case["relevant_sources"] for case in cases]
        self.assertEqual(
            evaluate_precision(
                [case["query"] for case in cases], ranked, [set(s) for s in ranked]
            ),
            {3: 110 / 150, 5: 0.536},
        )

    def test_invalid_alignment_and_cutoff(self):
        with self.assertRaises(ValueError):
            evaluate_precision([], [], [])
        with self.assertRaises(ValueError):
            evaluate_precision(["q"], [], [{"a"}])
        with self.assertRaises(ValueError):
            SourcePrecisionMetric(0)

    def test_summary_macro_thresholds_not_per_query_thresholds(self):
        ranked = [["a"]] * 17 + [[]] * 3
        relevant = [{"a"}] * 20
        output = io.StringIO()
        with redirect_stdout(output):
            summarize(
                ranked, relevant, [1] * 17 + [0] * 3, [0] * 20, label="Test",
                framework="deepeval", queries=[f"q{i}" for i in range(20)],
            )
        self.assertIn("Precision evaluator: DeepEval", output.getvalue())
        self.assertIn("Precision@5:        0.170 (17.00%) | target >= 17.00% | ceiling 20.00% (85% required) | PASS",
                      output.getvalue())

    def test_native_and_deepeval_summary_gate_parity(self):
        ranked = [["a", "a", "b"], ["c"], []]
        relevant = [{"a", "b"}, {"c"}, {"d"}]
        summaries = []
        for framework in ("native", "deepeval"):
            output = io.StringIO()
            with redirect_stdout(output):
                summarize(
                    ranked, relevant, [2, 1, 0], [1, 0, 0], label="Parity",
                    framework=framework, queries=["q1", "q2", "q3"],
                )
            summaries.append([
                line for line in output.getvalue().splitlines()
                if line.startswith(("Precision@", "Recall@"))
            ])
        self.assertEqual(summaries[0], summaries[1])
