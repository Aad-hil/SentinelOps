"""Offline tests for source-level retrieval precision and benchmark reporting."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from evaluation.retrieval_metrics import mean_precision_at_k, precision_at_k
from scripts.evaluate_retrieval import summarize

DATASET = Path(__file__).resolve().parents[2] / "evaluation" / "retrieval_cases.json"


class RetrievalPrecisionTests(unittest.TestCase):
    def test_precision_at_three_and_five(self):
        ranked = ["a", "noise", "b", "c", "other"]
        relevant = {"a", "b", "c"}
        self.assertAlmostEqual(precision_at_k(ranked, relevant, 3), 2 / 3)
        self.assertEqual(precision_at_k(ranked, relevant, 5), 0.6)

    def test_duplicate_relevant_source_counts_once(self):
        self.assertEqual(precision_at_k(["a", "a", "a"], {"a"}, 5), 0.2)

    def test_results_beyond_cutoff_do_not_count(self):
        self.assertEqual(precision_at_k(["x", "a"], {"a"}, 1), 0.0)

    def test_empty_or_short_retrieval_keeps_fixed_denominator(self):
        self.assertEqual(precision_at_k([], {"a"}, 5), 0.0)
        self.assertEqual(precision_at_k(["a"], {"a"}, 5), 0.2)

    def test_empty_relevance_returns_zero(self):
        self.assertEqual(precision_at_k(["a"], set(), 5), 0.0)

    def test_invalid_cutoff_rejected(self):
        with self.assertRaises(ValueError):
            precision_at_k(["a"], {"a"}, 0)
        with self.assertRaises(ValueError):
            mean_precision_at_k([["a"]], [{"a"}], -1)

    def test_macro_mean_and_invalid_inputs(self):
        self.assertEqual(mean_precision_at_k([["a"], []], [{"a"}, {"b"}], 5), 0.1)
        with self.assertRaises(ValueError):
            mean_precision_at_k([["a"]], [], 5)
        with self.assertRaises(ValueError):
            mean_precision_at_k([], [], 5)

    def test_dataset_theoretical_precision_ceilings(self):
        cases = json.loads(DATASET.read_text(encoding="utf-8"))
        ideal = [case["relevant_sources"] for case in cases]
        relevant = [set(sources) for sources in ideal]
        self.assertEqual(mean_precision_at_k(ideal, relevant, 3), 110 / 150)
        self.assertEqual(mean_precision_at_k(ideal, relevant, 5), 0.536)

    def test_summary_reports_exact_thresholds_and_status(self):
        ranked = [["a", "b", "c", "x", "y"]] * 3 + [["a", "x", "y"]] * 2
        relevant = [{"a", "b", "c"}] * 3 + [{"a"}] * 2
        output = io.StringIO()
        with redirect_stdout(output):
            summarize(ranked, relevant, [5, 5, 5, 3, 3], [0] * 5, label="Test")
        report = output.getvalue()
        self.assertIn("Precision@3:        0.733 (73.33%) | target >= 60% | PASS", report)
        self.assertIn("Precision@5:        0.440 (44.00%) | target >= 45% | FAIL", report)

    def test_summary_passes_at_exact_precision_three_boundary(self):
        ranked = [["a", "b", "c"]] * 3 + [[]] * 2
        relevant = [{"a", "b", "c"}] * 5
        output = io.StringIO()
        with redirect_stdout(output):
            summarize(ranked, relevant, [3, 3, 3, 0, 0], [0] * 5, label="Test")
        self.assertIn("Precision@3:        0.600 (60.00%) | target >= 60% | PASS",
                      output.getvalue())

    def test_summary_passes_at_exact_precision_five_boundary(self):
        ranked = [["a", "b", "c"]] * 3 + [[]]
        relevant = [{"a", "b", "c"}] * 4
        output = io.StringIO()
        with redirect_stdout(output):
            summarize(ranked, relevant, [3, 3, 3, 0], [0] * 4, label="Test")
        self.assertIn("Precision@5:        0.450 (45.00%) | target >= 45% | PASS",
                      output.getvalue())


if __name__ == "__main__":
    unittest.main()
