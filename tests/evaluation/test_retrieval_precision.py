"""Offline tests for source-level retrieval precision and benchmark reporting."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from evaluation.retrieval_metrics import (
    mean_precision_at_k,
    mean_returned_precision,
    meets_ceiling_target,
    precision_at_k,
    precision_ceiling_at_k,
    recall_ceiling_at_k,
    returned_precision,
)
from scripts.evaluate_retrieval import summarize

DATASET = Path(__file__).resolve().parents[2] / "evaluation" / "retrieval_cases.json"


class RetrievalPrecisionTests(unittest.TestCase):
    def test_actual_count_precision_keeps_empty_queries_and_penalizes_duplicates(self):
        self.assertEqual(returned_precision(["a", "b"], {"a", "b"}), 1.0)
        self.assertEqual(returned_precision(["a", "a"], {"a"}), 0.5)
        self.assertEqual(returned_precision([], {"a"}), 0.0)
        self.assertEqual(mean_returned_precision([["a", "b"], []], [{"a", "b"}, {"a"}]), 0.5)
        with self.assertRaises(ValueError):
            mean_returned_precision([], [])
        with self.assertRaises(ValueError):
            mean_returned_precision([["a"]], [])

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

    def test_dataset_theoretical_metric_ceilings(self):
        cases = json.loads(DATASET.read_text(encoding="utf-8"))
        ideal = [case["relevant_sources"] for case in cases]
        relevant = [set(sources) for sources in ideal]
        self.assertEqual(precision_ceiling_at_k(relevant, 3), 110 / 150)
        self.assertEqual(precision_ceiling_at_k(relevant, 5), 0.536)
        self.assertEqual(precision_ceiling_at_k(relevant, 3),
                         mean_precision_at_k(ideal, relevant, 3))
        self.assertEqual(precision_ceiling_at_k(relevant, 5),
                         mean_precision_at_k(ideal, relevant, 5))
        self.assertAlmostEqual(recall_ceiling_at_k(relevant, 5), 0.9891666666666667)
        self.assertAlmostEqual(precision_ceiling_at_k(relevant, 3) * 0.85, 0.6233333333333333)
        self.assertAlmostEqual(precision_ceiling_at_k(relevant, 5) * 0.85, 0.4556)
        self.assertAlmostEqual(recall_ceiling_at_k(relevant, 5) * 0.90, 0.89025)

    def test_ceiling_accounts_for_fewer_and_more_than_k_labels(self):
        relevant = [{"a"}, {"a", "b", "c", "d", "e", "f"}]
        self.assertEqual(precision_ceiling_at_k(relevant, 5), 0.6)
        self.assertAlmostEqual(recall_ceiling_at_k(relevant, 5), 11 / 12)

    def test_invalid_ceilings_rejected(self):
        for fn in (precision_ceiling_at_k, recall_ceiling_at_k):
            for relevance, cutoff in (([], 5), ([set()], 5), ([{"a"}], 0)):
                with (
                    self.subTest(metric=fn.__name__, relevance=relevance, cutoff=cutoff),
                    self.assertRaises(ValueError),
                ):
                    fn(relevance, cutoff)
        for ceiling, target in ((0, 0.85), (1.1, 0.85), (1.0, 0), (1.0, 1.1)):
            with self.assertRaises(ValueError):
                meets_ceiling_target(0.5, ceiling, target)

    def test_summary_reports_dataset_adjusted_thresholds(self):
        ranked = [["a", "b", "c", "x", "y"]] * 3 + [["a", "x", "y"]] * 2
        relevant = [{"a", "b", "c"}] * 3 + [{"a"}] * 2
        output = io.StringIO()
        with redirect_stdout(output):
            summarize(ranked, relevant, [5, 5, 5, 3, 3], [0] * 5, label="Test")
        report = output.getvalue()
        self.assertIn("Precision@3:        0.733 (73.33%) | target >= 62.33% | ceiling 73.33% (85% required) | PASS", report)
        self.assertIn("Precision@5:        0.440 (44.00%) | target >= 37.40% | ceiling 44.00% (85% required) | PASS", report)
        self.assertIn("Recall@5:           1.000 (100.00%) | target >= 90.00% | ceiling 100.00% (90% required) | PASS", report)

    def test_summary_exact_precision_boundaries_and_recall_fail(self):
        ranked = [["a"]] * 17 + [[]] * 3
        relevant = [{"a"}] * 20
        output = io.StringIO()
        with redirect_stdout(output):
            summarize(ranked, relevant, [1] * 17 + [0] * 3, [0] * 20, label="Test")
        report = output.getvalue()
        self.assertIn("Precision@3:        0.283 (28.33%) | target >= 28.33% | ceiling 33.33% (85% required) | PASS", report)
        self.assertIn("Precision@5:        0.170 (17.00%) | target >= 17.00% | ceiling 20.00% (85% required) | PASS", report)
        self.assertIn("Recall@5:           0.850 (85.00%) | target >= 90.00% | ceiling 100.00% (90% required) | FAIL", report)

    def test_summary_exact_recall_boundary(self):
        ranked = [["a"]] * 18 + [[]] * 2
        relevant = [{"a"}] * 20
        output = io.StringIO()
        with redirect_stdout(output):
            summarize(ranked, relevant, [1] * 18 + [0] * 2, [0] * 20, label="Test")
        self.assertIn("Recall@5:           0.900 (90.00%) | target >= 90.00% | ceiling 100.00% (90% required) | PASS", output.getvalue())

    def test_rounded_display_does_not_override_unrounded_failure(self):
        self.assertFalse(meets_ceiling_target(0.45559, 0.536, 0.85))
        self.assertTrue(meets_ceiling_target(0.4556, 0.536, 0.85))
        self.assertFalse(meets_ceiling_target(0.62, 110 / 150, 0.85))
        self.assertTrue(meets_ceiling_target(0.891, 0.9891666666666667, 0.90))


if __name__ == "__main__":
    unittest.main()
