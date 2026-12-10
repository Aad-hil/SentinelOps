"""Regression tests for the ingestion success-rate quality gate."""

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.ingestion_eval import evaluate_ingestion, format_report, load_manifest


class IngestionEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "knowledge"
        self.root.mkdir()
        self.manifest = Path(self.temp.name) / "manifest.json"
        self.manifest.write_text(json.dumps(["a.md", "b.md"]), encoding="utf-8")

    def test_repository_corpus_passes(self):
        report = evaluate_ingestion()
        self.assertEqual(len(report.expected), 14)
        self.assertEqual(report.success_rate, 100.0)
        self.assertTrue(report.passed)

    def test_all_expected_documents_ingested(self):
        for name in ("a.md", "b.md"):
            (self.root / name).write_text("# Runbook", encoding="utf-8")
        report = evaluate_ingestion(self.root, self.manifest)
        self.assertTrue(report.passed)
        self.assertEqual(report.success_rate, 100.0)
        self.assertIn("PASS", format_report(report))

    def test_missing_document_remains_in_denominator(self):
        (self.root / "a.md").write_text("# Runbook", encoding="utf-8")
        report = evaluate_ingestion(self.root, self.manifest)
        self.assertFalse(report.passed)
        self.assertEqual(report.success_rate, 50.0)
        self.assertEqual(report.missing, ("b.md",))
        self.assertIn("b.md", format_report(report))

    def test_empty_expected_document_fails(self):
        (self.root / "a.md").write_text("# Runbook", encoding="utf-8")
        (self.root / "b.md").write_text(" \n", encoding="utf-8")
        report = evaluate_ingestion(self.root, self.manifest)
        self.assertEqual(report.success_rate, 50.0)
        self.assertEqual(report.missing, ("b.md",))
        self.assertFalse(report.passed)

    def test_unexpected_document_is_reported_but_not_scored(self):
        for name in ("a.md", "b.md", "c.md"):
            (self.root / name).write_text("# Runbook", encoding="utf-8")
        report = evaluate_ingestion(self.root, self.manifest)
        self.assertTrue(report.passed)
        self.assertEqual(report.unexpected, ("c.md",))
        self.assertEqual(report.success_rate, 100.0)

    def test_loader_error_fails_batch(self):
        (self.root / "a.md").write_text("# Runbook", encoding="utf-8")
        (self.root / "b.md").write_bytes(b"\xff")
        report = evaluate_ingestion(self.root, self.manifest)
        self.assertFalse(report.passed)
        self.assertEqual(report.success_rate, 0.0)
        self.assertIn("UnicodeDecodeError", report.error)

    def test_invalid_manifest_rejected(self):
        for invalid in ([], ["a.md", "a.md"], ["../a.md"], ["a.txt"]):
            with self.subTest(manifest=invalid):
                self.manifest.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_manifest(self.manifest)


if __name__ == "__main__":
    unittest.main()
