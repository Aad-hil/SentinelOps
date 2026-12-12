"""Offline validation of the retrieval benchmark and its source labels."""

import json
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "evaluation" / "retrieval_cases.json"
KNOWLEDGE_ROOT = PROJECT_ROOT / "knowledge"


class RetrievalDatasetTests(unittest.TestCase):
    def setUp(self):
        self.cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        self.sources = {
            path.relative_to(KNOWLEDGE_ROOT).as_posix()
            for path in KNOWLEDGE_ROOT.rglob("*.md")
            if path.is_file()
        }

    def test_expected_dataset_size(self):
        self.assertEqual(len(self.cases), 50)
        self.assertEqual(
            sum(case["id"].startswith("gold-") for case in self.cases), 24
        )

    def test_v3_expected_relevance_judgment_count(self):
        self.assertEqual(
            sum(len(case["relevant_sources"]) for case in self.cases), 138
        )

    def test_unique_nonempty_ids_and_queries(self):
        ids = []
        queries = []
        for case in self.cases:
            self.assertIsInstance(case["id"], str)
            self.assertIsInstance(case["query"], str)
            self.assertTrue(case["id"].strip())
            self.assertTrue(case["query"].strip())
            ids.append(case["id"])
            queries.append(" ".join(case["query"].lower().split()))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(queries), len(set(queries)))

    def test_all_relevance_labels_are_valid_and_unique(self):
        for case in self.cases:
            with self.subTest(case=case["id"]):
                labels = case["relevant_sources"]
                self.assertIsInstance(labels, list)
                self.assertTrue(labels)
                self.assertTrue(all(isinstance(label, str) for label in labels))
                self.assertEqual(len(labels), len(set(labels)))
                self.assertLessEqual(set(labels), self.sources)

    def test_every_knowledge_document_is_represented(self):
        labelled = {
            source
            for case in self.cases
            for source in case["relevant_sources"]
        }
        self.assertEqual(labelled, self.sources)


if __name__ == "__main__":
    unittest.main()
