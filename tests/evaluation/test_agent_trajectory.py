"""Offline evaluator tests; no LangSmith service or credentials required."""
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from evaluation import agent_trajectory as traj


def example(case_id="INC-TEST"):
    return {
        "inputs": {"case_id": case_id, "fixture_sha256": "test"},
        "outputs": {"incident_id": "INC-TEST", "expected_nodes": list(traj.EXPECTED_NODES)},
    }


def output():
    return {
        "case_id": "INC-TEST",
        "events": [{"node": node, "status": "ok", "incident_id": "INC-TEST"} for node in traj.EXPECTED_NODES],
    }


class AgentTrajectoryTests(unittest.TestCase):
    def score(self, observed):
        e = example()
        return traj.trajectory_correctness(e["inputs"], observed, e["outputs"])["score"]

    def test_exact_sequence(self):
        self.assertEqual(self.score(output()), 1)

    def test_reordered_same_set_fails(self):
        observed = output()
        observed["events"][2], observed["events"][4] = observed["events"][4], observed["events"][2]
        self.assertEqual(self.score(observed), 0)

    def test_missing_repeated_and_unexpected_nodes_fail(self):
        for change in ("missing", "repeated", "unexpected"):
            observed = output()
            if change == "missing":
                observed["events"].pop(2)
            else:
                event = copy.deepcopy(observed["events"][2])
                if change == "unexpected":
                    event["node"] = "unexpected"
                observed["events"].insert(2, event)
            with self.subTest(change=change):
                self.assertEqual(self.score(observed), 0)

    def test_failed_event_wrong_incident_wrong_case_and_error_fail(self):
        for key, value in (("status", "error"), ("incident_id", "another")):
            observed = output()
            observed["events"][3][key] = value
            self.assertEqual(self.score(observed), 0)
        for key, value in (("case_id", "another"), ("error", "TimeoutError")):
            observed = output()
            observed[key] = value
            self.assertEqual(self.score(observed), 0)

    def test_missing_or_malformed_events_fail(self):
        for observed in (None, {}, {"case_id": "INC-TEST", "events": "not a trace"},
                         {"case_id": "INC-TEST", "events": [{}]}):
            with self.subTest(observed=observed):
                self.assertEqual(self.score(observed), 0)

    def test_modified_reference_rejected(self):
        e = example()
        e["outputs"]["expected_nodes"].reverse()
        with self.assertRaisesRegex(ValueError, "frozen policy"):
            traj.trajectory_correctness(e["inputs"], output(), e["outputs"])

    def test_summary_rejects_missing_duplicate_cases(self):
        e = example()
        row = traj.trajectory_details(e["inputs"], output(), e["outputs"])
        self.assertTrue(traj.summarize([row], [e])["passed"])
        with self.assertRaisesRegex(ValueError, "Missing, duplicate"):
            traj.summarize([row, row], [e, example("OTHER")])
        with self.assertRaisesRegex(ValueError, "Missing, duplicate"):
            traj.summarize([], [e])

    def test_dataset_reuse_checks_references_without_overwriting(self):
        e = example()
        client = MagicMock()
        client.has_dataset.return_value = True
        client.read_dataset.return_value = SimpleNamespace(id="id", name="dataset")
        client.list_examples.return_value = [SimpleNamespace(**e)]
        traj.ensure_dataset(client, [e])
        client.create_examples.assert_not_called()
        stale = copy.deepcopy(e)
        stale["outputs"]["expected_nodes"] = []
        client.list_examples.return_value = [SimpleNamespace(**stale)]
        with self.assertRaisesRegex(ValueError, "differs"):
            traj.ensure_dataset(client, [e])

    def test_cloud_report_checks_same_feedback(self):
        e = example()
        client = MagicMock()
        client.has_dataset.return_value = True
        client.read_dataset.return_value = SimpleNamespace(id="id", name="dataset")
        remote = SimpleNamespace(**e)
        client.list_examples.return_value = [remote]
        result = client.evaluate.return_value
        result.experiment_name = "experiment"
        result.url = None
        result.__iter__.return_value = iter([{
            "example": remote,
            "run": SimpleNamespace(outputs=output(), id="run-id"),
            "evaluation_results": {"results": [
                SimpleNamespace(key="trajectory_correctness", score=1),
            ]},
        }])
        summary = traj.evaluate_langsmith(client, lambda _: output(), [e])
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["cases"][0]["langsmith_run_id"], "run-id")
        result.__iter__.return_value = iter([{
            "example": remote,
            "run": SimpleNamespace(outputs=output(), id="run-id"),
            "evaluation_results": {"results": []},
        }])
        with self.assertRaisesRegex(ValueError, "Missing or inconsistent"):
            traj.evaluate_langsmith(client, lambda _: output(), [e])


if __name__ == "__main__":
    unittest.main()
