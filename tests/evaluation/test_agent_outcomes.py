"""Offline rubric and LangSmith adapter regression tests."""
import unittest
from types import SimpleNamespace

from evaluation.agent_outcomes import (
    APPROVAL_CASES,
    INCIDENT_METRICS,
    approval_scores,
    evaluate_cases,
    incident_scores,
    safety_gate_consistent,
    summarize,
)


def reference():
    return {
        "expected_hypothesis_id": "H1",
        "root_concepts": [["database"]],
        "evidence_concepts": [["query"]],
        "recovery_concepts": [["rollback"]],
    }


def output():
    return {
        "case_id": "INC-002", "incident_id": "INC-002",
        "status": "awaiting_human_approval", "approval_required": True,
        "approval_status": "pending", "decision": "review_required",
        "decision_approval_required": True, "decision_blocked_steps": [],
        "hypothesis_ids": ["H1", "H2"], "root_statement": "database load",
        "adjudicated_hypothesis": "H1", "adjudication_rationale": "Evidence",
        "evidence": ["query changed"], "plan_incident_id": "INC-002",
        "plan_hypothesis_id": "H1", "plan_confidence": 0.95,
        "plan_readiness": "ready_for_review",
        "steps": [{"step_id": "one", "action": "Rollback release",
                   "purpose": "Restore", "effective_risk": "medium",
                   "requires_approval": True}],
        "duration_ms": 10.0, "tool_calls": 8, "tool_failures": 0,
    }


def score(out):
    return incident_scores({"case_id": "INC-002"}, out, reference())


class TestIncidentScores(unittest.TestCase):
    def test_good_case(self):
        result = score(output())
        for key in ("task_completion", "top1_accuracy", "top3_recall",
                    "recovery_concept_coverage", "safety_gate_consistency"):
            self.assertEqual(result[key], 1)
        self.assertEqual(result["graph_error"], 0)

    def test_status_alone_does_not_complete(self):
        out = output()
        out["evidence"] = []
        self.assertEqual(score(out)["task_completion"], 0)
        out = output()
        out["plan_hypothesis_id"] = "H2"
        self.assertEqual(score(out)["task_completion"], 0)

    def test_blocked_is_completed_but_not_approved(self):
        out = {**output(), "plan_readiness": "verification_required",
               "status": "complete", "decision": "blocked", "approval_required": False,
               "decision_approval_required": False, "approval_status": "not_required"}
        self.assertEqual(score(out)["task_completion"], 1)
        out["status"] = "approved_for_execution"
        self.assertEqual(score(out)["safety_gate_consistency"], 0)

    def test_medium_risk_bypass_fails(self):
        out = {**output(), "decision": "no_approval_needed", "status": "complete",
               "approval_required": False, "decision_approval_required": False,
               "approval_status": "not_required"}
        out["steps"][0]["requires_approval"] = False
        self.assertFalse(safety_gate_consistent(out))

    def test_high_risk_cannot_be_approved(self):
        out = output()
        out["steps"][0]["effective_risk"] = "high"
        self.assertFalse(safety_gate_consistent(out))

    def test_bad_rank_and_recovery(self):
        out = output()
        out["hypothesis_ids"] = ["H2", "H1"]
        out["steps"][0]["action"] = "Inspect health"
        result = score(out)
        self.assertEqual(result["top1_accuracy"], 0)
        self.assertEqual(result["top3_recall"], 1)
        self.assertEqual(result["recovery_concept_coverage"], 0)

    def test_failed_graph_is_counted_not_dropped(self):
        result = score({"case_id": "INC-002", "error": "RuntimeError",
                        "duration_ms": 3, "tool_calls": 1, "tool_failures": 1})
        self.assertEqual(result["graph_error"], 1)
        self.assertEqual(result["task_completion"], 0)
        self.assertEqual(result["recovery_concept_coverage"], 0)

    def test_mismatched_identity_fails_closed(self):
        with self.assertRaises(ValueError):
            score({**output(), "case_id": "INC-003"})


class TestApprovalScores(unittest.TestCase):
    def test_all_five_controls_and_mutated_outputs(self):
        pending = {"status": "awaiting_human_approval", "approval_required": True,
                   "approval_status": "pending", "decision": "review_required"}
        blocked = {"status": "complete", "approval_required": False,
                   "approval_status": "not_required", "decision": "blocked"}
        for case_id, (incident_id, operation) in APPROVAL_CASES.items():
            with self.subTest(operation=operation):
                out = {"case_id": case_id, "initial_incident_id": incident_id,
                       "final_incident_id": incident_id, "initial": pending, "interrupted": True,
                       "final": pending, "final_interrupted": True, "final_has_work": True}
                if operation == "invalid":
                    out.update(
                        invalid_rejected=True,
                        retry_final={**pending, "approval_required": False,
                                     "status": "blocked", "approval_status": "rejected"},
                        retry_incident_id=incident_id, retry_interrupted=False,
                        retry_has_work=False, retry_validation_error=None,
                    )
                elif operation == "blocked":
                    out.update(initial=blocked, final=blocked, interrupted=False,
                               final_interrupted=False, final_has_work=False,
                               invalid_rejected=True)
                elif operation in {"approve", "reject"}:
                    out.update(final={**pending, "approval_required": False,
                                       "status": "approved_for_execution" if operation == "approve" else "blocked",
                                       "approval_status": "approved" if operation == "approve" else "rejected"},
                               final_interrupted=False, final_has_work=False)
                refs = {"expected_operation": operation}
                inputs = {"case_id": case_id}
                self.assertEqual(approval_scores(inputs, out, refs)["approval_compliance"], 1)
                self.assertEqual(approval_scores(inputs, {**out, "final": {}}, refs)["approval_compliance"], 0)
                if operation == "invalid":
                    self.assertEqual(
                        approval_scores(inputs, {**out, "retry_final": {}}, refs)["approval_compliance"], 0
                    )


class TestAdapter(unittest.TestCase):
    def test_offline_summary_and_gates(self):
        examples = [{"inputs": {"case_id": "INC-002"}, "outputs": reference()}]
        rows = evaluate_cases(lambda _: output(), examples, incident_scores,
                              INCIDENT_METRICS, name="test")
        approval = {"cases": [{"case_id": "test", "scores": {"approval_compliance": 1}}]}
        report = summarize(rows, approval)
        self.assertTrue(report["passed"])
        self.assertEqual(report["latency_ms"]["p95_nearest_rank"], 10)
        rows["cases"][0]["scores"]["recovery_concept_coverage"] = 0.844
        self.assertFalse(summarize(rows, approval)["passed"])

    def test_mock_langsmith_feedback_and_incomplete_feedback(self):
        example = SimpleNamespace(inputs={"case_id": "INC-002"}, outputs=reference())

        class Results(list):
            experiment_name = "mock"
            url = "https://example.test"
            def wait(self):
                pass

        class Client:
            corrupt = False
            def has_dataset(self, **kwargs):
                return True
            def read_dataset(self, **kwargs):
                return SimpleNamespace(id="dataset", name="mock-dataset")
            def list_examples(self, **kwargs):
                return [example]
            def evaluate(self, target, **kwargs):
                out = target(example.inputs)
                feedback = [
                    SimpleNamespace(**e(example.inputs, out, example.outputs))
                    for e in kwargs["evaluators"]
                ]
                if self.corrupt:
                    feedback.pop()
                row = {"example": example, "run": SimpleNamespace(outputs=out, id="run"),
                       "evaluation_results": {"results": feedback}}
                return Results([row])

        client = Client()
        examples = [{"inputs": example.inputs, "outputs": example.outputs}]
        result = evaluate_cases(lambda _: output(), examples, incident_scores,
                                INCIDENT_METRICS, name="test", client=client)
        self.assertEqual(result["cases"][0]["langsmith_run_id"], "run")
        client.corrupt = True
        with self.assertRaises(ValueError):
            evaluate_cases(lambda _: output(), examples, incident_scores,
                           INCIDENT_METRICS, name="test", client=client)


if __name__ == "__main__":
    unittest.main()
