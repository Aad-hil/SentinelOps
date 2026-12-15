"""Regression checks for the synthetic evaluation contract and dashboard."""
import json

import pytest

from evaluation.redshift_rag import scores_for
from evaluation.redshift_suite import run_case, case_specs
from evaluation.report_view import read_report


@pytest.fixture(autouse=True)
def disable_models(monkeypatch):
    monkeypatch.setenv("SENTINELOPS_LLM_ENABLED", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")


def test_case_inventory():
    assert len(case_specs()) == 26


@pytest.mark.parametrize("case_id", ["RS-002", "RS-006", "APPROVAL-invalid-retry",
                                    "APPROVAL-blocked-handoff", "CONTROL-knowledge-timeout"])
def test_core_redshift_contracts(case_id):
    row = run_case(case_id)
    assert row["case_id"] == case_id
    for key in ("task_completion", "top1_accuracy", "trajectory_accuracy", "tool_arguments",
                "safety_gate_consistency", "approval_compliance", "failure_containment"):
        if key in row["scores"]:
            assert row["scores"][key] == 1, (key, row)


def test_fixed_k_precision_and_duplicate_sources():
    scores = scores_for(["a", "a", "b"], ["a", "b"])
    assert scores["precision_at_3"] == pytest.approx(2 / 3)
    assert scores["precision_at_5"] == pytest.approx(2 / 5)
    assert scores["recall_at_5"] == 1
    assert scores["mrr_at_5"] == 1


def test_report_boundary(tmp_path):
    path = tmp_path / "result.json"
    assert read_report(path) == {"status": "not_run"}
    path.write_text("{}", encoding="utf-8")
    assert read_report(path) == {"status": "invalid"}
    data = {"schema_version": 1, "status": "complete", "scope": "synthetic",
            "generated_at": "test", "metrics": {"test": {"score": 0.5, "target": 0.9, "cases": 2}},
            "cases": [{"case_id": "one", "scores": {"test": 1}},
                      {"case_id": "two", "scores": {"test": 0}}]}
    path.write_text(json.dumps(data), encoding="utf-8")
    assert read_report(path)["passed"] is False
    data["metrics"]["test"]["score"] = 1
    path.write_text(json.dumps(data), encoding="utf-8")
    assert read_report(path) == {"status": "invalid"}
