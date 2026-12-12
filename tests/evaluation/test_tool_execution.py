"""Tests for observed execution outcomes, coverage, and fault detection."""
import pytest

from evaluation.tool_execution import (
    CaseResult,
    FaultControlResult,
    evaluate_case,
    format_report,
    run_evaluation,
    summarize,
)
from evaluation.tool_selection import build_cases
from graph.investigation import build_investigation_graph
from tools.call_tracking import ToolExecution
from tools.telemetry import query_metrics


def test_healthy_baseline_and_fault_controls():
    baseline, controls = run_evaluation()
    result = summarize(baseline, controls)
    assert result["case_count"] == result["complete_cases"] == 18
    assert result["attempted_calls"] == result["successful_calls"] == 141
    assert result["failed_calls"] == 0
    assert result["success_rate"] == 1.0
    assert result["per_tool"]["query_logs"] == {"attempted": 54, "successful": 54, "failed": 0}
    assert result["fault_controls_passed"] == result["fault_control_count"] == 2
    assert result["passed"]
    assert {control.expected_error for control in controls} == {"TimeoutError", "RuntimeError"}
    assert all(any(not call.returned for call in control.case.calls) for control in controls)
    assert "Overall: PASS" in format_report(baseline, controls)


def test_unexpected_live_failure_is_counted_not_dropped(monkeypatch):
    # Send invalid evidence to the actual tracked tool and let it raise.
    monkeypatch.setattr("agents.telemetry.query_metrics", lambda evidence: query_metrics(None))
    case = next(case for case in build_cases() if case.case_id == "INC-002")
    result = evaluate_case(build_investigation_graph(), case)
    assert not result.complete
    assert result.graph_error_type == "AttributeError"
    assert any(
        c.name == "query_metrics" and not c.returned and c.error_type == "AttributeError"
        for c in result.calls
    )
    assert result.missing_calls


def _valid_control():
    return FaultControlResult(
        "test-fault", "TimeoutError",
        CaseResult("fixture", (ToolExecution("search_knowledge", False, "TimeoutError", 0.1),), {}, None),
    )


def test_95_percent_gate_is_computed_from_actual_attempts():
    normal = ToolExecution("query_logs", True, None, 0.1)
    failure = ToolExecution("query_logs", False, "RuntimeError", 0.1)
    passing = CaseResult("fixture", (normal,) * 19 + (failure,), {}, None)
    failing = CaseResult("fixture", (normal,) * 18 + (failure,) * 2, {}, None)
    assert summarize((passing,), (_valid_control(),))["passed"]
    assert not summarize((failing,), (_valid_control(),))["passed"]


def test_high_rate_cannot_hide_aborted_or_incomplete_case():
    calls = (ToolExecution("query_logs", True, None, 0.1),) * 20
    for case in (
        CaseResult("aborted", calls, {}, "RuntimeError"),
        CaseResult("skipped", calls, {"search_knowledge": 1}, None),
    ):
        summary = summarize((case,), (_valid_control(),))
        assert summary["success_rate"] == 1.0
        assert not summary["passed"]


def test_wrong_or_undetected_fault_does_not_pass():
    case = CaseResult("fixture", (ToolExecution("search_knowledge", True, None, 0.1),), {}, None)
    control = FaultControlResult("test-fault", "TimeoutError", case)
    assert not control.passed
    assert not summarize((case,), (control,))["passed"]


def test_empty_evaluation_is_not_success():
    with pytest.raises(ValueError, match="No tool execution attempts"):
        summarize((), ())
