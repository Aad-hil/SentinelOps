"""Invocation capture is opt-in, isolated, and preserves tool behavior."""
import pytest

from simulator.scenarios import build_incident_002_evidence
from tools.call_tracking import capture_tool_calls, tracked_tool
from tools.telemetry import query_logs, query_metrics


def test_capture_is_scoped_and_does_not_change_results():
    evidence = build_incident_002_evidence()
    reference = query_logs(evidence, level="ERROR")
    with capture_tool_calls() as calls:
        assert query_logs(evidence, level="ERROR") == reference
        with capture_tool_calls() as nested:
            query_metrics(evidence)
        query_logs(evidence, level="WARN")
    query_metrics(evidence)
    assert calls == ["query_logs", "query_logs"]
    assert nested == ["query_metrics"]


def test_failed_invocations_are_still_captured_as_selections():
    @tracked_tool
    def failing_tool():
        raise ValueError("failed execution")

    with capture_tool_calls() as calls, pytest.raises(ValueError, match="failed execution"):
        failing_tool()
    assert calls == ["failing_tool"]
    with capture_tool_calls() as next_calls:
        pass
    assert next_calls == []


def test_detailed_capture_resolves_defaults_and_preserves_name_capture():
    from tools.call_tracking import capture_tool_invocations

    evidence = build_incident_002_evidence()
    with capture_tool_calls() as names, capture_tool_invocations() as invocations:
        query_metrics(evidence)
        query_logs(evidence=evidence, level="WARN")
    assert names == ["query_metrics", "query_logs"]
    assert invocations[0].name == "query_metrics"
    assert invocations[0].arguments == {
        "evidence": evidence, "metric_name": None, "service": None,
    }
    assert invocations[1].arguments == {"evidence": evidence, "level": "WARN"}
    query_metrics(evidence)
    assert len(invocations) == 2


def test_invalid_binding_is_recorded_and_original_exception_propagates():
    from tools.call_tracking import capture_tool_invocations

    with capture_tool_invocations() as invocations, pytest.raises(TypeError):
        query_logs(unrecognized_argument="ERROR")
    assert invocations[0].name == "query_logs"
    assert invocations[0].arguments is None


def test_execution_capture_records_normal_empty_results_and_raised_errors():
    from tools.call_tracking import capture_tool_executions

    @tracked_tool
    def empty_result():
        return []

    @tracked_tool
    def timeout():
        raise TimeoutError("injected")

    with capture_tool_calls() as names, capture_tool_executions() as executions:
        assert empty_result() == []
        with pytest.raises(TimeoutError):
            timeout()
    assert names == ["empty_result", "timeout"]
    assert [(e.name, e.returned, e.error_type) for e in executions] == [
        ("empty_result", True, None), ("timeout", False, "TimeoutError"),
    ]
    assert all(e.duration_ms >= 0 for e in executions)
    empty_result()
    assert len(executions) == 2


def test_execution_capture_isolated_after_exception():
    from tools.call_tracking import capture_tool_executions

    with pytest.raises(TypeError), capture_tool_executions() as executions:
        query_logs()
    assert executions[0].name == "query_logs"
    assert not executions[0].returned
    assert executions[0].error_type == "TypeError"
    with capture_tool_executions() as next_executions:
        pass
    assert next_executions == []


def test_detailed_capture_records_caller_and_completion_with_correct_context():
    from tools.call_tracking import capture_tool_invocations, tool_caller

    evidence = build_incident_002_evidence()
    with capture_tool_invocations() as calls:
        with tool_caller("telemetry"):
            query_logs(evidence, level="ERROR")
            with tool_caller("deployment"), pytest.raises(TypeError):
                query_logs()
            query_metrics(evidence)
        query_logs(evidence)
    assert [(c.caller, c.returned) for c in calls] == [
        ("telemetry", True), ("deployment", False), ("telemetry", True), (None, True),
    ]
