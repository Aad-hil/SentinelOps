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
