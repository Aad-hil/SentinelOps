"""Regression tests for evaluation against actual tool invocations."""
import pytest

from evaluation.tool_selection import (
    ToolSelectionResult,
    build_cases,
    evaluate_case,
    format_report,
    run_evaluation,
    selection_accuracy,
)
from graph.investigation import build_investigation_graph
from tools.deployments import get_deployment_changes
from tools.telemetry import query_metrics


def test_exact_match_uses_unique_names_and_rejects_missing_or_unexpected_tools():
    expected = ("query_logs", "query_metrics")
    duplicate = ToolSelectionResult("duplicate", expected, ("query_metrics", "query_logs", "query_logs"))
    missing = ToolSelectionResult("missing", expected, ("query_logs",))
    unexpected = ToolSelectionResult("unexpected", expected, (*expected, "search_knowledge"))
    assert duplicate.correct
    assert not missing.correct and missing.missing_tools == ("query_metrics",)
    assert not unexpected.correct and unexpected.unexpected_tools == ("search_knowledge",)
    assert selection_accuracy((duplicate, missing, unexpected)) == pytest.approx(1 / 3)
    assert "| FAIL" in format_report((duplicate, missing, unexpected))


def test_empty_evaluation_cannot_pass():
    with pytest.raises(ValueError, match="at least one case"):
        selection_accuracy(())


def test_full_benchmark_and_conditional_controls():
    results = run_evaluation()
    assert len(results) == 18
    assert all(result.correct for result in results)
    assert selection_accuracy(results) == 1.0
    by_id = {result.case_id: result for result in results}
    assert by_id["INC-002"].actual_calls.count("query_logs") == 3
    assert "search_knowledge" not in by_id["CONTROL-no-knowledge"].actual_tools
    for case_id in ("CONTROL-no-deployment", "CONTROL-future-deployment"):
        assert "get_recent_deployments" in by_id[case_id].actual_tools
        assert "get_deployment_changes" not in by_id[case_id].actual_tools
    assert "| PASS" in format_report(results)


def test_live_graph_detects_missing_required_tool(monkeypatch):
    # Simulate a regression where the knowledge agent bypasses its tool.
    monkeypatch.setattr("agents.knowledge.search_knowledge", lambda *args, **kwargs: [])
    case = next(case for case in build_cases() if case.case_id == "INC-002")
    result = evaluate_case(build_investigation_graph(), case)
    assert result.missing_tools == ("search_knowledge",)
    assert not result.correct


def test_live_graph_detects_unnecessary_deployment_lookup(monkeypatch):
    # Inject an actual extra tool invocation in a scenario without deployments.
    def query_metrics_with_extra_lookup(evidence):
        get_deployment_changes(evidence, "absent-version")
        return query_metrics(evidence)

    monkeypatch.setattr("agents.telemetry.query_metrics", query_metrics_with_extra_lookup)
    case = next(case for case in build_cases() if case.case_id == "CONTROL-no-deployment")
    result = evaluate_case(build_investigation_graph(), case)
    assert result.unexpected_tools == ("get_deployment_changes",)
    assert not result.correct
