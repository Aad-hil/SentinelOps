"""Checks for actual effective parameters and anti-skipping coverage."""
from dataclasses import replace

import pytest

from evaluation.tool_arguments import (
    assess_invocation,
    evaluate_case,
    expected_patterns,
    format_report,
    run_evaluation,
    summarize,
)
from evaluation.tool_selection import build_cases, initial_state_for_case
from graph.investigation import build_investigation_graph
from tools.call_tracking import ToolInvocation
from tools.deployments import get_deployment_changes, get_recent_deployments
from tools.knowledge import search_knowledge
from tools.telemetry import query_logs


def _case(case_id):
    return next(case for case in build_cases() if case.case_id == case_id)


def test_all_real_tool_arguments_and_coverage():
    results = run_evaluation()
    summary = summarize(results)
    assert len(results) == 18
    assert summary["correct_calls"] == summary["total_calls"] == 141
    assert summary["covered_patterns"] == summary["expected_patterns"] == 141
    assert summary["passed"]
    assert "Overall: PASS" in format_report(results)
    knowledge = next(c for c in results[0].calls if c.tool == "search_knowledge")
    assert knowledge.observed_parameters == {
        "top_k": 5, "retriever_matches": True, "query_matches": True,
    }


@pytest.mark.parametrize(
    ("tool", "changed", "wrong"),
    [
        ("query_logs", "level", "DEBUG"),
        ("query_metrics", "service", "database"),
        ("query_metrics", "metric_name", "cpu"),
        ("query_traces", "status", "OK"),
        ("get_recent_deployments", "before_detection", False),
        ("get_recent_deployments", "before_detection", 1),
        ("get_deployment_changes", "version", "outdated-version"),
        ("search_knowledge", "query", "unrelated query"),
        ("search_knowledge", "top_k", 6),
        ("search_knowledge", "top_k", 5.0),
    ],
)
def test_detects_wrong_effective_parameter(tool, changed, wrong):
    case = _case("INC-002")
    patterns = expected_patterns(case, initial_state_for_case(case)["knowledge_retriever"])
    reference = next(pattern for pattern in patterns if pattern.name == tool)
    arguments = {**reference.arguments, changed: wrong}
    result = assess_invocation(ToolInvocation(tool, arguments), patterns)
    assert not result.correct
    assert changed in result.mismatched_arguments


def test_same_incident_id_with_incomplete_evidence_is_not_correct_scope():
    case = _case("INC-002")
    patterns = expected_patterns(case, initial_state_for_case(case)["knowledge_retriever"])
    reference = next(p for p in patterns if p.name == "query_metrics")
    result = assess_invocation(ToolInvocation(reference.name, {
        **reference.arguments, "evidence": replace(case.evidence, metrics=()),
    }), patterns)
    assert not result.correct
    assert result.mismatched_arguments == ("evidence",)
    assert result.observed_parameters["evidence_matches"] is False


def test_case_insensitive_log_filter_is_equivalent():
    case = _case("INC-002")
    patterns = expected_patterns(case, initial_state_for_case(case)["knowledge_retriever"])
    assert assess_invocation(
        ToolInvocation("query_logs", {"evidence": case.evidence, "level": "warn"}),
        patterns,
    ).correct


def test_live_graph_detects_wrong_retrieval_query_and_top_k(monkeypatch):
    def wrong_search(retriever, query, *, top_k):
        return search_knowledge(retriever, "unrelated query", top_k=10)

    monkeypatch.setattr("agents.knowledge.search_knowledge", wrong_search)
    result = evaluate_case(build_investigation_graph(), _case("INC-002"))
    bad = next(call for call in result.calls if not call.correct)
    assert bad.tool == "search_knowledge"
    assert bad.mismatched_arguments == ("query", "top_k")
    assert "search_knowledge:incident_query" in result.missing_patterns
    assert not summarize((result,))["passed"]


def test_live_graph_detects_stale_deployment_version(monkeypatch):
    case = _case("INC-001")
    older = min(case.evidence.deployments, key=lambda d: d.timestamp)
    def wrong_details(evidence, version):
        return get_deployment_changes(evidence, older.version)

    monkeypatch.setattr("agents.deployment.get_deployment_changes", wrong_details)
    result = evaluate_case(build_investigation_graph(), case)
    bad = next(call for call in result.calls if not call.correct)
    assert bad.tool == "get_deployment_changes"
    assert bad.mismatched_arguments == ("version",)


def test_live_graph_detects_future_deployment_scope(monkeypatch):
    def wrong_history(evidence):
        return get_recent_deployments(evidence, before_detection=False)

    monkeypatch.setattr("agents.deployment.get_recent_deployments", wrong_history)
    result = evaluate_case(build_investigation_graph(), _case("CONTROL-future-deployment"))
    bad = {call.tool: call.mismatched_arguments for call in result.calls if not call.correct}
    assert bad == {
        "get_recent_deployments": ("before_detection",),
        "get_deployment_changes": ("unexpected_tool",),
    }


def test_repeat_correct_filter_cannot_hide_missing_required_filter(monkeypatch):
    def wrong_logs(evidence, *, level):
        return query_logs(evidence, level="ERROR" if level == "WARN" else level)

    monkeypatch.setattr("agents.telemetry.query_logs", wrong_logs)
    result = evaluate_case(build_investigation_graph(), _case("INC-002"))
    summary = summarize((result,))
    assert summary["accuracy"] == 1.0
    assert result.missing_patterns == ("query_logs:WARN",)
    assert not summary["passed"]


def test_empty_evaluation_cannot_pass():
    with pytest.raises(ValueError, match="No tool arguments evaluated"):
        summarize(())
