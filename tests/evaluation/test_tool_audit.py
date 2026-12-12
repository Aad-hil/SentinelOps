"""Regression tests for permission-boundary and duplicate-call auditing."""
from dataclasses import asdict

import pytest

from evaluation.tool_audit import (
    AuditControl,
    CallAudit,
    CaseAudit,
    audit_calls,
    authorization_violations,
    evaluate_case,
    format_report,
    run_evaluation,
    summarize,
)
from evaluation.tool_selection import build_cases, initial_state_for_case
from graph.investigation import build_investigation_graph
from tools.call_tracking import ToolInvocation
from tools.deployments import get_recent_deployments
from tools.telemetry import query_logs, query_metrics


def _case(case_id):
    return next(case for case in build_cases() if case.case_id == case_id)


def test_full_audit_and_all_controls():
    baseline, controls = run_evaluation()
    summary = summarize(baseline, controls)
    assert summary["case_count"] == summary["complete_cases"] == 18
    assert summary["attempted_calls"] == 141
    assert summary["unauthorized_calls"] == summary["redundant_calls"] == 0
    assert summary["controls_passed"] == summary["control_count"] == 9
    assert summary["passed"]
    assert "Overall: PASS" in format_report(baseline, controls)
    assert {call.caller for case in baseline for call in case.calls} == {
        "telemetry", "deployment", "knowledge",
    }
    # No raw arguments, evidence, query text, or client references in exports.
    assert set(asdict(baseline[0].calls[0])) == {
        "index", "tool", "caller", "returned", "violations", "duplicate_of",
    }


def test_real_graph_cross_agent_tool_call_detected(monkeypatch):
    def extra_lookup(evidence):
        get_recent_deployments(evidence)
        return query_metrics(evidence)

    monkeypatch.setattr("agents.telemetry.query_metrics", extra_lookup)
    result = evaluate_case(build_investigation_graph(), _case("INC-002"))
    unauthorized = [call for call in result.calls if call.unauthorized]
    assert len(unauthorized) == 1
    assert unauthorized[0].caller == "telemetry"
    assert unauthorized[0].tool == "get_recent_deployments"
    assert unauthorized[0].violations == ("caller_not_allowed",)


def test_real_graph_duplicate_call_detected(monkeypatch):
    def extra_logs(evidence, *, level):
        result = query_logs(evidence, level=level)
        if level == "WARN":
            query_logs(evidence, level="warn")
        return result

    monkeypatch.setattr("agents.telemetry.query_logs", extra_logs)
    result = evaluate_case(build_investigation_graph(), _case("INC-002"))
    assert result.redundant_count == 1
    assert result.unauthorized_count == 0
    assert result.complete
    redundant = next(call for call in result.calls if call.redundant)
    assert redundant.tool == "query_logs"
    assert redundant.duplicate_of is not None


def test_retry_only_becomes_redundant_after_success():
    case = _case("INC-002")
    args = {"evidence": case.evidence, "level": "ERROR"}
    calls = (
        ToolInvocation("query_logs", args, "telemetry", False),
        ToolInvocation("query_logs", args, "telemetry", True),
        ToolInvocation("query_logs", args, "telemetry", True),
        ToolInvocation("query_logs", {**args, "level": "WARN"}, "telemetry", True),
    )
    results = audit_calls(calls, case)
    assert [call.duplicate_of for call in results] == [None, None, 2, None]


def test_authorization_is_distinct_from_exact_argument_correctness():
    case = _case("INC-001")
    older = min(case.evidence.deployments, key=lambda deployment: deployment.timestamp)
    call = ToolInvocation(
        "get_deployment_changes", {"evidence": case.evidence, "version": older.version},
        "deployment", True,
    )
    # A historical deployment in scope is authorized even if the other
    # evaluator expects the newest eligible deployment.
    assert authorization_violations(call, case, None) == ()


def test_missing_caller_and_wrong_knowledge_client_are_flagged():
    case = _case("INC-002")
    call = ToolInvocation("query_logs", {"evidence": case.evidence, "level": "INFO"}, None, True)
    assert authorization_violations(call, case, None) == ("caller_not_allowed",)
    retriever = initial_state_for_case(case)["knowledge_retriever"]
    args = {"retriever": object(), "query": "unrelated", "top_k": 5}
    call = ToolInvocation("search_knowledge", args, "knowledge", True)
    assert authorization_violations(call, case, retriever) == (
        "knowledge_access_not_configured", "knowledge_query_out_of_scope",
    )


def _control():
    return AuditControl(
        CaseAudit("fixture-control", (CallAudit(1, "test", "test", True, ("caller_not_allowed",), None),)),
        1, 0,
    )


def test_zero_unauthorized_and_five_percent_redundancy_gates():
    def results(redundant, unauthorized):
        return (CaseAudit("fixture", tuple(
            CallAudit(i, "query_logs", "telemetry", True,
                      ("caller_not_allowed",) if i <= unauthorized else (),
                      1 if i > 20 - redundant else None)
            for i in range(1, 21)
        )),)
    assert summarize(results(1, 0), (_control(),))["passed"]
    assert not summarize(results(2, 0), (_control(),))["passed"]
    assert not summarize(results(0, 1), (_control(),))["passed"]


def test_missing_expected_patterns_or_aborted_graph_cannot_pass():
    normal = CallAudit(1, "query_logs", "telemetry", True, (), None)
    for case in (
        CaseAudit("skipped", (normal,), ("query_logs:WARN",)),
        CaseAudit("aborted", (normal,), (), "RuntimeError"),
    ):
        assert not summarize((case,), (_control(),))["passed"]


def test_empty_audit_does_not_pass():
    with pytest.raises(ValueError, match="requires baseline calls and controls"):
        summarize((), ())
