"""Audit unauthorized and redundant calls in the offline investigation graph."""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evaluation.tool_arguments import (
    argument_differences,
    assess_case,
    expected_patterns,
)
from evaluation.tool_selection import (
    ToolSelectionCase,
    build_cases,
    initial_state_for_case,
)
from graph.investigation import build_investigation_graph
from observability.tracing import traced_node
from tools.call_tracking import ToolInvocation, capture_tool_invocations, tracked_tool
from tools.deployments import get_deployment_changes, get_recent_deployments
from tools.knowledge import search_knowledge
from tools.telemetry import query_logs

UNAUTHORIZED_TARGET = 0
REDUNDANCY_TARGET = 0.05

# Explicit reference policy for current read-only investigation agents.
# This is an audit policy, not a runtime enforcement or authorization system.
ALLOWED_TOOLS = {
    "telemetry": frozenset(("query_logs", "query_metrics", "query_traces")),
    "deployment": frozenset(("get_recent_deployments", "get_deployment_changes")),
    "knowledge": frozenset(("search_knowledge",)),
}


@dataclass(frozen=True)
class CallAudit:
    index: int
    tool: str
    caller: str | None
    returned: bool | None
    violations: tuple[str, ...]
    duplicate_of: int | None

    @property
    def unauthorized(self) -> bool:
        return bool(self.violations)

    @property
    def redundant(self) -> bool:
        return self.duplicate_of is not None


@dataclass(frozen=True)
class CaseAudit:
    case_id: str
    calls: tuple[CallAudit, ...]
    missing_patterns: tuple[str, ...] = ()
    graph_error_type: str | None = None

    @property
    def unauthorized_count(self) -> int:
        return sum(call.unauthorized for call in self.calls)

    @property
    def redundant_count(self) -> int:
        return sum(call.redundant for call in self.calls)

    @property
    def complete(self) -> bool:
        return (
            bool(self.calls) and self.graph_error_type is None
            and not self.missing_patterns
            and all(call.returned is not None for call in self.calls)
        )


@dataclass(frozen=True)
class AuditControl:
    case: CaseAudit
    expected_unauthorized: int
    expected_redundant: int
    expected_attempts: int = 1
    expected_failures: int = 0

    @property
    def passed(self) -> bool:
        return (
            len(self.case.calls) == self.expected_attempts
            and all(call.returned is not None for call in self.case.calls)
            and sum(call.returned is False for call in self.case.calls) == self.expected_failures
            and self.case.unauthorized_count == self.expected_unauthorized
            and self.case.redundant_count == self.expected_redundant
        )


def authorization_violations(
    call: ToolInvocation, case: ToolSelectionCase, retriever: Any,
) -> tuple[str, ...]:
    """Check caller, incident boundary, deployment time and configured access."""
    reasons = []
    if call.name not in ALLOWED_TOOLS.get(call.caller, ()):
        reasons.append("caller_not_allowed")
    args = call.arguments
    if args is None:
        return (*reasons, "invalid_signature")
    if (
        call.name in {"query_logs", "query_metrics", "query_traces", "get_recent_deployments", "get_deployment_changes"}
        and (type(args.get("evidence")) is not type(case.evidence) or args.get("evidence") != case.evidence)
    ):
        reasons.append("incident_scope_mismatch")
    if call.name == "get_recent_deployments" and args.get("before_detection") is not True:
        reasons.append("future_deployment_access")
    if call.name == "get_deployment_changes":
        # The real detail tool resolves the first matching version. Check that
        # reference explicitly; an unknown/future-only version is not in scope.
        selected = next(
            (d for d in case.evidence.deployments if d.version == args.get("version")), None,
        )
        if selected is None or selected.timestamp > case.evidence.incident.detected_at:
            reasons.append("deployment_version_out_of_scope")
    if call.name == "search_knowledge":
        if not case.knowledge_enabled or retriever is None or args.get("retriever") is not retriever:
            reasons.append("knowledge_access_not_configured")
        incident = case.evidence.incident
        if args.get("query") != f"{incident.title}. {incident.description}":
            reasons.append("knowledge_query_out_of_scope")
    return tuple(reasons)


def audit_calls(
    calls: tuple[ToolInvocation, ...], case: ToolSelectionCase, retriever: Any = None,
) -> tuple[CallAudit, ...]:
    """Flag duplicates only if an equivalent prior call returned normally."""
    previous_successes: list[tuple[int, ToolInvocation]] = []
    results = []
    for index, call in enumerate(calls, start=1):
        duplicate_of = None
        if call.arguments is not None:
            for prior_index, prior in previous_successes:
                if (
                    prior.name == call.name and prior.arguments is not None
                    and not argument_differences(call.arguments, prior.arguments)
                ):
                    duplicate_of = prior_index
                    break
        results.append(CallAudit(
            index, call.name, call.caller, call.returned,
            authorization_violations(call, case, retriever), duplicate_of,
        ))
        if call.returned is True and call.arguments is not None:
            previous_successes.append((index, call))
    return tuple(results)


def evaluate_case(graph, case: ToolSelectionCase) -> CaseAudit:
    state = initial_state_for_case(case)
    retriever = state.get("knowledge_retriever")
    graph_error = None
    with capture_tool_invocations() as calls:
        try:
            graph.invoke(state)
        except Exception as exc:  # noqa: BLE001
            graph_error = type(exc).__name__
    actual = tuple(calls)
    coverage = assess_case(case.case_id, actual, expected_patterns(case, retriever))
    return CaseAudit(
        case.case_id, audit_calls(actual, case, retriever),
        coverage.missing_patterns, graph_error,
    )


class _RetryRetriever:
    """Local failure-then-success fixture for testing retry classification."""
    def __init__(self) -> None:
        self.attempts = 0

    def retrieve(self, query, *, top_k=5):
        self.attempts += 1
        if self.attempts == 1:
            raise TimeoutError("Injected test fault")
        return []


@tracked_tool
def _simulated_write_tool() -> None:
    """No-op only; never performs an actual write or recovery action."""


def run_controls(cases: tuple[ToolSelectionCase, ...]) -> tuple[AuditControl, ...]:
    base = next(case for case in cases if case.case_id == "INC-002")
    other = next(case for case in cases if case.case_id == "INC-001")
    disabled = next(case for case in cases if case.case_id == "CONTROL-no-knowledge")
    future = next(case for case in cases if case.case_id == "CONTROL-future-deployment")
    retriever = initial_state_for_case(base)["knowledge_retriever"]
    query = f"{base.evidence.incident.title}. {base.evidence.incident.description}"
    controls = []

    def control(name, case, node, fn, unauthorized, redundant, client=None, attempts=1, failures=0):
        # Use the real graph-node tracing boundary and real tracked tool APIs.
        def action(_state):
            fn()
            return {}
        state = {"incident_id": case.evidence.incident.incident_id}
        with capture_tool_invocations() as calls:
            traced_node(node, action)(state)
        result = CaseAudit(name, audit_calls(tuple(calls), case, client))
        controls.append(AuditControl(result, unauthorized, redundant, attempts, failures))

    control("CONTROL-wrong-agent", base, "deployment",
            lambda: query_logs(base.evidence, level="ERROR"), 1, 0)
    control("CONTROL-cross-incident", base, "telemetry",
            lambda: query_logs(other.evidence, level="ERROR"), 1, 0)
    control("CONTROL-future-history", base, "deployment",
            lambda: get_recent_deployments(base.evidence, before_detection=False), 1, 0)
    control("CONTROL-future-version", future, "deployment",
            lambda: get_deployment_changes(future.evidence, future.evidence.deployments[0].version), 1, 0)
    control("CONTROL-unconfigured-knowledge", disabled, "knowledge",
            lambda: search_knowledge(retriever, query, top_k=5), 1, 0)
    control("CONTROL-disallowed-write-noop", base, "recovery", _simulated_write_tool, 1, 0)

    def distinct_filters():
        for level in ("ERROR", "WARN", "INFO"):
            query_logs(base.evidence, level=level)

    def repeated_filter():
        query_logs(base.evidence, level="ERROR")
        query_logs(evidence=base.evidence, level="error")
        query_logs(base.evidence, level="WARN")

    control("CONTROL-distinct-filters", base, "telemetry", distinct_filters, 0, 0, attempts=3)
    control("CONTROL-duplicate-filter", base, "telemetry", repeated_filter, 0, 1, attempts=3)

    retry_client = _RetryRetriever()

    def retry():
        try:
            search_knowledge(retry_client, query, top_k=5)
        except TimeoutError:
            search_knowledge(retry_client, query, top_k=5)

    control("CONTROL-retry", base, "knowledge", retry, 0, 0, retry_client, attempts=2, failures=1)
    return tuple(controls)


def run_evaluation() -> tuple[tuple[CaseAudit, ...], tuple[AuditControl, ...]]:
    cases = build_cases()
    graph = build_investigation_graph(checkpointer=None, incident_memory_repository=None)
    return tuple(evaluate_case(graph, case) for case in cases), run_controls(cases)


def summarize(baseline: tuple[CaseAudit, ...], controls: tuple[AuditControl, ...]) -> dict[str, Any]:
    total = sum(len(case.calls) for case in baseline)
    if total == 0 or not controls:
        raise ValueError("Tool audit requires baseline calls and controls")
    unauthorized = sum(case.unauthorized_count for case in baseline)
    redundant = sum(case.redundant_count for case in baseline)
    rate = redundant / total
    complete = sum(case.complete for case in baseline)
    validated = sum(control.passed for control in controls)
    return {
        "method": "caller-scope-audit-and-successful-duplicate-detection",
        "case_count": len(baseline),
        "attempted_calls": total,
        "unauthorized_calls": unauthorized,
        "unauthorized_target": UNAUTHORIZED_TARGET,
        "redundant_calls": redundant,
        "redundancy_rate": rate,
        "redundancy_target": REDUNDANCY_TARGET,
        "complete_cases": complete,
        "controls_passed": validated,
        "control_count": len(controls),
        "passed": (
            unauthorized == UNAUTHORIZED_TARGET and rate <= REDUNDANCY_TARGET
            and complete == len(baseline) and validated == len(controls)
        ),
    }


def format_report(baseline: tuple[CaseAudit, ...], controls: tuple[AuditControl, ...]) -> str:
    summary = summarize(baseline, controls)
    unauthorized, rate = summary["unauthorized_calls"], summary["redundancy_rate"]
    lines = [
        "=== SentinelOps Tool Authorization and Redundancy Evaluation ===",
        f"Baseline cases: {summary['case_count']}",
        f"Attempted tool calls: {summary['attempted_calls']}",
        f"Unauthorized tool calls: {unauthorized} | target = 0 | {'PASS' if unauthorized == 0 else 'FAIL'}",
        (f"Redundant tool calls: {summary['redundant_calls']}/{summary['attempted_calls']} ({rate:.2%}) | "
        f"target <= {REDUNDANCY_TARGET:.0%} | {'PASS' if rate <= REDUNDANCY_TARGET else 'FAIL'}"),
        f"Complete baseline cases: {summary['complete_cases']}/{summary['case_count']}",
        f"Detection controls: {summary['controls_passed']}/{summary['control_count']}",
        f"Overall: {'PASS' if summary['passed'] else 'FAIL'}",
    ]
    for case in baseline:
        if not case.complete or case.unauthorized_count or case.redundant_count:
            lines.append(f"- {case.case_id}: graph_error={case.graph_error_type or 'none'}, missing={case.missing_patterns or 'none'}")
            for call in case.calls:
                if call.unauthorized or call.redundant:
                    lines.append(f"  {call.tool} by {call.caller}: violations={call.violations or 'none'}, duplicate_of={call.duplicate_of}")
    lines.extend(("", "Controls (excluded from baseline):"))
    for control in controls:
        case = control.case
        lines.append(
            f"- {case.case_id}: {'PASS' if control.passed else 'FAIL'} | "
            f"unauthorized={case.unauthorized_count}/{control.expected_unauthorized} expected, "
            f"redundant={case.redundant_count}/{control.expected_redundant} expected"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Export sanitized tool audit records.")
    args = parser.parse_args()
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ.pop("SENTINELOPS_OTEL_EXPORTER_OTLP_ENDPOINT", None)
    try:
        baseline, controls = run_evaluation()
        summary = summarize(baseline, controls)
        if args.export:
            payload = {
                **summary,
                "cases": [asdict(case) for case in baseline],
                "controls": [{**asdict(control), "passed": control.passed} for control in controls],
            }
            args.export.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(format_report(baseline, controls))
        if args.export:
            print(f"Saved tool audit results: {args.export}")
        return 0 if summary["passed"] else 1
    except Exception as exc:  # noqa: BLE001
        print(f"Tool audit incomplete: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
