"""Evaluate effective arguments of actual SentinelOps investigation tool calls."""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evaluation.tool_selection import (
    ToolSelectionCase,
    build_cases,
    initial_state_for_case,
)
from graph.investigation import build_investigation_graph
from tools.call_tracking import ToolInvocation, capture_tool_invocations

ARGUMENT_TARGET = 0.95


@dataclass(frozen=True)
class ArgumentPattern:
    name: str
    label: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class CallResult:
    tool: str
    correct: bool
    expected_pattern: str | None
    mismatched_arguments: tuple[str, ...]
    observed_parameters: dict[str, Any]


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    calls: tuple[CallResult, ...]
    expected_patterns: tuple[str, ...]
    missing_patterns: tuple[str, ...]


def expected_patterns(case: ToolSelectionCase, retriever: Any = None) -> tuple[ArgumentPattern, ...]:
    """Reference contract from case inputs, not the graph's selected calls.

    The incident-scoped bundle includes dependency observations, so telemetry
    and deployment history must not be narrowed to only the alerting service.
    """
    evidence = case.evidence
    patterns = [
        ArgumentPattern("query_logs", f"query_logs:{level}", {"evidence": evidence, "level": level})
        for level in ("ERROR", "WARN", "INFO")
    ]
    patterns.extend((
        ArgumentPattern("query_metrics", "query_metrics:all", {
            "evidence": evidence, "metric_name": None, "service": None,
        }),
        ArgumentPattern("query_traces", "query_traces:ERROR", {
            "evidence": evidence, "service": None, "status": "ERROR",
        }),
        ArgumentPattern("get_recent_deployments", "get_recent_deployments:before_detection", {
            "evidence": evidence, "service": None, "before_detection": True,
        }),
    ))
    eligible = [d for d in evidence.deployments if d.timestamp <= evidence.incident.detected_at]
    if "get_deployment_changes" in case.expected_tools:
        if not eligible:
            raise ValueError(f"{case.case_id}: missing reference deployment")
        latest = max(eligible, key=lambda d: d.timestamp)
        patterns.append(ArgumentPattern("get_deployment_changes", "get_deployment_changes:latest", {
            "evidence": evidence, "version": latest.version,
        }))
    if case.knowledge_enabled:
        if retriever is None:
            raise ValueError(f"{case.case_id}: missing reference retriever")
        incident = evidence.incident
        patterns.append(ArgumentPattern("search_knowledge", "search_knowledge:incident_query", {
            "retriever": retriever, "query": f"{incident.title}. {incident.description}", "top_k": 5,
        }))
    return tuple(patterns)


def _same_argument(name: str, actual: Any, expected: Any) -> bool:
    if name == "retriever":
        return actual is expected
    # Type checking prevents True == 1 and 5.0 == 5 from passing.
    if type(actual) is not type(expected):
        return False
    if name in {"level", "status"} and isinstance(actual, str):
        return actual.upper() == expected.upper()
    return actual == expected


def argument_differences(actual: dict[str, Any], expected: dict[str, Any]) -> tuple[str, ...]:
    return tuple(sorted(
        key for key in actual.keys() | expected.keys()
        if key not in actual or key not in expected
        or not _same_argument(key, actual[key], expected[key])
    ))


def _parameter_summary(
    arguments: dict[str, Any], pattern: ArgumentPattern | None,
) -> dict[str, Any]:
    """Export safe scalar parameters and match flags; no raw evidence/query/client."""
    summary: dict[str, Any] = {}
    for key in ("level", "status", "service", "metric_name", "version", "before_detection", "top_k"):
        if key in arguments:
            value = arguments[key]
            summary[key] = value if type(value) in {str, int, float, bool, type(None)} else "invalid type"
    for key in ("evidence", "retriever", "query"):
        if key in arguments or (pattern is not None and key in pattern.arguments):
            summary[f"{key}_matches"] = (
                pattern is not None
                and key in arguments and key in pattern.arguments
                and _same_argument(key, arguments[key], pattern.arguments[key])
            )
    return summary


def assess_invocation(call: ToolInvocation, patterns: tuple[ArgumentPattern, ...]) -> CallResult:
    candidates = [pattern for pattern in patterns if pattern.name == call.name]
    if not candidates:
        return CallResult(call.name, False, None, ("unexpected_tool",), {})
    if call.arguments is None:
        return CallResult(call.name, False, None, ("invalid_signature",), {})
    # With several acceptable log filters, choose the nearest reference for
    # diagnostics; exact match to ANY allowed pattern is sufficient.
    pattern = min(candidates, key=lambda p: len(argument_differences(call.arguments, p.arguments)))
    mismatches = argument_differences(call.arguments, pattern.arguments)
    return CallResult(
        call.name, not mismatches, pattern.label, mismatches,
        _parameter_summary(call.arguments, pattern),
    )


def assess_case(
    case_id: str, invocations: tuple[ToolInvocation, ...], patterns: tuple[ArgumentPattern, ...],
) -> CaseResult:
    calls = tuple(assess_invocation(invocation, patterns) for invocation in invocations)
    labels = tuple(pattern.label for pattern in patterns)
    matched = {call.expected_pattern for call in calls if call.correct}
    return CaseResult(case_id, calls, labels, tuple(label for label in labels if label not in matched))


def evaluate_case(graph, case: ToolSelectionCase) -> CaseResult:
    initial_state = initial_state_for_case(case)
    patterns = expected_patterns(case, initial_state.get("knowledge_retriever"))
    with capture_tool_invocations() as invocations:
        graph.invoke(initial_state)
    return assess_case(case.case_id, tuple(invocations), patterns)


def run_evaluation() -> tuple[CaseResult, ...]:
    graph = build_investigation_graph(checkpointer=None, incident_memory_repository=None)
    return tuple(evaluate_case(graph, case) for case in build_cases())


def summarize(results: tuple[CaseResult, ...]) -> dict[str, Any]:
    total = sum(len(r.calls) for r in results)
    expected = sum(len(r.expected_patterns) for r in results)
    if total == 0 or expected == 0:
        raise ValueError("No tool arguments evaluated")
    correct = sum(call.correct for r in results for call in r.calls)
    missing = sum(len(r.missing_patterns) for r in results)
    coverage = (expected - missing) / expected
    accuracy = correct / total
    return {
        "method": "effective-tool-argument-contract",
        "target": ARGUMENT_TARGET,
        "case_count": len(results),
        "total_calls": total,
        "correct_calls": correct,
        "accuracy": accuracy,
        "expected_patterns": expected,
        "covered_patterns": expected - missing,
        "coverage": coverage,
        "passed": accuracy >= ARGUMENT_TARGET and missing == 0,
    }


def format_report(results: tuple[CaseResult, ...]) -> str:
    summary = summarize(results)
    accuracy_pass = summary["accuracy"] >= ARGUMENT_TARGET
    coverage_pass = summary["coverage"] == 1.0
    lines = [
        "=== SentinelOps Tool Argument Evaluation ===",
        "Method: effective argument contracts (offline)",
        f"Cases: {len(results)}",
        f"Correct tool calls: {summary['correct_calls']}/{summary['total_calls']}",
        (f"Tool argument correctness: {summary['accuracy']:.3f} ({summary['accuracy']:.2%}) | "
        f"target >= {ARGUMENT_TARGET:.0%} | {'PASS' if accuracy_pass else 'FAIL'}"),
        (f"Required argument coverage: {summary['covered_patterns']}/{summary['expected_patterns']} "
        f"({summary['coverage']:.2%}) | target = 100% | {'PASS' if coverage_pass else 'FAIL'}"),
        f"Overall: {'PASS' if summary['passed'] else 'FAIL'}",
        "",
        "Case results:",
    ]
    for result in results:
        correct = sum(call.correct for call in result.calls)
        lines.append(
            f"- {result.case_id}: {correct}/{len(result.calls)} correct | "
            f"missing patterns={', '.join(result.missing_patterns) or 'none'}"
        )
        for call in result.calls:
            if not call.correct:
                lines.append(f"  {call.tool}: mismatched {', '.join(call.mismatched_arguments)}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Export per-call argument checks as JSON.")
    args = parser.parse_args()
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ.pop("SENTINELOPS_OTEL_EXPORTER_OTLP_ENDPOINT", None)
    try:
        results = run_evaluation()
        summary = summarize(results)
        if args.export:
            payload = {**summary, "cases": [asdict(result) for result in results]}
            args.export.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(format_report(results))
        if args.export:
            print(f"Saved argument checks: {args.export}")
        return 0 if summary["passed"] else 1
    except Exception as exc:  # noqa: BLE001
        print(f"Tool argument evaluation incomplete: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
