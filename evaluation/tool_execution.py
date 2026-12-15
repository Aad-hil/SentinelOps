"""Measure actual tool call completion and validate recording with fault controls."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from evaluation.tool_arguments import expected_patterns
from evaluation.tool_selection import (
    ToolSelectionCase,
    build_cases,
    initial_state_for_case,
)
from graph.investigation import build_investigation_graph
from tools.call_tracking import ToolExecution, capture_tool_executions

EXECUTION_TARGET = 0.95


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    calls: tuple[ToolExecution, ...]
    missing_calls: dict[str, int]
    graph_error_type: str | None

    @property
    def complete(self) -> bool:
        return self.graph_error_type is None and not self.missing_calls


@dataclass(frozen=True)
class FaultControlResult:
    control_id: str
    expected_error: str
    case: CaseResult

    @property
    def passed(self) -> bool:
        # A future workflow might handle the failure and finish normally.
        # Detection, not forced graph abortion, is the control's purpose.
        return any(
            call.name == "search_knowledge" and not call.returned
            and call.error_type == self.expected_error
            for call in self.case.calls
        )


class _FailingRetriever:
    """Inject known backend exceptions without any external request."""

    def __init__(self, error: type[Exception]) -> None:
        self.error = error

    def retrieve(self, query: str, *, top_k: int = 5):
        raise self.error("Injected evaluation fault")


def evaluate_case(graph, case: ToolSelectionCase, *, fault: type[Exception] | None = None) -> CaseResult:
    initial_state = initial_state_for_case(case)
    if fault is not None:
        if not case.knowledge_enabled:
            raise ValueError("Fault controls require a configured retriever")
        initial_state["knowledge_retriever"] = _FailingRetriever(fault)

    # Count required attempts independently from observed executions.
    # Argument matching is evaluated separately and does not affect this rate.
    required = Counter(
        pattern.name for pattern in expected_patterns(case, initial_state.get("knowledge_retriever"))
    )
    graph_error = None
    with capture_tool_executions() as executions:
        try:
            graph.invoke(initial_state)
        except Exception as exc:  # noqa: BLE001
            # Retain all attempted outcomes even if the graph aborts.
            graph_error = type(exc).__name__
    actual = Counter(call.name for call in executions)
    return CaseResult(case.case_id, tuple(executions), dict(required - actual), graph_error)


def run_evaluation() -> tuple[tuple[CaseResult, ...], tuple[FaultControlResult, ...]]:
    cases = build_cases()
    graph = build_investigation_graph(checkpointer=None, incident_memory_repository=None)
    baseline = tuple(evaluate_case(graph, case) for case in cases)
    base = next(case for case in cases if case.case_id == "INC-002")
    # Fault controls are deliberately excluded from the healthy baseline rate.
    controls = tuple(
        FaultControlResult(f"CONTROL-{label}", error.__name__, evaluate_case(graph, base, fault=error))
        for label, error in (("retrieval-timeout", TimeoutError), ("retrieval-backend-error", RuntimeError))
    )
    return baseline, controls


def summarize(baseline: tuple[CaseResult, ...], controls: tuple[FaultControlResult, ...]) -> dict[str, Any]:
    calls = [call for case in baseline for call in case.calls]
    if not calls:
        raise ValueError("No tool execution attempts recorded")
    if not controls:
        raise ValueError("No fault controls evaluated")
    successes = sum(call.returned for call in calls)
    rate = successes / len(calls)
    complete = sum(case.complete for case in baseline)
    by_tool: dict[str, dict[str, int]] = {}
    for call in calls:
        counts = by_tool.setdefault(call.name, {"attempted": 0, "successful": 0, "failed": 0})
        counts["attempted"] += 1
        counts["successful" if call.returned else "failed"] += 1
    controls_passed = sum(control.passed for control in controls)
    return {
        "method": "observed-tool-completion",
        "target": EXECUTION_TARGET,
        "case_count": len(baseline),
        "attempted_calls": len(calls),
        "successful_calls": successes,
        "failed_calls": len(calls) - successes,
        "success_rate": rate,
        "complete_cases": complete,
        "fault_controls_passed": controls_passed,
        "fault_control_count": len(controls),
        "per_tool": by_tool,
        "passed": rate >= EXECUTION_TARGET and complete == len(baseline) and controls_passed == len(controls),
    }


def format_report(baseline: tuple[CaseResult, ...], controls: tuple[FaultControlResult, ...]) -> str:
    summary = summarize(baseline, controls)
    rate = summary["success_rate"]
    lines = [
        "=== SentinelOps Tool Execution Evaluation ===",
        "Method: actual tool returns/exceptions (offline healthy backend)",
        f"Baseline cases: {summary['case_count']}",
        f"Successful tool calls: {summary['successful_calls']}/{summary['attempted_calls']}",
        f"Failed tool calls: {summary['failed_calls']}",
        (f"Tool execution success rate: {rate:.3f} ({rate:.2%}) | "
        f"target >= {EXECUTION_TARGET:.0%} | {'PASS' if rate >= EXECUTION_TARGET else 'FAIL'}"),
        (f"Complete baseline cases: {summary['complete_cases']}/{summary['case_count']} "
        f"| {'PASS' if summary['complete_cases'] == summary['case_count'] else 'FAIL'}"),
        (f"Fault detection controls: {summary['fault_controls_passed']}/{summary['fault_control_count']} "
        f"| {'PASS' if summary['fault_controls_passed'] == summary['fault_control_count'] else 'FAIL'}"),
        f"Overall: {'PASS' if summary['passed'] else 'FAIL'}",
        "",
        "Baseline results by tool:",
    ]
    for name, counts in sorted(summary["per_tool"].items()):
        lines.append(f"- {name}: {counts['successful']}/{counts['attempted']} successful")
    for case in baseline:
        if not case.complete or any(not call.returned for call in case.calls):
            lines.append(
                f"- {case.case_id}: graph_error={case.graph_error_type or 'none'}, "
                f"missing_attempts={case.missing_calls or 'none'}"
            )
            for call in case.calls:
                if not call.returned:
                    lines.append(f"  {call.name}: {call.error_type}")
    lines.extend(("", "Fault controls (excluded from baseline):"))
    for control in controls:
        case = control.case
        errors = ", ".join(
            f"{call.name}={call.error_type}" for call in case.calls if not call.returned
        ) or "none"
        lines.append(
            f"- {control.control_id}: {'PASS' if control.passed else 'FAIL'} | "
            f"expected={control.expected_error}, detected={errors}, "
            f"graph={'aborted (' + case.graph_error_type + ')' if case.graph_error_type else 'completed'}"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Export per-call execution results as JSON.")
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
                "cases": [{**asdict(case), "complete": case.complete} for case in baseline],
                "fault_controls": [{**asdict(control), "passed": control.passed} for control in controls],
            }
            args.export.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(format_report(baseline, controls))
        if args.export:
            print(f"Saved tool execution results: {args.export}")
        return 0 if summary["passed"] else 1
    except Exception as exc:  # noqa: BLE001
        print(f"Tool execution evaluation incomplete: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
