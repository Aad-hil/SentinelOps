"""Evaluate actual investigation tool selection against explicit expected sets."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Any

from graph.investigation import build_investigation_graph
from rag.retrieval import RetrievalResult
from simulator.benchmark import build_all_benchmark_incidents
from simulator.evidence import EvidenceBundle, build_evidence_bundle
from tools.call_tracking import capture_tool_calls

TOOL_SELECTION_TARGET = 0.95

# Reference policy, NOT read from supervisor plans, code or observed calls.
# An investigator must inspect logs, metrics, traces and deployment history;
# knowledge search is required when configured. Inspect deployment details
# only when a deployment eligible for investigation is known to exist.
_REQUIRED_DISCOVERY = (
    "query_logs", "query_metrics", "query_traces", "get_recent_deployments",
)
_ALL_TOOLS = (*_REQUIRED_DISCOVERY, "get_deployment_changes", "search_knowledge")


@dataclass(frozen=True)
class ToolSelectionCase:
    case_id: str
    evidence: EvidenceBundle
    knowledge_enabled: bool
    expected_tools: tuple[str, ...]


@dataclass(frozen=True)
class ToolSelectionResult:
    case_id: str
    expected_tools: tuple[str, ...]
    actual_calls: tuple[str, ...]

    @property
    def actual_tools(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.actual_calls)))

    @property
    def missing_tools(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.expected_tools) - set(self.actual_calls)))

    @property
    def unexpected_tools(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.actual_calls) - set(self.expected_tools)))

    @property
    def correct(self) -> bool:
        return not self.missing_tools and not self.unexpected_tools

    def as_record(self) -> dict:
        return {
            "case_id": self.case_id,
            "expected_tools": self.expected_tools,
            "actual_calls": self.actual_calls,
            "actual_tools": self.actual_tools,
            "missing_tools": self.missing_tools,
            "unexpected_tools": self.unexpected_tools,
            "correct": self.correct,
        }


class _OfflineRetriever:
    """Neutral retrieval backend; isolates selection from retrieval quality."""
    def retrieve(self, query: str, *, top_k: int = 5) -> list[RetrievalResult]:
        return []


def build_cases() -> tuple[ToolSelectionCase, ...]:
    """15 normal benchmark incidents plus three conditional-path controls."""
    cases = []
    for scenario in build_all_benchmark_incidents():
        evidence = build_evidence_bundle(
            incident=scenario.incident,
            logs=scenario.logs,
            metrics=scenario.metrics,
            deployments=scenario.deployments,
            traces=scenario.traces,
        )
        # The reference fixtures all contain a pre-detection deployment.
        # Fail on an unexpected fixture change rather than silently revise labels.
        if not any(d.timestamp <= evidence.incident.detected_at for d in evidence.deployments):
            raise ValueError(f"{evidence.incident.incident_id}: review deployment fixture expectations")
        cases.append(ToolSelectionCase(evidence.incident.incident_id, evidence, True, _ALL_TOOLS))

    base = next(case.evidence for case in cases if case.case_id == "INC-002")
    no_deployment = replace(base, deployments=())
    future_only = replace(
        base,
        deployments=(
            replace(base.deployments[0], timestamp=base.incident.detected_at + timedelta(minutes=1)),
        ),
    )
    cases.extend((
        ToolSelectionCase(
            "CONTROL-no-knowledge", base, False, (*_REQUIRED_DISCOVERY, "get_deployment_changes"),
        ),
        ToolSelectionCase(
            "CONTROL-no-deployment", no_deployment, True, (*_REQUIRED_DISCOVERY, "search_knowledge"),
        ),
        ToolSelectionCase(
            "CONTROL-future-deployment", future_only, True, (*_REQUIRED_DISCOVERY, "search_knowledge"),
        ),
    ))
    return tuple(cases)


def initial_state_for_case(case: ToolSelectionCase) -> dict[str, Any]:
    """Share the same offline graph inputs between tool evaluations."""
    initial_state: dict[str, Any] = {
        "incident_id": case.evidence.incident.incident_id,
        "incident_summary": case.evidence.incident.description,
        "evidence": case.evidence,
    }
    if case.knowledge_enabled:
        initial_state["knowledge_retriever"] = _OfflineRetriever()
    return initial_state


def evaluate_case(graph, case: ToolSelectionCase) -> ToolSelectionResult:
    """Run the real graph and capture actual tool invocations, not a plan."""
    initial_state = initial_state_for_case(case)
    with capture_tool_calls() as calls:
        graph.invoke(initial_state)
    return ToolSelectionResult(case.case_id, case.expected_tools, tuple(calls))


def run_evaluation() -> tuple[ToolSelectionResult, ...]:
    graph = build_investigation_graph(checkpointer=None, incident_memory_repository=None)
    return tuple(evaluate_case(graph, case) for case in build_cases())


def selection_accuracy(results: Iterable[ToolSelectionResult]) -> float:
    """Fraction of complete cases with an exactly correct selected tool set."""
    results = tuple(results)
    if not results:
        raise ValueError("Tool selection evaluation requires at least one case")
    return sum(result.correct for result in results) / len(results)


def format_report(results: tuple[ToolSelectionResult, ...]) -> str:
    accuracy = selection_accuracy(results)
    lines = [
        "=== SentinelOps Tool Selection Evaluation ===",
        "Method: exact match of actual unique tool names (offline)",
        f"Cases: {len(results)}",
        f"Correct tool sets: {sum(r.correct for r in results)}/{len(results)}",
        (f"Tool selection accuracy: {accuracy:.3f} ({accuracy:.2%}) | "
        f"target >= {TOOL_SELECTION_TARGET:.0%} | {'PASS' if accuracy >= TOOL_SELECTION_TARGET else 'FAIL'}"),
        "",
        "Case results:",
    ]
    for result in results:
        status = "PASS" if result.correct else "FAIL"
        lines.append(
            f"- {result.case_id}: {status} | "
            f"expected={len(result.expected_tools)}, selected={len(result.actual_tools)} | "
            f"missing={', '.join(result.missing_tools) or 'none'} | "
            f"unexpected={', '.join(result.unexpected_tools) or 'none'}"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write per-case tool call traces and scores as JSON.")
    args = parser.parse_args()
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ.pop("SENTINELOPS_OTEL_EXPORTER_OTLP_ENDPOINT", None)
    try:
        results = run_evaluation()
        accuracy = selection_accuracy(results)
        passed = accuracy >= TOOL_SELECTION_TARGET
        if args.export:
            payload = {
                "method": "unique-tool-set-exact-match",
                "target": TOOL_SELECTION_TARGET,
                "case_count": len(results),
                "correct_case_count": sum(r.correct for r in results),
                "accuracy": accuracy,
                "passed": passed,
                "cases": [r.as_record() for r in results],
            }
            args.export.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(format_report(results))
        if args.export:
            print(f"Saved tool selection traces: {args.export}")
        return 0 if passed else 1
    except Exception as exc:  # noqa: BLE001
        print(f"Tool selection evaluation incomplete: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
