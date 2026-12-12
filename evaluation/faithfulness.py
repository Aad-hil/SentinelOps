"""Evaluate grounding of SentinelOps' adjudicated root-cause statements."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
from typing import Any

FAITHFULNESS_TARGET = 0.90
DEFAULT_JUDGE = "qwen2.5:7b"
OLLAMA_URL = "http://127.0.0.1:11434"
OBSERVED_EVIDENCE = {
    "telemetry": {"metric", "log", "trace", "recovery"},
    "deployment": {"deployment", "deployment_change"},
}


@dataclass(frozen=True)
class FaithfulnessCase:
    incident_id: str
    question: str
    hypothesis_id: str
    hypothesis_status: str
    statement: str
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class ClaimVerdict:
    claim: str
    verdict: str
    reason: str | None = None


@dataclass(frozen=True)
class FaithfulnessResult:
    case: FaithfulnessCase
    score: float
    claims: tuple[ClaimVerdict, ...]
    reason: str | None = None

    @property
    def unsupported_count(self) -> int:
        return sum(claim.verdict != "yes" for claim in self.claims)


def build_case(state: Mapping[str, Any], scenario: Any) -> FaithfulnessCase:
    """Use the actual adjudicated statement, not a benchmark answer.

    Scenario descriptions can themselves contain causal assertions. They
    remain inputs, not grounding evidence. Only incident observations
    collected by telemetry and deployment agents are admissible.
    """
    incident = scenario.incident
    adjudication = state.get("adjudication")
    if adjudication is None:
        raise ValueError(f"{incident.incident_id}: no adjudicated root-cause conclusion")
    matches = [
        item for item in state.get("hypotheses", [])
        if item.hypothesis_id == adjudication.hypothesis_id
    ]
    if len(matches) != 1 or not matches[0].statement.strip():
        raise ValueError(f"{incident.incident_id}: missing or ambiguous adjudicated statement")
    hypothesis = matches[0]
    context = []
    for item in state.get("evidence_items", []):
        if item.evidence_type not in OBSERVED_EVIDENCE.get(item.agent, set()):
            continue
        timestamp = item.timestamp.isoformat() if item.timestamp is not None else "unknown"
        context.append(
            f"[{item.evidence_type}] {item.source} | time={timestamp} | {item.observation}"
        )
    return FaithfulnessCase(
        incident_id=incident.incident_id,
        question=f"Investigate {incident.title}. {incident.description}",
        hypothesis_id=hypothesis.hypothesis_id,
        hypothesis_status=hypothesis.status,
        statement=hypothesis.statement,
        evidence=tuple(dict.fromkeys(context)),
    )


def judge_case(
    case: FaithfulnessCase, metric_factory: Callable[[], Any],
) -> FaithfulnessResult:
    """Judge the statement as written; borderline/unsupported claims fail."""
    if not case.statement.strip():
        raise ValueError(f"{case.incident_id}: empty root-cause statement")
    if not case.evidence:
        return FaithfulnessResult(
            case, 0.0,
            (ClaimVerdict(case.statement, "borderline", "No observed incident evidence."),),
            "No observed incident evidence.",
        )

    from deepeval.test_case import LLMTestCase

    metric = metric_factory()
    score = float(metric.measure(
        LLMTestCase(
            input=case.question,
            actual_output=case.statement,
            retrieval_context=list(case.evidence),
        ),
        _show_indicator=False,
    ))
    claims = tuple(metric.claims)
    verdicts = tuple(metric.verdicts)
    if not claims or len(claims) != len(verdicts):
        raise ValueError(f"{case.incident_id}: incomplete claim extraction or verdicts")
    assessed = []
    for claim, verdict in zip(claims, verdicts, strict=True):
        value = getattr(verdict.verdict, "value", verdict.verdict)
        if not isinstance(claim, str) or not claim.strip() or value not in {"yes", "no", "borderline"}:
            raise ValueError(f"{case.incident_id}: invalid claim or verdict")
        assessed.append(ClaimVerdict(claim, value, verdict.reason))
    expected = sum(item.verdict == "yes" for item in assessed) / len(assessed)
    if not isfinite(score) or not isclose(score, expected, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"{case.incident_id}: score does not match strict claim verdicts")
    return FaithfulnessResult(case, score, tuple(assessed), metric.reason)


def make_metric_factory(model_name: str) -> Callable[[], Any]:
    """Use the explicit local Ollama backend, never a default cloud judge."""
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.models import OllamaModel

    model = OllamaModel(
        model=model_name, base_url=OLLAMA_URL, temperature=0.0,
        generation_kwargs={"num_ctx": 8192},
    )
    return lambda: FaithfulnessMetric(
        model=model,
        eval_mode="llm",
        threshold=FAITHFULNESS_TARGET,
        async_mode=False,
        include_reason=True,
        penalize_ambiguous_claims=True,
    )


def calibration_cases() -> tuple[tuple[FaithfulnessCase, bool], ...]:
    """Known supported, contradicted, unsupported and causal-overclaim controls."""
    observations = (
        "At 12:00 a new deployment was recorded.",
        "At 12:05 the primary database CPU reading was 95 percent.",
    )
    examples = (
        ("supported", "At 12:05 primary database CPU was 95 percent.", True),
        ("contradicted", "At 12:05 primary database CPU was 15 percent.", False),
        ("unsupported", "The database primary exhausted its memory.", False),
        ("causal-overclaim", "The new deployment caused the high primary database CPU.", False),
    )
    return tuple(
        (FaithfulnessCase(
            f"control-{name}", "Assess the observed database incident.",
            "control", "control", statement, observations,
        ), expected)
        for name, statement, expected in examples
    )


def check_judge(metric_factory: Callable[[], Any]) -> tuple[FaithfulnessResult, ...]:
    """Fail closed if the local judge cannot distinguish elementary controls."""
    results = []
    for case, expected_fully_supported in calibration_cases():
        result = judge_case(case, metric_factory)
        passed = (result.unsupported_count == 0) == expected_fully_supported
        print(f"{case.incident_id}: score={result.score:.3f} | {'PASS' if passed else 'FAIL'}", flush=True)
        results.append(result)
        if not passed:
            raise ValueError(
                f"Judge calibration failed on {case.incident_id}; "
                f"reason: {result.reason}. Do not trust benchmark scores."
            )
    return tuple(results)


def collect_cases(incident_ids: Sequence[str] = ()) -> tuple[FaithfulnessCase, ...]:
    """Execute the same dry-run investigation graph as the incident benchmark."""
    from graph.investigation import build_investigation_graph
    from simulator.benchmark import build_all_benchmark_incidents

    scenarios = build_all_benchmark_incidents()
    available = {scenario.incident.incident_id for scenario in scenarios}
    requested = set(incident_ids)
    if unknown := requested - available:
        raise ValueError(f"Unknown incident IDs: {', '.join(sorted(unknown))}")
    graph = build_investigation_graph(checkpointer=None, incident_memory_repository=None)
    cases = []
    for scenario in scenarios:
        incident = scenario.incident
        if requested and incident.incident_id not in requested:
            continue
        state = graph.invoke({
            "incident_id": incident.incident_id,
            "incident_summary": incident.description,
            "evidence": scenario,
        })
        cases.append(build_case(state, scenario))
    return tuple(cases)


def format_report(results: Sequence[FaithfulnessResult]) -> tuple[str, bool]:
    """Report macro/micro support and the conservative critical-claim gate."""
    if not results:
        raise ValueError("No incidents evaluated")
    total_claims = sum(len(result.claims) for result in results)
    unsupported = sum(result.unsupported_count for result in results)
    macro = mean(result.score for result in results)
    micro = (total_claims - unsupported) / total_claims
    overall_pass = macro >= FAITHFULNESS_TARGET and unsupported == 0
    lines = [
        "=== SentinelOps Root-Cause Faithfulness ===",
        f"Incidents evaluated: {len(results)}",
        (
            f"Mean faithfulness:   {macro:.3f} | target >= {FAITHFULNESS_TARGET:.2f} | "
            f"{'PASS' if macro >= FAITHFULNESS_TARGET else 'FAIL'}"
        ),
        f"Claim support (micro): {micro:.3f} ({total_claims - unsupported}/{total_claims})",
        (
            f"Unsupported/borderline root-cause claims: {unsupported} | target = 0 | "
            f"{'PASS' if unsupported == 0 else 'FAIL'}"
        ),
        f"Overall: {'PASS' if overall_pass else 'FAIL'}",
        "",
    ]
    for result in results:
        case = result.case
        lines.append(
            f"{case.incident_id}: {case.hypothesis_id} ({case.hypothesis_status}) "
            f"| faithfulness={result.score:.3f} | "
            f"observations={len(case.evidence)} | unsupported={result.unsupported_count}"
        )
        lines.append(f"  Statement: {case.statement}")
        for claim in result.claims:
            lines.append(f"  [{claim.verdict.upper()}] {claim.claim}")
            if claim.reason:
                lines.append(f"    Reason: {claim.reason}")
    return "\n".join(lines), overall_pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE)
    parser.add_argument("--incident-id", action="append", default=[], help="Limit to an incident; repeat for several.")
    parser.add_argument("--export", type=Path, help="Optional JSON report with evidence and per-claim verdicts.")
    args = parser.parse_args()
    if not args.judge_model.strip() or "cloud" in args.judge_model.lower():
        parser.error("Choose an installed local Ollama model (not a cloud model).")

    # This offline benchmark must not export traces or DeepEval telemetry.
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ.pop("SENTINELOPS_OTEL_EXPORTER_OTLP_ENDPOINT", None)
    try:
        cases = collect_cases(args.incident_id)
        scope = "selected incidents (smoke test)" if args.incident_id else "full incident benchmark"
        print(f"Evaluation scope: {scope} ({len(cases)} cases)", flush=True)
        print(f"Local faithfulness judge: {args.judge_model} ({OLLAMA_URL})", flush=True)
        factory = make_metric_factory(args.judge_model)
        print("Running judge calibration controls...", flush=True)
        controls = check_judge(factory)
        print(f"Evaluating {len(cases)} incident conclusions...", flush=True)
        results = []
        for case in cases:
            result = judge_case(case, factory)
            print(f"Scored {case.incident_id}: {result.score:.3f}", flush=True)
            results.append(result)
        report, passed = format_report(results)
        print(report)
        if args.export:
            payload = {
                "judge": args.judge_model,
                "scope": "selected" if args.incident_id else "all",
                "macro_target": FAITHFULNESS_TARGET,
                "unsupported_claim_target": 0,
                "passed": passed,
                "calibration": [asdict(result) for result in controls],
                "results": [asdict(result) for result in results],
            }
            args.export.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"Saved evidence and verdicts: {args.export}")
        return 0 if passed else 1
    except Exception as exc:  # noqa: BLE001 - CLI boundary: an incomplete run must not pass.
        print(
            f"Faithfulness evaluation incomplete: {type(exc).__name__}: {exc}\n"
            "For dependency or connection errors, install the faithfulness extra, "
            "start Ollama and pull the selected local model. "
            "No valid aggregate score is produced for an incomplete evaluation.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
