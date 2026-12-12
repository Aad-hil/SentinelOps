"""Evaluate temporal consistency of root-cause causal-chain scoring offline."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime, timedelta
from itertools import permutations
from pathlib import Path

from agents.root_cause import generate_hypotheses
from graph.evidence import EvidenceItem

# Temporal invariants must hold on every controlled case, not just on average.
TARGET = 1.0
EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class CausalOrderCase:
    case_id: str
    hypothesis_id: str
    items: tuple[EvidenceItem, ...]
    expected_complete: bool


@dataclass(frozen=True)
class CausalOrderResult:
    case_id: str
    hypothesis_id: str
    expected_complete: bool
    score: float
    causal_evidence: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return 0.0 <= self.score <= 1.0 and (self.score == 1.0) == self.expected_complete


def build_cases() -> tuple[CausalOrderCase, ...]:
    """Hand-label chronology controls; do not use scorer rules to label them.

    Each of the three observations in a family expresses exactly one stage.
    We keep text constant across permutations and vary only the timestamps.
    """
    families = {
        "H1": ("release published", "query execution slowed", "error rate increased"),
        "H2": ("traffic surged", "CPU saturation increased", "latency increased"),
        "H5": ("long-running query started", "lock contention increased", "error rate increased"),
    }
    cases = []
    for hypothesis_id, observations in families.items():
        items = tuple(
            EvidenceItem(
                source=f"event-{index + 1}",
                evidence_type="log",
                observation=observation,
                timestamp=EPOCH + timedelta(minutes=index),
                agent="telemetry",
            )
            for index, observation in enumerate(observations)
        )
        for order in permutations(range(3)):
            # order encodes the real event sequence; arrival order is unchanged.
            timed = tuple(
                replace(item, timestamp=EPOCH + timedelta(minutes=order.index(index)))
                for index, item in enumerate(items)
            )
            cases.append(CausalOrderCase(
                f"{hypothesis_id}-timeline-{''.join(str(i + 1) for i in order)}",
                hypothesis_id, timed, order == (0, 1, 2),
            ))
        cases.extend((
            CausalOrderCase(f"{hypothesis_id}-arrival-shuffled", hypothesis_id, items[::-1], True),
            CausalOrderCase(f"{hypothesis_id}-missing-mechanism", hypothesis_id, (items[0], items[2]), False),
            CausalOrderCase(
                f"{hypothesis_id}-unknown-trigger-time", hypothesis_id,
                (replace(items[0], timestamp=None), *items[1:]), False,
            ),
            CausalOrderCase(
                f"{hypothesis_id}-runbook-trigger", hypothesis_id,
                (replace(items[0], evidence_type="knowledge", agent="knowledge"), *items[1:]), False,
            ),
            CausalOrderCase(
                f"{hypothesis_id}-recovery-trigger", hypothesis_id,
                (replace(items[0], evidence_type="recovery"), *items[1:]), False,
            ),
        ))
    return tuple(cases)


def evaluate_case(case: CausalOrderCase) -> CausalOrderResult:
    # Exercise the real root-cause agent's generated hypothesis, not a
    # reimplementation of its temporal scoring algorithm.
    hypotheses = generate_hypotheses({"evidence_items": list(case.items)})
    hypothesis = next(h for h in hypotheses if h.hypothesis_id == case.hypothesis_id)
    return CausalOrderResult(
        case.case_id, case.hypothesis_id, case.expected_complete,
        hypothesis.causal_score, hypothesis.causal_evidence,
    )


def run_evaluation() -> tuple[CausalOrderResult, ...]:
    return tuple(evaluate_case(case) for case in build_cases())


def summarize(results: tuple[CausalOrderResult, ...]) -> dict:
    positives = [result for result in results if result.expected_complete]
    negatives = [result for result in results if not result.expected_complete]
    if not positives or not negatives:
        raise ValueError("Both complete and incomplete timelines must be evaluated")
    if len({result.case_id for result in results}) != len(results):
        raise ValueError("Duplicate evaluation case ID")
    correct = sum(result.passed for result in results)
    return {
        "method": "controlled-root-cause-temporal-order",
        "target": TARGET,
        "cases": len(results),
        "correct": correct,
        "accuracy": correct / len(results),
        "valid_timelines": len(positives),
        "valid_timelines_accepted": sum(result.passed for result in positives),
        "invalid_timelines": len(negatives),
        "invalid_timelines_rejected": sum(result.passed for result in negatives),
        "passed": correct == len(results),
    }


def format_report(results: tuple[CausalOrderResult, ...]) -> str:
    summary = summarize(results)
    lines = [
        "=== SentinelOps Causal-Order Evaluation ===",
        "Scope: controlled synthetic root-cause evidence (not proof of causality)",
        f"Cases: {summary['cases']}",
        f"Valid timelines accepted: {summary['valid_timelines_accepted']}/{summary['valid_timelines']}",
        f"Invalid/incomplete timelines rejected: {summary['invalid_timelines_rejected']}/{summary['invalid_timelines']}",
        (
            f"Temporal consistency accuracy: {summary['accuracy']:.2%} | target = {TARGET:.0%} | "
            f"{'PASS' if summary['passed'] else 'FAIL'}"
        ),
        "",
        "Case results:",
    ]
    for result in results:
        expected = "complete" if result.expected_complete else "partial"
        lines.append(
            f"- {result.case_id}: {'PASS' if result.passed else 'FAIL'} | "
            f"expected={expected}, causal_score={result.score:.3f}"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Export metrics and case verdicts as JSON.")
    args = parser.parse_args()
    try:
        results = run_evaluation()
        summary = summarize(results)
        if args.export:
            payload = {
                **summary,
                "results": [{**asdict(result), "passed": result.passed} for result in results],
            }
            args.export.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(format_report(results))
        if args.export:
            print(f"Saved causal-order results: {args.export}")
        return 0 if summary["passed"] else 1
    except Exception as exc:  # noqa: BLE001 - CLI reports incomplete evaluations.
        print(f"Causal-order evaluation incomplete: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
