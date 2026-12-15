"""Score the observed agent-node trajectory; optionally publish a LangSmith experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

TARGET = 0.95
RUBRIC = "agent-node-sequence-v1"
# Reference workflow policy, maintained independently of the supervisor plan.
# Human approval is deliberately excluded: the dry-run checkpoint is a no-op
# and does not emit an observability event. Test HITL separately.
EXPECTED_NODES = (
    "historical_memory",
    "supervisor", "telemetry",
    "supervisor", "knowledge",
    "supervisor", "deployment",
    "supervisor", "root_cause",
    "supervisor", "critic",
    "supervisor", "adjudication",
    "supervisor", "recovery",
    "supervisor", "safety",
)


def _fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def build_examples(cases) -> list[dict]:
    """Freeze synthetic evidence identity and expected node policy; no gold in target inputs."""
    return [
        {
            "inputs": {
                "case_id": case.case_id,
                "fixture_sha256": _fingerprint({
                    "evidence": asdict(case.evidence),
                    "knowledge_enabled": case.knowledge_enabled,
                }),
            },
            "outputs": {
                "incident_id": case.evidence.incident.incident_id,
                "expected_nodes": list(EXPECTED_NODES),
            },
        }
        for case in cases
    ]


def trajectory_details(inputs: dict, outputs: dict | None, reference_outputs: dict) -> dict:
    """Exact ordered-match plus all-success and case-identity guards."""
    expected = reference_outputs["expected_nodes"]
    if expected != list(EXPECTED_NODES):
        raise ValueError("Reference trajectory differs from the frozen policy")
    actual = outputs or {}
    events = actual.get("events")
    malformed = not isinstance(events, list) or any(
        not isinstance(e, dict) or not isinstance(e.get("node"), str)
        for e in (events if isinstance(events, list) else [])
    )
    valid_events = [] if malformed else events
    names = [e["node"] for e in valid_events]
    failed_nodes = [
        e["node"] for e in valid_events
        if e.get("status") != "ok" or e.get("incident_id") != reference_outputs["incident_id"]
    ]
    correct = (
        not malformed
        and actual.get("case_id") == inputs["case_id"]
        and not actual.get("error")
        and names == expected
        and not failed_nodes
    )
    return {
        "case_id": inputs["case_id"],
        "correct": correct,
        "actual_nodes": names,
        "expected_nodes": expected,
        "missing_nodes": sorted(set(expected) - set(names)),
        "unexpected_nodes": sorted(set(names) - set(expected)),
        "failed_or_wrong_incident_nodes": failed_nodes,
        "error": actual.get("error"),
        "malformed_trace": malformed,
    }


def trajectory_correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    """LangSmith custom code evaluator: score the actual emitted node events."""
    details = trajectory_details(inputs, outputs, reference_outputs)
    return {
        "key": "trajectory_correctness",
        "score": int(details["correct"]),
        "comment": "Exact successful node sequence" if details["correct"] else json.dumps(details),
    }


def build_target(cases, examples, graph):
    """Build a target over the actual graph using only known synthetic fixtures."""
    from evaluation.tool_selection import initial_state_for_case

    by_id = {case.case_id: case for case in cases}
    expected_inputs = {e["inputs"]["case_id"]: e["inputs"] for e in examples}

    def run(inputs: dict) -> dict:
        case_id = inputs["case_id"]
        if inputs != expected_inputs.get(case_id):
            raise ValueError("Unknown or modified synthetic trajectory input")
        try:
            result = graph.invoke(initial_state_for_case(by_id[case_id]))
            events = [
                {"node": e.get("node"), "status": e.get("status"), "incident_id": e.get("incident_id")}
                for e in result.get("observability_events", [])
            ]
            return {"case_id": case_id, "events": events}
        except Exception as exc:  # noqa: BLE001
            # This is a failed case, not a dropped evaluation row.
            return {"case_id": case_id, "events": [], "error": type(exc).__name__}

    return run


def ensure_dataset(client, examples: list[dict]):
    """Reuse only an exact versioned dataset; never overwrite an existing one."""
    name = f"sentinelops-agent-trajectory-v1-{_fingerprint(examples)[:12]}"
    if client.has_dataset(dataset_name=name):
        dataset = client.read_dataset(dataset_name=name)
    else:
        dataset = client.create_dataset(
            dataset_name=name,
            description="Synthetic SentinelOps node trajectory cases; no production data.",
        )
        client.create_examples(dataset_id=dataset.id, examples=examples)
    remote = list(client.list_examples(dataset_id=dataset.id))
    expected = {e["inputs"]["case_id"]: (e["inputs"], e["outputs"]) for e in examples}
    actual = {e.inputs["case_id"]: (e.inputs, e.outputs) for e in remote}
    if len(remote) != len(expected) or actual != expected:
        raise ValueError("LangSmith dataset differs from local frozen fixtures; do not reuse it")
    return dataset, remote


def summarize(rows: list[dict], examples: list[dict]) -> dict:
    expected_ids = [e["inputs"]["case_id"] for e in examples]
    actual_ids = [r["case_id"] for r in rows]
    if not expected_ids or len(actual_ids) != len(expected_ids) or set(actual_ids) != set(expected_ids):
        raise ValueError("Missing, duplicate or unexpected evaluation cases")
    correct = sum(row["correct"] for row in rows)
    score = correct / len(rows)
    return {
        "rubric": RUBRIC,
        "case_count": len(rows),
        "correct_case_count": correct,
        "trajectory_accuracy": score,
        "target": TARGET,
        "passed": score >= TARGET,
        "cases": sorted(rows, key=lambda r: r["case_id"]),
    }


def evaluate_offline(target, examples: list[dict]) -> dict:
    rows = [
        trajectory_details(e["inputs"], target(e["inputs"]), e["outputs"])
        for e in examples
    ]
    return summarize(rows, examples)


def evaluate_langsmith(client, target, examples: list[dict]) -> dict:
    dataset, remote = ensure_dataset(client, examples)
    results = client.evaluate(
        target,
        data=remote,
        evaluators=[trajectory_correctness],
        experiment_prefix="sentinelops-trajectory",
        description="Deterministic observed-node ordered-match; synthetic dry-run only.",
        max_concurrency=1,
    )
    results.wait()
    rows = []
    for row in results:
        example, run = row["example"], row["run"]
        details = trajectory_details(example.inputs, run.outputs, example.outputs)
        feedback = [
            item for item in row["evaluation_results"]["results"]
            if item.key == "trajectory_correctness"
        ]
        if len(feedback) != 1 or feedback[0].score != int(details["correct"]):
            raise ValueError("Missing or inconsistent LangSmith evaluator result")
        rows.append({**details, "langsmith_run_id": str(run.id)})
    return {
        **summarize(rows, examples),
        "langsmith_dataset": dataset.name,
        "langsmith_experiment": results.experiment_name,
        "langsmith_experiment_url": getattr(results, "url", None),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--langsmith", action="store_true", help="Upload synthetic evaluation traces and feedback.")
    parser.add_argument("--export", type=Path, required=True)
    args = parser.parse_args()
    try:
        from dotenv import load_dotenv

        load_dotenv(".env")
        if args.langsmith:
            if not os.getenv("LANGSMITH_API_KEY"):
                raise ValueError("Set LANGSMITH_API_KEY locally; do not share the key")
            os.environ["LANGSMITH_TRACING"] = "true"
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
        else:
            os.environ["LANGSMITH_TRACING"] = "false"
            os.environ["LANGCHAIN_TRACING_V2"] = "false"
        os.environ.pop("SENTINELOPS_OTEL_EXPORTER_OTLP_ENDPOINT", None)
        from evaluation.tool_selection import build_cases
        from graph.investigation import build_investigation_graph

        cases = build_cases()
        examples = build_examples(cases)
        target = build_target(cases, examples, build_investigation_graph(
            checkpointer=None, incident_memory_repository=None,
        ))
        if args.langsmith:
            from langsmith import Client

            summary = evaluate_langsmith(Client(), target, examples)
        else:
            summary = evaluate_offline(target, examples)
        args.export.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("=== SentinelOps Agent Trajectory Evaluation ===")
        print(f"Cases: {summary['case_count']}")
        print(f"Correct trajectories: {summary['correct_case_count']}/{summary['case_count']}")
        print(f"Trajectory accuracy: {summary['trajectory_accuracy']:.2%} | target >= {TARGET:.0%} | "
              f"{'PASS' if summary['passed'] else 'FAIL'}")
        if args.langsmith:
            print("LangSmith experiment:", summary["langsmith_experiment"])
            if summary["langsmith_experiment_url"]:
                print("Experiment URL:", summary["langsmith_experiment_url"])
        print(f"Saved per-case results: {args.export}")
        return 0 if summary["passed"] else 1
    except Exception as exc:  # noqa: BLE001
        print(f"Agent trajectory evaluation incomplete: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
