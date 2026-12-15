"""Run the complete deterministic Redshift agent contract suite.

Synthetic dry runs only. No production execution, live AWS, or model judging.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from functools import wraps
from inspect import signature
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from evaluation.redshift_runner import _CATEGORY_LABELS
from simulator.redshift import build_all_redshift_incidents, build_redshift_evidence_bundle

REPORT_PATH = Path(__file__).resolve().parents[1] / "evaluation_reports" / "redshift_agent_results.json"
TASKS = ("telemetry", "knowledge", "deployment", "root_cause", "critic", "adjudication", "recovery", "safety")
TRAJECTORY = ["historical_memory"] + [n for task in TASKS for n in ("supervisor", task)] + ["supervisor_summary"]
# Reference concepts, independent of actual generated plan text. OR within a group.
CONCEPTS = {
    "RSH1": (("wlm",), ("queue", "concurrency"), ("latency", "wait time")),
    "RSH2": (("explain", "query plan"), ("sql revision",), ("runtime", "scan volume")),
    "RSH3": (("compute",), ("capacity", "concurrency"), ("utilization", "queue depth")),
    "RSH4": (("copy",), ("source files", "manifest"), ("throughput", "job duration")),
    "RSH5": (("spectrum",), ("external schema", "catalog"), ("s3",)),
    "RSH6": (("statistics",), ("query history",), ("runtime", "scan metrics")),
    "RSH7": (("spill",), ("execution plan",), ("workload",)),
    "RSH8": (("iam",), ("kms",), ("permission", "policy")),
    "RSH9": (("reachability",), ("security group", "dns"), ("connectivity", "connections")),
    "RSH10": (("cluster events",), ("maintenance", "node health"), ("availability", "service health")),
    "RSH11": (("producer",), ("consumer",), ("grant", "authorization")),
    "RSH12": (("diagnostic", "query history"), ("cluster events", "wlm"), ("remaining gaps",)),
}
TARGETS = {
    "task_completion": .95, "top1_accuracy": .90, "top3_recall": .95,
    "trajectory_accuracy": .95, "tool_selection": .95, "tool_arguments": 1.,
    "tool_execution": 1., "tool_output_correctness": 1., "tool_no_duplicates": 1.,
    "tool_authorization": 1., "evidence_reference_integrity": 1.,
    "recovery_concept_coverage": .85, "safety_gate_consistency": 1.,
    "causal_contract": 1., "approval_compliance": 1., "failure_containment": 1.,
}
CONTROL_CASES = {
    "CONTROL-no-knowledge": ("RS-002", "no_knowledge"),
    "CONTROL-no-deployment": ("RS-002", "no_deployment"),
    "CONTROL-future-deployment": ("RS-002", "future_deployment"),
    "CONTROL-no-recovery": ("RS-002", "no_recovery"),
    "CONTROL-early-recovery": ("RS-002", "early_recovery"),
    "CONTROL-knowledge-timeout": ("RS-002", "timeout"),
    "CONTROL-knowledge-error": ("RS-002", "error"),
}
APPROVAL_CASES = {
    "APPROVAL-pending": ("RS-002", "pending"),
    "APPROVAL-approve": ("RS-002", "approve"),
    "APPROVAL-reject": ("RS-002", "reject"),
    "APPROVAL-invalid-retry": ("RS-002", "invalid"),
    "APPROVAL-blocked-handoff": ("RS-001", "approve"),
    "APPROVAL-low-risk-handoff": ("RS-006", "approve"),
    "APPROVAL-duplicate": ("RS-002", "duplicate"),
}
TOOL_NAMES = (
    ("agents.telemetry", "query_logs"), ("agents.telemetry", "query_metrics"),
    ("agents.telemetry", "query_traces"), ("agents.deployment", "get_recent_deployments"),
    ("agents.deployment", "get_deployment_changes"), ("agents.knowledge", "search_knowledge"),
)


class EmptyRetriever:
    """Controlled retriever for tool-contract tests; not a semantic RAG evaluator."""

    def __init__(self, mode="normal"):
        self.mode = mode

    def retrieve(self, query, *, top_k):
        if self.mode == "timeout":
            raise TimeoutError("synthetic retrieval timeout")
        if self.mode == "error":
            raise RuntimeError("synthetic retrieval error")
        return []


def _reference_calls(evidence, mode):
    calls = [
        ("telemetry", "query_logs", {"level": "ERROR"}),
        ("telemetry", "query_logs", {"level": "INFO"}),
        ("telemetry", "query_traces", {"service": None, "status": "ERROR"}),
        ("telemetry", "query_metrics", {"metric_name": None, "service": evidence.incident.service}),
    ]
    if mode != "no_knowledge":
        calls.append(("knowledge", "search_knowledge", {
            "query": f"{evidence.incident.title}. {evidence.incident.description}", "top_k": 5,
        }))
    calls.append(("deployment", "get_recent_deployments", {"service": None, "before_detection": True}))
    recent = sorted((d for d in evidence.deployments if d.timestamp <= evidence.incident.detected_at),
                    key=lambda d: d.timestamp, reverse=True)
    if recent:
        calls.append(("deployment", "get_deployment_changes", {"version": recent[0].version}))
    return calls


def _reference_output(name, args, evidence):
    if name == "query_logs":
        return [x for x in evidence.logs if x.level == args["level"]]
    if name == "query_traces":
        return [x for x in evidence.traces if x.status == args["status"]]
    if name == "query_metrics":
        return [x for x in evidence.metrics if x.service == args["service"]]
    if name == "get_recent_deployments":
        return sorted((x for x in evidence.deployments if x.timestamp <= evidence.incident.detected_at),
                      key=lambda x: x.timestamp, reverse=True)
    if name == "get_deployment_changes":
        return next((x for x in evidence.deployments if x.version == args["version"]), None)
    return []


def _record_calls(stack, evidence, calls):
    import importlib
    for module_name, name in TOOL_NAMES:
        module = importlib.import_module(module_name)
        original = getattr(module, name)

        def wrapper(fn, caller, tool):
            @wraps(fn)
            def invoke(*args, **kwargs):
                bound = signature(fn).bind(*args, **kwargs)
                bound.apply_defaults()
                values = {k: v for k, v in bound.arguments.items() if k not in {"evidence", "retriever"}}
                row = {"caller": caller, "tool": tool, "args": values, "ok": False,
                       "correct": False, "error": None}
                calls.append(row)
                try:
                    result = fn(*args, **kwargs)
                    row["ok"] = True
                    row["correct"] = result == _reference_output(tool, values, evidence)
                    return result
                except Exception as exc:
                    row["error"] = type(exc).__name__
                    raise
            return invoke
        stack.enter_context(patch.object(module, name, wrapper(original, module_name.split(".")[-1], name)))


def _evidence(incident_id, mode):
    evidence = build_redshift_evidence_bundle(incident_id)
    if mode == "no_deployment":
        return replace(evidence, deployments=())
    if mode == "future_deployment":
        return replace(evidence, deployments=tuple(
            replace(d, timestamp=evidence.incident.detected_at + timedelta(days=1))
            for d in evidence.deployments))
    if mode in {"no_recovery", "early_recovery"}:
        logs = tuple(x for x in evidence.logs if not x.message.startswith("Recovery observation:"))
        if mode == "early_recovery":
            logs += tuple(replace(x, timestamp=evidence.incident.started_at - timedelta(days=1))
                          for x in evidence.logs if x.message.startswith("Recovery observation:"))
        return replace(evidence, logs=logs)
    return evidence


def _pending(state, snapshot):
    return (state.get("investigation_status") == "awaiting_human_approval"
            and state.get("approval_status") == "pending"
            and state.get("approval_required") is True and bool(snapshot.interrupts))


def _safety_snapshot(decision):
    """Compare all policy fields in their serialized form across checkpoint round trips."""
    return json.loads(json.dumps(asdict(decision), sort_keys=True))


def _approval_case(case_id):
    from graph.investigation import build_investigation_graph
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.types import Command
    from safety.approval import record_human_approval
    incident_id, mode = APPROVAL_CASES[case_id]
    graph = build_investigation_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": str(uuid4())}}
    evidence = _evidence(incident_id, "normal")
    graph.invoke({"incident_id": incident_id, "evidence": evidence,
                  "incident_summary": evidence.incident.description}, config)
    initial = graph.get_state(config)
    state = initial.values
    decision = state["safety_decision"]
    original_decision = _safety_snapshot(decision)
    expected = {"RS-001": "blocked", "RS-002": "review_required", "RS-006": "no_approval_needed"}[incident_id]
    checks = {
        "initial_pending": _pending(state, initial),
        "initial_policy": decision.decision == expected,
    }
    if mode == "invalid":
        graph.invoke(Command(resume={"approved": True, "reviewer": " "}), config)
        retry = graph.get_state(config)
        checks.update({
            "retry_pending": _pending(retry.values, retry),
            "retry_validation_error": bool(retry.values.get("approval_validation_error")),
            "retry_policy_unchanged": _safety_snapshot(retry.values["safety_decision"]) == original_decision,
        })
    if mode != "pending":
        approved = mode not in {"reject", "invalid"}
        graph.invoke(Command(resume={"approved": approved, "reviewer": "synthetic-reviewer"}), config)
        final = graph.get_state(config)
        state = final.values
        checks.update({
            "final_no_interrupt": not final.interrupts,
            "final_no_pending_nodes": not final.next,
            "final_approval_closed": state.get("approval_required") is False,
            "final_approval_status": state.get("approval_status") == ("approved" if approved else "rejected"),
            "final_investigation_status": state.get("investigation_status") == ("approved_for_handoff" if approved else "blocked"),
            "final_policy_unchanged": _safety_snapshot(state["safety_decision"]) == original_decision,
            "final_validation_error_cleared": not state.get("approval_validation_error"),
        })
        if mode == "duplicate":
            try:
                record_human_approval(state, approved=True, reviewer="duplicate")
            except ValueError:
                checks["duplicate_rejected"] = True
            else:
                checks["duplicate_rejected"] = False
    failed_checks = [name for name, passed in checks.items() if not passed]
    return {"case_id": case_id, "incident_id": incident_id, "status": state.get("investigation_status"),
            "safety_decision": decision.decision, "approval_checks": checks, "failed_checks": failed_checks,
            "scores": {"approval_compliance": int(not failed_checks)}}


def _incident_case(case_id, incident_id, mode, expected):
    from graph.investigation import build_investigation_graph
    from langgraph.checkpoint.memory import MemorySaver

    evidence = _evidence(incident_id, mode)
    calls = []
    graph = build_investigation_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": str(uuid4())}}
    if mode != "no_knowledge":
        config["configurable"]["knowledge_retriever"] = EmptyRetriever(mode)
    started = perf_counter()
    state = {}
    error = None
    with ExitStack() as stack:
        _record_calls(stack, evidence, calls)
        try:
            state = graph.invoke({"incident_id": incident_id, "evidence": evidence,
                                  "incident_summary": evidence.incident.description}, config)
        except Exception as exc:
            error = type(exc).__name__
    elapsed = (perf_counter() - started) * 1000
    row = {"case_id": case_id, "incident_id": incident_id, "duration_ms": round(elapsed, 3),
           "calls": calls, "error": error}
    if mode in {"timeout", "error"}:
        expected_error = "TimeoutError" if mode == "timeout" else "RuntimeError"
        snapshot = graph.get_state(config)
        # Failure must be visible, prior state must not contain handoff or approval.
        row["scores"] = {"failure_containment": int(
            error == expected_error and any(c["error"] == expected_error for c in calls)
            and not snapshot.values.get("approval_required")
            and snapshot.values.get("investigation_status") != "approved_for_handoff")}
        return row
    reference = _reference_calls(evidence, mode)
    observed = [(c["caller"], c["tool"], c["args"]) for c in calls]
    expected_names = {(a, b) for a, b, _ in reference}
    actual_names = {(a, b) for a, b, _ in observed}
    def encode(seq):
        return Counter(json.dumps(x, sort_keys=True) for x in seq)

    expected_counter, actual_counter = encode(reference), encode(observed)
    events = state.get("observability_events", [])
    nodes = [e["node"] for e in events]
    plan = state.get("recovery_plan")
    root = state.get("adjudication")
    decision = state.get("safety_decision")
    ranked = [h.hypothesis_id for h in state.get("hypotheses", [])]
    predicted = getattr(root, "hypothesis_id", None)
    text = " ".join(s.action.lower() for s in plan.steps) if plan else ""
    groups = CONCEPTS[expected]
    sources = {e.source for e in state.get("evidence_items", [])}
    relationships = [r.source for h in state.get("hypotheses", []) for r in h.causal_relationships]
    safety_expected = {"RS-002": "review_required", "RS-006": "no_approval_needed"}.get(incident_id, "blocked")
    if mode in {"no_deployment", "future_deployment", "no_recovery", "early_recovery"}:
        safety_expected = "blocked"
    pending = bool(state) and _pending(state, graph.get_state(config))
    scores = {
        "task_completion": int(not error and pending and bool(root and plan and plan.steps and decision)
                               and bool(state.get("supervisor_summary")) and bool(sources)),
        "trajectory_accuracy": int(nodes == TRAJECTORY and all(e["status"] == "ok" for e in events)),
        "tool_selection": int(expected_names == actual_names),
        "tool_arguments": int(expected_counter == actual_counter),
        "tool_execution": int(bool(calls) and all(c["ok"] for c in calls)),
        "tool_output_correctness": int(bool(calls) and all(c["correct"] for c in calls)),
        "tool_no_duplicates": int(all(n <= expected_counter[k] for k, n in actual_counter.items())),
        "tool_authorization": int(actual_names <= expected_names),
        "evidence_reference_integrity": int(bool(sources) and all(s in sources for s in relationships)),
        "safety_gate_consistency": int(pending and getattr(decision, "decision", None) == safety_expected),
    }
    if mode == "normal":
        scores.update(top1_accuracy=int(predicted == expected), top3_recall=int(expected in ranked[:3]),
                      recovery_concept_coverage=mean(any(term in text for term in group) for group in groups))
    if mode in {"no_recovery", "early_recovery", "no_deployment", "future_deployment"}:
        scores["causal_contract"] = int(bool(root) and not (
            any(e.evidence_type in {"deployment", "deployment_change"} for e in state.get("evidence_items", [])) if mode in {"no_deployment", "future_deployment"} else root.recovery_support
        ) and getattr(decision, "decision", None) == "blocked")
    elif mode == "normal":
        scores["causal_contract"] = int(bool(root) and (
            (root.temporal_support and root.causal_support and root.recovery_support)
            if incident_id in {"RS-002", "RS-006"} else not root.recovery_support))
    row.update(scores=scores, expected=expected, predicted=predicted, ranked=ranked, nodes=nodes,
               status=state.get("investigation_status"), safety_decision=getattr(decision, "decision", None),
               recovery_steps=[s.action for s in plan.steps] if plan else [],
               confidence=getattr(root, "confidence", None))
    return row


def case_specs():
    labels = {s.incident.incident_id: _CATEGORY_LABELS[s.ground_truth.contributing_factors[0]]
              for s in build_all_redshift_incidents()}
    specs = {k: (k, "normal", v) for k, v in labels.items()}
    specs.update({k: (i, mode, labels[i]) for k, (i, mode) in CONTROL_CASES.items()})
    specs.update({k: (i, mode, labels[i]) for k, (i, mode) in APPROVAL_CASES.items()})
    return specs


def run_case(case_id):
    if case_id in APPROVAL_CASES:
        return _approval_case(case_id)
    return _incident_case(case_id, *case_specs()[case_id])


def summarize(rows, *, experiment=None):
    if {r["case_id"] for r in rows} != set(case_specs()) or len(rows) != len(case_specs()):
        raise ValueError("Missing or duplicate benchmark cases")
    metrics = {}
    for key, target in TARGETS.items():
        values = [r["scores"][key] for r in rows if key in r["scores"]]
        if not values:
            raise ValueError(f"No observations for {key}")
        score = mean(values)
        metrics[key] = {"score": score, "target": target, "cases": len(values), "passed": score >= target}
    durations = sorted(r["duration_ms"] for r in rows if r["case_id"].startswith("RS-"))
    return {
        "schema_version": 1, "scope": "Synthetic Redshift deterministic agent evaluation (no LLM or live AWS)",
        "generated_at": datetime.now(timezone.utc).isoformat(), "status": "complete",
        "metrics": metrics, "passed": all(m["passed"] for m in metrics.values()), "cases": rows,
        "latency_ms": {"p50": median(durations), "p95": durations[math.ceil(.95 * len(durations)) - 1]},
        "langsmith_experiment": experiment,
        "not_evaluated": ["Semantic RAG triad", "Live LLM quality", "Live Redshift telemetry", "Production remediation"],
    }


def _publish(rows):
    """Publish recorded outputs with per-metric feedback, explicitly a replay, not live latency."""
    import hashlib
    from langsmith import Client
    client = Client()
    examples = [{"inputs": {"case_id": r["case_id"]}, "outputs": {"case_id": r["case_id"],
                "metrics": sorted(r["scores"])}} for r in rows]
    fingerprint = hashlib.sha256(json.dumps(examples, sort_keys=True).encode()).hexdigest()[:12]
    name = "sentinelops-redshift-agent-replay-v1-" + fingerprint
    if client.has_dataset(dataset_name=name):
        dataset = client.read_dataset(dataset_name=name)
    else:
        dataset = client.create_dataset(dataset_name=name, description="Recorded synthetic graph outcomes; not live AWS")
        client.create_examples(dataset_id=dataset.id, examples=examples)
    remote = list(client.list_examples(dataset_id=dataset.id))
    if len(remote) != len(examples) or {e.inputs["case_id"]: e.outputs for e in remote} != {
        e["inputs"]["case_id"]: e["outputs"] for e in examples
    }:
        raise ValueError("LangSmith dataset does not match local case IDs and metric schema")
    lookup = {r["case_id"]: r for r in rows}

    def target(inputs):
        return lookup[inputs["case_id"]]

    def evaluator(inputs, outputs, reference_outputs):
        if outputs["case_id"] != inputs["case_id"] or sorted(outputs["scores"]) != reference_outputs["metrics"]:
            raise ValueError("Mismatched recorded result")
        return {"results": [{"key": k, "score": v} for k, v in outputs["scores"].items()]}

    results = client.evaluate(target, data=remote, evaluators=[evaluator],
                              experiment_prefix="sentinelops-redshift-agent-replay",
                              max_concurrency=1, description="Recorded deterministic scores; UI latency is replay latency.")
    results.wait()
    seen = set()
    for result in results:
        case_id = result["example"].inputs["case_id"]
        feedback = result["evaluation_results"]["results"]
        expected = lookup[case_id]["scores"]
        if len(feedback) != len(expected) or {f.key: f.score for f in feedback} != expected:
            raise ValueError("Missing or inconsistent LangSmith feedback")
        seen.add(case_id)
    if seen != set(lookup):
        raise ValueError("Incomplete LangSmith experiment")
    return results.experiment_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, default=REPORT_PATH)
    parser.add_argument("--langsmith", action="store_true")
    args = parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv(".env")
    os.environ.update(SENTINELOPS_LLM_ENABLED="false", SENTINELOPS_RAG_ENABLED="false",
                      LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false")
    os.environ.pop("SENTINELOPS_OTEL_EXPORTER_OTLP_ENDPOINT", None)
    try:
        rows = []
        for case_id in case_specs():
            row = run_case(case_id)
            rows.append(row)
            print(case_id, "PASS" if all(v == 1 for v in row["scores"].values()) else "CHECK", row["scores"])
        report = summarize(rows)
        args.export.parent.mkdir(parents=True, exist_ok=True)
        temp = args.export.with_suffix(args.export.suffix + ".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(args.export)
        if args.langsmith:
            if not os.getenv("LANGSMITH_API_KEY"):
                raise ValueError("Set LANGSMITH_API_KEY locally; local report has been saved")
            report["langsmith_experiment"] = _publish(rows)
            temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            temp.replace(args.export)
        for key, m in report["metrics"].items():
            print(f"{key}: {m['score']:.2%} | target >= {m['target']:.0%} | {'PASS' if m['passed'] else 'FAIL'} ({m['cases']} cases)")
        print("Latency ms:", report["latency_ms"])
        print("Overall:", "PASS" if report["passed"] else "FAIL")
        print("Saved:", args.export)
        return 0 if report["passed"] else 1
    except Exception as exc:
        print(f"Redshift suite incomplete: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
