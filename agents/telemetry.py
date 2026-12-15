from graph.evidence import EvidenceItem
from graph.state import (
    AgentFinding,
    InvestigationState,
    append_agent_evidence,
    append_finding,
)
from tools.telemetry import query_logs, query_metrics, query_traces

_RECOVERY_LOG_TERMS = ("rollback", "returned toward baseline", "recovery")


def _is_recovery_log(message: str) -> bool:
    """Identify INFO logs that provide explicit recovery evidence."""
    normalized = message.lower()
    return any(term in normalized for term in _RECOVERY_LOG_TERMS)


def run_telemetry_agent(state: InvestigationState) -> dict:
    """Investigate telemetry and publish normalized evidence."""
    evidence = state["evidence"]
    error_logs = query_logs(evidence, level="ERROR")
    warning_logs = query_logs(evidence, level="WARN")
    recovery_logs = [
        log for log in query_logs(evidence, level="INFO") if _is_recovery_log(log.message)
    ]
    error_traces = query_traces(evidence, status="ERROR")
    # The evidence bundle is already incident-scoped. Include dependency metrics
    # as well as the alerting service (e.g. database metrics for a web incident).
    metrics = query_metrics(evidence)

    metric_names = sorted({metric.metric_name for metric in metrics})
    evidence_refs = tuple(
        [
            f"error_logs={len(error_logs)}",
            f"warning_logs={len(warning_logs)}",
            f"recovery_logs={len(recovery_logs)}",
            f"error_traces={len(error_traces)}",
            f"metric_points={len(metrics)}",
        ]
        + metric_names
    )

    items: list[EvidenceItem] = []
    for log in (*error_logs, *warning_logs):
        items.append(EvidenceItem(
            source=f"log:{log.timestamp.isoformat()}",
            evidence_type="log",
            observation=log.message,
            timestamp=log.timestamp,
            relevance=0.8 if log.level == "ERROR" else 0.7,
            agent="telemetry",
        ))
    for log in recovery_logs:
        items.append(EvidenceItem(
            source=f"log:{log.timestamp.isoformat()}",
            evidence_type="recovery",
            observation=log.message,
            timestamp=log.timestamp,
            relevance=0.9,
            agent="telemetry",
        ))
    for trace in error_traces:
        items.append(EvidenceItem(
            source=f"trace:{trace.trace_id}",
            evidence_type="trace",
            observation=(
                f"{trace.operation} returned ERROR with duration {trace.duration_ms:.1f}ms"
            ),
            timestamp=trace.timestamp,
            relevance=0.75,
            agent="telemetry",
        ))
    for metric in metrics:
        items.append(EvidenceItem(
            source=f"metric:{metric.metric_name}:{metric.timestamp.isoformat()}",
            evidence_type="metric",
            observation=f"{metric.metric_name}={metric.value}",
            timestamp=metric.timestamp,
            relevance=0.7,
            agent="telemetry",
        ))

    summary = (
        f"Telemetry tools found {len(error_logs)} error logs, {len(warning_logs)} warning logs, "
        f"{len(recovery_logs)} recovery logs, {len(error_traces)} error traces, and "
        f"{len(metrics)} incident-scoped metric points across "
        f"{len({metric.service for metric in metrics})} services."
    )
    finding = AgentFinding(
        agent="telemetry",
        category="telemetry",
        summary=summary,
        evidence=evidence_refs,
        confidence=0.75 if error_logs or error_traces else 0.45,
    )
    result = append_finding(state, finding)
    result.update(append_agent_evidence(state, items))
    return result
