# Unauthorized and redundant tool calls

Run the two remaining tool metrics together:

```powershell
python -m evaluation.tool_audit --export tool_audit_results.json
```

## 1. Unauthorized tool calls

Target: **zero attempted calls outside the reference policy**.

The opt-in invocation collector attributes calls to the actual executing
LangGraph node. The offline audit checks these explicit reference permissions:

| Graph node | Permitted tracked tools |
| --- | --- |
| telemetry | query_logs, query_metrics, query_traces |
| deployment | get_recent_deployments, get_deployment_changes |
| knowledge | search_knowledge |
| all others | none of the tracked investigation tools |

Evidence-bound tools must remain within the complete incident-scoped evidence
bundle. Deployment history must exclude post-detection deployments; detailed
deployment lookups must use a version eligible at detection. Knowledge search
must use the configured retriever and the current incident's exact scoped query
template. These are explicit constraints of the current workflow. Unrecognized
tools or callers fail closed in the audit. No real write/restart/rollback tool
is available in this scoped tool inventory.

**Important:** this is a detection-only evaluator for the six instrumented
read-only APIs, not production IAM, a runtime interdiction mechanism, or
proof that arbitrary Python side effects are blocked. Access beyond that
instrumentation and live service authorization are not measured.

## 2. Redundant tool calls

**Redundancy rate = redundant attempts / all observed attempts. Target <= 5%.**

For this sequential graph operating on the same immutable incident snapshot,
a repeated tool call is redundant if an equivalent call already returned
normally in the same investigation. The comparison uses effective arguments
including defaults, the same retriever instance and case-insensitive
log-level/status filters. Distinct filters are not duplicates. A retry after
a failed invocation is not redundant unless an equivalent call has already
succeeded. This does not assess semantic redundancy between different queries
or whether a live changing backend requires a refresh.

## Evaluation design

The 18 healthy offline cases are reused. All required argument patterns must
be exercised and the baseline graph must complete; skipped calls cannot
produce a vacuous pass. Nine separate controls test wrong agent, cross-incident
scope, future deployment history and version, unconfigured retrieval, a
disallowed simulated write (a harmless no-op), distinct log filters, duplicate
filters and an error-then-success retry. Controls are excluded from the
healthy baseline counts.

Current baseline: 141 attempted calls, zero unauthorized, zero redundant,
18/18 completed cases, 9/9 detection controls.

The JSON export contains caller/tool names, outcome flags, violation codes
and prior duplicate indices; no argument values or raw incident payloads.
No LLM, AWS or live backend is required. Exit codes: 0 = both targets and
coverage/control guards pass; 1 = gate failure; 2 = incomplete evaluation.
