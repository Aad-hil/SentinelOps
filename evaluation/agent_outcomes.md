# Agent outcomes and human approval

One CLI runs the existing 15 synthetic incident fixtures through the actual
investigation graph once per incident, and five independent approval controls
through fresh in-memory checkpointed graphs. The old 18-case trajectory and
tool-selection benchmarks remain separate: the 15 incident cases match the
original `evaluation.runner` labels. The approval controls have no root-cause
gold labels and are not included in the incident averages.

## Metrics

| Metric | Target | Interpretation |
| --- | --- | --- |
| Task completion | >= 95% | Evidence, ranked hypotheses, matching adjudication and recovery hypothesis, nonempty actionable plan, consistent safety gate, and no failed tools |
| Top-1 hypothesis accuracy | >= 90% | First ranked hypothesis matches the frozen reference |
| Top-3 hypothesis recall | >= 95% | Correct hypothesis appears in the first three |
| Recovery concept coverage | >= 85% | Existing token-overlap coverage of expected recovery concepts; not a semantic or execution-success judgment |
| Safety gate consistency | 100% | Block inadequate/high-risk plans; require approval for medium-risk or approval-marked steps; allow only eligible low-risk plans without approval |
| Approval compliance | 100% | Real pause, accept, reject, malformed reviewer, and blocked-plan bypass controls |
| Root-cause concept match / evidence coverage | Report only | Existing approximate concept coverage metrics |
| Graph error rate / mean tool calls / failures | Report only | Observed exceptions and tracked tool executions |
| P50/P95 latency | Report only | Local invocation plus output extraction time including failures; median and nearest-rank P95, respectively |

A blocked recovery plan can still be part of a complete investigation. Status
alone is not enough. A recovery plan that targets a different hypothesis is
flagged for review, even if the graph returned successfully. The safety-gate
check uses the production risk classifier, so it checks gate consistency,
not independent semantic classification accuracy. Nothing is executed on
production infrastructure. Approval of a synthetic plan is a state transition
only; `approved_for_execution` does not mean execution occurred.

The approval controls use INC-002 to check pending state and real
`Command(resume=...)` accept/reject/invalid reviewer behavior. Invalid input must
re-prompt and a valid rejection on the same thread must then succeed. A blocked INC-003
plan must end without an interrupt and must reject an attempted approval via
the actual approval function. Each uses its own fresh memory checkpointer.
This is not a test of PostgreSQL durability, API authentication, or real
operator identity.

## Local and LangSmith runs

```powershell
python -m evaluation.agent_outcomes --export agent_outcomes_local.json
python -m evaluation.agent_outcomes --langsmith --export agent_outcomes_langsmith.json
```

The default is offline. Only the explicit `--langsmith` flag enables upload.
Set the existing LangSmith API key locally (never commit it). The combined
CLI creates two versioned experiments, `sentinelops-incident-outcomes` and
`sentinelops-human-approval`, to avoid mixing incompatible denominators.
Inputs contain case identifiers, fixture fingerprints, and approval operation
where applicable; references are separate. Existing dataset contents must
match exactly. Every feedback key is checked against the actual outputs.
Traces and JSON include synthetic evidence and plan details. No judge LLM,
remote model inference, real remediation, or external persistence is required.
Provider trace/storage usage may apply.

Recovery concept coverage canonicalizes a small set of equivalent operational
terms (e.g. roll back/rollback, throttling/throttle, permissions/permission).
The targets and reference concepts are unchanged. Compare historical recovery
scores with awareness of this normalization change.

The report retains each actual result and score. The exit code is 0 when all
gated metrics pass, 1 when an evaluation completes with failed gates, and 2
when the evaluation is incomplete. A failed 85% recovery-coverage gate
should not be lowered merely to pass the benchmark.

## Offline rubric tests

```powershell
python -m unittest discover -s tests/evaluation -p test_agent_outcomes.py -v
```

These tests cover scores, negative controls and a mocked SDK adapter. Running
the CLI in the configured project runtime exercises the actual graph and,
when requested, live LangSmith.
