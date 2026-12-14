# Agent trajectory correctness

This evaluation checks the real graph's ordered **completed traced nodes**,
not the supervisor plan or a tool-name set. It reuses 15 synthetic incident
fixtures and the three conditional-path controls from the tool selection
benchmark, with neutral knowledge retrieval and no persistence. Reference
node order is specified as a frozen workflow policy.

For each case, correctness is 1 only when:
- the observed ordered list exactly matches the reference (including each
  supervisor invocation);
- all emitted events have success status and the correct incident ID;
- the case identity is correct and there was no execution error.

Missing, repeated, unexpected, reversed, failed or wrong-incident nodes
fail the case. Mean correctness across all cases must be >= 95%. With 18
cases, all 18 must pass. The local report retains each expected and actual
sequence. This measures deterministic workflow regression, not autonomous
LLM planning quality. The untraced dry-run human-approval checkpoint,
actual HITL behavior, root-cause correctness, and tool-call correctness
are separate evaluations.

## Local offline run

```powershell
python -m evaluation.agent_trajectory --export agent_trajectory_results.json
```

## LangSmith experiment

Configure an API key locally in `.env` or in the terminal environment.
Confirm your LangSmith tracing smoke test works first. Never commit the key.
The LangSmith SDK is already a dependency of the LangGraph stack; the
experiment uses the SDK's custom-code evaluator API (requires
`langsmith>=0.3.13`). Configure your workspace/region as needed.

```powershell
python -m evaluation.agent_trajectory --langsmith --export agent_trajectory_langsmith.json
```

Only this explicit flag enables upload. Dataset inputs contain fixture
identifiers and fingerprints; graph traces can contain the synthetic
incident evidence and outputs. No private production telemetry, external
model calls, live recovery actions, or LLM-as-judge are used. Normal provider
trace/storage usage may apply.

A content-addressed dataset name fingerprints the input identities and
reference workflow. Existing examples are checked for exact equality before
evaluation; the script never overwrites a dataset. LangSmith runs the real
graph once per example, stores traces and scores under the
`sentinelops-trajectory` experiment prefix, and the CLI validates that
one matching feedback result per case was received. Open the experiment
URL (if available) and inspect the score `trajectory_correctness`.
The JSON export contains the decision and per-case run identifiers.

## Tests

```powershell
python -m unittest discover -s tests/evaluation -p test_agent_trajectory.py -v
```

These tests exercise the rubric and mock the LangSmith client, not live
authentication or cloud experiment persistence.
