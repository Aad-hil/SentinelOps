# Tool execution success rate

A correct tool name and correct parameters do not guarantee that the
tool actually executes successfully.

**Execution success rate = normal returns / attempted calls. Target: >= 95%.**
The actual tool entry point records whether it returned normally or raised
an exception, with the exception type and elapsed duration. Empty results
count as normal returns; returned-content quality and response validation
are separate evaluations. Failed calls are retained even when the graph
aborts. The evaluator also requires all baseline graphs to complete without
skipping required tool attempts and requires its fault controls to pass.

Run locally:

```powershell
python -m evaluation.tool_execution --export tool_execution_results.json
```

## Healthy baseline

Run the same 18 offline tool cases (15 synthetic incidents and the three
conditional-path controls). The configured knowledge backend is the same
neutral offline retriever, so no external calls, model inference, Docker
services, or credentials are required.

The current baseline is 141/141 successful calls with 18/18 completed
cases. This is a scripted, synthetic healthy-path measurement, not a
production SLA or a test of Bedrock or a live vector database.

## Independent fault detection controls

Run INC-002 twice with a retriever that raises a known error:

- `TimeoutError` (simulated retrieval timeout).
- `RuntimeError` (simulated backend exception).

Both controls must detect the actual failed `search_knowledge` call and
expected exception type. They are reported separately, excluded from the
healthy success rate, and do not prove fault recovery. At present both
injected failures abort the graph; resilience remains a separate concern.

The optional JSON export contains per-tool outcomes, error type and
duration, without raw arguments, payloads or exception messages.

Exit codes: 0 = success-rate, completion and control gates pass; 1 = a
gate fails; 2 = incomplete evaluation/configuration error.
