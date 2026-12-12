# Tool argument correctness

This complements [tool selection](tool_selection.md). The real graph must
also supply the correct effective parameters to its selected tools.
Python signatures are bound and defaults applied, so an omitted argument is
evaluated using its effective value. Calls are captured at the real tool
entry point, not reconstructed from the agent's plan.

**Correctness = correct actual calls / all actual calls. Target: >= 95%.**
A call is correct when its full effective argument contract matches an
allowed reference pattern. The required-pattern coverage guard also requires
every expected argument combination to be exercised by at least one correct
call (100% coverage). This prevents a skipped WARN query, for example, from
inflating the score. Repetition of a valid call does not by itself make its
arguments wrong; redundancy is a separate metric.

| Tool | Required effective parameters |
| --- | --- |
| query_logs | Complete incident evidence; ERROR, WARN and INFO in separate calls (case insensitive) |
| query_traces | Complete incident evidence; status ERROR; service unrestricted |
| query_metrics | Complete incident evidence; no metric-name or service restriction |
| get_recent_deployments | Complete incident evidence; before_detection=True; service unrestricted |
| get_deployment_changes | Complete incident evidence; latest eligible deployment version by timestamp |
| search_knowledge | Configured retriever; exact incident title plus description; integer top_k=5 |

The expected scope is the full incident-scoped evidence bundle, including
dependencies, not simply the incident ID. The existing 18 selection cases
include 15 synthetic incidents plus no-knowledge, no-deployment and
future-only-deployment controls. The deployment details reference is selected
from fixture timestamps, independently of tool results. No knowledge or
deployment-details call is expected when its prerequisite is absent.

Run:

```powershell
python -m evaluation.tool_arguments --export tool_argument_results.json
```

The opt-in argument capture is in memory only. JSON records tool names,
allowed scalar parameters, match flags, mismatched argument names and
missing patterns, not raw evidence bundles, retriever objects or query text.
The name-only selection evaluator remains unchanged. No model judge or live
backend is required; the retrieval backend is a neutral offline stub.
This evaluates a deterministic argument contract, not the semantic quality of
alternative search queries or the tools' execution success.

Development baseline: **141/141 correct calls, 141/141 required patterns**.
Exit codes: 0 = both gates pass; 1 = one or both gates fail; 2 = incomplete
evaluation or execution error.
