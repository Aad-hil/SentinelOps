# Tool selection accuracy

Evaluate which investigation tools the graph actually calls, against a
reference policy independent of the supervisor's planned tasks.

## Metric

`correct tool sets / evaluated cases`. A case is correct only if the set of
unique observed tool names exactly matches the expected set: neither missing
nor unexpected tools. Target: **at least 95%**. Multiple calls to the same tool
do not change selection accuracy (e.g. ERROR, WARN and INFO log queries).
Argument correctness, order, execution outcomes and redundant calls are
separate evaluation dimensions.

## Reference cases

- 15 original synthetic benchmark incidents, with a configured offline
  knowledge retriever and an eligible pre-detection deployment: inspect logs,
  metrics, traces, knowledge, deployment history and deployment changes.
- No knowledge retriever: omit knowledge search, but still collect the other
  evidence.
- No deployment: inspect deployment history, but do not request details for a
  nonexistent deployment.
- Only a future deployment: inspect history, but do not request details for a
  deployment after detection.

The expected tool sets are explicit in `evaluation/tool_selection.py`, not
derived from observed calls or the implementation's agent plan.

## Run locally

```powershell
python -m evaluation.tool_selection --export tool_selection_results.json
```

The real LangGraph investigation executes; an opt-in invocation collector wraps
the six public read-only tool functions. Only tool names are captured, not
arguments or raw incident data. The search tool delegates to a neutral offline
retriever that returns no documents; this isolates tool selection from
retrieval relevance and avoids model downloads or external services. Historical
memory and persistence are disabled. Each result includes the ordered actual
calls, unique selected tools, missing/unexpected tools and pass/fail.

Exit codes: 0 = pass, 1 = accuracy below 95%, 2 = incomplete evaluation/error.

Baseline: 18/18 exact matches on these development fixtures. This demonstrates
the current scripted workflow's tool routing and conditional behavior, not
generalization to unseen incidents or an LLM's autonomous tool-selection
capability. No LLM judge, AWS, Qdrant service, Ollama or LangSmith required.
