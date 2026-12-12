# RAG triad — semantic context relevance

**Question:** How much of the retrieved text directly helps answer the user's query?

The existing precision/recall benchmark checks labeled source IDs, not the
relevance of every sentence retrieved from those sources. This separate
metric reviews the actual text returned by the selected pipeline.

## Metric and gate

Each query's context is split into deterministic text units (sentences or
Markdown list fragments). Headings are retained for interpretation, but are
not counted as standalone facts. Each unit receives a semantic review label:

- **1** — materially helps answer the specific question: a requested fact,
  useful diagnostic check, mechanism or directly useful context.
- **0** — unrelated, generic, keyword overlap without utility, or borderline.

For each query: relevant units / all returned units. An empty retrieval
scores zero. The primary metric is the mean of these per-query scores,
with **target >= 0.80 and zero empty queries**. Micro relevance (all relevant
units / all units) is reported separately. This is a project gate, not a
universal standard or a ceiling-normalized precision target.

This rubric is inspired by statement-level contextual relevancy, but is
a custom evaluator, **not** the built-in DeepEval ContextualRelevancyMetric.
The deterministic segmentation and arithmetic do not perform semantic
judgment themselves.

## Capture the real context

```powershell
python -m evaluation.context_relevance capture --dataset development --query-id db-cpu-001 --export context_smoke.json
```

The capture fixes the previously selected configuration: all-mpnet-base-v2,
document chunking, 20 candidates, ms-marco-MiniLM-L12-v2 reranker, one result
per source, constrained reciprocal rank fusion, top five. It uses the same
retrieval/index/ranking functions as the retrieval benchmark. No source
relevance labels, gold answers or reranker scores are given to the reviewer.
The file includes exact returned texts, rank, source, chunk ID, deterministic
review units and hashes to detect accidental edits. Capturing is not scoring.

Remove `--query-id` to capture 50 development queries, or use
`--dataset holdout` for the 30 held-out queries. Keep the scope separate
and do not change gates based on observed results.

## Option A — offline review (recommended if local inference is slow)

Review the capture's original query and every numbered text unit with its
heading. For each case, replace `"labels": null` with the ordered array of
binary integer labels, e.g. `"labels": [1, 0, 1]` for three units. Do not
edit the query, contexts, units or digest. Then run:

```powershell
python -m evaluation.context_relevance score --input context_reviewed.json --reviewer "Human reviewer" --export context_scores.json
```

Identify the real reviewer (including if assistant-assisted). No embeddings,
reranking, Ollama, DeepEval or paid APIs are needed to score a saved capture.
An assistant review is development evidence pending independent verification.

## Option B — local semantic judge

With Ollama running and an installed local model:

```powershell
python -m evaluation.context_relevance judge --input context_smoke.json --judge-model qwen2.5:7b --export context_smoke_scores.json
```

Three hand-labeled mixed positive/negative control prompts must pass exactly
before the judge scores the benchmark. It then makes one structured local
HTTP model request per nonempty query (no separate LLM statement extraction
or explanation generation). The response must contain exactly one binary
label per unit. No cloud judge, retries or hidden default API key. This
reduces model calls but cannot guarantee fast inference or a reliable judge.

Timeouts, incomplete output, failed calibration and missing labels never
produce a valid aggregate. Per-query progress is saved after each judgment;
an interrupted run has an incomplete status and no summary. Resume a saved
partial run (same model, rerun calibration, retain already judged queries)
using a new output filename:

```powershell
python -m evaluation.context_relevance judge --input context_smoke_scores.json --resume --judge-model qwen2.5:7b --export context_smoke_resumed.json
```

The default request timeout is 180 seconds. Use `--timeout` if needed.
A smoke test is not a full benchmark result.

## Interpretation

Context relevance measures content utility, not factual validity, coverage of
all needed facts, answer quality or groundedness. Whole-document retrieval
can produce high source-level recall while including irrelevant sentences.
The 80% threshold is intentionally fixed; if it fails, inspect noisy units
and consider section-level retrieval or context compression in a subsequent
experiment, using the same evaluation protocol and independent validation.

The benchmark has not yet been scored with real local models or human labels;
automated tests use synthetic text and mocked model/retrieval responses.

Exit codes: 0 = successful capture or scored gate pass; 1 = scored gate fail;
2 = incomplete evaluation. Each report identifies the dataset, review method
and whether the scope is a selected-query smoke test or full dataset.
