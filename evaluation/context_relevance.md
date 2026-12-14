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


## Topic-focused adaptive retrieval experiment

The default capture remains the 14-document baseline (44.82% macro
relevance and 90.30% source Recall@5 on the saved assistant-reviewed
development capture). It is not replaced by the experimental strategy.

```powershell
python -m evaluation.context_relevance capture --dataset development --strategy topic --min-score -2 --export topic_context_review.json
```

The topic strategy is deterministic, heading-aware sentence/list-item
chunking, not an LLM-generated knowledge base. It indexes 89 complete
text units from the same 14 documents (maximum 247 characters including
headings). It retains title and section information, never emits heading-only
chunks and does not cut an oversized statement mid-sentence. The same
segmentation policy as the review metric is used; no relevance labels or
gold questions are consulted when chunking or ranking.

Keep the MPNet embedding model, 20 dense candidates and MiniLM-L12
cross-encoder. Unlike the document configuration, rank at the topic level
without constrained RRF or one-per-source diversification. Return at most
five distinct chunks whose raw reranker score is at least -2. Multiple
topics can originate from one document. A query with no qualifying topic
returns empty rather than forcing irrelevant context. The threshold is a
starting experimental value from earlier retrieval work, not a calibrated
probability or proven optimal threshold.

The capture now reports the unchanged labeled-source Recall@5 and its
existing target (90% of the dataset-specific attainable ceiling), even
before semantic review. Relevance must still be measured using the
actual text. A high semantic relevance score with a failing source recall
gate is a tradeoff, not a joint quality pass. A five-atomic-topic cap also
cannot preserve every relevant sentence of broad/multi-part questions.

## Hierarchical parent-child retrieval experiment

```powershell
python -m evaluation.context_relevance capture --dataset development --strategy hierarchical --min-score -2 --export hierarchical_context_review.json
```

This is an optional development experiment, not a replacement for the
deployed/default retriever. The parent stage uses the **unchanged
full-document baseline**: 14 vectors, 20 dense candidates, MiniLM-L12
reranking, one result per source, constrained RRF and top five documents.
The child stage expands only the actual selected parent texts into the
same heading-aware atomic topic units and reranks them in one batch with
the same cross-encoder. It first selects the best qualifying child from
each parent (sorted by child score), then adds the highest-scoring remaining
qualifying topics, up to ten children total. This gives multipart questions
more room while keeping narrow questions adaptive. The initial raw-score
cutoff is -2, not a calibrated relevance probability. No qualifying child
means that parent can be omitted, and no weak context is backfilled.

The export keeps the full parent list for recall diagnostics but measures
semantic context relevance **only on the returned child text**. Each selected
child must exactly match a topic from an observed parent; both stages are
included in the capture hash.

- Parent Source Recall@5: distinct gold sources in the candidate parent list.
- Final Source Recall@5: distinct gold sources represented in the first five
  **actual selected children**. Coverage-first ordering represents qualifying
  parents before additional topics. It is not simply the parent recall.
- Final source recall (all returned topics) and parent source retention:
  separate diagnostics, not evidence completeness scores.
- Mean semantic context relevance: the same fixed 80% gate and zero-empty
  requirement on the selected child units, plus the unchanged final
  source Recall@5 target (89.03% on the full development dataset).

No gold labels enter retrieval or child selection. The exact-label reuse
command below can also score hierarchical children using the prior reviewed
document capture; any unmatched text still needs review. Compare the
previous reviewed full-document baseline (44.82% relevance and 90.30%
source recall) and the topic experiment (67.37% source recall, semantic
review pending). Real model results for the hierarchical experiment remain
pending. A higher parent recall alone is not a successful final-context
evaluation, and even ten short topics do not guarantee complete evidence.

## Query decomposition experiment

The paired answer smoke test exposed a specific failure: neither the original
document ranking nor the hierarchical -6 ranking retrieved the traffic-spike
or rollback runbook for the multi-part question. A new opt-in strategy
decomposes distinct information needs before retrieval instead of changing the
chunk size or relaxing the final five-document budget.

```powershell
python -m evaluation.context_relevance capture --dataset development --strategy decomposed --decomposition-model qwen2.5:7b --query-id db-cpu-001 --query-id cache-003 --query-id gold-multihop-001 --export decomposed_context_smoke.json
```

An installed local Ollama model receives **only the original question**. It
is asked for zero focused queries for a single need or two to three standalone
queries for a multi-part question. A list of metrics is not by itself a reason
to split. The local model may instead emit one valid query or repeat
an original/duplicate query. Normalize exact repeats; when fewer than two
distinct focused queries remain, explicitly retain the original ranking.
Do not treat a single rewrite as decomposition. The JSON schema, string
types and output bounds are validated; malformed or timed-out responses
still fail closed, with the affected question ID printed on invalid output. Decomposition may still be semantically wrong:
inspect the actual subqueries. No gold sources, expected answers, corpus
contents or review labels enter this generation step.

Retrieve the original query with the existing MPNet/MiniLM-L12 document
ranker and constrained RRF. Each focused query uses the same local retriever,
20-candidate cap, reranker and top-five distinct-source ranking. Reserve the
first not-yet-selected document from each focused ranking, then fill remaining
slots from the original ranking, preserving source uniqueness. Zero focused
queries reproduce the original ranking exactly. This coverage-first merger
does not compare raw cross-encoder scores from different questions. The final
context still contains at most five whole documents (not five per subquery).

The trace stores actual subqueries, original ranking, and focused rankings;
validation replays the selection and checks source text consistency.
Recall is evaluated on the final five documents, with original-query recall
and change reported separately. For the multi-part question, which has eight
labeled sources, the fixed top-five ceiling remains 5/8. The strategy may
improve evidence diversity without increasing overall source recall or
answer completeness; real model results are needed.

The smoke test selects three deliberately chosen questions, not the entire
development set. New text units require semantic review; reuse only exact
known labels. Keep the production/default retrieval unchanged, evaluate
full development and then held-out queries before adopting changes. The
[answer relevance guide](answer_relevance.md) shows the paired comparison.

### Reuse exact reviewed units without another LLM

If the previous reviewed capture is available, optional offline reuse
transfers only identical query/source/heading/text units. It is independent
of the retrieval step and does not consult source relevance labels to
decide semantic relevance.

```powershell
python -m evaluation.context_relevance reuse --input topic_context_review.json --reference context_reviewed.json --export topic_context_labeled.json
```

Changed or previously unseen units remain `null` labels. Review those before
running the `score` command; incomplete labels cannot produce an aggregate.
The reuse report also measures the fraction of distinct positively labeled
units from the reference capture retained by the new selection. This is
reference-context retention, not ground-truth evidence recall or answer
completeness. All reused judgments inherit the original reviewer limitations.

Compare on development first; validate the chosen configuration with
separately reviewed holdout contexts. Do not tune on holdout or reuse
development labels across datasets. The context threshold remains 80% and
the original source recall threshold remains unchanged. The CLI score
exit code is still the semantic gate; source recall is reported separately.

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
