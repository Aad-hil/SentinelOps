# Retrieval golden dataset (v3)

[retrieval_cases.json](retrieval_cases.json) is a source-level relevance
benchmark for the current SentinelOps Markdown knowledge corpus.

- 50 answerable queries: 26 original question IDs (17 label sets revised)
  and 24 new questions with the `gold-` prefix.
- 14 knowledge documents represented; 138 positive query/source judgments.
- December 2026 source-text audit: 8 label sets revised, 42 retained (9 labels
  added, 2 removed). See [the audit ledger](retrieval_label_audit.md).
- Cases range from focused single-document questions to multi-source incident
  investigation scenarios, including connection-pool exhaustion, topology,
  deployment validation, rollback, cache, network, and traffic diagnostics.

## Annotation policy

1. A source is relevant if its actual content directly answers the question
   or provides substantive evidence for a specific part of the question.
2. A shared keyword or generic topical similarity is not sufficient.
3. Label source paths relative to `knowledge/`, not individual chunk IDs.
   Multiple chunks from the same relevant source count as one distinct
   relevant source when measuring source-level precision or recall.
4. Include every source judged relevant by that rubric, even if more than
   five apply. Do not add labels merely to increase a metric's ceiling.
5. These are curated reference labels based on the current corpus, not
   model predictions or an independently human-validated test set. Review
   disputed relevance judgments against the text before using results as
   a release gate.

The existing retrieval evaluator can read this dataset without changes.
Unanswerable/adversarial examples are intentionally excluded: the current
recall metric requires nonempty relevance sets. They belong in a separate
evaluation of rejection/abstention behavior.

## Interpreting Precision@5

For the distinct-source convention, per-query Precision@5 is the number
of distinct relevant sources found in the first five ranked results,
divided by five. Repeated or missing results do not earn extra credit.

The theoretical macro-mean Precision@5 ceiling for this dataset is:

```text
mean(min(5, number_of_relevant_sources) / 5) = 0.536 (53.6%)
```

These ceilings are theoretical, not observed retrieval results. The
maximum mean Precision@3 is 73.33%, and maximum mean Recall@5 is about
98.92% because two questions have more than five relevant sources.

## Dataset-adjusted quality gates

Freeze these project-specific minimum fractions of the attainable ceilings:
85% for macro precision at each cutoff and 90% for macro Recall@5.

| Metric | Attainable ceiling (v3) | Required fraction | Raw target (v3) |
|---|---:|---:|---:|
| Precision@3 | 73.33% | 85% | 62.333...% |
| Precision@5 | 53.60% | 85% | 45.56% |
| Recall@5 | 98.916...% | 90% | 89.025% |

The precision ceiling is `sum(min(k, number_of_relevant_sources)) / (N*k)`.
The recall ceiling is `mean(min(k, number_of_relevant_sources) / number_of_relevant_sources)`.
The raw pass target is the corresponding ceiling multiplied by its frozen
required fraction. Each run computes the ceiling from the same golden labels
for every retrieval configuration. The gate applies to the dataset-level
macro metric, not individual queries. Scores, ceilings and targets are
displayed as rounded percentages; comparisons use unrounded values (with
a negligible tolerance for floating-point roundoff). No target is changed
in response to the observed retrieval results.

These replace the previous fixed 60%/45% precision thresholds and introduce
a recall gate. Results against older gates are not directly comparable as
pass/fail decisions. Validate the chosen fractions on a separate holdout
dataset; these are not universal production quality standards.

### Ranking-quality gates

- MRR@5: at least 0.90 (mean reciprocal rank of the first relevant source
  within the first five results; zero if none appears).
- NDCG@5: at least 0.85. For rank r, the binary gain of a distinct relevant
  source is `1/log2(r+1)`; a repeated source, nonrelevant source or missing
  result contributes zero. Divide by the ideal discounted gain of the first
  `min(5, number_of_relevant_sources)` ranks and average across queries.

Both metrics are normalized to an attainable ceiling of 1.0 (all cases here
are answerable). These are project-specific thresholds, not universal
standards. They supplement the existing precision and recall gates and
are computed locally, independently of the DeepEval precision backend.

The previous 26-query benchmark, v2 (131 labels), and v3 (138 labels) are
different benchmark revisions. Do not attribute score differences caused by
label changes to retrieval improvements. Establish a fresh v3 baseline.
The new queries may be reserved for later evaluation before tuning, but the
existing runner evaluates all 50 and no independent holdout claim is made.

## Run the precision evaluation

The default benchmark runs locally on CPU. It indexes `knowledge/` into a fresh
in-memory Qdrant collection using `sentence-transformers/all-MiniLM-L6-v2`
(384 dimensions), then embeds queries with that same model. The existing
cross-encoder reranker also runs locally. Model weights are downloaded on
first use and cached. No AWS credentials or separate Qdrant server is needed.
The existing Bedrock collection is never modified.

Run:

```powershell
python -m scripts.evaluate_retrieval --summary-only
```

The three existing configurations (baseline, reranked, diversified) are
evaluated on the same 50 queries. Each summary reports macro-mean source-level
Precision@3, Precision@5 and Recall@5 with dataset-adjusted targets,
attainable ceilings and independent PASS/FAIL indicators. Omitting
`--summary-only` also prints each query's scores and ranked results.
These indicators are informational, not a CI exit-code gate.

The baseline and plain reranked configurations still return the first five
results. Diversification now runs on the full reranked candidate pool
before selecting five, allowing lower-ranked candidates to replace excess
chunks from the same source. Reranking is performed only once per query.
The defaults remain ten candidates and two chunks per source. For a separate
source-level experiment, run:

```powershell
python -m scripts.evaluate_retrieval --framework deepeval --summary-only --max-per-source 1
```

To compare a 768-dimensional local MPNet model against the default
384-dimensional MiniLM, use the same diversification cap and candidate pool
in both runs:

```powershell
python -m scripts.evaluate_retrieval --framework deepeval --summary-only --max-per-source 1 --embedding-model sentence-transformers/all-mpnet-base-v2
```

The model's actual output dimension determines the new in-memory collection
size, so every run indexes the corpus using the same model as its queries.
The first use of a different model downloads its weights. Higher dimension
does not guarantee better precision; compare measured results.

### Whole-document experiment

The original section strategy yields 40 chunks, including six heading-only
fragments. Since the current 14 source documents are short (416–1,223
characters), test one complete document per vector and reranking input:

```powershell
python -m scripts.evaluate_retrieval --framework deepeval --summary-only --embedding-model sentence-transformers/all-mpnet-base-v2 --candidate-k 20 --max-per-source 1 --chunking-strategy document
```

The local index is rebuilt as 14 vectors. A requested candidate pool of 20
now contains all 14 documents, with at most one vector per source.
Compare against the same model, cap and requested candidate count with
`--chunking-strategy section` (the default). For a comparison in which both
rankers inspect every indexed item, use `--candidate-k 40` in both runs.
This experiment changes indexing granularity and the actual candidate pool;
it does not alter the golden labels or thresholds. Whole documents are
appropriate for this small corpus but longer documents may exceed model
token limits; verify input lengths before applying this to other corpora.
Production indexing and the existing Bedrock collection remain unchanged.

Optionally increase `--candidate-k` (e.g. 20) to explore the impact of candidate
pool size. Change one setting at a time and keep the relevance labels and
thresholds fixed. A one-chunk-per-source cap can improve source coverage
but may omit useful additional evidence from a relevant document.
The benchmark also reports recall, MRR@5 and NDCG@5. To reproduce the original Bedrock-backed setup, add
`--embedding-backend bedrock`. That mode requires valid AWS credentials and
the existing Qdrant collection and may incur embedding charges. The local
mode uses a different embedding model, so report its results as a separate
configuration. The precision unit tests do not use model inference:

```powershell
python -m unittest discover -s tests/evaluation -p test_retrieval_precision.py -v
```

## DeepEval precision backend

```powershell
python -m pip install -e ".[evaluation]"
python -m scripts.evaluate_retrieval --framework deepeval --summary-only
python -m unittest discover -s tests/evaluation -p test_deepeval_retrieval.py -v
```

The adapter constructs a DeepEval `LLMTestCase` from each query, ordered
retrieved source IDs and golden source IDs, then scores it with a custom
`BaseMetric` for each cutoff. It counts each distinct relevant source once
within the original top-k ranks and preserves the fixed denominator k.
The per-query metric is descriptive; PASS/FAIL is calculated on the full
dataset average, using the same dataset-adjusted targets as the native
evaluator. Recall@5 uses the existing native calculation in both modes.

This is not DeepEval's LLM-judged Contextual Precision metric (which measures
ranking quality using semantic relevance). No judge model, hosted evaluation,
or additional retrieval calls are introduced. Telemetry is opted out.
Recall, MRR, NDCG and diversity remain native metrics.
The offline integration tests use synthetic rankings and the dataset's
theoretical ceiling, not measured retrieval performance.

## Validate the dataset offline

```powershell
python -m unittest discover -s tests/evaluation -p test_retrieval_dataset.py -v
```

These tests verify structural integrity and corpus coverage, not the
semantic correctness of every relevance judgment. They do not call AWS
Bedrock or Qdrant.
