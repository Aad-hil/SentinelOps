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

The proposed 45% threshold is attainable but demanding (about 84% of the
ceiling); it should be calibrated after a real baseline run. This ceiling
is not an observed retrieval result. Precision@3 has a theoretical mean
ceiling of 73.33%. Mean Recall@5 has a ceiling of approximately 98.92%
because two questions have more than five relevant sources.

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
Precision@3 (proposed target 60%) and Precision@5 (proposed target 45%),
with independent PASS/FAIL indicators using unrounded scores. Omitting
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
The benchmark still reports its existing recall and MRR metrics. To reproduce the original Bedrock-backed setup, add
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
dataset average, using the same targets as the native evaluator.

This is not DeepEval's LLM-judged Contextual Precision metric (which measures
ranking quality using semantic relevance). No judge model, hosted evaluation,
or additional retrieval calls are introduced. Telemetry is opted out.
Recall, MRR and diversity remain native metrics.
The offline integration tests use synthetic rankings and the dataset's
theoretical ceiling, not measured retrieval performance.

## Validate the dataset offline

```powershell
python -m unittest discover -s tests/evaluation -p test_retrieval_dataset.py -v
```

These tests verify structural integrity and corpus coverage, not the
semantic correctness of every relevance judgment. They do not call AWS
Bedrock or Qdrant.
