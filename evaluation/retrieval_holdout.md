# Retrieval holdout benchmark (v1)

The [holdout cases](retrieval_holdout_cases.json) are a separate, source-level
benchmark for the same 14 Markdown knowledge documents. They contain 30 new
answerable questions and 92 positive source judgments. Every case includes a
source-specific annotation rationale supporting its labels.

## Separation and limitations

- The original [50 development queries](retrieval_cases.json) and their
  138 labels are unchanged. They were used for model, RRF and threshold tuning.
- Holdout IDs and normalized question texts do not overlap the development
  dataset. The new cases emphasize concrete evidence comparisons, confounders,
  recovery safety and operational scenarios rather than restating generic
  troubleshooting questions.
- The same annotation policy applies: label direct answers or substantive
  supporting evidence; shared terminology alone is not sufficient. Labels
  were curated from the corpus without running retrieval on the holdout.
- This is an author-curated, same-corpus query holdout, not independently
  human-annotated ground truth or an evaluation on new knowledge documents.
  Some topics necessarily overlap because the corpus is small. Unanswerable
  questions require a separate abstention benchmark.
- Freeze the question file, source labels and ranking policy before evaluating.
  If results motivate tuning, reserve another unseen test set for the final
  assessment; do not repeatedly tune and report on this holdout as independent.

Dataset SHA-256 (UTF-8 with LF line endings):
`af29042a1608171906241ec3b72ae553902e0dfbd6f4355f4664a77b33e24dbd`.

## Frozen configuration

| Setting | Value |
|---|---|
| Embedding | sentence-transformers/all-mpnet-base-v2 |
| Chunking | document |
| Candidates requested | 20 (all 14 documents on this corpus) |
| Top K / max per source | 5 / 1 |
| Reranker | cross-encoder/ms-marco-MiniLM-L12-v2 |
| Fusion | equal-weight constrained RRF, rank constant 60 |
| Adaptive raw minimum rerank score | -10 |
| Evaluation framework | DeepEval (deterministic source precision) |

The original [dataset-adjusted gates](retrieval_dataset.md) remain fixed:
85% of attainable Precision@3 and Precision@5, 90% of attainable Recall@5.
The holdout has different relevance counts, so its calculated raw targets
are different without changing the quality policy.

| Metric | Holdout ceiling | Required raw threshold |
|---|---:|---:|
| Precision@3 | 82.222...% | 69.888...% |
| Precision@5 | 59.333...% | 50.433...% |
| Recall@5 | 98.492...% | 88.642857...% |

Use the adaptive summary for the frozen configuration. Require all three
existing gates to pass. For conservative adoption of filtering, additionally
compare with the unfiltered constrained-RRF summary: removing results should
not reduce relevant source coverage (a recall drop indicates missing evidence).
Report actual-count macro/micro precision, average result count, MRR and empty
retrievals alongside the gates. Do not lower thresholds based on the observed
holdout scores.

After the initial holdout experiment, the evaluator added MRR@5 >= 0.90
and NDCG@5 >= 0.85 as additional project-specific ranking-quality checks.
These are supplemental diagnostics for subsequent runs, not a retrospective
change to the original three-gate holdout decision.

## Run

```powershell
python -m scripts.evaluate_retrieval --dataset holdout --framework deepeval --summary-only --max-per-source 1 --embedding-model sentence-transformers/all-mpnet-base-v2 --candidate-k 20 --chunking-strategy document --reranker-model cross-encoder/ms-marco-MiniLM-L12-v2 --top-k-fusion --adaptive-min-score -10
```

The runner loads only the selected dataset; omitting `--dataset` still uses
the development benchmark. Baseline, reranked, diversified and unfiltered
constrained RRF comparisons use the same queries and the same model inference.
No measurement of holdout retrieval performance is claimed until the models
are actually run.
