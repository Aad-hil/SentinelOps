"""Local DeepEval adapter for deterministic source-level retrieval precision."""

from __future__ import annotations

import os
from collections.abc import Sequence

# This evaluation is intentionally local and does not require a judge model.
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

from evaluation.retrieval_metrics import precision_at_k


class SourcePrecisionMetric(BaseMetric):
    """Measure distinct relevant source IDs within the original first k ranks."""

    def __init__(self, k: int):
        if k <= 0:
            raise ValueError("k must be greater than zero")
        self.k = k
        # Individual queries are scored, not gated: some have fewer than k qrels.
        self.threshold = 0.0
        self.score = None
        self.success = False
        self.reason = None
        self.error = None
        self.evaluation_model = None
        self.async_mode = False
        self.strict_mode = False
        self.verbose_mode = False

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        self.error = None
        self.success = False
        self.score = None
        self.reason = None
        if test_case.retrieval_context is None or test_case.context is None:
            self.error = "Both ranked and reference source IDs are required."
            raise ValueError(self.error)
        self.score = precision_at_k(
            test_case.retrieval_context, set(test_case.context), self.k
        )
        self.reason = (
            f"{round(self.score * self.k)} distinct relevant sources "
            f"in the first {self.k} ranks."
        )
        self.success = self.is_successful()
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        return self.error is None and self.score is not None and self.score >= self.threshold

    @property
    def __name__(self) -> str:
        return f"Source Precision@{self.k}"


def evaluate_precision(
    queries: Sequence[str],
    ranked_sources: Sequence[Sequence[str]],
    relevant_sets: Sequence[set[str]],
    cutoffs: Sequence[int] = (3, 5),
) -> dict[int, float]:
    """Score DeepEval test cases, then aggregate with exact integer hit counts."""
    if not queries or not (len(queries) == len(ranked_sources) == len(relevant_sets)):
        raise ValueError("Nonempty queries, ranked sources, and relevance sets must align.")
    metrics = {k: SourcePrecisionMetric(k) for k in cutoffs}
    hits = dict.fromkeys(metrics, 0)
    for query, ranked, relevant in zip(queries, ranked_sources, relevant_sets, strict=True):
        # Context fields contain document IDs, not document text. No answer is generated.
        case = LLMTestCase(
            input=query,
            actual_output="",
            retrieval_context=list(ranked),
            context=sorted(relevant),
        )
        for k, metric in metrics.items():
            hits[k] += round(metric.measure(case) * k)
    return {k: count / (len(queries) * k) for k, count in hits.items()}
