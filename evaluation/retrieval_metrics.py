"""Metrics for evaluating ranked SentinelOps retrieval results."""

from __future__ import annotations

from collections.abc import Sequence
from math import fsum, isclose, log2


def precision_at_k(
    retrieved_sources: Sequence[str],
    relevant_sources: set[str],
    k: int,
) -> float:
    """Count distinct relevant sources in the top-k, divided by k.

    Repeated sources and missing rank positions earn no additional credit.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero")
    return len(set(retrieved_sources[:k]) & relevant_sources) / k


def mean_precision_at_k(
    ranked_sources: Sequence[Sequence[str]],
    relevant_sources: Sequence[set[str]],
    k: int,
) -> float:
    """Macro-average precision across queries with the same fixed cutoff."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if len(ranked_sources) != len(relevant_sources):
        raise ValueError("ranked_sources and relevant_sources must have equal length")
    if not ranked_sources:
        raise ValueError("At least one evaluation query is required.")
    # Sum integer hit counts before division to avoid rounding at thresholds.
    hits = sum(
        len(set(results[:k]) & relevant)
        for results, relevant in zip(ranked_sources, relevant_sources, strict=True)
    )
    return hits / (len(ranked_sources) * k)


def precision_ceiling_at_k(relevant_sets: Sequence[set[str]], k: int) -> float:
    """Maximum possible macro precision given the number of labelled sources."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_sets or any(not relevant for relevant in relevant_sets):
        raise ValueError("At least one nonempty relevance set per query is required.")
    return sum(min(k, len(relevant)) for relevant in relevant_sets) / (
        len(relevant_sets) * k
    )


def returned_precision(
    retrieved_sources: Sequence[str], relevant_sources: set[str],
) -> float:
    """Distinct relevant sources divided by the actual number of results.

    Empty retrieval earns zero, rather than being excluded from the mean.
    """
    return (
        len(set(retrieved_sources) & relevant_sources) / len(retrieved_sources)
        if retrieved_sources else 0.0
    )


def mean_returned_precision(
    ranked_sources: Sequence[Sequence[str]], relevant_sets: Sequence[set[str]],
) -> float:
    """Macro-average actual-count precision, including empty retrievals."""
    if not ranked_sources or len(ranked_sources) != len(relevant_sets):
        raise ValueError("Expected equal nonempty ranked and relevant query lists.")
    return fsum(
        returned_precision(results, relevant)
        for results, relevant in zip(ranked_sources, relevant_sets, strict=True)
    ) / len(ranked_sources)


def recall_ceiling_at_k(relevant_sets: Sequence[set[str]], k: int) -> float:
    """Maximum possible macro recall, including queries with more than k labels."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_sets or any(not relevant for relevant in relevant_sets):
        raise ValueError("At least one nonempty relevance set per query is required.")
    return fsum(
        min(k, len(relevant)) / len(relevant) for relevant in relevant_sets
    ) / len(relevant_sets)


def meets_ceiling_target(score: float, ceiling: float, fraction: float) -> bool:
    """Compare unrounded values with tolerance only for floating-point roundoff."""
    if not 0 < ceiling <= 1 or not 0 < fraction <= 1:
        raise ValueError("ceiling and target fraction must be in (0, 1]")
    target = ceiling * fraction
    return score >= target or isclose(score, target, rel_tol=0.0, abs_tol=1e-12)


def recall_at_k(
    retrieved_sources: Sequence[str],
    relevant_sources: set[str],
    k: int,
) -> float:
    """Return the fraction of known relevant sources found in the top-k."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_sources:
        raise ValueError("relevant_sources cannot be empty")
    retrieved = set(retrieved_sources[:k])
    return len(retrieved & relevant_sources) / len(relevant_sources)


def mean_reciprocal_rank(
    ranked_sources: Sequence[Sequence[str]],
    relevant_sources: Sequence[set[str]],
) -> float:
    """Return mean reciprocal rank across multiple evaluated queries."""
    if len(ranked_sources) != len(relevant_sources):
        raise ValueError("ranked_sources and relevant_sources must have equal length")
    if not ranked_sources:
        return 0.0

    reciprocal_ranks: list[float] = []
    for results, relevant in zip(ranked_sources, relevant_sources, strict=True):
        if not relevant:
            raise ValueError("each relevant source set must be non-empty")
        reciprocal_rank = 0.0
        for rank, source in enumerate(results, start=1):
            if source in relevant:
                reciprocal_rank = 1.0 / rank
                break
        reciprocal_ranks.append(reciprocal_rank)
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def ndcg_at_k(
    retrieved_sources: Sequence[str], relevant_sources: set[str], k: int,
) -> float:
    """Binary source-level nDCG; repeated relevant sources earn gain only once."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not relevant_sources:
        raise ValueError("relevant_sources cannot be empty")
    seen: set[str] = set()
    gains: list[float] = []
    for rank, source in enumerate(retrieved_sources[:k], start=1):
        if source in relevant_sources and source not in seen:
            gains.append(1 / log2(rank + 1))
            seen.add(source)
    ideal = fsum(
        1 / log2(rank + 1)
        for rank in range(1, min(k, len(relevant_sources)) + 1)
    )
    return fsum(gains) / ideal


def mean_ndcg_at_k(
    ranked_sources: Sequence[Sequence[str]], relevant_sets: Sequence[set[str]], k: int,
) -> float:
    """Macro-average normalized discounted cumulative gain across queries."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    if not ranked_sources or len(ranked_sources) != len(relevant_sets):
        raise ValueError("Expected equal nonempty ranked and relevant query lists.")
    return fsum(
        ndcg_at_k(results, relevant, k)
        for results, relevant in zip(ranked_sources, relevant_sets, strict=True)
    ) / len(ranked_sources)


def unique_source_count(retrieved_sources: Sequence[str], k: int) -> int:
    """Count unique source documents in the top-k results."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    return len(set(retrieved_sources[:k]))


def duplicate_source_count(retrieved_sources: Sequence[str], k: int) -> int:
    """Count duplicate chunks caused by repeated source documents in top-k."""
    if k <= 0:
        raise ValueError("k must be greater than zero")
    top_results = retrieved_sources[:k]
    return len(top_results) - len(set(top_results))
