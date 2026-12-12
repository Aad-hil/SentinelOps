"""Extract and rerank query-relevant child topics from ranked parent documents."""
from __future__ import annotations

from collections.abc import Sequence
from math import isfinite

from rag.reranking import Reranker, rerank_results
from rag.retrieval import RetrievalResult
from rag.topic_chunking import markdown_topics

DEFAULT_CHILD_LIMIT = 10


def child_topics(parents: Sequence[RetrievalResult]) -> list[RetrievalResult]:
    """Expand only the selected parent text; retain portable source provenance."""
    if len({parent.source for parent in parents}) != len(parents):
        raise ValueError("Parent documents must have distinct sources")
    children = []
    for rank, parent in enumerate(parents, start=1):
        for index, topic in enumerate(markdown_topics(parent.content)):
            children.append(RetrievalResult(
                content=topic.content,
                source=parent.source,
                category=parent.category,
                chunk_id=f"{parent.source}::topic-{index}",
                score=0.0,
                metadata={
                    "parent_chunk_id": parent.chunk_id,
                    "parent_rank": rank,
                    "topic_heading": topic.heading,
                    "chunk_index": str(index),
                },
            ))
    return children


def select_hierarchical_topics(
    query: str,
    parents: Sequence[RetrievalResult],
    reranker: Reranker,
    *,
    max_contexts: int = DEFAULT_CHILD_LIMIT,
    min_score: float = -2.0,
) -> list[RetrievalResult]:
    """Rank all children in one batch, cover qualifying sources, then add detail.

    One best qualifying child per parent is selected first, ordered by child
    score. The remaining budget is filled by the highest scoring other
    qualifying children. No weak backfill, gold labels, or forced source quota.
    A lower-ranked parent with useful detail may precede a second child from
    a higher-ranked parent: this is intentionally coverage-first selection.
    """
    if max_contexts <= 0 or not isfinite(min_score):
        raise ValueError("Expected positive child limit and finite score threshold")
    children = child_topics(parents)
    ranked = rerank_results(query, children, reranker, top_k=max(1, len(children)))
    if any(not isfinite(item.score) for item in ranked):
        raise ValueError("Reranker returned nonfinite child scores")
    primary = []
    additional = []
    seen_sources: set[str] = set()
    for item in ranked:
        if item.score < min_score:
            continue
        if item.source not in seen_sources:
            primary.append(item)
            seen_sources.add(item.source)
        else:
            additional.append(item)
    return [*primary, *additional][:max_contexts]
