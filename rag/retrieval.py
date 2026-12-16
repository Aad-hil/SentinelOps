"""Baseline semantic retrieval for the SentinelOps knowledge corpus."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Protocol

from rag.embeddings import (
    BedrockEmbeddingProvider,
    EmbeddingProvider,
    create_embedding_provider_from_env,
)
from rag.vector_store import DEFAULT_COLLECTION, QdrantVectorStore, default_collection_for_embedding


@dataclass(frozen=True)
class RetrievalResult:
    """One knowledge chunk returned by semantic retrieval."""

    content: str
    source: str
    category: str
    chunk_id: str
    score: float
    metadata: dict[str, Any]


class Retriever(Protocol):
    def retrieve(self, query: str, *, top_k: int = 5) -> list[RetrievalResult]: ...


class KnowledgeRetriever:
    """Embed a query and retrieve the most similar chunks from Qdrant."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        vector_store: QdrantVectorStore | None = None,
    ) -> None:
        self.embedding_provider = embedding_provider or BedrockEmbeddingProvider()
        self.vector_store = vector_store or QdrantVectorStore(
            collection_name=DEFAULT_COLLECTION,
            dimension=self.embedding_provider.dimension,
        )

    def retrieve(self, query: str, *, top_k: int = 5) -> list[RetrievalResult]:
        """Return the top-k semantically similar knowledge chunks."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_embedding = self.embedding_provider.embed_text(query)
        points = self.vector_store.search(query_embedding, limit=top_k)

        results: list[RetrievalResult] = []
        for point in points:
            payload = getattr(point, "payload", None) or {}
            results.append(
                RetrievalResult(
                    content=str(payload.get("content", "")),
                    source=str(payload.get("source", "")),
                    category=str(payload.get("category", "")),
                    chunk_id=str(payload.get("chunk_id", "")),
                    score=float(getattr(point, "score", 0.0)),
                    metadata={
                        key: value
                        for key, value in payload.items()
                        if key not in {"content", "source", "category", "chunk_id"}
                    },
                )
            )
        return results


def create_knowledge_retriever_from_env() -> Retriever:
    """Create a retriever whose embedding dimensions match its Qdrant collection."""
    policy = os.getenv("SENTINELOPS_RAG_POLICY", "dense").strip().lower()
    if policy == "redshift-adaptive-v1":
        from rag.redshift_runtime import create_adaptive_redshift_retriever
        return create_adaptive_redshift_retriever()
    if policy != "dense":
        raise ValueError("SENTINELOPS_RAG_POLICY must be 'dense' or 'redshift-adaptive-v1'")
    provider = create_embedding_provider_from_env()
    provider_name = os.getenv("SENTINELOPS_EMBEDDING_PROVIDER", "local").strip().lower()
    collection_name = os.getenv("QDRANT_COLLECTION") or default_collection_for_embedding(
        provider_name, provider.dimension
    )
    store = QdrantVectorStore(
        url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        collection_name=collection_name,
        dimension=provider.dimension,
    )
    return KnowledgeRetriever(embedding_provider=provider, vector_store=store)
