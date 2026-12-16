"""Opt-in local Redshift retrieval using the frozen adaptive context policy."""
from dataclasses import replace
from pathlib import Path
from threading import Lock

from rag.context_policy import (
    REDSHIFT_CANDIDATE_K, REDSHIFT_EMBEDDING_MODEL, REDSHIFT_POLICY,
    REDSHIFT_POLICY_NAME, REDSHIFT_RERANKER_MODEL, select_indices,
    unique_source_candidates,
)
from rag.retrieval import KnowledgeRetriever, RetrievalResult


class AdaptiveRedshiftRetriever:
    """Retain scored runbooks from the dense top-five; never consult gold labels."""

    def __init__(self, dense: KnowledgeRetriever, reranker):
        self.dense = dense
        self.reranker = reranker
        self._lock = Lock()

    def retrieve(self, query: str, *, top_k: int = 5) -> list[RetrievalResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        with self._lock:
            hits = self.dense.retrieve(query, top_k=REDSHIFT_CANDIDATE_K)
            candidates = unique_source_candidates(hits)
            if not candidates:
                return []
            scores = [float(x) for x in self.reranker.predict(
                [(query, hit.content) for hit in candidates]
            )]
        if len(scores) != len(candidates):
            raise ValueError("One cross-encoder score required per candidate")
        indices = select_indices(scores, REDSHIFT_POLICY)[:top_k]
        return [
            replace(candidates[i], metadata={
                **candidates[i].metadata,
                "retrieval_provenance": {
                    "policy": REDSHIFT_POLICY_NAME,
                    "embedding_model": REDSHIFT_EMBEDDING_MODEL,
                    "embedding_dimensions": 768,
                    "reranker_model": REDSHIFT_RERANKER_MODEL,
                    "candidate_count": len(candidates),
                    "retained_count": len(indices),
                    "dense_rank": i + 1,
                    "dense_score": candidates[i].score,
                    "rerank_score": scores[i],
                    "retained_rank": rank,
                    "margin": REDSHIFT_POLICY["margin"],
                    "rescue_margin": REDSHIFT_POLICY["rescue_margin"],
                    "chunk_id": candidates[i].chunk_id,
                },
            })
            for rank, i in enumerate(indices, 1)
        ]


def create_adaptive_redshift_retriever() -> AdaptiveRedshiftRetriever:
    """Build an isolated in-memory index, with the same corpus/settings as evaluation."""
    from qdrant_client import QdrantClient
    from sentence_transformers import CrossEncoder
    from rag.embeddings import SentenceTransformerEmbeddingProvider
    from rag.indexer import index_knowledge
    from rag.vector_store import QdrantVectorStore

    provider = SentenceTransformerEmbeddingProvider(model_name=REDSHIFT_EMBEDDING_MODEL)
    if provider.dimension != 768:
        raise ValueError("Adaptive Redshift policy requires the 768-dimensional MPNet model")
    client = QdrantClient(":memory:")
    try:
        store = QdrantVectorStore(collection_name="redshift_runtime_adaptive",
                                  dimension=provider.dimension, client=client)
        index = index_knowledge(
            knowledge_root=Path(__file__).resolve().parents[1] / "knowledge_redshift",
            embedding_provider=provider, vector_store=store,
            chunk_size=900, chunk_overlap=0,
        )
        if index.documents < 5 or index.chunks != index.documents:
            raise ValueError("Adaptive policy requires at least five single-chunk runbooks")
        dense = KnowledgeRetriever(embedding_provider=provider, vector_store=store)
        return AdaptiveRedshiftRetriever(dense, CrossEncoder(REDSHIFT_RERANKER_MODEL))
    except Exception:
        client.close()
        raise
