"""Test the local retrieval benchmark path without downloading model weights."""

from unittest.mock import patch

from rag.embeddings import LocalEmbeddingProvider
from scripts.evaluate_retrieval import build_evaluation_retriever


class FakeSentenceModel:
    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        return [
            [1.0, 0.0, 0.0] if "database" in text.lower() else [0.0, 1.0, 0.0]
            for text in texts
        ]


def test_local_index_and_retrieval_without_bedrock_or_qdrant_server(tmp_path):
    knowledge = tmp_path / "knowledge"
    runbooks = knowledge / "runbooks"
    runbooks.mkdir(parents=True)
    (runbooks / "database.md").write_text("# Database\nCheck CPU.", encoding="utf-8")
    (runbooks / "network.md").write_text("# Network\nCheck DNS.", encoding="utf-8")
    provider = LocalEmbeddingProvider(model=FakeSentenceModel())
    with (
        patch("rag.embeddings.LocalEmbeddingProvider", return_value=provider),
        patch("rag.retrieval.BedrockEmbeddingProvider", side_effect=AssertionError("AWS")),
        patch("rag.indexer.BedrockEmbeddingProvider", side_effect=AssertionError("AWS")),
    ):
        retriever = build_evaluation_retriever("local", knowledge)
        results = retriever.retrieve("database", top_k=2)
    try:
        assert retriever.embedding_provider is provider
        assert retriever.vector_store.dimension == 3
        assert retriever.vector_store.collection_name == "sentinelops_eval_local"
        assert results[0].source == "runbooks/database.md"
        assert len(results) == 2
    finally:
        retriever.vector_store.client.close()
