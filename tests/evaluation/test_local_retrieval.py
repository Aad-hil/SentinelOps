"""Test the local retrieval benchmark path without downloading model weights."""

from unittest.mock import patch

import pytest

from rag.embeddings import DEFAULT_LOCAL_MODEL, LocalEmbeddingProvider
from scripts.evaluate_retrieval import build_evaluation_retriever


class FakeSentenceModel:
    def __init__(self, dimension=3):
        self.dimension = dimension

    def get_embedding_dimension(self):
        return self.dimension

    def encode(self, texts, **kwargs):
        return [
            ([1.0, 0.0] if "database" in text.lower() else [0.0, 1.0])
            + [0.0] * (self.dimension - 2)
            for text in texts
        ]


@pytest.mark.parametrize(
    ("model_name", "dimension"),
    [(None, 384), ("sentence-transformers/all-mpnet-base-v2", 768)],
)
def test_local_index_and_retrieval_without_bedrock_or_qdrant_server(
    tmp_path, model_name, dimension
):
    knowledge = tmp_path / "knowledge"
    runbooks = knowledge / "runbooks"
    runbooks.mkdir(parents=True)
    (runbooks / "database.md").write_text("# Database\nCheck CPU.", encoding="utf-8")
    (runbooks / "network.md").write_text("# Network\nCheck DNS.", encoding="utf-8")
    expected_model = model_name or DEFAULT_LOCAL_MODEL
    provider = LocalEmbeddingProvider(
        model_name=expected_model, model=FakeSentenceModel(dimension)
    )
    with (
        patch("rag.embeddings.LocalEmbeddingProvider", return_value=provider) as factory,
        patch("rag.retrieval.BedrockEmbeddingProvider", side_effect=AssertionError("AWS")),
        patch("rag.indexer.BedrockEmbeddingProvider", side_effect=AssertionError("AWS")),
    ):
        retriever = build_evaluation_retriever(
            "local", knowledge, embedding_model=model_name
        )
        factory.assert_called_once_with(model_name=expected_model)
        results = retriever.retrieve("database", top_k=2)
    try:
        assert retriever.embedding_provider is provider
        assert retriever.vector_store.dimension == dimension
        assert retriever.vector_store.collection_name == "sentinelops_eval_local"
        assert results[0].source == "runbooks/database.md"
        assert len(results) == 2
    finally:
        retriever.vector_store.client.close()


def test_custom_local_model_is_rejected_for_bedrock(tmp_path):
    with (
        patch("rag.retrieval.BedrockEmbeddingProvider", side_effect=AssertionError("AWS")),
        pytest.raises(ValueError, match="only with the local backend"),
    ):
        build_evaluation_retriever(
            "bedrock", tmp_path, embedding_model="sentence-transformers/all-mpnet-base-v2"
        )



def test_document_strategy_indexes_complete_corpus_once_per_source():
    from pathlib import Path

    knowledge = Path(__file__).resolve().parents[2] / "knowledge"
    provider = LocalEmbeddingProvider(model=FakeSentenceModel(384))
    with (
        patch("rag.embeddings.LocalEmbeddingProvider", return_value=provider),
        patch("rag.retrieval.BedrockEmbeddingProvider", side_effect=AssertionError("AWS")),
        patch("rag.indexer.BedrockEmbeddingProvider", side_effect=AssertionError("AWS")),
    ):
        retriever = build_evaluation_retriever(
            "local", knowledge, chunking_strategy="document"
        )
        try:
            results = retriever.retrieve("database", top_k=20)
            assert len(results) == 14
            assert len({result.source for result in results}) == 14
            for result in results:
                assert result.chunk_id == f"{result.source}::document"
                assert result.content == (knowledge / result.source).read_text(
                    encoding="utf-8"
                ).strip()
        finally:
            retriever.vector_store.client.close()


def test_document_strategy_rejected_for_bedrock(tmp_path):
    with (
        patch("rag.retrieval.BedrockEmbeddingProvider", side_effect=AssertionError("AWS")),
        pytest.raises(ValueError, match="requires the local backend"),
    ):
        build_evaluation_retriever("bedrock", tmp_path, chunking_strategy="document")
