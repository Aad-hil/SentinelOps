"""Compare baseline, reranked, and diversified retrieval."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from math import fsum, isfinite
from pathlib import Path
from typing import TYPE_CHECKING

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.retrieval_metrics import (
    duplicate_source_count,
    mean_ndcg_at_k,
    mean_precision_at_k,
    mean_reciprocal_rank,
    mean_returned_precision,
    meets_ceiling_target,
    ndcg_at_k,
    precision_at_k,
    precision_ceiling_at_k,
    recall_at_k,
    recall_ceiling_at_k,
    returned_precision,
    unique_source_count,
)

if TYPE_CHECKING:
    from rag.reranking import Reranker
    from rag.retrieval import RetrievalResult

CASES_PATH = PROJECT_ROOT / "evaluation" / "retrieval_cases.json"
HOLDOUT_CASES_PATH = PROJECT_ROOT / "evaluation" / "retrieval_holdout_cases.json"
PRECISION_TARGET_FRACTIONS = {3: 0.85, 5: 0.85}
RECALL_K = 5
RECALL_TARGET_FRACTION = 0.90
RANKING_K = 5
MRR_TARGET = 0.90
NDCG_TARGET = 0.85
RRF_RANK_CONSTANT = 60


def print_quality_gate(label: str, score: float, ceiling: float, fraction: float) -> None:
    """Display the raw score, dataset-adjusted target and attainable ceiling."""
    target = ceiling * fraction
    status = "PASS" if meets_ceiling_target(score, ceiling, fraction) else "FAIL"
    print(
        f"{label + ':':<20}{score:.3f} ({score:.2%}) | "
        f"target >= {target:.2%} | ceiling {ceiling:.2%} "
        f"({fraction:.0%} required) | {status}"
    )


def print_ranking_gate(label: str, score: float, target: float) -> None:
    """Report normalized ranking metrics with fixed project targets."""
    status = "PASS" if meets_ceiling_target(score, 1.0, target) else "FAIL"
    print(f"{label + ':':<20}{score:.3f} | target >= {target:.3f} | {status}")


def summarize(
    ranked_sources: list[list[str]],
    relevant_sets: list[set[str]],
    unique_counts: list[int],
    duplicate_counts: list[int],
    *,
    label: str,
    framework: str = "native",
    queries: list[str] | None = None,
) -> None:
    recalls = [
        recall_at_k(sources, relevant, RECALL_K)
        for sources, relevant in zip(ranked_sources, relevant_sets, strict=True)
    ]
    mrr = mean_reciprocal_rank(
        [sources[:RANKING_K] for sources in ranked_sources], relevant_sets
    )
    ndcg = mean_ndcg_at_k(ranked_sources, relevant_sets, RANKING_K)
    regressions = sum(recall < 1.0 for recall in recalls)

    if framework == "deepeval":
        from evaluation.deepeval_retrieval import evaluate_precision

        if queries is None:
            raise ValueError("DeepEval requires the original evaluation queries.")
        precisions = evaluate_precision(
            queries, ranked_sources, relevant_sets, tuple(PRECISION_TARGET_FRACTIONS)
        )
    elif framework == "native":
        precisions = {
            k: mean_precision_at_k(ranked_sources, relevant_sets, k)
            for k in PRECISION_TARGET_FRACTIONS
        }
    else:
        raise ValueError(f"Unknown precision framework: {framework}")

    print(f"=== {label} Summary ===")
    if framework == "deepeval":
        print("Precision evaluator: DeepEval (local, deterministic)")
    for k, fraction in PRECISION_TARGET_FRACTIONS.items():
        print_quality_gate(
            f"Precision@{k}", precisions[k],
            precision_ceiling_at_k(relevant_sets, k), fraction,
        )
    print_quality_gate(
        f"Recall@{RECALL_K}", fsum(recalls) / len(recalls),
        recall_ceiling_at_k(relevant_sets, RECALL_K), RECALL_TARGET_FRACTION,
    )
    print_ranking_gate(f"MRR@{RANKING_K}", mrr, MRR_TARGET)
    print_ranking_gate(f"NDCG@{RANKING_K}", ndcg, NDCG_TARGET)
    print(f"Avg unique sources: {sum(unique_counts) / len(unique_counts):.2f}")
    print(f"Avg duplicate chunks: {sum(duplicate_counts) / len(duplicate_counts):.2f}")
    print(f"Queries below full recall: {regressions}/{len(recalls)}")


def print_results(
    label: str, results: list, relevant: set[str], *, score_key: str | None = None,
) -> None:
    print(f"  {label}:")
    for rank, result in enumerate(results, start=1):
        marker = "*" if result.source in relevant else " "
        score = result.score if score_key is None else result.metadata[score_key]
        print(f"   {marker}{rank}. {score:.4f} | {result.source}")


def build_evaluation_retriever(
    backend: str,
    knowledge_root: Path,
    *,
    embedding_model: str | None = None,
    chunking_strategy: str = "section",
):
    """Keep the local evaluation index isolated from the runtime Bedrock index."""
    from rag.retrieval import KnowledgeRetriever

    if chunking_strategy not in {"section", "document", "topic"}:
        raise ValueError(f"Unknown chunking strategy: {chunking_strategy}")
    if backend == "bedrock":
        if chunking_strategy != "section":
            raise ValueError("Non-section chunking requires the local backend")
        if embedding_model is not None:
            raise ValueError("--embedding-model is available only with the local backend")
        print("Embedding backend: Bedrock (existing Qdrant collection)")
        return KnowledgeRetriever()
    if backend != "local":
        raise ValueError(f"Unknown embedding backend: {backend}")

    from qdrant_client import QdrantClient

    from rag.embeddings import DEFAULT_LOCAL_MODEL, LocalEmbeddingProvider
    from rag.indexer import index_knowledge
    from rag.vector_store import QdrantVectorStore

    print("Loading local embedding model (first use may download weights)...")
    provider = LocalEmbeddingProvider(
        model_name=DEFAULT_LOCAL_MODEL if embedding_model is None else embedding_model
    )
    store = QdrantVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="sentinelops_eval_local",
        dimension=provider.dimension,
    )
    result = index_knowledge(
        knowledge_root=knowledge_root,
        embedding_provider=provider,
        vector_store=store,
        chunking_strategy=chunking_strategy,
    )
    if not result.vectors:
        raise ValueError("Local knowledge index is empty; check the knowledge directory.")
    print(
        f"Embedding backend: {provider.model_name} ({provider.dimension} dimensions)\n"
        f"Chunking strategy: {chunking_strategy}\n"
        f"Local index: {result.documents} documents, {result.chunks} chunks "
        f"({result.vectors} vectors; in-memory Qdrant)"
    )
    return KnowledgeRetriever(embedding_provider=provider, vector_store=store)


def rank_configurations(
    query: str,
    candidates: Sequence[RetrievalResult],
    reranker: Reranker,
    *,
    top_k: int,
    max_per_source: int,
) -> tuple[list[RetrievalResult], list[RetrievalResult], list[RetrievalResult]]:
    """Rerank once, then diversify the full candidate pool before truncation."""
    from rag.reranking import diversify_results, rerank_results

    ranked_candidates = rerank_results(
        query, candidates, reranker, top_k=max(top_k, len(candidates))
    )
    return (
        list(candidates[:top_k]),
        ranked_candidates[:top_k],
        diversify_results(
            ranked_candidates, top_k=top_k, max_per_source=max_per_source
        ),
    )


def fuse_top_k(
    baseline: Sequence[RetrievalResult],
    diversified: Sequence[RetrievalResult],
) -> list[RetrievalResult]:
    """Apply equal-weight RRF within the diversified top-k candidate set.

    Only the original top-k lists contribute ranks. A chunk absent from the
    baseline contributes zero on that leg. Keeping the diversified set fixed
    preserves source coverage and duplicate counts; ties retain reranked order.
    """
    baseline_ranks = {
        (result.source, result.chunk_id): rank
        for rank, result in enumerate(baseline, start=1)
    }
    fused = []
    for rank, result in enumerate(diversified, start=1):
        score = 1 / (RRF_RANK_CONSTANT + rank)
        baseline_rank = baseline_ranks.get((result.source, result.chunk_id))
        if baseline_rank is not None:
            score += 1 / (RRF_RANK_CONSTANT + baseline_rank)
        fused.append(
            replace(
                result, score=score,
                metadata={**result.metadata, "fusion_score": score},
            )
        )
    return sorted(fused, key=lambda result: result.score, reverse=True)


def filter_adaptive_top_k(
    results: Sequence[RetrievalResult], min_score: float,
) -> list[RetrievalResult]:
    """Filter by the original cross-encoder score, retaining ranking order.

    RRF scores are ranks, not relevance scores. Use the stored rerank score
    even after fusion. Do not backfill filtered documents or force a result.
    """
    if not isfinite(min_score):
        raise ValueError("Adaptive minimum score must be finite.")
    selected = []
    for result in results:
        score = result.metadata.get("rerank_score")
        if score is None or not isfinite(score):
            raise ValueError("Adaptive retrieval requires a finite rerank_score.")
        if score >= min_score:
            selected.append(result)
    return selected


def summarize_adaptive(
    ranked_sources: list[list[str]], relevant_sets: list[set[str]], *,
    threshold: float, framework: str, queries: list[str], top_k: int,
) -> None:
    """Keep fixed-k gates while reporting actual-count precision separately."""
    summarize(
        ranked_sources,
        relevant_sets,
        [unique_source_count(sources, top_k) for sources in ranked_sources],
        [duplicate_source_count(sources, top_k) for sources in ranked_sources],
        label=f"Adaptive retrieval (min rerank score={threshold:g})",
        framework=framework,
        queries=queries,
    )
    total = sum(map(len, ranked_sources))
    hits = sum(
        len(set(sources) & relevant)
        for sources, relevant in zip(ranked_sources, relevant_sets, strict=True)
    )
    empty = sum(not sources for sources in ranked_sources)
    print(f"Returned precision (macro): {mean_returned_precision(ranked_sources, relevant_sets):.2%}")
    print(f"Returned precision (micro): {hits / total if total else 0:.2%}")
    print(f"Avg returned results:       {total / len(ranked_sources):.2f}")
    print(f"Empty retrievals:           {empty}/{len(ranked_sources)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=("development", "holdout"), default="development",
        help="Use the original tuning dataset (default) or the separate holdout questions.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Skip per-query detail; print aggregate results only.",
    )
    parser.add_argument(
        "--framework",
        choices=("native", "deepeval"),
        default="native",
        help="Precision scoring backend (default: native).",
    )
    parser.add_argument(
        "--embedding-backend",
        choices=("local", "bedrock"),
        default="local",
        help="Local CPU embeddings and a fresh in-memory index (default), or Bedrock.",
    )
    parser.add_argument(
        "--embedding-model",
        help="Local Sentence Transformers model ID or path (default: all-MiniLM-L6-v2).",
    )
    parser.add_argument(
        "--reranker-model",
        help="Local CrossEncoder model ID or path (default: ms-marco-MiniLM-L6-v2).",
    )
    parser.add_argument(
        "--chunking-strategy",
        choices=("section", "document", "topic"),
        default="section",
        help="Local indexing granularity: Markdown sections (default), whole documents, or topics.",
    )
    parser.add_argument(
        "--candidate-k", type=int, default=10,
        help="Number of candidates to retrieve and rerank (default: 10).",
    )
    parser.add_argument(
        "--max-per-source", type=int, default=2,
        help="Maximum chunks per document in diversified results (default: 2).",
    )
    parser.add_argument(
        "--top-k-fusion", action="store_true",
        help="Also evaluate constrained reciprocal rank fusion within the diversified top five.",
    )
    parser.add_argument(
        "--adaptive-min-score", type=float, action="append", default=[],
        help="Also evaluate variable-length retrieval using a raw reranker score "
        "threshold; repeat to compare thresholds without additional model inference.",
    )
    args = parser.parse_args()
    if args.embedding_backend != "local" and args.embedding_model is not None:
        parser.error("--embedding-model is available only with the local backend")
    if args.embedding_backend != "local" and args.chunking_strategy != "section":
        parser.error("Non-section chunking requires the local backend")
    if args.candidate_k < 5:
        parser.error("--candidate-k must be at least 5")
    if args.max_per_source < 1:
        parser.error("--max-per-source must be at least 1")
    if any(not isfinite(score) for score in args.adaptive_min_score):
        parser.error("--adaptive-min-score must be finite")

    if args.framework == "deepeval":
        try:
            from evaluation.deepeval_retrieval import evaluate_precision  # noqa: F401
        except ModuleNotFoundError as exc:
            parser.error(
                f"DeepEval unavailable ({exc}). Install with "
                'python -m pip install -e ".[evaluation]"'
            )

    # Defer model/database imports so metric and reporting tests run offline.
    from rag.reranking import DEFAULT_RERANKER_MODEL, LocalCrossEncoderReranker

    dataset_path = HOLDOUT_CASES_PATH if args.dataset == "holdout" else CASES_PATH
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    print(f"Evaluation dataset: {args.dataset} ({dataset_path.name}, {len(cases)} queries)")
    queries = [case["query"] for case in cases]
    retriever = build_evaluation_retriever(
        args.embedding_backend,
        PROJECT_ROOT / "knowledge",
        embedding_model=args.embedding_model,
        chunking_strategy=args.chunking_strategy,
    )
    reranker_model = (
        DEFAULT_RERANKER_MODEL if args.reranker_model is None else args.reranker_model
    )
    print(
        f"Loading local cross-encoder reranker: {reranker_model} "
        "(first use may download weights)..."
    )
    reranker = LocalCrossEncoderReranker(model_name=reranker_model, device="cpu")
    candidate_k = args.candidate_k
    top_k = 5
    max_per_source = args.max_per_source

    baseline_sources: list[list[str]] = []
    reranked_sources: list[list[str]] = []
    diversified_sources: list[list[str]] = []
    fused_sources: list[list[str]] = []
    adaptive_sources: dict[float, list[list[str]]] = {
        score: [] for score in args.adaptive_min_score
    }
    relevant_sets: list[set[str]] = []
    baseline_unique: list[int] = []
    reranked_unique: list[int] = []
    diversified_unique: list[int] = []
    baseline_duplicates: list[int] = []
    reranked_duplicates: list[int] = []
    diversified_duplicates: list[int] = []

    print(
        f"Evaluating {len(cases)} queries: baseline top_k={top_k}, "
        f"reranking candidates={candidate_k}, max_per_source={max_per_source}\n"
    )

    for case in cases:
        relevant = set(case["relevant_sources"])
        candidates = retriever.retrieve(case["query"], top_k=candidate_k)
        baseline, reranked, diversified = rank_configurations(
            case["query"],
            candidates,
            reranker,
            top_k=top_k,
            max_per_source=max_per_source,
        )

        baseline_source_list = [result.source for result in baseline]
        reranked_source_list = [result.source for result in reranked]
        diversified_source_list = [result.source for result in diversified]

        baseline_sources.append(baseline_source_list)
        reranked_sources.append(reranked_source_list)
        diversified_sources.append(diversified_source_list)
        if args.top_k_fusion:
            fused = fuse_top_k(baseline, diversified)
            fused_source_list = [result.source for result in fused]
            fused_sources.append(fused_source_list)
        adaptive_results = {}
        for threshold, rankings in adaptive_sources.items():
            filtered = filter_adaptive_top_k(
                fused if args.top_k_fusion else diversified, threshold
            )
            adaptive_results[threshold] = filtered
            rankings.append([result.source for result in filtered])
        relevant_sets.append(relevant)

        baseline_unique.append(unique_source_count(baseline_source_list, top_k))
        reranked_unique.append(unique_source_count(reranked_source_list, top_k))
        diversified_unique.append(
            unique_source_count(diversified_source_list, top_k)
        )
        baseline_duplicates.append(duplicate_source_count(baseline_source_list, top_k))
        reranked_duplicates.append(duplicate_source_count(reranked_source_list, top_k))
        diversified_duplicates.append(
            duplicate_source_count(diversified_source_list, top_k)
        )

        baseline_recall = recall_at_k(baseline_source_list, relevant, top_k)
        reranked_recall = recall_at_k(reranked_source_list, relevant, top_k)
        diversified_recall = recall_at_k(
            diversified_source_list, relevant, top_k
        )

        if not args.summary_only:
            print(
                f"[{case['id']}] recall@5: baseline={baseline_recall:.3f} | "
                f"reranked={reranked_recall:.3f} | "
                f"diversified={diversified_recall:.3f}"
            )
            for label, sources in (
                ("Baseline", baseline_source_list),
                ("Reranked", reranked_source_list),
                ("Diversified", diversified_source_list),
            ):
                p3 = precision_at_k(sources, relevant, 3)
                p5 = precision_at_k(sources, relevant, 5)
                ndcg = ndcg_at_k(sources, relevant, RANKING_K)
                print(
                    f"  {label}: Precision@3={p3:.3f} | Precision@5={p5:.3f} | "
                    f"NDCG@{RANKING_K}={ndcg:.3f}"
                )
            print_results("Baseline", baseline, relevant)
            print_results("Reranked", reranked, relevant)
            print_results("Reranked + diversified", diversified, relevant)
            if args.top_k_fusion:
                print(
                    "  Constrained RRF: "
                    f"Precision@3={precision_at_k(fused_source_list, relevant, 3):.3f} | "
                    f"Precision@5={precision_at_k(fused_source_list, relevant, 5):.3f} | "
                    f"NDCG@{RANKING_K}={ndcg_at_k(fused_source_list, relevant, RANKING_K):.3f}"
                )
                print_results("Reranked + diversified + constrained RRF", fused, relevant)
            for threshold, filtered in adaptive_results.items():
                sources = [result.source for result in filtered]
                print(
                    f"  Adaptive (min score={threshold:g}): "
                    f"returned={len(sources)} | "
                    f"precision={returned_precision(sources, relevant):.3f} | "
                    f"recall={recall_at_k(sources, relevant, top_k):.3f} | "
                    f"NDCG@{RANKING_K}={ndcg_at_k(sources, relevant, RANKING_K):.3f}"
                )
                print_results("Adaptive (raw rerank scores)", filtered, relevant,
                              score_key="rerank_score")
            print()

    summarize(
        baseline_sources,
        relevant_sets,
        baseline_unique,
        baseline_duplicates,
        label="Baseline",
        framework=args.framework,
        queries=queries,
    )
    print()
    summarize(
        reranked_sources,
        relevant_sets,
        reranked_unique,
        reranked_duplicates,
        label="Reranked",
        framework=args.framework,
        queries=queries,
    )
    print()
    summarize(
        diversified_sources,
        relevant_sets,
        diversified_unique,
        diversified_duplicates,
        label="Reranked + diversified",
        framework=args.framework,
        queries=queries,
    )
    if args.top_k_fusion:
        print()
        summarize(
            fused_sources,
            relevant_sets,
            diversified_unique,
            diversified_duplicates,
            label="Reranked + diversified + constrained RRF",
            framework=args.framework,
            queries=queries,
        )
    for threshold, ranked_sources in adaptive_sources.items():
        print()
        summarize_adaptive(
            ranked_sources, relevant_sets, threshold=threshold,
            framework=args.framework, queries=queries, top_k=top_k,
        )


if __name__ == "__main__":
    main()
