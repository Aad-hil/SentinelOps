"""Shared, label-free Redshift context selection for runtime and evaluation."""
import math

REDSHIFT_EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
REDSHIFT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L12-v2"
REDSHIFT_POLICY_NAME = "redshift-adaptive-v1"
REDSHIFT_POLICY = {"order": "cross", "max_contexts": 5, "margin": 2.0, "rescue_margin": 5.0}
REDSHIFT_CANDIDATE_K = 20


def unique_source_candidates(hits, limit=5):
    """Preserve first ranking occurrence of each source."""
    unique = {}
    for hit in hits:
        unique.setdefault(hit.source, hit)
    return list(unique.values())[:limit]


def select_indices(cross_scores, policy):
    """Choose context indices from scores and original ranks only."""
    if not cross_scores or not all(math.isfinite(float(s)) for s in cross_scores):
        raise ValueError("Expected finite reranker scores for each candidate")
    dense = list(range(len(cross_scores)))
    cross = sorted(dense, key=lambda i: (-float(cross_scores[i]), i))
    positions = {idx: rank for rank, idx in enumerate(cross, 1)}
    if policy["order"] == "dense":
        ranked = dense
    elif policy["order"] == "cross":
        ranked = cross
    elif policy["order"] == "rrf":
        ranked = sorted(dense, key=lambda i: (-(1 / (60 + i + 1) + 1 / (60 + positions[i])), i))
    else:
        raise ValueError("Unknown context policy")
    margin = policy["margin"]
    if margin is not None:
        if margin < 0 or policy["order"] != "cross":
            raise ValueError("Margin requires nonnegative cross-score gap")
        best = float(cross_scores[cross[0]])
        ranked = [i for i in ranked if best - float(cross_scores[i]) <= margin]
    # Optional development experiment: rescue only candidates supported by both rankings.
    rescue = policy.get("rescue_margin")
    if rescue is not None:
        if margin is None or not math.isfinite(rescue) or rescue < margin:
            raise ValueError("Rescue requires a finite gap at least as large as the cross margin")
        agreed = {i for i in cross[:2] if i in dense[:2]
                  and best - float(cross_scores[i]) <= rescue}
        ranked = [i for i in cross if i in ranked or i in agreed]
    k = policy["max_contexts"]
    if type(k) is not int or not 1 <= k <= 5:
        raise ValueError("max_contexts must be between 1 and 5")
    return ranked[:k]

