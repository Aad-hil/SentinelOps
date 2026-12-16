"""Calibrate Redshift context selection against the recorded development audit.

Only already-captured top-five contexts are considered. No answer generation,
gold labels in selection, cloud calls, or claims of holdout generalization.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import mean

from evaluation.redshift_rag import ROOT, apply_reviews, digest


CONTEXT_TARGET = .80
SOURCE_RECALL_TARGET = .90


def policies():
    result = []
    for order in ("dense", "cross", "rrf"):
        for k in (1, 2, 3, 5):
            result.append({"order": order, "max_contexts": k, "margin": None})
    # Relative cross-encoder score gaps, NOT probabilities. Predeclared sweep.
    for margin in (0., .5, 1., 2., 4.):
        result.append({"order": "cross", "max_contexts": 5, "margin": margin})
    return result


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


def evaluate_policy(rows, ratings, scores, policy):
    results = []
    for row, labels, cross in zip(rows, ratings, scores, strict=True):
        if len(labels) != len(row["contexts"]) or len(cross) != len(labels):
            raise ValueError("Mismatched candidate labels or scores")
        selected = select_indices(cross, policy)
        kept = [row["contexts"][i]["source"] for i in selected]
        relevant_count = sum(labels[i] for i in selected)
        relevant_total = sum(labels)
        expected = set(row["expected"])
        if not expected:
            raise ValueError("Missing primary relevance label")
        results.append({
            "case_id": row["case_id"], "selected": kept, "selected_count": len(kept),
            "relevant_count": relevant_count, "reviewed_relevant_total": relevant_total,
            "context_relevance": relevant_count / len(kept) if kept else 0.,
            "source_recall": len(set(kept) & expected) / len(expected),
            "reviewed_context_recall": relevant_count / relevant_total if relevant_total else None,
        })
    context = mean(r["context_relevance"] for r in results)
    recall = mean(r["source_recall"] for r in results)
    relevant_recalls = [r["reviewed_context_recall"] for r in results if r["reviewed_context_recall"] is not None]
    returned = sum(r["selected_count"] for r in results)
    empty = sum(r["selected_count"] == 0 for r in results)
    return {
        "policy": policy, "context_relevance": context,
        "context_relevance_micro": sum(r["relevant_count"] for r in results) / returned if returned else 0.,
        "source_recall": recall, "reviewed_context_recall": mean(relevant_recalls) if relevant_recalls else None,
        "average_contexts": returned / len(results), "empty": empty,
        "passed": context >= CONTEXT_TARGET and recall >= SOURCE_RECALL_TARGET and empty == 0,
        "cases": results,
    }


def select_best(results):
    """Never recommend a deployment policy if no policy clears both gates."""
    passing = [r for r in results if r["passed"]]
    return max(passing, key=lambda r: (r["source_recall"], r["context_relevance"],
                                      r["reviewed_context_recall"] or 0., -r["average_contexts"])) if passing else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=ROOT / "evaluation_reports" / "redshift_rag_capture.json")
    parser.add_argument("--review", type=Path, default=ROOT / "evaluation" / "reviews" / "redshift_rag_qwen25_3b_review.json")
    parser.add_argument("--export", type=Path, default=ROOT / "evaluation_reports" / "redshift_context_calibration.json")
    parser.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L12-v2")
    args = parser.parse_args()

    captured = json.loads(args.capture.read_text(encoding="utf-8"))
    rows = captured["cases"] if isinstance(captured, dict) else captured
    gold = json.loads((ROOT / "evaluation" / "redshift_retrieval_cases.json").read_text(encoding="utf-8"))
    expected = {c["id"]: (c["query"], c["relevant_sources"]) for c in gold}
    if len(rows) != len(gold) or {r["case_id"]: (r["query"], r["expected"]) for r in rows} != expected:
        raise ValueError("Capture differs from golden dataset")
    reviewer = apply_reviews(rows, args.review)
    review = json.loads(args.review.read_text(encoding="utf-8"))
    by_id = {r["case_id"]: r for r in review["reviews"]}
    ratings = [by_id[r["case_id"]]["context_relevance"] for r in rows]
    if any(len(r["contexts"]) != 5 or len({c["source"] for c in r["contexts"]}) != 5 for r in rows):
        raise ValueError("Calibration expects five unique captured sources per question")

    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder(args.reranker_model)
    pairs = [(r["query"], c["text"]) for r in rows for c in r["contexts"]]
    raw = reranker.predict(pairs)
    raw = [float(x) for x in raw]
    if len(raw) != len(pairs) or not all(math.isfinite(x) for x in raw):
        raise ValueError("Invalid cross-encoder response")
    scores = [raw[i:i + 5] for i in range(0, len(raw), 5)]
    results = [evaluate_policy(rows, ratings, scores, p) for p in policies()]
    best = select_best(results)
    print("=== Redshift development context calibration ===")
    print("Fixed captured candidate pool; no answer-generation calls.")
    for r in results:
        p = r["policy"]
        print(f"{p['order']:5} k={p['max_contexts']} margin={str(p['margin']):4} | "
              f"context={r['context_relevance']:.2%} | primary recall={r['source_recall']:.2%} | "
              f"reviewed recall={r['reviewed_context_recall']:.2%} | avg returned={r['average_contexts']:.2f} | "
              f"{'PASS' if r['passed'] else 'FAIL'}")
    if best:
        print("Development candidate (requires independent holdout):", best["policy"])
    else:
        print("No policy met both targets. Keep the current baseline until further improvement.")
        eligible = [r for r in results if r["source_recall"] >= SOURCE_RECALL_TARGET and not r["empty"]]
        if eligible:
            nearest = max(eligible, key=lambda r: (r["context_relevance"], r["source_recall"]))
            print("Best context relevance while retaining primary recall:", nearest["policy"],
                  f"{nearest['context_relevance']:.2%}")
    report = {
        "scope": "Development-only assistant-reviewed context filtering; no regenerated answers",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reviewer": reviewer, "model": args.reranker_model, "cases": len(rows),
        "targets": {"context_relevance": CONTEXT_TARGET, "source_recall": SOURCE_RECALL_TARGET},
        "capture_hashes": {r["case_id"]: digest(r) for r in rows},
        "policy_results": results, "recommended_policy": best["policy"] if best else None,
        "not_evaluated": ["Answer relevance after filtering", "Answer faithfulness after filtering", "Independent holdout"],
    }
    args.export.parent.mkdir(parents=True, exist_ok=True)
    temp = args.export.with_suffix(args.export.suffix + ".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(args.export)
    print("Saved:", args.export)
    return 0 if best else 1


if __name__ == "__main__":
    raise SystemExit(main())
