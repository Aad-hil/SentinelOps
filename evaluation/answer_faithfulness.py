"""Evaluate generated-answer faithfulness on frozen RAG evidence.

Offline semantic review, not an LLM judge or a source-label relevance metric.
A text unit passes only if all its factual assertions and recommendations are
supported by the retrieved context at their stated strength.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean

from evaluation.answer_relevance import validate_answer_capture, write_json

RUBRIC = "answer-unit-faithfulness-v1"
TARGET = 0.90
VERDICTS = {"supported", "unsupported", "contradicted", "borderline", "abstention"}


def prepare_review(capture: dict) -> dict:
    """Preserve the exact generated answers and actual retrieval contexts."""
    validate_answer_capture(capture)
    reviews = []
    for variant in capture["variants"]:
        for entry in variant["answers"]:
            result = entry["result"]
            if result is None:
                raise ValueError(f"{entry['id']}: missing generated answer")
            reviews.append({
                "variant_id": variant["variant_id"],
                "id": entry["id"],
                "answer_sha256": result["answer_sha256"],
                "units": [
                    {"unit_id": unit["unit_id"], "verdict": None, "reason": None, "evidence": []}
                    for unit in result["units"]
                ],
            })
    return {"rubric": RUBRIC, "answer_capture": capture, "reviews": reviews}


def _validate_unit(unit: dict, judgment: dict, contexts: dict[int, str]) -> str:
    if set(judgment) != {"unit_id", "verdict", "reason", "evidence"}:
        raise ValueError("Invalid faithfulness judgment structure")
    verdict, reason, evidence = judgment["verdict"], judgment["reason"], judgment["evidence"]
    if (type(judgment["unit_id"]) is not int or judgment["unit_id"] != unit["unit_id"]
            or not isinstance(verdict, str) or verdict not in VERDICTS
            or not isinstance(reason, str) or not reason.strip() or not isinstance(evidence, list)):
        raise ValueError("Missing or invalid faithfulness judgment")
    if verdict in {"supported", "contradicted"} and not evidence:
        raise ValueError("Supported or contradicted units require exact context excerpts")
    for citation in evidence:
        if (not isinstance(citation, dict) or set(citation) != {"rank", "quote"}
                or type(citation["rank"]) is not int or citation["rank"] not in contexts
                or not isinstance(citation["quote"], str) or not citation["quote"].strip()
                or citation["quote"] not in contexts[citation["rank"]]):
            raise ValueError("Evidence quote is not present in the actual retrieved context")
    return verdict


def summarize(pack: dict) -> dict:
    if pack["rubric"] != RUBRIC:
        raise ValueError("Unsupported faithfulness rubric")
    capture = pack["answer_capture"]
    expected = prepare_review(capture)
    reviews = pack["reviews"]
    if not isinstance(reviews, list) or len(reviews) != len(expected["reviews"]):
        raise ValueError("Missing or extra answer reviews")
    cursor = 0
    variants = []
    for variant in capture["variants"]:
        cases = []
        for case, entry in zip(variant["capture"]["cases"], variant["answers"], strict=True):
            result = entry["result"]
            review = reviews[cursor]
            identity = expected["reviews"][cursor]
            cursor += 1
            if not isinstance(review, dict) or any(
                review.get(k) != identity[k] for k in ("variant_id", "id", "answer_sha256")
            ):
                raise ValueError("Missing, reordered or stale answer review")
            if not isinstance(review["units"], list) or len(review["units"]) != len(result["units"]):
                raise ValueError("Missing or extra reviewed answer units")
            context_text = {item["rank"]: item["content"] for item in case["contexts"]}
            verdicts = [
                _validate_unit(unit, judgment, context_text)
                for unit, judgment in zip(result["units"], review["units"], strict=True)
            ]
            supported = verdicts.count("supported")
            abstentions = verdicts.count("abstention")
            non_supported = sum(verdicts.count(v) for v in ("unsupported", "borderline", "contradicted"))
            claim_units = supported + non_supported
            cases.append({
                "id": case["id"], "supported": supported, "claim_units": claim_units,
                "unsupported": verdicts.count("unsupported"),
                "borderline": verdicts.count("borderline"),
                "contradicted": verdicts.count("contradicted"),
                "abstentions": abstentions,
                "empty": not verdicts, "truncated": result["finish_reason"] == "length",
                "score": supported / claim_units if claim_units else None,
            })
        scored = [case["score"] for case in cases if case["score"] is not None]
        macro = mean(scored) if scored else 0.0
        supported = sum(c["supported"] for c in cases)
        total = sum(c["claim_units"] for c in cases)
        bad = sum(c["unsupported"] + c["borderline"] + c["contradicted"] for c in cases)
        unscorable = len(cases) - len(scored)
        truncated = sum(c["truncated"] for c in cases)
        variants.append({
            "variant_id": variant["variant_id"],
            "strategy": variant["capture"]["retrieval_config"]["chunking_strategy"],
            "mean_faithfulness": macro, "micro_faithfulness": supported / total if total else 0.0,
            "supported_units": supported, "claim_units": total, "non_supported_units": bad,
            "unscorable_answers": unscorable, "truncated_answers": truncated,
            "passed": macro >= TARGET and bad == 0 and unscorable == 0 and truncated == 0,
            "cases": cases,
        })
    return {
        "rubric": RUBRIC, "dataset": capture["dataset"], "scope": capture["scope"],
        "query_count": len(capture["query_ids"]), "target": TARGET, "variants": variants,
    }


def format_report(summary: dict) -> str:
    lines = [
        "=== SentinelOps RAG Answer Faithfulness ===",
        f"Dataset: {summary['dataset']} ({summary['scope']}, {summary['query_count']} queries)",
    ]
    for v in summary["variants"]:
        lines.extend([
            f"--- {v['variant_id']}: {v['strategy']} ---",
            f"Mean unit faithfulness: {v['mean_faithfulness']:.2%} | target >= {TARGET:.0%}",
            f"Micro support: {v['micro_faithfulness']:.2%} ({v['supported_units']}/{v['claim_units']})",
            f"Unsupported/borderline/contradicted units: {v['non_supported_units']} | target = 0",
            f"Unscorable answers: {v['unscorable_answers']} | truncated: {v['truncated_answers']}",
            f"Overall: {'PASS' if v['passed'] else 'FAIL'}",
        ])
    if summary["scope"] != "full":
        lines.append("Selected questions only: not a full-dataset pass.")
    lines.append("Offline semantic judgments; quotes are mechanically verified, entailment is reviewer assessed.")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "score"):
        command = sub.add_parser(action)
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--export", type=Path, required=True)
        if action == "score":
            command.add_argument("--reviewer", required=True)
    args = parser.parse_args()
    try:
        if args.input.resolve() == args.export.resolve() or args.export.exists():
            raise ValueError("Provide a new export path to preserve the original artifact")
        pack = json.loads(args.input.read_text(encoding="utf-8-sig"))
        if args.action == "prepare":
            write_json(args.export, prepare_review(pack))
            print(f"Saved unreviewed evidence: {args.export}")
            print("No faithfulness score until all units have been reviewed.")
            return 0
        if not args.reviewer.strip():
            raise ValueError("Identify the reviewer honestly")
        summary = summarize(pack)
        write_json(args.export, {
            **pack, "summary": summary,
            "review": {"method": "saved-semantic-review", "reviewer": args.reviewer,
                       "independent_validation": "not asserted"},
        })
        print(format_report(summary))
        return 0 if all(v["passed"] for v in summary["variants"]) else 1
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        print(f"Answer faithfulness evaluation incomplete: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
