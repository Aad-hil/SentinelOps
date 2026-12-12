"""Score saved, evidence-linked faithfulness reviews without an inference backend."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evaluation.faithfulness import (
    FAITHFULNESS_TARGET,
    ClaimVerdict,
    FaithfulnessCase,
    FaithfulnessResult,
    collect_cases,
    format_report,
)

DEFAULT_REVIEW = Path(__file__).with_name("faithfulness_review.json")
REVIEW_SCHEMA_VERSION = 1


def case_fingerprint(case: FaithfulnessCase) -> str:
    """Bind each label set to the exact hypothesis and observed evidence."""
    payload = asdict(case)
    # Evidence is a set of observations; its presentation order is not meaningful.
    payload["evidence"] = sorted(case.evidence)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def prepare_review(cases: Sequence[FaithfulnessCase]) -> dict[str, Any]:
    """Create an ungraded review worksheet; no invented labels or auto-pass."""
    return {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "reviewer": "",
        "review_status": "unreviewed",
        "rubric": "candidate-claim-grounding-v1",
        "cases": [
            {"incident_id": case.incident_id, "case_sha256": case_fingerprint(case),
             "statement": case.statement, "observed_evidence": list(case.evidence), "claims": []}
            for case in cases
        ],
    }


def _require_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {label}")
    return value


def score_review(
    cases: Sequence[FaithfulnessCase], review: Mapping[str, Any],
) -> tuple[FaithfulnessResult, ...]:
    """Validate all reviewed cases before returning any aggregate score."""
    if review.get("schema_version") != REVIEW_SCHEMA_VERSION:
        raise ValueError("Unsupported review schema version")
    _require_text(review.get("reviewer"), "reviewer identity")
    if review.get("review_status") not in {"assistant-reviewed", "human-reviewed"}:
        raise ValueError("Review must contain completed, attributed verdicts")
    if review.get("rubric") != "candidate-claim-grounding-v1":
        raise ValueError("Unsupported review rubric")
    entries = review.get("cases")
    if not isinstance(entries, list):
        raise TypeError("Review cases must be a list")
    by_id = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError("Invalid review case")
        incident_id = _require_text(entry.get("incident_id"), "incident ID")
        if incident_id in by_id:
            raise ValueError(f"Duplicate review case: {incident_id}")
        by_id[incident_id] = entry
    results = []
    for case in cases:
        entry = by_id.get(case.incident_id)
        if entry is None:
            raise ValueError(f"{case.incident_id}: no reviewed labels")
        if entry.get("case_sha256") != case_fingerprint(case) or entry.get("statement") != case.statement:
            raise ValueError(f"{case.incident_id}: review is stale; regenerate and re-review this case")
        claims = entry.get("claims")
        if not isinstance(claims, list) or not claims:
            raise ValueError(f"{case.incident_id}: no reviewed claims")
        assessed = []
        evidence = set(case.evidence)
        seen_claims = set()
        for claim in claims:
            if not isinstance(claim, dict):
                raise TypeError(f"{case.incident_id}: invalid review claim")
            text = _require_text(claim.get("claim"), "claim text")
            reason = _require_text(claim.get("reason"), "review reason")
            verdict = claim.get("verdict")
            if verdict not in {"yes", "no", "borderline"}:
                raise ValueError(f"{case.incident_id}: invalid verdict")
            if text in seen_claims:
                raise ValueError(f"{case.incident_id}: duplicate claim")
            seen_claims.add(text)
            refs = claim.get("evidence_refs")
            if not isinstance(refs, list) or not refs or any(
                not isinstance(ref, str) or ref not in evidence for ref in refs
            ):
                raise ValueError(f"{case.incident_id}: missing or invalid evidence references")
            assessed.append(ClaimVerdict(text, verdict, reason))
        supported = sum(claim.verdict == "yes" for claim in assessed)
        results.append(FaithfulnessResult(
            case, supported / len(assessed), tuple(assessed),
            f"{supported}/{len(assessed)} claims fully supported in saved review.",
        ))
    return tuple(results)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-file", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--incident-id", action="append", default=[])
    parser.add_argument("--export", type=Path)
    parser.add_argument("--prepare", type=Path, help="Export a blank review worksheet instead of scoring.")
    args = parser.parse_args()
    if args.prepare and args.export:
        parser.error("Choose --prepare or --export, not both")
    os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "1"
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ.pop("SENTINELOPS_OTEL_EXPORTER_OTLP_ENDPOINT", None)
    try:
        cases = collect_cases(args.incident_id)
        if args.prepare:
            # Avoid overwriting a completed review accidentally.
            with args.prepare.open("x", encoding="utf-8") as handle:
                json.dump(prepare_review(cases), handle, indent=2)
                handle.write("\n")
            print(f"Prepared {len(cases)} ungraded cases: {args.prepare}")
            return 0
        review = json.loads(args.review_file.read_text(encoding="utf-8"))
        results = score_review(cases, review)
        report, passed = format_report(results)
        print("Evaluation method: saved reviewer labels (offline; no LLM inference)")
        print(f"Reviewer: {review['reviewer']}")
        print(f"Review status: {review['review_status']} (not a calibrated DeepEval score)")
        print(f"Scope: {'selected incidents' if args.incident_id else 'full incident benchmark'}")
        print(report)
        if args.export:
            selected_ids = {case.incident_id for case in cases}
            payload = {
                "method": "saved-review-labels",
                "reviewer": review["reviewer"],
                "review_status": review["review_status"],
                "rubric": review["rubric"],
                "scope": "selected" if args.incident_id else "all",
                "macro_target": FAITHFULNESS_TARGET,
                "unsupported_claim_target": 0,
                "passed": passed,
                "results": [asdict(result) for result in results],
                "review_labels": [entry for entry in review["cases"] if entry["incident_id"] in selected_ids],
            }
            args.export.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"Saved review scores and evidence: {args.export}")
        return 0 if passed else 1
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        print(f"Review evaluation incomplete: {exc}. No valid aggregate score produced.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
