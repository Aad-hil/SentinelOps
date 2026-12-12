"""Offline label replay validates the current case and evidence before scoring."""
import json
from dataclasses import replace
from unittest.mock import patch

import pytest

from evaluation.faithfulness import FaithfulnessCase, collect_cases, format_report
from evaluation.faithfulness_review import (
    DEFAULT_REVIEW,
    case_fingerprint,
    prepare_review,
    score_review,
)


def sample_case():
    return FaithfulnessCase(
        "INC-X", "Investigate the incident", "H1", "candidate",
        "A query change may have contributed to high CPU. The causal mechanism is confirmed.",
        ("A query change was logged.", "CPU rose to 95%.", "Query trace duration increased."),
    )


def completed_review(case):
    review = prepare_review((case,))
    review["reviewer"] = "Test reviewer"
    review["review_status"] = "human-reviewed"
    review["cases"][0]["claims"] = [
        {"claim": "A query change may have contributed to high CPU.",
         "verdict": "yes", "reason": "The matching query trace supports a tentative link.",
         "evidence_refs": list(case.evidence)},
        {"claim": "The causal mechanism is confirmed.", "verdict": "borderline",
         "reason": "No isolated intervention is recorded.", "evidence_refs": [case.evidence[0]]},
    ]
    return review


def test_saved_review_scores_without_calling_a_judge():
    case = sample_case()
    with patch("evaluation.faithfulness.make_metric_factory", side_effect=AssertionError("No inference allowed")):
        (result,) = score_review((case,), completed_review(case))
    assert result.score == 0.5
    assert result.unsupported_count == 1
    assert not format_report((result,))[1]


@pytest.mark.parametrize("changed", ["statement", "evidence", "status"])
def test_changed_case_invalidates_saved_verdicts(changed):
    case = sample_case()
    review = completed_review(case)
    modified = {
        "statement": replace(case, statement="The query definitely caused high CPU."),
        "evidence": replace(case, evidence=(*case.evidence, "CPU was normal.")),
        "status": replace(case, hypothesis_status="insufficient_evidence"),
    }[changed]
    with pytest.raises(ValueError, match="stale"):
        score_review((modified,), review)


def test_evidence_order_does_not_invalidate_review():
    case = sample_case()
    reordered = replace(case, evidence=tuple(reversed(case.evidence)))
    assert case_fingerprint(reordered) == case_fingerprint(case)
    assert score_review((reordered,), completed_review(case))[0].score == 0.5


def test_review_rejects_missing_evidence_reference():
    case = sample_case()
    review = completed_review(case)
    review["cases"][0]["claims"][0]["evidence_refs"] = ["Invented evidence"]
    with pytest.raises(ValueError, match="invalid evidence references"):
        score_review((case,), review)


def test_blank_worksheet_cannot_score():
    case = sample_case()
    with pytest.raises(ValueError, match="reviewer identity"):
        score_review((case,), prepare_review((case,)))


def test_bundled_preliminary_review_matches_all_live_benchmark_cases():
    cases = collect_cases()
    review = json.loads(DEFAULT_REVIEW.read_text(encoding="utf-8"))
    results = score_review(cases, review)
    assert len(results) == 15
    assert review["review_status"] == "assistant-reviewed"
    assert {case.incident_id for case in cases} == {entry["incident_id"] for entry in review["cases"]}
    assert sum(len(result.claims) for result in results) == 34
    assert sum(result.unsupported_count for result in results) == 6
    assert not format_report(results)[1]
