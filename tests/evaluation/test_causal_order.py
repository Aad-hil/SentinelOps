"""Regression tests for the causal timeline evaluation and scorer."""
from dataclasses import replace

import pytest

from evaluation.causal_order import (
    build_cases,
    evaluate_case,
    format_report,
    run_evaluation,
    summarize,
)


@pytest.mark.parametrize("case", build_cases(), ids=lambda case: case.case_id)
def test_real_scorer_respects_control_timeline(case):
    result = evaluate_case(case)
    assert result.passed
    # Synthetic controls have unique sources, so we can independently
    # verify the actual evidence selected for the score.
    timestamps = {item.source: item.timestamp for item in case.items}
    selected = [timestamps[source] for source in result.causal_evidence]
    assert all(timestamp is not None for timestamp in selected)
    assert selected == sorted(selected)
    assert result.score == round(len(selected) / 3, 3)
    if case.expected_complete:
        assert result.causal_evidence == ("event-1", "event-2", "event-3")


def test_full_suite_coverage():
    results = run_evaluation()
    summary = summarize(results)
    assert summary["cases"] == summary["correct"] == 33
    assert summary["valid_timelines"] == summary["valid_timelines_accepted"] == 6
    assert summary["invalid_timelines"] == summary["invalid_timelines_rejected"] == 27
    assert summary["passed"]
    assert "100.00%" in format_report(results)


def test_evaluation_rejects_incorrect_or_vacuous_results():
    results = run_evaluation()
    negative = next(result for result in results if not result.expected_complete)
    positive = next(result for result in results if result.expected_complete)
    assert not summarize((positive, replace(negative, score=1.0)))["passed"]
    assert not summarize((replace(positive, score=0.667), negative))["passed"]
    assert not replace(negative, score=float("nan")).passed
    with pytest.raises(ValueError):
        summarize(())
    with pytest.raises(ValueError):
        summarize((positive,))
    with pytest.raises(ValueError):
        summarize((positive, negative, negative))


def test_cli_exports_results(tmp_path, monkeypatch):
    from evaluation.causal_order import main

    path = tmp_path / "results.json"
    monkeypatch.setattr("sys.argv", ["causal_order", "--export", str(path)])
    assert main() == 0
    import json
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["passed"]
    assert len(payload["results"]) == 33
