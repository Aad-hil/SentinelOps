"""Offline contract and metric-reporting tests; no live judge is called."""

import json
import sys
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from evaluation.faithfulness import (
    ClaimVerdict,
    FaithfulnessCase,
    FaithfulnessResult,
    build_case,
    build_evaluation_template,
    calibration_cases,
    check_judge,
    collect_cases,
    compact_observations,
    format_report,
    judge_case,
    main,
    make_metric_factory,
    make_observed_evidence_metric,
)


def item(agent, evidence_type, observation):
    return SimpleNamespace(
        agent=agent, evidence_type=evidence_type, observation=observation,
        source=f"{agent}:{evidence_type}", timestamp=datetime(2026, 1, 1, tzinfo=UTC),
    )


def example_case(evidence=("CPU reading: 95 percent.",)):
    return FaithfulnessCase(
        "INC-001", "Investigate elevated database CPU.",
        "H1", "supported", "CPU was 95 percent.", evidence,
    )


def fake_metric(claims, verdicts, score):
    metric = Mock()
    metric.claims = claims
    metric.verdicts = [
        SimpleNamespace(verdict=verdict, reason="reason" if verdict != "yes" else None)
        for verdict in verdicts
    ]
    metric.reason = "judge result"
    metric.measure.return_value = score
    return metric


def test_case_uses_adjudicated_statement_and_only_observed_evidence():
    scenario = SimpleNamespace(
        incident=SimpleNamespace(
            incident_id="INC-001", title="Database incident",
            description="Narrative contains a causal assertion.",
        ),
        ground_truth="benchmark answer must not leak",
    )
    target = SimpleNamespace(hypothesis_id="H1", statement="A claim.", status="candidate")
    state = {
        "hypotheses": [SimpleNamespace(hypothesis_id="H2", statement="Other claim."), target],
        "adjudication": SimpleNamespace(hypothesis_id="H1"),
        "evidence_items": [
            item("telemetry", "metric", "db_cpu_percent=95"),
            item("deployment", "deployment_change", "new version deployed"),
            item("knowledge", "knowledge", "generic runbook describes cause"),
            item("knowledge", "knowledge_reference", "runbook path only"),
            item("critic", "log", "unverified agent conclusion"),
            item("telemetry", "knowledge", "not an observed telemetry event"),
        ],
    }
    case = build_case(state, scenario)
    assert case.hypothesis_id == "H1"
    assert case.hypothesis_status == "candidate"
    assert case.statement == target.statement
    assert len(case.evidence) == 2
    context = " ".join(case.evidence)
    assert "db_cpu_percent=95" in context
    assert "new version deployed" in context
    assert "2026-01-01T00:00:00+00:00" in context
    for excluded in ("Narrative", "benchmark answer", "generic runbook", "unverified", "runbook path"):
        assert excluded not in context


def test_missing_adjudication_is_not_a_passing_case():
    scenario = SimpleNamespace(incident=SimpleNamespace(incident_id="INC-001"))
    with pytest.raises(ValueError, match="no adjudicated"):
        build_case({}, scenario)


def test_judge_receives_actual_statement_and_evidence_and_penalizes_borderline():
    pytest.importorskip("deepeval")
    case = example_case()
    metric = fake_metric(["claim one", "claim two"], ["yes", "borderline"], 0.5)
    result = judge_case(case, lambda: metric)
    assert result.score == 0.5
    assert result.unsupported_count == 1
    arg = metric.measure.call_args.args[0]
    assert arg.input == case.question
    assert arg.actual_output == case.statement
    assert arg.retrieval_context == list(case.evidence)
    assert arg.expected_output is None


@pytest.mark.parametrize(
    ("claims", "verdicts", "score"),
    [
        ([], [], 1.0),
        (["a", "b"], ["yes"], 1.0),
        (["a"], ["borderline"], 1.0),
        (["a"], ["unknown"], 0.0),
    ],
)
def test_judge_invalid_or_inconsistent_claims_fail_closed(claims, verdicts, score):
    pytest.importorskip("deepeval")
    metric = fake_metric(claims, verdicts, score)
    with pytest.raises(ValueError):
        judge_case(example_case(), lambda: metric)


def test_missing_evidence_is_unsupported_without_calling_judge():
    factory = Mock()
    result = judge_case(example_case(evidence=()), factory)
    assert result.score == 0.0
    assert result.unsupported_count == 1
    factory.assert_not_called()


def test_report_requires_no_unsupported_critical_claim_even_if_average_passes():
    case = example_case()
    claims = tuple(ClaimVerdict(f"Supported claim {i}", "yes") for i in range(9))
    result = FaithfulnessResult(case, 0.9, (*claims, ClaimVerdict("Unsupported", "borderline")))
    report, passed = format_report([result])
    assert not passed
    assert "Mean faithfulness:   0.900 | target >= 0.90 | PASS" in report
    assert "Unsupported/borderline root-cause claims: 1 | target = 0 | FAIL" in report
    assert "Overall: FAIL" in report
    report, passed = format_report([FaithfulnessResult(case, 1.0, claims)])
    assert passed
    assert "Overall: PASS" in report


def test_judge_calibration_rejects_unsupported_claim_that_gets_full_credit():
    cases = calibration_cases()
    results = [
        FaithfulnessResult(case, 1.0, (ClaimVerdict(case.statement, "yes"),))
        for case, _expected in cases
    ]
    with (
        patch("evaluation.faithfulness.judge_case", side_effect=results),
        pytest.raises(ValueError, match="control-contradicted"),
    ):
        check_judge(Mock())


@pytest.mark.parametrize("failed_control", [
    "control-causal-overclaim", "control-causal-supported",
    "control-tentative-supported", "control-tentative-unsupported",
])
def test_calibration_rejects_both_causal_error_directions(failed_control, capsys):
    results = []
    for case, expected in calibration_cases():
        supported = not expected if case.incident_id == failed_control else expected
        results.append(FaithfulnessResult(
            case, float(supported),
            (ClaimVerdict(case.statement, "yes" if supported else "borderline", "test reason"),),
        ))
    with (
        patch("evaluation.faithfulness.judge_case", side_effect=results),
        pytest.raises(ValueError, match=failed_control),
    ):
        check_judge(Mock())
    assert "Reason: test reason" in capsys.readouterr().out


def test_calibration_accepts_correct_evidence_grounding():
    results = [
        FaithfulnessResult(case, float(expected), (ClaimVerdict(
            case.statement, "yes" if expected else "borderline",
        ),))
        for case, expected in calibration_cases()
    ]
    with patch("evaluation.faithfulness.judge_case", side_effect=results):
        assert check_judge(Mock()) == tuple(results)
    assert len(results) == 7


def test_local_metric_factory_enables_strict_unsupported_claim_handling():
    pytest.importorskip("deepeval")
    with (
        patch("deepeval.models.OllamaModel") as model,
        patch("evaluation.faithfulness.make_observed_evidence_metric") as metric,
    ):
        factory = make_metric_factory("qwen2.5:7b")
        factory()
    model.assert_called_once_with(
        model="qwen2.5:7b", base_url="http://127.0.0.1:11434",
        temperature=0.0, generation_kwargs={"num_ctx": 8192, "num_predict": 512},
    )
    metric.assert_called_once_with(model.return_value)
    template = build_evaluation_template()
    assert "NOT sufficient for yes" in template.generate_verdicts(["claim"], "observation")


def test_compact_observations_preserves_all_measurements_and_other_evidence():
    def record(name, time, value):
        return f"[metric] metric:{name}:{time} | time={time} | {name}={value}"

    time_a = "2025-01-09T01:26:00+00:00"
    time_b = "2025-01-09T01:33:00+00:00"
    records = [
        record("db_cpu", time_a, "52"),
        record("db_cpu", time_b, "99"),
        record("db_cpu", time_b, "98"),  # preserve contradictory observations
        record("latency_ms", time_a, "4.2e1"),
        "database saturation warning logged",
        record("db_cpu", time_a, "unknown"),
        f"[metric] metric:db_cpu:{time_a} | time={time_b} | db_cpu=12",
    ]
    compact = compact_observations(records)
    assert compact == [
        *records[4:],
        f"[metric series] metric:db_cpu | timestamp=value | {time_a}=52; {time_b}=99; {time_b}=98",
        f"[metric series] metric:latency_ms | timestamp=value | {time_a}=4.2e1",
    ]
    assert len("\n".join(compact)) < len("\n".join(records))


def test_actual_deepeval_metric_with_stubbed_structured_judge():
    pytest.importorskip("deepeval")
    from deepeval.models import DeepEvalBaseLLM

    prompts = []

    class StubJudge(DeepEvalBaseLLM):
        def load_model(self):
            return self

        def get_model_name(self):
            return "offline-stub"

        def generate(self, prompt, schema=None):
            prompts.append((schema.__name__, prompt))
            payloads = {
                "Claims": {"claims": ["CPU was 95 percent.", "Deployment caused high CPU."]},
                "Verdicts": {"verdicts": [
                    {"verdict": "yes"},
                    {"verdict": "borderline", "reason": "No causal evidence."},
                ]},
            }
            return schema.model_validate(payloads[schema.__name__])

        async def a_generate(self, prompt, schema=None):
            return self.generate(prompt, schema=schema)

    case = replace(
        example_case(evidence=("Deployment recorded.", "CPU reading: 95 percent.")),
        statement="CPU was 95 percent. Deployment caused high CPU.",
    )
    metric = make_observed_evidence_metric(StubJudge("offline-stub"))
    assert metric.eval_mode == "llm"
    assert metric.threshold == 0.9
    assert metric.penalize_ambiguous_claims is True
    assert metric.include_reason is False
    assert metric.async_mode is False
    result = judge_case(case, lambda: metric)
    assert result.score == 0.5
    assert result.unsupported_count == 1
    assert result.claims[1].verdict == "borderline"
    assert result.claims[1].reason == "No causal evidence."
    assert result.reason == "1/2 claims fully supported by observed evidence."
    assert [name for name, _ in prompts] == ["Claims", "Verdicts"]
    prompt_map = dict(prompts)
    assert "Keep a causal relationship as an explicit claim" in prompt_map["Claims"]
    assert case.statement in prompt_map["Claims"]
    assert "Deployment caused high CPU." in prompt_map["Verdicts"]
    assert "NOT sufficient for yes" in prompt_map["Verdicts"]
    assert "controlled intervention" in prompt_map["Verdicts"]
    assert "even if hedged" in prompt_map["Verdicts"]
    assert "do not upgrade it to a proven cause" in prompt_map["Verdicts"]
    assert "Preserve modal language" in prompt_map["Claims"]
    for observation in case.evidence:
        assert observation in prompt_map["Verdicts"]


def test_cli_selected_export_records_evidence_and_failed_gate(tmp_path, capsys):
    case = example_case()
    result = FaithfulnessResult(
        case, 0.0, (ClaimVerdict(case.statement, "no", "Contradictory evidence"),),
    )
    output = tmp_path / "report.json"
    with (
        patch.dict("os.environ", {}),
        patch.object(sys, "argv", ["faithfulness", "--incident-id", "INC-001", "--export", str(output)]),
        patch("evaluation.faithfulness.collect_cases", return_value=(case,)) as collect,
        patch("evaluation.faithfulness.make_metric_factory"),
        patch("evaluation.faithfulness.check_judge", return_value=()),
        patch("evaluation.faithfulness.judge_case", return_value=result),
    ):
        assert main() == 1
    collect.assert_called_once_with(["INC-001"])
    assert "selected incidents (smoke test)" in capsys.readouterr().out
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert not payload["passed"]
    assert payload["scope"] == "selected"
    assert payload["judge_strategy"] == "recorded-evidence-2-stage"
    assert payload["calibration_version"] == "causal-and-tentative-v2"
    assert payload["max_output_tokens"] == 512
    assert payload["results"][0]["case"]["evidence"] == list(case.evidence)


def test_collect_real_benchmark_cases_without_external_judge():
    pytest.importorskip("langgraph")
    cases = collect_cases()
    assert len(cases) == 15
    assert all(case.evidence and case.statement for case in cases)
    assert all(case.hypothesis_id.startswith("H") for case in cases)
    assert all("knowledge_reference" not in " ".join(case.evidence) for case in cases)


def test_faithfulness_receives_incident_002_database_observations():
    pytest.importorskip("langgraph")
    (case,) = collect_cases(["INC-002"])
    assert case.hypothesis_id == "H1"
    assert "may have introduced" in case.statement
    assert case.statement.startswith("Candidate explanation:")
    context = "\n".join(case.evidence)
    assert "db_primary_cpu_percent=99" in context
    assert "db_query_latency_ms=1120" in context
    assert "db_queue_depth=84" in context
    assert "database workload saturation detected" in context
    assert "rollback initiated" in context
    compact = "\n".join(compact_observations(case.evidence))
    assert "metric:db_primary_cpu_percent" in compact
    assert "2025-01-09T01:33:00+00:00=99" in compact
    assert "database workload saturation detected" in compact
    assert len(compact) < len(context)
