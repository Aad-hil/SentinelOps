from types import SimpleNamespace

from recovery.planner import build_recovery_plan


def make_state(**overrides):
    state = {"incident_id": "INC-001"}
    state.update(overrides)
    return state


def test_plan_requires_verification_when_causal_evidence_is_incomplete():
    adjudication = SimpleNamespace(
        hypothesis_id="H1",
        confidence=0.55,
        temporal_support=False,
        causal_support=False,
        recovery_support=False,
        alternative_gaps=("post-rollback recovery evidence",),
    )
    critique = SimpleNamespace(
        missing_evidence=("evidence linking the deployment to a specific database query",),
    )

    plan = build_recovery_plan(make_state(adjudication=adjudication, critique=critique))

    assert plan.readiness == "verification_required"
    assert plan.confidence == 0.55
    assert plan.requires_approval is True
    assert plan.steps[0].step_id == "collect-missing-evidence"
    assert any("database query" in evidence for evidence in plan.steps[0].evidence)


def test_plan_is_ready_for_review_only_after_all_support_checks():
    adjudication = SimpleNamespace(
        hypothesis_id="H1",
        confidence=0.95,
        temporal_support=True,
        causal_support=True,
        recovery_support=True,
        alternative_gaps=(),
    )

    plan = build_recovery_plan(make_state(adjudication=adjudication))

    assert plan.readiness == "ready_for_review"
    assert [step.step_id for step in plan.steps] == [
        "identify-query",
        "rollback-deployment",
        "verify-database-recovery",
    ]
    assert plan.steps[0].requires_approval is False
    assert plan.steps[1].requires_approval is True
    assert plan.steps[2].requires_approval is False


def test_plan_is_blocked_without_adjudication():
    plan = build_recovery_plan(make_state())

    assert plan.readiness == "blocked"
    assert plan.hypothesis_id is None
    assert plan.steps[0].step_id == "verify-root-cause"
    assert plan.requires_approval is False


def test_plan_uses_hypothesis_specific_recovery_actions():
    adjudication = SimpleNamespace(
        hypothesis_id="H9",
        confidence=0.95,
        temporal_support=True,
        causal_support=True,
        recovery_support=True,
        alternative_gaps=(),
    )

    hypothesis = SimpleNamespace(
        hypothesis_id="H9",
        causal_evidence=("telemetry-write-latency", "telemetry-query-cpu"),
    )
    plan = build_recovery_plan(
        make_state(adjudication=adjudication, hypotheses=(hypothesis,))
    )
    actions = [step.action.lower() for step in plan.steps]

    assert plan.readiness == "ready_for_review"
    assert any("expensive database" in action or "write/query" in action for action in actions)
    assert any("write latency" in action for action in actions)
    assert all(step.evidence for step in plan.steps) is True


def test_plan_supports_all_generic_hypothesis_templates():
    for hypothesis_id in [f"H{i}" for i in range(1, 13)]:
        adjudication = SimpleNamespace(
            hypothesis_id=hypothesis_id,
            confidence=0.95,
            temporal_support=True,
            causal_support=True,
            recovery_support=True,
            alternative_gaps=(),
        )
        plan = build_recovery_plan(make_state(adjudication=adjudication))
        assert plan.steps
        assert plan.readiness == "ready_for_review"


def test_migration_signal_does_not_override_adjudicated_permission_failure():
    """INC-011 exposed a generic migration signal overriding the final diagnosis."""
    adjudication = SimpleNamespace(
        hypothesis_id="H8",
        confidence=0.95,
        temporal_support=False,
        causal_support=False,
        recovery_support=False,
        alternative_gaps=(),
    )
    permission = SimpleNamespace(
        hypothesis_id="H8", causal_evidence=("permissions-evidence",),
        causal_score=0.8, supporting_evidence=("permissions",),
    )
    migration = SimpleNamespace(
        hypothesis_id="H6", causal_evidence=("migration-evidence",),
        causal_score=0.7, supporting_evidence=("migration",),
    )
    plan = build_recovery_plan(make_state(
        adjudication=adjudication,
        hypotheses=(permission, migration),
        evidence_items=[SimpleNamespace(source="log", observation="migration insert permission failure")],
    ))
    assert plan.hypothesis_id == "H8"
    assert plan.readiness == "verification_required"
    assert any("correct-permissions" in step.step_id for step in plan.steps)
    assert any("revert-write-path" in step.step_id for step in plan.steps)
    assert not any("prepare-stabilize-migration" == step.step_id for step in plan.steps)
