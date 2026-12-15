from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from graph.investigation import build_investigation_graph
from simulator.scenarios import build_incident_002_evidence


def _initial_state():
    evidence = build_incident_002_evidence()
    return {
        "incident_id": evidence.incident.incident_id,
        "incident_summary": evidence.incident.description,
        "evidence": evidence,
    }


def test_human_approval_checkpoint_interrupts_and_resumes():
    graph = build_investigation_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "approval-test-1"}}

    paused = graph.invoke(_initial_state(), config=config)

    assert paused["investigation_status"] == "awaiting_human_approval"
    assert paused["approval_required"] is True
    assert paused["approval_status"] == "pending"
    snapshot = graph.get_state(config)
    assert snapshot.interrupts

    completed = graph.invoke(
        Command(resume={"approved": True, "reviewer": "operator-1"}),
        config=config,
    )

    assert completed["approval_status"] == "approved"
    assert completed["approval_required"] is False
    assert completed["investigation_status"] == "approved_for_execution"


def test_human_rejection_resumes_to_blocked_state():
    graph = build_investigation_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "approval-test-2"}}

    graph.invoke(_initial_state(), config=config)
    blocked = graph.invoke(
        Command(resume={"approved": False, "reviewer": "operator-1"}),
        config=config,
    )

    assert blocked["approval_status"] == "rejected"
    assert blocked["approval_required"] is False
    assert blocked["investigation_status"] == "blocked"


def test_invalid_approval_reprompts_and_valid_retry_can_reject():
    graph = build_investigation_graph(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "approval-test-invalid"}}
    graph.invoke(_initial_state(), config=config)
    for response in (
        {"approved": True, "reviewer": " "},
        {"approved": "yes", "reviewer": "operator-1"},
    ):
        paused = graph.invoke(Command(resume=response), config=config)
        snapshot = graph.get_state(config)
        assert paused["approval_status"] == "pending"
        assert paused["approval_required"] is True
        assert paused["investigation_status"] == "awaiting_human_approval"
        assert paused["approval_validation_error"]
        assert snapshot.interrupts
        assert "human_approval" in snapshot.next

    rejected = graph.invoke(
        Command(resume={"approved": False, "reviewer": "operator-1"}),
        config=config,
    )
    assert rejected["approval_status"] == "rejected"
    assert rejected["approval_required"] is False
    assert rejected["approval_validation_error"] is None
    assert rejected["investigation_status"] == "blocked"
    assert not graph.get_state(config).interrupts
