"""Local API contracts for the current Redshift investigation flow."""
import importlib
import pytest
from fastapi import HTTPException
from langgraph.checkpoint.memory import MemorySaver
from graph.investigation import build_investigation_graph

@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("SENTINELOPS_CHECKPOINT_BACKEND", "memory")
    monkeypatch.setenv("SENTINELOPS_RAG_ENABLED", "false")
    module = importlib.import_module("app.api")
    checkpoint = MemorySaver()
    monkeypatch.setattr(module, "_CHECKPOINTER", checkpoint)
    monkeypatch.setattr(module, "_GRAPH", build_investigation_graph(checkpointer=checkpoint))
    return module

def test_health_and_catalog(api):
    assert api.health() == {"status": "ok"}
    assert api.dashboard().path.name == "index.html"
    incidents = api.list_incidents()
    assert len(incidents) == 12
    assert all(item["service"] == "amazon-redshift" for item in incidents)

def test_investigation_persistence_and_deletion(api):
    request = api.InvestigationRequest(incident_id="RS-001")
    result = api.investigate(request)
    assert result.root_cause.hypothesis_id == "RSH1"
    assert result.safety_decision.decision == "blocked"
    assert result.approval_required is True
    assert result.status == "awaiting_human_approval"
    assert result.evidence and result.hypotheses
    assert api.get_incident("RS-001").incident_id == "RS-001"
    with pytest.raises(HTTPException) as exc:
        api.investigate(request)
    assert exc.value.status_code == 409
    assert api.delete_incident("RS-001")["status"] == "deleted"
    with pytest.raises(HTTPException) as exc:
        api.get_incident("RS-001")
    assert exc.value.status_code == 404

def test_invalid_incident_and_approval_guard(api):
    with pytest.raises(HTTPException) as exc:
        api.investigate(api.InvestigationRequest(incident_id="INC-001"))
    assert exc.value.status_code == 404
    api.investigate(api.InvestigationRequest(incident_id="RS-001"))
    approved = api.approve_investigation("RS-001", api.ApprovalRequest(approved=True, reviewer="operator"))
    assert approved.status == "approved_for_handoff"
    with pytest.raises(HTTPException) as exc:
        api.approve_investigation("RS-001", api.ApprovalRequest(approved=True, reviewer="operator"))
    assert exc.value.status_code == 409


def test_rs002_requires_human_approval(api):
    result = api.investigate(api.InvestigationRequest(incident_id="RS-002"))
    assert result.root_cause.hypothesis_id == "RSH2"
    assert result.root_cause.temporal_support
    assert result.root_cause.causal_support
    assert result.root_cause.recovery_support
    assert result.safety_decision.decision == "review_required"
    assert result.status == "awaiting_human_approval"
    assert result.approval_required is True
    approved = api.approve_investigation(
        "RS-002", api.ApprovalRequest(approved=True, reviewer="demo-operator")
    )
    assert approved.status == "approved_for_handoff"
    assert approved.approval_status == "approved"
    assert approved.approval_required is False


def test_rs006_low_risk_still_requires_approval(api):
    result = api.investigate(api.InvestigationRequest(incident_id="RS-006"))
    assert result.root_cause.hypothesis_id == "RSH6"
    assert result.root_cause.temporal_support
    assert result.root_cause.causal_support
    assert result.root_cause.recovery_support
    assert result.recovery_plan.readiness == "ready_for_review"
    assert all(step.risk == "low" and not step.requires_approval for step in result.recovery_plan.steps)
    assert result.safety_decision.decision == "no_approval_needed"
    assert result.status == "awaiting_human_approval"
    assert result.approval_required is True
    assert result.approval_status == "pending"
    assert any(item.evidence_type == "recovery" for item in result.evidence)


def test_runtime_rag_provenance_survives_checkpoint(api, monkeypatch):
    from rag.redshift_runtime import AdaptiveRedshiftRetriever
    from rag.retrieval import RetrievalResult

    class Dense:
        def retrieve(self, query, *, top_k):
            return [RetrievalResult("General WLM guidance", "runbooks/wlm.md",
                                    "runbook", "wlm-1", .9, {})]

    class Cross:
        def predict(self, pairs):
            return [3.0]

    monkeypatch.setattr(api, "_get_knowledge_retriever",
                        lambda: AdaptiveRedshiftRetriever(Dense(), Cross()))
    result = api.investigate(api.InvestigationRequest(incident_id="RS-001"))
    evidence = [e for e in result.evidence if e.evidence_type == "knowledge"]
    assert len(evidence) == 1
    assert evidence[0].retrieval_provenance["policy"] == "redshift-adaptive-v1"
    persisted = api.get_incident("RS-001")
    assert any(e.retrieval_provenance == evidence[0].retrieval_provenance
               for e in persisted.evidence)
    assert result.approval_required is True
    assert result.safety_decision is not None
