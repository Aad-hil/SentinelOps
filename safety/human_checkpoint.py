from langgraph.types import interrupt

from graph.state import InvestigationState
from safety.approval import record_human_approval


def run_human_approval_checkpoint(
    state: InvestigationState,
) -> dict:
    """Pause for operator approval and explicitly route the decision."""
    if not state.get("approval_required"):
        return {}

    decision = interrupt(
        {
            "type": "recovery_approval",
            "incident_id": state.get("incident_id"),
            "message": "SentinelOps is requesting human approval for the proposed recovery plan.",
            "decision": (
                state["safety_decision"].decision
                if state.get("safety_decision") is not None
                else None
            ),
            "risk_level": (
                state["safety_decision"].risk_level
                if state.get("safety_decision") is not None
                else None
            ),
            "recovery_plan": state.get("recovery_plan"),
            "instructions": "Resume with {'approved': true|false, 'reviewer': '<name>'}.",
            "validation_error": state.get("approval_validation_error"),
        }
    )

    # Return an error update and let the graph route to a fresh interrupt.
    # Throwing here can leave a failed checkpoint that is no longer scheduled.
    if not isinstance(decision, dict):
        return {"approval_validation_error": "Human approval response must be a dictionary."}

    approved = decision.get("approved")
    reviewer = decision.get("reviewer")
    if not isinstance(approved, bool):
        return {"approval_validation_error": "A boolean approved value is required."}
    if not isinstance(reviewer, str) or not reviewer.strip():
        return {"approval_validation_error": "A nonblank reviewer is required."}

    update = record_human_approval(
        state,
        approved=approved,
        reviewer=reviewer,
    )
    return {**update, "approval_validation_error": None}
