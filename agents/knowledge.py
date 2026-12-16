from langchain_core.runnables import RunnableConfig

from graph.evidence import EvidenceItem
from graph.state import AgentFinding, InvestigationState, append_agent_evidence, append_finding
from tools.knowledge import search_knowledge


_RUNBOOK_HINTS = {
    "wlm": ("runbooks/wlm.md",),
    "queue": ("runbooks/wlm.md",),
    "query plan": ("runbooks/sql-plan.md",),
    "query-plan": ("runbooks/sql-plan.md",),
    "capacity": ("runbooks/capacity.md",),
    "copy": ("runbooks/copy.md",),
    "spectrum": ("runbooks/spectrum.md",),
    "statistics": ("runbooks/table-design.md",),
    "spill": ("runbooks/spill.md",),
    "authorization": ("runbooks/authorization.md",),
    "connectivity": ("runbooks/network.md",),
    "maintenance": ("runbooks/cluster-health.md",),
    "shared dataset": ("runbooks/data-sharing.md",),
    "unclassified": ("runbooks/unknown.md",),
}


def run_knowledge_agent(
    state: InvestigationState,
    config: RunnableConfig = None,
) -> dict:
    """Search current knowledge and publish historical incident context."""
    evidence = state["evidence"]
    retriever = state.get("knowledge_retriever")
    if retriever is None and config is not None:
        retriever = config.get("configurable", {}).get("knowledge_retriever")
    query = f"{evidence.incident.title}. {evidence.incident.description}"

    items: list[EvidenceItem] = []
    if retriever is not None:
        results = search_knowledge(retriever, query, top_k=5)
        sources = tuple(dict.fromkeys(result.source for result in results))
        for result in results:
            items.append(EvidenceItem(
                source=result.source,
                evidence_type="knowledge",
                observation=result.content,
                relevance=max(0.0, min(1.0, result.score)),
                agent="knowledge",
                retrieval_provenance=result.metadata.get("retrieval_provenance"),
            ))
        knowledge_confidence = 0.7 if results else 0.3
    else:
        lowered = query.lower()
        fallback: list[str] = []
        for keyword, hints in _RUNBOOK_HINTS.items():
            if keyword in lowered:
                fallback.extend(hints)
        sources = tuple(dict.fromkeys(fallback))
        for source in sources:
            items.append(EvidenceItem(
                source=source,
                evidence_type="knowledge_reference",
                observation=f"Relevant knowledge source selected: {source}",
                relevance=0.65,
                agent="knowledge",
            ))
        knowledge_confidence = 0.65 if sources else 0.35

    historical = list(state.get("historical_incidents", []))
    historical_context = tuple(
        f"{match.incident_id}: {match.title} (similarity={match.score:.3f})"
        for match in historical
    )
    summary = (
        "Knowledge Agent retrieved relevant knowledge sources: "
        + (", ".join(sources) if sources else "no matching sources")
    )
    if historical:
        summary += ". Historical incidents: " + "; ".join(historical_context)

    if results_provenance := next((item.retrieval_provenance for item in items
                                  if item.retrieval_provenance), None):
        summary += (f". Adaptive RAG retained {results_provenance['retained_count']} of "
                    f"{results_provenance['candidate_count']} candidate runbooks.")
    elif retriever is None:
        summary += ". Keyword references only; no vector retrieval."

    finding = AgentFinding(
        agent="knowledge",
        category="knowledge",
        summary=summary,
        evidence=sources + historical_context,
        confidence=knowledge_confidence,
    )
    result = append_finding(state, finding)
    result.update(append_agent_evidence(state, items))
    result["messages"] = list(state.get("messages", [])) + [
        (
            f"Knowledge Agent incorporated {len(historical)} relevant historical incidents."
            if historical
            else "Knowledge Agent found no relevant historical incidents."
        )
    ]
    return result
