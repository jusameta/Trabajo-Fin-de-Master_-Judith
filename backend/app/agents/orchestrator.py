"""
Agent A — Orquestrador de triatge i enrutament.

Implementa el patró ReAct (Reason → Act → Observe) via LangGraph.
Gestiona l'estat de cada expedient i delega als agents especialitzats.
"""
from __future__ import annotations

import logging
import os
from typing import Annotated, TypedDict

from langchain_anthropic import ChatAnthropic
# from langchain_google_genai import ChatGoogleGenerativeAI  # alternativa temporal sin créditos Claude
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from app.tools.claim_tools import AGENT_TOOLS
from app.db.models import ClaimStatus
from app.agents.agent_bc import agent_bc_node  # rama feature/agent-bc: B+C fusionados

logger = logging.getLogger(__name__)

MOCK_LLM = os.getenv("MOCK_LLM", "false").lower() == "true"


# ── State ──────────────────────────────────────────────────────────────────

class ClaimState(TypedDict):
    claim_id: str
    messages: Annotated[list[BaseMessage], add_messages]
    status: ClaimStatus
    extracted_data: dict
    policy_check: dict | None
    decision: str | None
    hitl_required: bool
    # Agent B
    submitted_docs: list[str]
    doc_validation: dict | None
    agent_b_next_action: str | None


# ── LLM ────────────────────────────────────────────────────────────────────

def _build_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        temperature=0,
    ).bind_tools(AGENT_TOOLS)
# def _build_llm():  # alternativa Gemini (sin créditos Claude)
#     return ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0).bind_tools(AGENT_TOOLS)


# ── Nodes ──────────────────────────────────────────────────────────────────

def triage_node(state: ClaimState) -> dict:
    """
    Analitza la reclamació entrant i decideix el primer agent a activar.
    En modo MOCK_LLM enruta directamente a agent_b sin llamar a la API.
    """
    if MOCK_LLM:
        logger.info("Triage (mock): enrutando directamente a agent_b")
        mock_response = AIMessage(
            content="",
            tool_calls=[{
                "name": "validate_documents",
                "args": {"claim_id": state["claim_id"], "doc_types": []},
                "id": "mock_tool_call_1",
                "type": "tool_call",
            }],
        )
        return {"messages": [mock_response]}

    llm = _build_llm()
    system = (
        "Ets l'Agent A — Orquestrador del sistema Smart-Claims de Seguros Pepín. "
        "El teu rol és analitzar cada reclamació entrant i decidir quin agent "
        "especialitzat ha d'intervenir primer. Raona pas a pas (Chain of Thought) "
        "abans d'actuar. Sempre justifica la decisió d'enrutament."
    )
    response = llm.invoke([
        {"role": "system", "content": system},
        *state["messages"],
    ])
    return {"messages": [response]}


def route_after_triage(state: ClaimState) -> str:
    """Router: decideix el proper node basant-se en les tool_calls."""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        tool_name = last.tool_calls[0]["name"]
        routing_map = {
            "validate_documents": "agent_bc",  # B+C fusionados en esta rama
            "check_policy":       "agent_d",
            "resolve_claim":      "agent_e",
            "check_fraud":        "agent_g",
        }
        return routing_map.get(tool_name, END)
    return END


def hitl_node(state: ClaimState) -> dict:
    """
    Human-in-the-Loop: pausa el flux per a revisió humana.
    Activat quan l'import supera el llindar o la confiança és baixa.
    """
    logger.info("HITL activat per l'expedient %s", state["claim_id"])
    return {
        "hitl_required": True,
        "status": ClaimStatus.PENDING_REVIEW,
    }


# ── Graph ──────────────────────────────────────────────────────────────────

def build_orchestrator() -> StateGraph:
    graph = StateGraph(ClaimState)

    graph.add_node("triage",    triage_node)
    graph.add_node("hitl",      hitl_node)

    # rama feature/agent-bc: agent_bc reemplaza agent_b + agent_c
    graph.add_node("agent_bc",  agent_bc_node)
    graph.add_node("agent_d",   _stub("agent_d"))
    graph.add_node("agent_e",   _stub("agent_e"))
    graph.add_node("agent_g",   _stub("agent_g"))

    graph.set_entry_point("triage")
    graph.add_conditional_edges("triage",    route_after_triage)
    graph.add_conditional_edges("agent_bc",  route_after_agent_bc)

    return graph.compile()


def route_after_agent_bc(state: ClaimState) -> str:
    """Router: decide el siguiente nodo tras la validación completa del Agente BC."""
    return {
        "PROCEED_TO_RESOLUTION": "agent_d",   # docs validados → verificación cobertura (Agent D)
        "REQUEST_MORE_INFO":     END,
        "STOP_COMPLIANCE_FLAG":  END,
        "ESCALATE_HITL":         "hitl",
    }.get(state.get("agent_b_next_action"), END)


def _stub(name: str):
    """Stub temporal fins que cada agent estigui implementat."""
    def _node(state: ClaimState) -> dict:
        logger.debug("Agent %s stub cridat per %s", name, state["claim_id"])
        return {}
    _node.__name__ = name
    return _node


# ── Public API ─────────────────────────────────────────────────────────────

orchestrator = build_orchestrator()


async def process_claim(
    claim_id: str,
    claim_text: str,
    claim_context: dict | None = None,
) -> ClaimState:
    """
    Punto de entrada público: recibe una reclamación y ejecuta el grafo de agentes.

    Args:
        claim_id: Identificador único del expediente.
        claim_text: Texto de la reclamación (correo, formulario web, WhatsApp, etc.).
        claim_context: Datos del cliente y metadatos de adjuntos (client_id, amounts,
                       reclamante_es_propietario, vehiculo_bajo_financiamiento, etc.).

    Returns:
        Estado final del grafo con la decisión y el razonamiento CoT.
    """
    initial_state: ClaimState = {
        "claim_id": claim_id,
        "messages": [HumanMessage(content=claim_text)],
        "status": ClaimStatus.OPEN,
        "extracted_data": claim_context or {},
        "policy_check": None,
        "decision": None,
        "hitl_required": False,
        "submitted_docs": [],
        "doc_validation": None,
        "agent_b_next_action": None,
    }
    return await orchestrator.ainvoke(initial_state)
