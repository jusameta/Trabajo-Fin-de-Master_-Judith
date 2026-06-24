"""
Agent A — Orquestador central (hub de comunicación entre agentes).

Patrón: el orquestador es el ÚNICO punto de comunicación entre agentes.
Ningún agente habla directamente con otro; todo pasa por aquí.

Flujo con imágenes:
  triage → agent_b (Fase 1: texto + ArNes)
         → [si images_pending] → agent_c (lectura de imágenes)
                               → agent_b (Fase 2: validación completa)
         → [si no hay imágenes] → validación completa directa → END

Implementa el patrón ReAct (Reason → Act → Observe) via LangGraph.
"""
from __future__ import annotations

import logging
import os
from typing import Annotated, TypedDict

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from app.tools.claim_tools import AGENT_TOOLS
from app.db.models import ClaimStatus
from app.agents.agent_b import agent_b_node

logger = logging.getLogger(__name__)

_MOCK_LLM = os.getenv("MOCK_LLM", "false").lower() in ("true", "1", "yes")


#      State compartido entre todos los agentes               

class ClaimState(TypedDict):
    claim_id: str
    messages: Annotated[list[BaseMessage], add_messages]
    status: ClaimStatus
    extracted_data: dict
    policy_check: dict | None
    decision: str | None
    hitl_required: bool
    # Agent B — validación documental
    submitted_docs: list[str]
    doc_validation: dict | None
    agent_b_next_action: str | None
    arnes_result: dict | None
    # Agent B ↔ Agent C — procesamiento de imágenes via orquestador
    images_pending: list[str]       # B detecta imágenes → orquestador envía a C
    image_descriptions: dict | None  # C devuelve descripciones → orquestador envía a B


#      LLM del orquestador           

def _build_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        max_output_tokens=2048,
        temperature=0,
    ).bind_tools(AGENT_TOOLS)


#      Nodo triage           

def triage_node(state: ClaimState) -> dict:
    """Analiza la reclamación entrante y decide el primer agente a activar."""
    if _MOCK_LLM:
        # En modo mock: siempre ir directamente a validación documental
        return {}

    llm = _build_llm()
    system = (
        "Eres el Agente A — Orquestador del sistema Smart-Claims de Seguros Pepín. "
        "Tu rol es analizar cada reclamación entrante y decidir qué agente especializado "
        "debe intervenir primero. Para reclamaciones de daños propios, llama a la tool "
        "'validate_documents' para iniciar la validación documental. "
        "Razona paso a paso antes de actuar."
    )
    response = llm.invoke([
        {"role": "system", "content": system},
        *state["messages"],
    ])
    return {"messages": [response]}


def route_after_triage(state: ClaimState) -> str:
    """
    Router post-triage. En mock o sin tool_call → agent_b por defecto.
    Con LLM real: el modelo decide llamando a una tool de enrutamiento.
    """
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        routing_map = {
            "validate_documents": "agent_b",
            "check_policy":       "agent_d",
            "check_fraud":        "agent_g",
        }
        return routing_map.get(last.tool_calls[0]["name"], "agent_b")
    return "agent_b"


#      Nodo HITL               

def hitl_node(state: ClaimState) -> dict:
    """Human-in-the-Loop: pausa el flujo para revisión humana."""
    logger.info("HITL activado — expediente %s", state["claim_id"])
    return {
        "hitl_required": True,
        "status": ClaimStatus.PENDING_REVIEW,
    }


#      Routing post-Agent B            

def route_after_agent_b(state: ClaimState) -> str:
    """
    Decide el siguiente nodo después de que B termine.

    · Si B detectó imágenes (images_pending) → orquestador envía a C.
    · Si B emitió veredicto final → END / hitl según next_action.
    """
    if state.get("images_pending"):
        logger.debug("Orquestador: images_pending detectado → agent_c")
        return "agent_c"

    return {
        "PROCEED_TO_RESOLUTION": END,
        "REQUEST_MORE_INFO":     END,
        "STOP_COMPLIANCE_FLAG":  END,
        "ESCALATE_HITL":         "hitl",
    }.get(state.get("agent_b_next_action"), END)


#      Routing post-Agent C            

def route_after_agent_c(state: ClaimState) -> str:
    """C siempre devuelve el control a B (Fase 2) para validación completa."""
    logger.debug("Orquestador: Agent C completado → agent_b Fase 2")
    return "agent_b"


#      Stubs para agentes pendientes de implementación                

def _stub(name: str):
    def _node(state: ClaimState) -> dict:
        logger.debug("Agente %s (stub) invocado — expediente %s", name, state["claim_id"])
        if name == "agent_c":
            # El stub de C debe limpiar images_pending y fijar image_descriptions={}
            # para que B pueda continuar a la Fase 2 sin quedarse en bucle.
            return {"image_descriptions": {}, "images_pending": []}
        return {}
    _node.__name__ = name
    return _node


#      Construcción del grafo        

def build_orchestrator() -> StateGraph:
    graph = StateGraph(ClaimState)

    graph.add_node("triage",  triage_node)
    graph.add_node("hitl",    hitl_node)
    graph.add_node("agent_b", agent_b_node)

    # Agent C: stub hasta que el equipo lo implemente.
    # El routing B→C→B ya está configurado; solo hay que reemplazar el stub.
    graph.add_node("agent_c", _stub("agent_c"))
    graph.add_node("agent_d", _stub("agent_d"))
    graph.add_node("agent_e", _stub("agent_e"))
    graph.add_node("agent_g", _stub("agent_g"))

    graph.set_entry_point("triage")
    graph.add_conditional_edges("triage",   route_after_triage)
    graph.add_conditional_edges("agent_b",  route_after_agent_b)
    graph.add_conditional_edges("agent_c",  route_after_agent_c)

    return graph.compile()


orchestrator = build_orchestrator()


#      API pública           

async def process_claim(
    claim_id: str,
    claim_text: str,
    claim_context: dict | None = None,
) -> ClaimState:
    """
    Punto de entrada: recibe una reclamación y ejecuta el grafo de agentes.

    Args:
        claim_id: Identificador único del expediente.
        claim_text: Texto de la reclamación (correo, WhatsApp, formulario web...).
        claim_context: Metadatos del cliente y del siniestro (client_id, amounts,
                       incident_date, attachment_metadata, etc.).

    Returns:
        Estado final del grafo con decisión y razonamiento CoT.
    """
    initial_state: ClaimState = {
        "claim_id":             claim_id,
        "messages":             [HumanMessage(content=claim_text)],
        "status":               ClaimStatus.OPEN,
        "extracted_data":       claim_context or {},
        "policy_check":         None,
        "decision":             None,
        "hitl_required":        False,
        "submitted_docs":       [],
        "doc_validation":       None,
        "agent_b_next_action":  None,
        "arnes_result":         None,
        "images_pending":       [],
        "image_descriptions":   None,
    }
    return await orchestrator.ainvoke(initial_state)
