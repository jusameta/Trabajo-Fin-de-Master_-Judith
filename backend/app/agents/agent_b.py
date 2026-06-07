"""
Agent B — Validación Documental (SP-PCS-009.1, Daños Propios).

Flujo híbrido:
  1. LLM extrae qué doc_ids menciona/adjunta el cliente en su mensaje de texto libre.
  2. Python determinista cruza los doc_ids contra el checklist JSON.
  3. Tool check_fraud (Agent G) como filtro temprano OFAC/fraude.
  4. LLM genera el Chain-of-Thought visible (reasoning) para trazabilidad.
  5. Si faltan documentos → request_more_info al cliente.
  6. log_decision siempre.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_anthropic import ChatAnthropic

from app.db.models import ClaimStatus
from app.tools.claim_tools import check_fraud, log_decision, request_more_info

if TYPE_CHECKING:
    from app.agents.orchestrator import ClaimState

logger = logging.getLogger(__name__)

# ── Checklist (cargado una vez al importar el módulo) ──────────────────────

_CHECKLIST_PATH = Path(__file__).parent.parent.parent / "data" / "checklist_danos_propios.json"

def _load_checklist() -> dict:
    with _CHECKLIST_PATH.open(encoding="utf-8") as f:
        return json.load(f)

_CHECKLIST: dict = _load_checklist()


# ── LLM ────────────────────────────────────────────────────────────────────

def _build_llm() -> ChatAnthropic:
    return ChatAnthropic(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        temperature=0,
    )


# ── Paso 1: Extracción de doc_ids desde texto libre ────────────────────────

def _extract_docs_from_text(
    claim_text: str,
    attachment_metadata: list[str],
) -> list[str]:
    """
    El LLM lee el mensaje del cliente y los nombres de adjuntos,
    y devuelve la lista de doc_ids del checklist que identifica como presentes.
    """
    checklist_ids = json.dumps(
        {d["id"]: d["nombre"] for d in _CHECKLIST["documentos_obligatorios"] + _CHECKLIST["documentos_condicionales"]},
        ensure_ascii=False,
        indent=2,
    )

    system = (
        "Eres el Agente B de Seguros Pepín, especializado en validación documental. "
        "Tu tarea es identificar qué documentos del checklist ha aportado el cliente "
        "basándote en su mensaje de texto y los nombres de archivos adjuntos. "
        "Responde ÚNICAMENTE con un objeto JSON con una clave 'doc_ids' que contenga "
        "una lista de los IDs de documentos identificados. "
        "No incluyas documentos que no estén claramente mencionados o adjuntos. "
        "Sé conservador: si hay duda, no lo incluyas.\n\n"
        f"IDs válidos y sus nombres:\n{checklist_ids}"
    )

    user_content = (
        f"Mensaje del cliente:\n{claim_text}\n\n"
        f"Archivos adjuntos: {attachment_metadata if attachment_metadata else '(ninguno)'}"
    )

    llm = _build_llm()
    response = llm.invoke([
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ])

    try:
        raw = response.content.strip()
        # Extraer bloque JSON si viene envuelto en markdown
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw)
        return [str(d) for d in result.get("doc_ids", [])]
    except (json.JSONDecodeError, AttributeError):
        logger.warning("Agent B: no se pudo parsear la respuesta del LLM, devolviendo lista vacía")
        return []


# ── Paso 2: Validación determinista contra el checklist ───────────────────

def _run_deterministic_validation(
    extracted_doc_ids: list[str],
    reclamante_es_propietario: bool | None,
    vehiculo_bajo_financiamiento: bool | None,
) -> dict:
    """
    Cruza los doc_ids extraídos contra los obligatorios y condicionales del checklist.
    Las validaciones de datos (ArNes) quedan como 'unknown' hasta que se implemente el mock.
    """
    aportados = set(extracted_doc_ids)

    # Documentos obligatorios
    obligatorios = {d["id"] for d in _CHECKLIST["documentos_obligatorios"]}
    missing_obligatorios = list(obligatorios - aportados)

    # Documentos condicionales
    missing_condicionales: list[str] = []
    pending_conditional: list[str] = []

    for doc in _CHECKLIST["documentos_condicionales"]:
        cond = doc["condicion"]
        campo = cond["campo"]
        valor_esperado = cond["valor"]

        if campo == "reclamante_es_propietario":
            if reclamante_es_propietario is None:
                pending_conditional.append(doc["id"])
            elif reclamante_es_propietario == valor_esperado:
                if doc["id"] not in aportados:
                    missing_condicionales.append(doc["id"])

        elif campo == "vehiculo_bajo_financiamiento":
            if vehiculo_bajo_financiamiento is None:
                pending_conditional.append(doc["id"])
            elif vehiculo_bajo_financiamiento == valor_esperado:
                if doc["id"] not in aportados:
                    missing_condicionales.append(doc["id"])

    # Validaciones de datos (ArNes pendiente de implementar)
    data_validation = {v["id"]: "unknown" for v in _CHECKLIST["validaciones_datos"]}

    missing_docs = missing_obligatorios + missing_condicionales
    is_valid = (
        len(missing_docs) == 0
        and len(pending_conditional) == 0
        and not any(v == "fail" for v in data_validation.values())
    )

    return {
        "is_valid": is_valid,
        "missing_docs": missing_docs,
        "pending_conditional": pending_conditional,
        "data_validation": data_validation,
    }


# ── Paso 3: Generación del CoT reasoning ──────────────────────────────────

def _generate_cot_reasoning(
    claim_id: str,
    extracted_docs: list[str],
    det_result: dict,
    fraud_result: dict,
    claim_text: str,
) -> str:
    """
    El LLM genera el Chain-of-Thought visible que justifica la decisión del Agente B.
    Este reasoning queda almacenado en AgentDecision para trazabilidad y demo.
    """
    system = (
        "Eres el Agente B de Seguros Pepín, especializado en validación documental "
        "de reclamaciones de daños propios (SP-PCS-009.1). "
        "Recibes los resultados de la validación ya procesada y debes generar "
        "un razonamiento paso a paso (Chain of Thought) claro y formal que explique: "
        "1) qué documentos identificaste en el mensaje del cliente, "
        "2) qué documentos faltan o están pendientes de confirmar, "
        "3) el resultado del cribado de cumplimiento, "
        "4) la recomendación final con justificación. "
        "Usa lenguaje formal. Sé específico con los IDs de documentos. "
        "Máximo 300 palabras."
    )

    context = (
        f"Expediente: {claim_id}\n\n"
        f"Documentos identificados en el mensaje: {extracted_docs}\n\n"
        f"Resultado validación documental:\n{json.dumps(det_result, ensure_ascii=False, indent=2)}\n\n"
        f"Resultado cribado fraude/cumplimiento:\n{json.dumps(fraud_result, ensure_ascii=False, indent=2)}\n\n"
        f"Fragmento del mensaje del cliente:\n{claim_text[:500]}"
    )

    llm = _build_llm()
    response = llm.invoke([
        {"role": "system", "content": system},
        {"role": "user", "content": context},
    ])
    return response.content


# ── Nodo LangGraph público ─────────────────────────────────────────────────

def agent_b_node(state: "ClaimState") -> dict:
    """
    Nodo LangGraph del Agente B — Validación Documental Híbrida.
    Implementa el proceso SP-PCS-009.1 para reclamaciones de daños propios.
    """
    claim_id = state["claim_id"]
    extracted_data = state.get("extracted_data", {})
    messages = state.get("messages", [])

    # Extraer el texto del cliente del último mensaje humano
    claim_text = ""
    for msg in reversed(messages):
        if hasattr(msg, "content") and msg.content:
            claim_text = msg.content
            break

    client_id = extracted_data.get("client_id", "UNKNOWN")
    amount = float(extracted_data.get("amount_requested") or 0.0)
    client_email = extracted_data.get("client_email", f"{client_id}@example.com")
    attachment_metadata = extracted_data.get("attachment_metadata", [])
    reclamante_es_propietario = extracted_data.get("reclamante_es_propietario")
    vehiculo_bajo_financiamiento = extracted_data.get("vehiculo_bajo_financiamiento")

    logger.info("Agent B iniciado — expediente %s", claim_id)

    # ── Paso 1: Extraer doc_ids del mensaje del cliente ────────────────────
    extracted_docs = _extract_docs_from_text(claim_text, attachment_metadata)
    logger.debug("Agent B: docs identificados %s", extracted_docs)

    # ── Paso 2: Validación determinista ───────────────────────────────────
    det_result = _run_deterministic_validation(
        extracted_doc_ids=extracted_docs,
        reclamante_es_propietario=reclamante_es_propietario,
        vehiculo_bajo_financiamiento=vehiculo_bajo_financiamiento,
    )

    # ── Paso 3: Filtro temprano de fraude/cumplimiento (Agent G) ──────────
    fraud_result = check_fraud.invoke({
        "claim_id": claim_id,
        "client_id": client_id,
        "amount": amount,
    })

    if fraud_result.get("is_flagged"):
        logger.warning("Agent B: expediente %s marcado por cumplimiento", claim_id)
        reasoning = (
            f"STOP_COMPLIANCE_FLAG: El cliente {client_id} ha sido marcado en el cribado "
            f"de cumplimiento (OFAC/listas restrictivas). "
            f"Risk score: {fraud_result['risk_score']}. "
            f"El flujo se detiene antes de invocar al Agente C."
        )
        log_decision.invoke({
            "claim_id": claim_id,
            "agent": "agent_b",
            "reasoning": reasoning,
            "action": "STOP_COMPLIANCE_FLAG",
        })
        return {
            "status": ClaimStatus.COMPLIANCE_FLAGGED,
            "doc_validation": {
                "is_valid": False,
                "missing_docs": [],
                "pending_conditional": [],
                "data_validation": {},
                "next_action": "STOP_COMPLIANCE_FLAG",
                "reasoning": reasoning,
            },
            "agent_b_next_action": "STOP_COMPLIANCE_FLAG",
            "decision": "Agent B: STOP_COMPLIANCE_FLAG",
        }

    # ── Paso 4: Decidir next_action ────────────────────────────────────────
    if det_result["is_valid"]:
        next_action = "PROCEED_TO_AGENT_C"
        new_status = ClaimStatus.EXTRACTING
    elif det_result["missing_docs"] or det_result["pending_conditional"]:
        next_action = "REQUEST_MORE_INFO"
        new_status = ClaimStatus.VALIDATING
    else:
        next_action = "ESCALATE_HITL"
        new_status = ClaimStatus.PENDING_REVIEW

    # ── Paso 5: Generar CoT reasoning ─────────────────────────────────────
    reasoning = _generate_cot_reasoning(
        claim_id=claim_id,
        extracted_docs=extracted_docs,
        det_result={**det_result, "next_action": next_action},
        fraud_result=fraud_result,
        claim_text=claim_text,
    )

    # ── Paso 6: Construir salida estructurada ─────────────────────────────
    doc_validation = {
        "is_valid": det_result["is_valid"],
        "missing_docs": det_result["missing_docs"],
        "pending_conditional": det_result["pending_conditional"],
        "data_validation": det_result["data_validation"],
        "next_action": next_action,
        "reasoning": reasoning,
    }

    # ── Paso 7: Solicitar información al cliente si falta algo ─────────────
    if next_action == "REQUEST_MORE_INFO":
        all_missing = det_result["missing_docs"] + det_result["pending_conditional"]
        request_more_info.invoke({
            "claim_id": claim_id,
            "missing_fields": all_missing,
            "client_email": client_email,
        })
        logger.info("Agent B: solicitando docs faltantes %s → %s", all_missing, client_email)

    # ── Paso 8: Registrar decisión ────────────────────────────────────────
    log_decision.invoke({
        "claim_id": claim_id,
        "agent": "agent_b",
        "reasoning": reasoning,
        "action": next_action,
    })

    logger.info("Agent B completado — expediente %s → %s", claim_id, next_action)

    return {
        "status": new_status,
        "doc_validation": doc_validation,
        "agent_b_next_action": next_action,
        "decision": f"Agent B: {next_action}",
    }
