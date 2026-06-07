"""
Agent B — Validación Documental (SP-PCS-009.1, Daños Propios).

Flujo híbrido (MVP — Entrega 2):
  1. LLM extrae qué doc_ids menciona/adjunta el cliente en su mensaje de texto libre.
  2. Python determinista cruza los doc_ids contra el checklist JSON.
  3. Tool check_fraud (Agent G) como filtro temprano OFAC/fraude.
  4. LLM genera el Chain-of-Thought visible (reasoning) para trazabilidad.
  5. Si faltan documentos → request_more_info al cliente.
  6. log_decision siempre.

─────────────────────────────────────────────────────────────────────────────
ARQUITECTURA COMPLETA (pendiente Entrega 3 — integración con Agent C):

El MVP actual solo realiza el PASO 1 de validación: comprobar si el cliente
DECLARA haber adjuntado los documentos requeridos (basándose en su texto y
los nombres de archivo).

La arquitectura completa require DOS pasos:

  PASO 1 — Presencia (implementado):
    Agent B lee el email + nombres de adjuntos y verifica que el cliente
    ha aportado el conjunto documental completo según el checklist.
    Resultado: next_action = PROCEED_TO_AGENT_C (si están todos presentes).

  PASO 2 — Validación de contenido (pendiente, requiere Agent C):
    Agent C lee el CONTENIDO REAL de cada adjunto con visión multimodal (VLM).
    "foto1.jpg" no es válido por su nombre; es válido si la imagen muestra
    daños en el vehículo del expediente.
    Agent B recibe los resultados de Agent C y valida que cada documento
    ES lo que dice ser (no solo que existe).
    Esto elimina el fraude documental (ej. mandar una foto cualquiera como
    "foto de daños").

  Todos los documentos con deriva_a_agente_C=true en el checklist JSON deben
  pasar por Agent C antes de que Agent B pueda completar su validación final.

En la Entrega 3, agent_b_node() debe esperar el resultado de Agent C y
ejecutar la fase de validación cruzada antes de emitir is_valid=True.
─────────────────────────────────────────────────────────────────────────────
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_anthropic import ChatAnthropic
# from langchain_google_genai import ChatGoogleGenerativeAI  # alternativa temporal sin créditos Claude

from app.db.models import ClaimStatus
from app.tools.claim_tools import check_fraud, log_decision, query_arnes, request_more_info

if TYPE_CHECKING:
    from app.agents.orchestrator import ClaimState

logger = logging.getLogger(__name__)

# Si MOCK_LLM=true en el entorno, no se hacen llamadas reales a la API
MOCK_LLM = os.getenv("MOCK_LLM", "false").lower() == "true"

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
# def _build_llm():  # alternativa Gemini (sin créditos Claude)
#     return ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)


# ── Paso 1: Extracción de doc_ids desde texto libre ────────────────────────

def _extract_docs_from_text(
    claim_text: str,
    attachment_metadata: list[str],
) -> list[str]:
    """
    El LLM lee el mensaje del cliente y los nombres de adjuntos,
    y devuelve la lista de doc_ids del checklist que identifica como presentes.
    En modo MOCK_LLM usa mapeo por palabras clave sin llamar a la API.
    """
    if MOCK_LLM:
        return _extract_docs_mock(claim_text, attachment_metadata)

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
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw)
        return [str(d) for d in result.get("doc_ids", [])]
    except (json.JSONDecodeError, AttributeError):
        logger.warning("Agent B: no se pudo parsear la respuesta del LLM, devolviendo lista vacía")
        return []


def _extract_docs_mock(claim_text: str, attachment_metadata: list[str]) -> list[str]:
    """Extracción de doc_ids por palabras clave. Usado cuando MOCK_LLM=true."""
    keywords = {
        "acta_policial":        ["acta policial", "acta.pdf", "policial"],
        "aviso_accidente":      ["aviso de accidente", "aviso_accidente", "aviso.pdf", "pepin-frm"],
        "licencia_conducir":    ["carnet de conducir", "carnet.jpg", "licencia", "carnet"],
        "matricula":            ["matricula", "matricula.pdf"],
        "cedula_propietario":   ["cedula", "cedula.pdf", "cédula"],
        "cotizacion_reparacion":["cotizacion", "cotizacion.pdf", "presupuesto", "taller"],
        "fotos_danos":          ["fotos", "foto", ".jpg", ".jpeg", "foto1", "danos"],
        "acto_venta_notarizado":["acto de venta", "notarizado"],
        "certificacion_financiera": ["certificacion financiera", "financiera"],
    }
    texto = (claim_text + " " + " ".join(attachment_metadata)).lower()
    encontrados = []
    for doc_id, palabras in keywords.items():
        if any(p in texto for p in palabras):
            encontrados.append(doc_id)
    logger.info("Agent B (mock): docs identificados → %s", encontrados)
    return encontrados


# ── Paso 2: Validación determinista contra el checklist ───────────────────

def _run_deterministic_validation(
    extracted_doc_ids: list[str],
    reclamante_es_propietario: bool | None,
    vehiculo_bajo_financiamiento: bool | None,
    arnes_result: dict | None = None,
) -> dict:
    """
    Cruza los doc_ids extraídos contra obligatorios y condicionales del checklist,
    e integra los resultados de ArNes (poliza_vigente, prima_pagada, etc.) si están disponibles.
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

    # Validaciones de datos — ArNes si disponible, "unknown" si no hay respuesta
    if arnes_result and arnes_result.get("found"):
        data_validation = arnes_result["validaciones"]
    else:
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
        "arnes_found": arnes_result.get("found", False) if arnes_result else False,
        "arnes_poliza": arnes_result.get("numero_poliza") if arnes_result else None,
    }


# ── Paso 3: Generación del CoT reasoning ──────────────────────────────────

def _generate_cot_reasoning(
    claim_id: str,
    extracted_docs: list[str],
    det_result: dict,
    fraud_result: dict,
    claim_text: str,
    arnes_result: dict | None = None,
) -> str:
    """
    El LLM genera el Chain-of-Thought visible que justifica la decisión del Agente B.
    Este reasoning queda almacenado en AgentDecision para trazabilidad y demo.
    En modo MOCK_LLM devuelve un texto generado sin llamar a la API.
    """
    if MOCK_LLM:
        next_action = det_result.get("next_action", "?")
        missing = det_result.get("missing_docs", [])
        pending = det_result.get("pending_conditional", [])
        arnes_poliza = det_result.get("arnes_poliza", "N/A")
        arnes_found = det_result.get("arnes_found", False)
        dv = det_result.get("data_validation", {})
        arnes_fails = [k for k, v in dv.items() if v == "fail"]
        return (
            f"[MOCK CoT] Expediente {claim_id}. "
            f"Documentos identificados: {extracted_docs}. "
            f"Documentos faltantes: {missing}. "
            f"Condicionales pendientes: {pending}. "
            f"ArNes: {'póliza ' + str(arnes_poliza) + ' consultada' if arnes_found else 'cliente no encontrado en ArNes'}. "
            f"Validaciones ArNes fallidas: {arnes_fails if arnes_fails else 'ninguna'}. "
            f"Cribado fraude: risk_score={fraud_result.get('risk_score', 0):.3f}, flagged={fraud_result.get('is_flagged', False)}. "
            f"Recomendación: {next_action}."
        )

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

    arnes_ctx = ""
    if arnes_result and arnes_result.get("found"):
        arnes_ctx = (
            f"\nConsulta ArNes — Póliza {arnes_result.get('numero_poliza')}:\n"
            f"  Cobertura restante: {arnes_result.get('cobertura_restante_euros', 'N/A')} €\n"
            f"  Deducible aplicable: {arnes_result.get('deducible_euros', 'N/A')} €\n"
        )

    context = (
        f"Expediente: {claim_id}\n\n"
        f"Documentos identificados en el mensaje: {extracted_docs}\n\n"
        f"Resultado validación documental + ArNes:\n{json.dumps(det_result, ensure_ascii=False, indent=2)}\n"
        f"{arnes_ctx}\n"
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

    # ── Paso 1b: Consultar ArNes (sistema core asegurador) ─────────────────
    incident_date = extracted_data.get("incident_date") or datetime.now().strftime("%Y-%m-%d")
    arnes_result = query_arnes.invoke({
        "claim_id": claim_id,
        "client_id": client_id,
        "incident_date": incident_date,
    })
    logger.info(
        "Agent B: ArNes consultado — póliza=%s, vigente=%s",
        arnes_result.get("numero_poliza"),
        arnes_result.get("validaciones", {}).get("poliza_vigente"),
    )

    # ── Paso 2: Validación determinista ───────────────────────────────────
    det_result = _run_deterministic_validation(
        extracted_doc_ids=extracted_docs,
        reclamante_es_propietario=reclamante_es_propietario,
        vehiculo_bajo_financiamiento=vehiculo_bajo_financiamiento,
        arnes_result=arnes_result,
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
    # NOTA ARQUITECTÓNICA (Entrega 3):
    # PROCEED_TO_AGENT_C significa "los documentos están presentes según el cliente".
    # NO significa que los documentos sean válidos en contenido.
    # Agent C debe leer cada adjunto con VLM y devolver su clasificación real.
    # Después, Agent B debe ejecutar una segunda pasada de validación cruzada
    # antes de emitir un is_valid=True definitivo.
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
        arnes_result=arnes_result,
    )

    # ── Paso 6: Construir salida estructurada ─────────────────────────────
    doc_validation = {
        "is_valid": det_result["is_valid"],
        "missing_docs": det_result["missing_docs"],
        "pending_conditional": det_result["pending_conditional"],
        "data_validation": det_result["data_validation"],
        "arnes_poliza": det_result.get("arnes_poliza"),
        "arnes_found": det_result.get("arnes_found", False),
        "arnes_cobertura_restante_euros": arnes_result.get("cobertura_restante_euros"),
        "arnes_deducible_euros": arnes_result.get("deducible_euros"),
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
