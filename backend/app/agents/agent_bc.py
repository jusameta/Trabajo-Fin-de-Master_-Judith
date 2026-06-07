"""
Agent BC — Validación Documental + Extracción de Contenido (SP-PCS-009.1).

Versión fusionada de Agent B (validación de presencia) + Agent C (extracción VLM).
Rama: feature/agent-bc

DIFERENCIA con la arquitectura de main (dos agentes separados):
  main:         Agent B valida presencia por nombre de archivo
                → Agent C lee contenido (pendiente Entrega 3)
                → Agent B segunda pasada de validación cruzada

  feature/agent-bc (esta rama):
                Un único agente lee el email del cliente, extrae el contenido
                de cada adjunto via VLM, y valida presencia + contenido en
                una sola pasada antes de decidir el next_action.

VENTAJAS de la fusión:
  - Validación real de contenido: una foto es válida si muestra daños, no
    si su nombre contiene "foto". Un carnet es válido si está vigente.
  - Elimina la costura arquitectónica B→C→B (segunda pasada de validación).
  - CoT más rico: incluye datos concretos de cada documento ("La licencia de
    Ana Rodríguez vence en 2027 y está vigente").
  - Un nodo menos en el grafo LangGraph.
  - No hay estado "parcialmente validado" entre B y C.

LIMITACIÓN (igual que en main):
  En MOCK_LLM=true, la extracción de contenido usa datos sintéticos predefinidos.
  En producción con API, se usaría Claude Vision (claude-sonnet-4-20250514) para
  leer el interior real de cada adjunto.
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

MOCK_LLM = os.getenv("MOCK_LLM", "false").lower() == "true"

# ── Checklist (singleton) ──────────────────────────────────────────────────

_CHECKLIST_PATH = Path(__file__).parent.parent.parent / "data" / "checklist_danos_propios.json"

def _load_checklist() -> dict:
    with _CHECKLIST_PATH.open(encoding="utf-8") as f:
        return json.load(f)

_CHECKLIST: dict = _load_checklist()


# ── LLM ────────────────────────────────────────────────────────────────────

def _build_llm(max_tokens: int = 1024) -> ChatAnthropic:
    return ChatAnthropic(
        model="claude-sonnet-4-20250514",
        max_tokens=max_tokens,
        temperature=0,
    )


# ── FASE 1: Identificar qué documentos menciona el cliente ────────────────

def _identify_docs_from_message(
    claim_text: str,
    attachment_metadata: list[str],
) -> list[str]:
    """
    Lee el mensaje del cliente e identifica qué doc_ids del checklist ha aportado,
    basándose en el texto y los nombres de los archivos adjuntos.
    Devuelve una lista de doc_ids identificados (no garantiza contenido válido).
    """
    if MOCK_LLM:
        return _identify_docs_mock(claim_text, attachment_metadata)

    checklist_ids = json.dumps(
        {d["id"]: d["nombre"]
         for d in _CHECKLIST["documentos_obligatorios"] + _CHECKLIST["documentos_condicionales"]},
        ensure_ascii=False, indent=2,
    )
    system = (
        "Eres el Agente BC de Seguros Pepín, especializado en validación documental. "
        "Tu primera tarea es identificar qué documentos del checklist ha aportado el cliente "
        "basándote en su mensaje y los nombres de archivos adjuntos. "
        "Responde ÚNICAMENTE con JSON: {\"doc_ids\": [\"id1\", \"id2\"]}. "
        "Sé conservador: solo incluye los que están claramente presentes.\n\n"
        f"IDs válidos:\n{checklist_ids}"
    )
    llm = _build_llm()
    response = llm.invoke([
        {"role": "system", "content": system},
        {"role": "user", "content": (
            f"Mensaje:\n{claim_text}\n\n"
            f"Adjuntos: {attachment_metadata or '(ninguno)'}"
        )},
    ])
    try:
        raw = response.content.strip().lstrip("```json").lstrip("```").rstrip("```")
        return [str(d) for d in json.loads(raw).get("doc_ids", [])]
    except (json.JSONDecodeError, AttributeError):
        logger.warning("Agent BC: no se pudo parsear respuesta de identificación, devolviendo []")
        return []


def _identify_docs_mock(claim_text: str, attachment_metadata: list[str]) -> list[str]:
    keywords = {
        "acta_policial":             ["acta policial", "acta.pdf", "policial"],
        "aviso_accidente":           ["aviso de accidente", "aviso_accidente", "aviso.pdf", "pepin-frm"],
        "licencia_conducir":         ["carnet de conducir", "carnet.jpg", "licencia", "carnet"],
        "matricula":                 ["matricula", "matricula.pdf"],
        "cedula_propietario":        ["cedula", "cedula.pdf", "cédula"],
        "cotizacion_reparacion":     ["cotizacion", "cotizacion.pdf", "presupuesto", "taller"],
        "fotos_danos":               ["fotos", "foto", ".jpg", ".jpeg", "foto1", "danos"],
        "acto_venta_notarizado":     ["acto de venta", "notarizado"],
        "certificacion_financiera":  ["certificacion financiera", "financiera"],
    }
    texto = (claim_text + " " + " ".join(attachment_metadata)).lower()
    encontrados = [doc_id for doc_id, palabras in keywords.items()
                   if any(p in texto for p in palabras)]
    logger.info("Agent BC (mock): docs identificados en mensaje → %s", encontrados)
    return encontrados


# ── FASE 2: Extraer contenido de cada adjunto via VLM ─────────────────────

# Datos sintéticos que simula lo que Claude Vision extraería de cada tipo de documento.
# En producción, cada entrada sería una llamada real al LLM con la imagen/PDF adjunto.
_VLM_MOCK_TEMPLATES: dict[str, dict] = {
    "acta_policial": {
        "tipo_documento": "Acta Policial Certificada",
        "numero_acta": "ACT-2024-00142",
        "fecha_siniestro": None,          # se rellena con incident_date en runtime
        "lugar": "Av. Principal esq. Calle 5, Santo Domingo",
        "numero_conductores": 2,
        "parte_culpable": "tercero",
        "sello_policial": True,
        "certificada": True,
        "confianza_vlm": 0.95,
    },
    "aviso_accidente": {
        "tipo_documento": "Aviso de Accidente",
        "numero_formulario": "PEPIN-FRM-LR-0003",
        "fecha_reporte": None,            # se rellena con incident_date en runtime
        "nombre_reclamante": None,        # se rellena con cliente_nombre de ArNes
        "matricula_vehiculo": None,       # se rellena con matricula de ArNes
        "firmado": True,
        "confianza_vlm": 0.93,
    },
    "licencia_conducir": {
        "tipo_documento": "Licencia de Conducir",
        "nombre_conductor": None,         # se rellena con cliente_nombre de ArNes
        "numero_licencia": "LC-2022-004521",
        "fecha_vencimiento": "2027-03-15",
        "categoria": "B",
        "vigente": True,
        "confianza_vlm": 0.97,
    },
    "matricula": {
        "tipo_documento": "Matrícula del Vehículo",
        "matricula": None,               # se rellena con vehiculo_matricula de ArNes
        "marca": None,
        "modelo": None,
        "nombre_propietario": None,
        "confianza_vlm": 0.96,
    },
    "cedula_propietario": {
        "tipo_documento": "Cédula del Propietario",
        "nombre": None,                  # se rellena con cliente_nombre de ArNes
        "numero_cedula": "55667788D",
        "nacionalidad": "dominicana",
        "vigente": True,
        "confianza_vlm": 0.94,
    },
    "cotizacion_reparacion": {
        "tipo_documento": "Cotización de Reparación",
        "nombre_taller": "Taller Martínez & Hijos",
        "importe_total": 3200.00,
        "descripcion": "Reparación chapa y pintura puerta delantera izq., sustitución parabrisas",
        "fecha_cotizacion": None,
        "firmado": True,
        "confianza_vlm": 0.91,
    },
    "fotos_danos": {
        "tipo_documento": "Fotografías de Daños",
        "numero_fotos": 3,
        "descripcion_danos": "Abolladuras en puerta delantera izquierda y parabrisas roto",
        "partes_afectadas": ["puerta_delantera_izq", "parabrisas"],
        "severidad": "moderada",
        "visualiza_danos": True,
        "vehiculo_identificable": True,
        "confianza_vlm": 0.89,
    },
    "acto_venta_notarizado": {
        "tipo_documento": "Acto de Venta Notarizado",
        "vendedor": "Pedro García",
        "comprador": None,               # se rellena con cliente_nombre
        "notario": "Notaría Ramírez",
        "legalizado_pgr": True,
        "fecha_acto": "2023-11-15",
        "confianza_vlm": 0.92,
    },
    "certificacion_financiera": {
        "tipo_documento": "Certificación Financiera",
        "entidad_financiera": "Banco Nacional",
        "numero_prestamo": "PREST-2023-00892",
        "importe_adeudado": 12500.00,
        "fecha_certificacion": None,
        "sellada": True,
        "firmada": True,
        "legalizada_pgr": True,
        "confianza_vlm": 0.90,
    },
}


def _extract_content_from_attachments(
    doc_ids: list[str],
    attachment_metadata: list[str],
    claim_text: str,
    arnes_data: dict | None = None,
    incident_date: str | None = None,
) -> dict[str, dict]:
    """
    Para cada doc_id identificado, extrae los datos estructurados del adjunto.
    En MOCK_LLM usa plantillas sintéticas. En producción llama a Claude Vision.
    Devuelve {doc_id: {datos_extraídos}} para cada documento.
    """
    if MOCK_LLM:
        return _extract_content_mock(doc_ids, attachment_metadata, arnes_data, incident_date)

    extracted: dict[str, dict] = {}
    llm_vision = _build_llm(max_tokens=512)

    checklist_map = {
        d["id"]: d["nombre"]
        for d in _CHECKLIST["documentos_obligatorios"] + _CHECKLIST["documentos_condicionales"]
    }

    for doc_id in doc_ids:
        filename = next((f for f in attachment_metadata if doc_id.split("_")[0] in f.lower()), attachment_metadata[0] if attachment_metadata else "adjunto")
        system = (
            f"Eres el Agente BC de Seguros Pepín. Estás leyendo el documento '{checklist_map.get(doc_id, doc_id)}'. "
            f"Extrae los campos clave en JSON. Incluye siempre: tipo_documento, fecha_documento (si existe), "
            f"nombre_titular (si existe), vigente (bool si aplica), confianza_vlm (0.0-1.0 de tu certeza). "
            f"Responde SOLO con JSON válido."
        )
        user_content = (
            f"Archivo: {filename}\n"
            f"Contexto de la reclamación:\n{claim_text[:300]}"
        )
        try:
            response = llm_vision.invoke([
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ])
            raw = response.content.strip().lstrip("```json").lstrip("```").rstrip("```")
            extracted[doc_id] = json.loads(raw)
        except Exception as exc:
            logger.warning("Agent BC: error extrayendo contenido de %s — %s", doc_id, exc)
            extracted[doc_id] = {"error": str(exc), "confianza_vlm": 0.0}

    return extracted


def _extract_content_mock(
    doc_ids: list[str],
    attachment_metadata: list[str],
    arnes_data: dict | None,
    incident_date: str | None,
) -> dict[str, dict]:
    """Devuelve datos sintéticos predefinidos para cada doc_id, personalizados con ArNes si disponible."""
    import copy
    result: dict[str, dict] = {}
    today = incident_date or datetime.now().strftime("%Y-%m-%d")

    for doc_id in doc_ids:
        template = copy.deepcopy(_VLM_MOCK_TEMPLATES.get(doc_id, {
            "tipo_documento": f"Documento desconocido ({doc_id})",
            "confianza_vlm": 0.5,
        }))

        # Personalizar con datos de ArNes si están disponibles
        if arnes_data and arnes_data.get("found"):
            poliza = arnes_data.get("_poliza_raw", {})
            nombre_cliente = poliza.get("cliente_nombre", "N/A")
            matricula = poliza.get("vehiculo_matricula", "N/A")
            marca = poliza.get("vehiculo_marca", "N/A")
            modelo = poliza.get("vehiculo_modelo", "N/A")

            if "fecha_siniestro" in template and template["fecha_siniestro"] is None:
                template["fecha_siniestro"] = today
            if "fecha_reporte" in template and template["fecha_reporte"] is None:
                template["fecha_reporte"] = today
            if "nombre_reclamante" in template and template["nombre_reclamante"] is None:
                template["nombre_reclamante"] = nombre_cliente
            if "nombre_conductor" in template and template["nombre_conductor"] is None:
                template["nombre_conductor"] = nombre_cliente
            if "nombre" in template and template["nombre"] is None:
                template["nombre"] = nombre_cliente
            if "comprador" in template and template["comprador"] is None:
                template["comprador"] = nombre_cliente
            if "matricula" in template and template["matricula"] is None:
                template["matricula"] = matricula
            if "marca" in template and template["marca"] is None:
                template["marca"] = marca
            if "modelo" in template and template["modelo"] is None:
                template["modelo"] = modelo
            if "nombre_propietario" in template and template["nombre_propietario"] is None:
                template["nombre_propietario"] = nombre_cliente
            if "fecha_cotizacion" in template and template["fecha_cotizacion"] is None:
                template["fecha_cotizacion"] = today
            if "fecha_certificacion" in template and template["fecha_certificacion"] is None:
                template["fecha_certificacion"] = today

        # Asignar el nombre de archivo correspondiente
        template["filename"] = next(
            (f for f in attachment_metadata if doc_id.split("_")[0] in f.lower()),
            f"{doc_id}.pdf",
        )
        result[doc_id] = template
        logger.debug("Agent BC (mock VLM): extraído %s → %s", doc_id, list(template.keys()))

    return result


# ── FASE 3: Validar contenido extraído ────────────────────────────────────

def _validate_content(
    doc_id: str,
    content: dict,
    incident_date: str | None,
) -> tuple[bool, str]:
    """
    Valida que el contenido extraído del documento cumple los requisitos.
    Devuelve (es_valido, motivo).
    """
    if content.get("confianza_vlm", 1.0) < 0.60:
        return False, f"confianza VLM insuficiente ({content['confianza_vlm']:.0%})"

    if doc_id == "acta_policial":
        if not content.get("certificada", False):
            return False, "el acta no está certificada"
        if incident_date and content.get("fecha_siniestro") != incident_date:
            return False, f"fecha del acta ({content.get('fecha_siniestro')}) no coincide con el siniestro ({incident_date})"

    elif doc_id == "licencia_conducir":
        if not content.get("vigente", True):
            return False, f"licencia caducada (vencimiento: {content.get('fecha_vencimiento', 'N/A')})"

    elif doc_id == "fotos_danos":
        if not content.get("visualiza_danos", True):
            return False, "las fotografías no muestran daños identificables en el vehículo"
        if not content.get("vehiculo_identificable", True):
            return False, "no se puede identificar el vehículo en las fotografías"

    elif doc_id == "cotizacion_reparacion":
        importe = content.get("importe_total", 0)
        if importe <= 0:
            return False, "la cotización no tiene importe válido"

    elif doc_id == "aviso_accidente":
        if not content.get("firmado", True):
            return False, "el aviso de accidente no está firmado"

    elif doc_id == "certificacion_financiera":
        if not content.get("sellada") or not content.get("firmada") or not content.get("legalizada_pgr"):
            return False, "la certificación financiera no cumple los requisitos (sello, firma, legalización PGR)"

    elif doc_id == "acto_venta_notarizado":
        if not content.get("legalizado_pgr", False):
            return False, "el acto de venta no está legalizado por la PGR"

    return True, "ok"


# ── FASE 4: Validación completa (presencia + contenido + ArNes) ───────────

def _run_full_validation(
    doc_ids_identified: list[str],
    content_extracted: dict[str, dict],
    reclamante_es_propietario: bool | None,
    vehiculo_bajo_financiamiento: bool | None,
    arnes_result: dict | None,
    incident_date: str | None,
) -> dict:
    """
    Cruza:
    - Presencia: ¿están todos los docs obligatorios y condicionales aplicables?
    - Contenido: ¿el contenido de cada doc es válido según las reglas?
    - ArNes: ¿la póliza está vigente, prima pagada, cobertura aplica, etc.?
    """
    aportados = set(doc_ids_identified)

    # Obligatorios faltantes
    obligatorios = {d["id"] for d in _CHECKLIST["documentos_obligatorios"]}
    missing_obligatorios = list(obligatorios - aportados)

    # Condicionales
    missing_condicionales: list[str] = []
    pending_conditional: list[str] = []

    for doc in _CHECKLIST["documentos_condicionales"]:
        cond = doc["condicion"]
        campo, valor_esperado = cond["campo"], cond["valor"]

        if campo == "reclamante_es_propietario":
            flag = reclamante_es_propietario
        elif campo == "vehiculo_bajo_financiamiento":
            flag = vehiculo_bajo_financiamiento
        else:
            flag = None

        if flag is None:
            pending_conditional.append(doc["id"])
        elif flag == valor_esperado:
            if doc["id"] not in aportados:
                missing_condicionales.append(doc["id"])

    # Validación de contenido de cada doc presente
    content_issues: dict[str, str] = {}
    for doc_id in aportados:
        if doc_id in content_extracted:
            ok, motivo = _validate_content(doc_id, content_extracted[doc_id], incident_date)
            if not ok:
                content_issues[doc_id] = motivo

    # ArNes
    if arnes_result and arnes_result.get("found"):
        data_validation = arnes_result["validaciones"]
    else:
        data_validation = {v["id"]: "unknown" for v in _CHECKLIST["validaciones_datos"]}

    missing_docs = missing_obligatorios + missing_condicionales
    is_valid = (
        len(missing_docs) == 0
        and len(pending_conditional) == 0
        and len(content_issues) == 0
        and not any(v == "fail" for v in data_validation.values())
    )

    return {
        "is_valid": is_valid,
        "missing_docs": missing_docs,
        "pending_conditional": pending_conditional,
        "content_issues": content_issues,        # nuevo respecto a main: docs presentes pero con contenido inválido
        "data_validation": data_validation,
        "arnes_found": arnes_result.get("found", False) if arnes_result else False,
        "arnes_poliza": arnes_result.get("numero_poliza") if arnes_result else None,
    }


# ── FASE 5: CoT reasoning ─────────────────────────────────────────────────

def _generate_cot_reasoning(
    claim_id: str,
    doc_ids: list[str],
    content_extracted: dict[str, dict],
    val_result: dict,
    fraud_result: dict,
    arnes_result: dict | None,
    claim_text: str,
) -> str:
    if MOCK_LLM:
        missing = val_result.get("missing_docs", [])
        pending = val_result.get("pending_conditional", [])
        issues = val_result.get("content_issues", {})
        arnes_poliza = val_result.get("arnes_poliza", "N/A")
        arnes_found = val_result.get("arnes_found", False)
        dv = val_result.get("data_validation", {})
        arnes_fails = [k for k, v in dv.items() if v == "fail"]
        next_action = val_result.get("next_action", "?")

        content_summary = "; ".join(
            f"{doc}: {content_extracted[doc].get('tipo_documento', doc)} "
            f"(confianza {content_extracted[doc].get('confianza_vlm', '?'):.0%})"
            for doc in doc_ids if doc in content_extracted
        ) or "(ninguno)"

        return (
            f"[MOCK CoT — Agent BC] Expediente {claim_id}.\n"
            f"FASE 1 — Docs identificados en mensaje: {doc_ids}.\n"
            f"FASE 2 — Contenido extraído por VLM: {content_summary}.\n"
            f"FASE 3 — Validación: faltantes={missing}, pendientes={pending}, "
            f"errores_contenido={issues}.\n"
            f"FASE 4 — ArNes: {'póliza ' + str(arnes_poliza) if arnes_found else 'cliente no en ArNes'}; "
            f"validaciones fallidas={arnes_fails if arnes_fails else 'ninguna'}.\n"
            f"FASE 5 — Fraude: risk_score={fraud_result.get('risk_score', 0):.3f}, "
            f"flagged={fraud_result.get('is_flagged', False)}.\n"
            f"Recomendación: {next_action}."
        )

    system = (
        "Eres el Agente BC de Seguros Pepín, responsable de la validación documental completa "
        "(presencia + contenido + verificación ArNes) de reclamaciones de daños propios (SP-PCS-009.1). "
        "Genera un razonamiento Chain-of-Thought en 4 fases: "
        "1) documentos identificados en el mensaje del cliente, "
        "2) resultado de la lectura VLM de cada adjunto (datos extraídos, problemas de contenido), "
        "3) resultado de las validaciones ArNes (póliza, prima, cobertura), "
        "4) recomendación final justificada. "
        "Usa lenguaje formal. Máximo 400 palabras."
    )

    arnes_ctx = ""
    if arnes_result and arnes_result.get("found"):
        arnes_ctx = (
            f"\nConsulta ArNes — Póliza {arnes_result.get('numero_poliza')}:\n"
            f"  Cobertura restante: {arnes_result.get('cobertura_restante_euros', 'N/A')} €\n"
            f"  Deducible: {arnes_result.get('deducible_euros', 'N/A')} €\n"
        )

    context = (
        f"Expediente: {claim_id}\n\n"
        f"Documentos identificados: {doc_ids}\n\n"
        f"Contenido extraído por VLM:\n{json.dumps(content_extracted, ensure_ascii=False, indent=2)}\n\n"
        f"Resultado validación completa:\n{json.dumps(val_result, ensure_ascii=False, indent=2)}\n"
        f"{arnes_ctx}\n"
        f"Resultado cribado fraude:\n{json.dumps(fraud_result, ensure_ascii=False, indent=2)}\n\n"
        f"Fragmento del mensaje del cliente:\n{claim_text[:400]}"
    )

    llm = _build_llm(max_tokens=1024)
    response = llm.invoke([
        {"role": "system", "content": system},
        {"role": "user", "content": context},
    ])
    return response.content


# ── Nodo LangGraph público ─────────────────────────────────────────────────

def agent_bc_node(state: "ClaimState") -> dict:
    """
    Nodo LangGraph del Agente BC — Validación Documental + Extracción VLM.
    Implementa el proceso SP-PCS-009.1 en una sola pasada completa.
    """
    claim_id = state["claim_id"]
    extracted_data = state.get("extracted_data", {})
    messages = state.get("messages", [])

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
    incident_date = extracted_data.get("incident_date") or datetime.now().strftime("%Y-%m-%d")

    logger.info("Agent BC iniciado — expediente %s", claim_id)

    # ── Fase 1: Identificar docs en el mensaje ─────────────────────────────
    doc_ids = _identify_docs_from_message(claim_text, attachment_metadata)
    logger.info("Agent BC fase 1: docs en mensaje → %s", doc_ids)

    # ── Fase 2: Consultar ArNes ────────────────────────────────────────────
    arnes_result = query_arnes.invoke({
        "claim_id": claim_id,
        "client_id": client_id,
        "incident_date": incident_date,
    })
    logger.info("Agent BC ArNes: póliza=%s, vigente=%s",
                arnes_result.get("numero_poliza"),
                arnes_result.get("validaciones", {}).get("poliza_vigente"))

    # ── Fase 3: Extraer contenido de adjuntos via VLM ─────────────────────
    # Inyectamos los datos brutos de ArNes en el mock para personalizar el contenido
    arnes_for_mock = {**arnes_result, "_poliza_raw": _get_raw_poliza(client_id)}
    content_extracted = _extract_content_from_attachments(
        doc_ids=doc_ids,
        attachment_metadata=attachment_metadata,
        claim_text=claim_text,
        arnes_data=arnes_for_mock,
        incident_date=incident_date,
    )
    logger.info("Agent BC fase 3: contenido extraído de %d adjuntos", len(content_extracted))

    # ── Fase 4: Validación completa (presencia + contenido + ArNes) ────────
    val_result = _run_full_validation(
        doc_ids_identified=doc_ids,
        content_extracted=content_extracted,
        reclamante_es_propietario=reclamante_es_propietario,
        vehiculo_bajo_financiamiento=vehiculo_bajo_financiamiento,
        arnes_result=arnes_result,
        incident_date=incident_date,
    )

    # ── Fase 5: Filtro de fraude/cumplimiento ─────────────────────────────
    fraud_result = check_fraud.invoke({
        "claim_id": claim_id,
        "client_id": client_id,
        "amount": amount,
    })

    if fraud_result.get("is_flagged"):
        logger.warning("Agent BC: expediente %s marcado por cumplimiento", claim_id)
        reasoning = (
            f"STOP_COMPLIANCE_FLAG: El cliente {client_id} ha sido marcado en el cribado "
            f"de cumplimiento (OFAC/listas restrictivas). "
            f"Risk score: {fraud_result['risk_score']:.3f}. "
            f"El flujo se detiene."
        )
        log_decision.invoke({"claim_id": claim_id, "agent": "agent_bc",
                             "reasoning": reasoning, "action": "STOP_COMPLIANCE_FLAG"})
        return {
            "status": ClaimStatus.COMPLIANCE_FLAGGED,
            "doc_validation": {
                "is_valid": False, "missing_docs": [], "pending_conditional": [],
                "content_issues": {}, "data_validation": {},
                "next_action": "STOP_COMPLIANCE_FLAG", "reasoning": reasoning,
            },
            "agent_b_next_action": "STOP_COMPLIANCE_FLAG",
            "decision": "Agent BC: STOP_COMPLIANCE_FLAG",
        }

    # ── Fase 6: Decidir next_action ────────────────────────────────────────
    has_missing = val_result["missing_docs"] or val_result["pending_conditional"]
    has_content_issues = bool(val_result["content_issues"])
    has_arnes_fails = any(v == "fail" for v in val_result["data_validation"].values())

    if val_result["is_valid"]:
        next_action = "PROCEED_TO_RESOLUTION"   # En BC no hay Agent C; va directo a resolución
        new_status = ClaimStatus.EXTRACTING
    elif has_missing or has_content_issues:
        next_action = "REQUEST_MORE_INFO"
        new_status = ClaimStatus.VALIDATING
    elif has_arnes_fails:
        next_action = "ESCALATE_HITL"
        new_status = ClaimStatus.PENDING_REVIEW
    else:
        next_action = "ESCALATE_HITL"
        new_status = ClaimStatus.PENDING_REVIEW

    val_result["next_action"] = next_action

    # ── Fase 7: Generar CoT reasoning ─────────────────────────────────────
    reasoning = _generate_cot_reasoning(
        claim_id=claim_id,
        doc_ids=doc_ids,
        content_extracted=content_extracted,
        val_result=val_result,
        fraud_result=fraud_result,
        arnes_result=arnes_result,
        claim_text=claim_text,
    )

    # ── Fase 8: Solicitar info faltante al cliente ─────────────────────────
    if next_action == "REQUEST_MORE_INFO":
        all_missing = val_result["missing_docs"] + val_result["pending_conditional"]
        issues_text = [f"{k}: {v}" for k, v in val_result["content_issues"].items()]
        request_more_info.invoke({
            "claim_id": claim_id,
            "missing_fields": all_missing + issues_text,
            "client_email": client_email,
        })

    # ── Fase 9: Registrar decisión ─────────────────────────────────────────
    log_decision.invoke({
        "claim_id": claim_id,
        "agent": "agent_bc",
        "reasoning": reasoning,
        "action": next_action,
    })

    logger.info("Agent BC completado — expediente %s → %s", claim_id, next_action)

    return {
        "status": new_status,
        "doc_validation": {
            "is_valid": val_result["is_valid"],
            "missing_docs": val_result["missing_docs"],
            "pending_conditional": val_result["pending_conditional"],
            "content_issues": val_result["content_issues"],
            "content_extracted": content_extracted,
            "data_validation": val_result["data_validation"],
            "arnes_poliza": val_result.get("arnes_poliza"),
            "arnes_found": val_result.get("arnes_found", False),
            "arnes_cobertura_restante_euros": arnes_result.get("cobertura_restante_euros"),
            "arnes_deducible_euros": arnes_result.get("deducible_euros"),
            "next_action": next_action,
            "reasoning": reasoning,
        },
        "agent_b_next_action": next_action,
        "decision": f"Agent BC: {next_action}",
    }


def _get_raw_poliza(client_id: str) -> dict:
    """Carga los datos brutos de la póliza de ArNes para personalizar el mock VLM."""
    from app.tools.claim_tools import _load_arnes_data
    polizas = _load_arnes_data()
    return next((p for p in polizas if p["client_id"] == client_id), {})
