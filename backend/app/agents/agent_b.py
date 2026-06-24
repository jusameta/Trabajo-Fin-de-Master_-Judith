"""
Agent B — Validación Documental (SP-PCS-009.1, Daños Propios).

Arquitectura en dos fases:

  Fase 1 — Texto puro:
    1. Separar adjuntos de texto (PDF, formularios) de imágenes (JPG, PNG...).
    2. Extraer doc_ids del mensaje del cliente y adjuntos textuales.
    3. Consultar ArNes (vigencia, prima, cobertura, deducible).
    4. Si hay imágenes → ponerlas en images_pending y devolver al orquestador.
       El orquestador las enviará al Agente C y volverá a invocar a B (Fase 2).
    5. Si no hay imágenes → pasar directamente a validación completa.

  Fase 2 — Validación completa (tras recibir descripciones de C):
    6. Extraer doc_ids adicionales de las descripciones textuales de C.
    7. Validar el expediente completo contra el checklist.
    8. Cribado de fraude/cumplimiento (Agent G).
    9. Generar Chain-of-Thought (CoT) reasoning.
    10. Emitir veredicto: PROCEED_TO_RESOLUTION | REQUEST_MORE_INFO |
        STOP_COMPLIANCE_FLAG | ESCALATE_HITL.

La clave conceptual: B siempre trabaja sobre texto.
C convierte imágenes en texto para que B pueda seguir razonando.
C no es un decisor paralelo a B; es una herramienta de percepción.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from langchain_google_genai import ChatGoogleGenerativeAI

from app.db.models import ClaimStatus
from app.tools.claim_tools import check_fraud, log_decision, query_arnes, request_more_info

if TYPE_CHECKING:
    from app.agents.orchestrator import ClaimState

logger = logging.getLogger(__name__)

_MOCK_LLM = os.getenv("MOCK_LLM", "false").lower() in ("true", "1", "yes")

#      Checklist               

_CHECKLIST_PATH = Path(__file__).parent.parent.parent / "data" / "checklist_danos_propios.json"

def _load_checklist() -> dict:
    with _CHECKLIST_PATH.open(encoding="utf-8") as f:
        return json.load(f)

_CHECKLIST: dict = _load_checklist()

#      Extensiones de imagen       

_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".bmp",
    ".tiff", ".tif", ".webp", ".heic", ".heif",
}

#      Keywords para modo MOCK_LLM                     

_MOCK_KEYWORDS: dict[str, list[str]] = {
    "acta_policial":           ["acta", "policial", "policía", "policia", "denuncia", "atestado"],
    "aviso_accidente":         ["aviso", "notificación", "notificacion", "formulario", "pepin-frm", "lr-0003"],
    "licencia_conducir":       ["carnet", "licencia", "permiso de conducir", "driver", "conducir"],
    "matricula":               ["matrícula", "matricula", "placa", "circulación", "circulacion", "permiso de circulación"],
    "cedula_propietario":      ["cédula", "cedula", "propietario", "titular", "identidad"],
    "cotizacion_reparacion":   ["cotización", "cotizacion", "presupuesto", "taller", "reparación", "reparacion"],
    "fotos_danos":             ["foto", "fotografía", "fotografia", "imagen", "picture", "danos", "daños", "abolladuras"],
    "acto_venta_notarizado":   ["escritura", "compraventa", "notarial", "notario", "venta"],
    "certificacion_financiera":["financiera", "financiamiento", "banco", "carta banco", "certificacion financiera"],
}


#      LLM          

def _build_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        max_output_tokens=1024,
        temperature=0,
    )


#      Separación de adjuntos texto / imagen

def _separate_attachments(attachment_metadata: list[str]) -> tuple[list[str], list[str]]:
    """Devuelve (adjuntos_texto, adjuntos_imagen) según extensión de fichero."""
    text_docs, images = [], []
    for fname in attachment_metadata:
        if Path(fname).suffix.lower() in _IMAGE_EXTENSIONS:
            images.append(fname)
        else:
            text_docs.append(fname)
    return text_docs, images


#      Lectura real de PDFs

def _extract_pdf_text(file_path: str) -> str:
    """Extrae el texto de un PDF con pdfplumber. Devuelve '' si falla."""
    try:
        import pdfplumber
        with pdfplumber.open(file_path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages).strip()
    except Exception as exc:
        logger.warning("No se pudo leer PDF '%s': %s", file_path, exc)
        return ""


def _read_text_attachments(attachment_paths: list[str]) -> str:
    """
    Para cada adjunto de texto, intenta leer el contenido si el path existe en disco.
    Devuelve el texto concatenado listo para enviar a Gemini.
    Solo actúa cuando attachment_metadata contiene rutas absolutas o relativas reales.
    """
    blocks = []
    for path_str in attachment_paths:
        p = Path(path_str)
        if not p.exists():
            continue
        if p.suffix.lower() == ".pdf":
            content = _extract_pdf_text(str(p))
            if content:
                blocks.append(f"[Contenido de {p.name}]\n{content[:3000]}")
    return "\n\n".join(blocks)


#      Extracción de doc_ids

def _extract_docs_mock(text: str, attachment_names: list[str], pdf_texts: str = "") -> list[str]:
    combined = (text + " " + " ".join(attachment_names) + " " + pdf_texts).lower()
    return [doc_id for doc_id, kws in _MOCK_KEYWORDS.items()
            if any(kw in combined for kw in kws)]


def _extract_docs_llm(text: str, attachment_names: list[str], pdf_texts: str = "") -> list[str]:
    checklist_ids = json.dumps(
        {d["id"]: d["nombre"]
         for d in _CHECKLIST["documentos_obligatorios"] + _CHECKLIST["documentos_condicionales"]},
        ensure_ascii=False, indent=2,
    )
    system = (
        "Eres el Agente B de Seguros Pepín, especializado en validación documental. "
        "Tu tarea es identificar qué documentos del checklist ha aportado el cliente "
        "basándote en su mensaje de texto, los nombres de archivos adjuntos "
        "y el contenido extraído de los PDFs adjuntos. "
        "Responde ÚNICAMENTE con JSON: {\"doc_ids\": [lista de IDs]}. "
        "Sé conservador: si hay duda, no incluyas el documento. "
        "No incluyas imágenes — esas las procesará el Agente C por separado.\n\n"
        f"IDs válidos:\n{checklist_ids}"
    )
    user_content = f"Mensaje del cliente:\n{text}\n\n"
    user_content += f"Nombres de adjuntos de texto: {attachment_names or '(ninguno)'}\n"
    if pdf_texts:
        user_content += f"\nContenido extraído de los PDFs:\n{pdf_texts}"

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
        return [str(d) for d in json.loads(raw).get("doc_ids", [])]
    except (json.JSONDecodeError, AttributeError):
        logger.warning("Agent B: error parseando respuesta LLM, usando keyword fallback")
        return _extract_docs_mock(text, attachment_names, pdf_texts)


def _extract_docs_from_text(text: str, attachment_paths: list[str]) -> list[str]:
    pdf_texts = _read_text_attachments(attachment_paths)
    attachment_names = [Path(p).name for p in attachment_paths]
    if _MOCK_LLM:
        return _extract_docs_mock(text, attachment_names, pdf_texts)
    return _extract_docs_llm(text, attachment_names, pdf_texts)


def _extract_docs_from_image_descriptions(image_descriptions: dict[str, str]) -> list[str]:
    """Keyword matching sobre las descripciones en texto que generó el Agente C."""
    if not image_descriptions:
        return []
    combined = " ".join(image_descriptions.values()).lower()
    return [doc_id for doc_id, kws in _MOCK_KEYWORDS.items()
            if any(kw in combined for kw in kws)]


#      Validación determinista contra el checklist                        

def _run_deterministic_validation(
    extracted_doc_ids: list[str],
    reclamante_es_propietario: bool | None,
    vehiculo_bajo_financiamiento: bool | None,
    arnes_result: dict | None = None,
) -> dict:
    aportados = set(extracted_doc_ids)

    # Obligatorios
    obligatorios = {d["id"] for d in _CHECKLIST["documentos_obligatorios"]}
    missing_obligatorios = list(obligatorios - aportados)

    # Condicionales
    missing_condicionales: list[str] = []
    pending_conditional: list[str] = []

    for doc in _CHECKLIST["documentos_condicionales"]:
        cond = doc["condicion"]
        campo, valor_esperado = cond["campo"], cond["valor"]

        if campo == "reclamante_es_propietario":
            valor_real = reclamante_es_propietario
        elif campo == "vehiculo_bajo_financiamiento":
            valor_real = vehiculo_bajo_financiamiento
        else:
            pending_conditional.append(doc["id"])
            continue

        if valor_real is None:
            pending_conditional.append(doc["id"])
        elif valor_real == valor_esperado and doc["id"] not in aportados:
            missing_condicionales.append(doc["id"])

    # Validaciones de datos (ArNes)
    if arnes_result and arnes_result.get("found"):
        data_validation = dict(arnes_result["validaciones"])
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
    }


#      CoT Reasoning  

def _generate_cot_mock(
    claim_id: str,
    all_docs: list[str],
    det_result: dict,
    fraud_result: dict,
    image_descriptions: dict,
    next_action: str,
) -> str:
    lines = [f"[Agent B — Expediente {claim_id}]", ""]
    lines.append("PASO 1 — Documentos identificados:")
    lines.append(f"  Del texto/adjuntos: {all_docs}")
    if image_descriptions:
        lines.append(f"  De imágenes (via Agent C): {list(image_descriptions.keys())}")
        for fname, desc in image_descriptions.items():
            lines.append(f"    · {fname}: {desc[:100]}…")
    lines += [
        "",
        "PASO 2 — Validación documental (SP-PCS-009.1):",
        f"  Faltantes: {det_result['missing_docs'] or 'ninguno'}",
        f"  Condicionales pendientes: {det_result['pending_conditional'] or 'ninguno'}",
        "",
        "PASO 3 — Validaciones ArNes:",
    ]
    for k, v in det_result["data_validation"].items():
        icon = "✓" if v == "pass" else "✗" if v == "fail" else "?"
        lines.append(f"  {icon} {k}: {v}")
    lines += [
        "",
        "PASO 4 — Cribado cumplimiento (Agent G):",
        f"  Risk score: {fraud_result.get('risk_score', 0):.3f}  |  "
        f"Marcado: {'SÍ' if fraud_result.get('is_flagged') else 'NO'}",
        "",
        f"DECISIÓN → {next_action}",
    ]
    return "\n".join(lines)


def _generate_cot_llm(
    claim_id: str,
    all_docs: list[str],
    det_result: dict,
    fraud_result: dict,
    image_descriptions: dict,
    claim_text: str,
) -> str:
    context = (
        f"Expediente: {claim_id}\n\n"
        f"Documentos identificados (texto + imágenes de C): {all_docs}\n\n"
        + ("Descripciones de imágenes (Agent C):\n"
           + "\n".join(f"  {k}: {v}" for k, v in image_descriptions.items())
           + "\n\n" if image_descriptions else "")
        + f"Validación documental:\n{json.dumps(det_result, ensure_ascii=False, indent=2)}\n\n"
        f"Fraude/cumplimiento:\n{json.dumps(fraud_result, ensure_ascii=False, indent=2)}\n\n"
        f"Mensaje del cliente:\n{claim_text[:400]}"
    )
    system = (
        "Eres el Agente B de Seguros Pepín. "
        "Genera un razonamiento Chain-of-Thought (máx. 300 palabras) que explique: "
        "1) qué documentos identificaste del texto y cuáles leyó el Agente C de imágenes, "
        "2) qué falta o está pendiente según el checklist SP-PCS-009.1, "
        "3) el resultado de las validaciones ArNes y del cribado de cumplimiento, "
        "4) la recomendación final con justificación. "
        "Usa lenguaje formal. Sé específico con los IDs de documentos."
    )
    llm = _build_llm()
    return llm.invoke([
        {"role": "system", "content": system},
        {"role": "user", "content": context},
    ]).content


#      Nodo LangGraph público        

def agent_b_node(state: "ClaimState") -> dict:
    """
    Nodo LangGraph del Agente B — Validación Documental.

    Fase 1: procesa texto, detecta imágenes, consulta ArNes.
      · Si hay imágenes → pone images_pending y devuelve (el orquestador envía a C).
      · Si no hay imágenes → pasa directamente a validación.

    Fase 2 (tras Agent C): incorpora descripciones, valida todo, emite veredicto.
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
    incident_date = extracted_data.get("incident_date", "")
    attachment_metadata = extracted_data.get("attachment_metadata", [])
    reclamante_es_propietario = extracted_data.get("reclamante_es_propietario")
    vehiculo_bajo_financiamiento = extracted_data.get("vehiculo_bajo_financiamiento")

    # image_descriptions == None  → Fase 1 (primera vez que corre B)
    # image_descriptions == dict  → Fase 2 (después de que C procesó imágenes)
    image_descriptions = state.get("image_descriptions")
    is_phase_2 = image_descriptions is not None

    logger.info("Agent B Fase %d — expediente %s", 2 if is_phase_2 else 1, claim_id)

    #      Siempre: separar adjuntos y extraer doc_ids del texto            
    text_attachments, image_files = _separate_attachments(attachment_metadata)
    extracted_text_docs = _extract_docs_from_text(claim_text, text_attachments)
    logger.debug("Agent B: docs texto=%s | imágenes=%s", extracted_text_docs, image_files)

    if not is_phase_2:
        #      Fase 1: consultar ArNes             
        arnes = query_arnes.invoke({
            "claim_id": claim_id,
            "client_id": client_id,
            "incident_date": incident_date,
        })
        logger.debug("Agent B ArNes: found=%s", arnes.get("found"))

        if image_files:
            # Imágenes encontradas → delegar a C y volver en Fase 2
            logger.info("Agent B: %d imagen(es) detectada(s), delegando a Agent C", len(image_files))
            return {
                "images_pending": image_files,
                "arnes_result": arnes,
            }

        # Sin imágenes → continuar directamente a validación
        image_descriptions = {}
    else:
        #      Fase 2: recuperar ArNes calculado en Fase 1                         
        arnes = state.get("arnes_result") or {}

    #      Validación completa   

    # Extraer doc_ids adicionales de las descripciones de C (son texto → mismo proceso)
    docs_from_images = _extract_docs_from_image_descriptions(image_descriptions)
    all_docs = list(set(extracted_text_docs + docs_from_images))
    logger.debug("Agent B: doc_ids finales=%s", all_docs)

    det_result = _run_deterministic_validation(
        extracted_doc_ids=all_docs,
        reclamante_es_propietario=reclamante_es_propietario,
        vehiculo_bajo_financiamiento=vehiculo_bajo_financiamiento,
        arnes_result=arnes,
    )

    #      Filtro cumplimiento / fraude (Agent G)                       
    fraud_result = check_fraud.invoke({
        "claim_id": claim_id,
        "client_id": client_id,
        "amount": amount,
    })

    if fraud_result.get("is_flagged"):
        logger.warning("Agent B: expediente %s marcado por cumplimiento", claim_id)
        reasoning = (
            f"STOP_COMPLIANCE_FLAG: cliente {client_id} marcado en cribado de cumplimiento "
            f"(OFAC/listas restrictivas). Risk score: {fraud_result['risk_score']:.3f}."
        )
        log_decision.invoke({"claim_id": claim_id, "agent": "agent_b",
                              "reasoning": reasoning, "action": "STOP_COMPLIANCE_FLAG"})
        return {
            "status": ClaimStatus.COMPLIANCE_FLAGGED,
            "doc_validation": {
                "is_valid": False, "missing_docs": [], "pending_conditional": [],
                "data_validation": {}, "next_action": "STOP_COMPLIANCE_FLAG",
                "reasoning": reasoning,
            },
            "agent_b_next_action": "STOP_COMPLIANCE_FLAG",
            "decision": "Agent B: STOP_COMPLIANCE_FLAG",
        }

    #      Decidir next_action                              
    if det_result["is_valid"]:
        next_action = "PROCEED_TO_RESOLUTION"
        new_status = ClaimStatus.EXTRACTING
    elif det_result["missing_docs"] or det_result["pending_conditional"]:
        next_action = "REQUEST_MORE_INFO"
        new_status = ClaimStatus.VALIDATING
    else:
        next_action = "ESCALATE_HITL"
        new_status = ClaimStatus.PENDING_REVIEW

    #      Generar CoT reasoning                          
    det_with_action = {**det_result, "next_action": next_action}
    if _MOCK_LLM:
        reasoning = _generate_cot_mock(
            claim_id, all_docs, det_with_action, fraud_result, image_descriptions, next_action)
    else:
        reasoning = _generate_cot_llm(
            claim_id, all_docs, det_with_action, fraud_result,
            image_descriptions, claim_text)

    #      Construir salida estructurada                           
    doc_validation: dict = {
        "is_valid": det_result["is_valid"],
        "missing_docs": det_result["missing_docs"],
        "pending_conditional": det_result["pending_conditional"],
        "data_validation": det_result["data_validation"],
        "next_action": next_action,
        "reasoning": reasoning,
        "image_descriptions_summary": {k: v[:120] for k, v in image_descriptions.items()},
    }
    if arnes.get("found"):
        doc_validation["arnes_poliza"] = arnes.get("numero_poliza")
        doc_validation["arnes_cobertura_restante_euros"] = arnes.get("cobertura_restante_euros")
        doc_validation["arnes_deducible_euros"] = arnes.get("deducible_euros")

    #      Solicitar información si faltan documentos               
    if next_action == "REQUEST_MORE_INFO":
        all_missing = det_result["missing_docs"] + det_result["pending_conditional"]
        request_more_info.invoke({
            "claim_id": claim_id,
            "missing_fields": all_missing,
            "client_email": client_email,
        })
        logger.info("Agent B: solicitando docs faltantes %s → %s", all_missing, client_email)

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
