from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from app.agents.orchestrator import process_claim

router = APIRouter()


class ClaimRequest(BaseModel):
    claim_id: str
    client_id: str
    claim_type: str
    channel: str = "email"
    text: str
    amount_requested: float | None = None
    incident_date: str | None = None              # YYYY-MM-DD, fecha del siniestro
    reclamante_es_propietario: bool | None = None
    vehiculo_bajo_financiamiento: bool | None = None
    attachment_metadata: list[str] = []


class ClaimResponse(BaseModel):
    claim_id: str
    status: str
    message: str
    doc_validation: dict | None = None


@router.post("/", response_model=ClaimResponse)
async def create_claim(claim: ClaimRequest):
    try:
        final_state = await process_claim(
            claim_id=claim.claim_id,
            claim_text=claim.text,
            claim_context={
                "client_id": claim.client_id,
                "amount_requested": claim.amount_requested,
                "incident_date": claim.incident_date,
                "reclamante_es_propietario": claim.reclamante_es_propietario,
                "vehiculo_bajo_financiamiento": claim.vehiculo_bajo_financiamiento,
                "client_email": f"{claim.client_id}@example.com",
                "attachment_metadata": claim.attachment_metadata,
            },
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return ClaimResponse(
        claim_id=claim.claim_id,
        status=final_state["status"].value,
        message=final_state.get("decision") or "Procesado",
        doc_validation=final_state.get("doc_validation"),
    )


@router.get("/{claim_id}")
async def get_claim(claim_id: str):
    # TODO: consultar MariaDB — Entrega 2 S3
    return {"claim_id": claim_id, "status": "open"}
