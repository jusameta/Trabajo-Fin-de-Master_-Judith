"""
Smart-Claims Agent — Backend entrypoint.
"""
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

load_dotenv()
from fastapi.middleware.cors import CORSMiddleware

from app.db.session import init_db
from app.routers import claims, agents, health


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await init_db()
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning(
            "BD no disponible (¿sin Docker?): %s — el sistema arranca en modo sin persistencia.", exc
        )
    yield


app = FastAPI(
    title="Smart-Claims Agent",
    description="MVP d'agent agèntic per a la gestió de sinistres — Seguros Pepín",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],  # Streamlit
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["health"])
app.include_router(claims.router, prefix="/api/v1/claims", tags=["claims"])
app.include_router(agents.router, prefix="/api/v1/agents", tags=["agents"])
