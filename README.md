# Smart-Claims Agent

> **TFM — Máster en Machine Learning e Inteligencia Artificial**
> OBS Business School · Edición 2510
> Empresa de referencia: Seguros Pepín, S.A.

Sistema agéntico de procesamiento multimodal y ejecución autónoma para la gestión de reclamaciones de siniestros. El agente integra LLMs con capacidades de visión (VLM), razonamiento ReAct y recuperación semántica (RAG) para automatizar el ciclo completo de una reclamación: recepción, validación documental, verificación de cobertura, detección de fraude y resolución autónoma.

---

## Tabla de contenidos

1. [Arquitectura del sistema](#1-arquitectura-del-sistema)
2. [Stack tecnológico](#2-stack-tecnológico)
3. [Estructura del repositorio](#3-estructura-del-repositorio)
4. [Prerrequisitos](#4-prerrequisitos)
5. [Configuración del entorno](#5-configuración-del-entorno)
6. [Puesta en marcha con Docker](#6-puesta-en-marcha-con-docker)
7. [Servicios y URLs](#7-servicios-y-urls)
8. [Agentes implementados](#8-agentes-implementados)
9. [Base de datos](#9-base-de-datos)
10. [RAG y base de conocimiento](#10-rag-y-base-de-conocimiento)
11. [Mock APIs](#11-mock-apis)
12. [Frontend Streamlit](#12-frontend-streamlit)
13. [Testing](#13-testing)
14. [Flujo de trabajo del equipo](#14-flujo-de-trabajo-del-equipo)
15. [Variables de entorno](#15-variables-de-entorno)
16. [Decisiones de diseño](#16-decisiones-de-diseño)
17. [Registro de cambios](#17-registro-de-cambios)

---

## 1. Arquitectura del sistema

El sistema se organiza en cinco capas funcionales orquestadas por LangGraph con patrón ReAct (Reason → Act → Observe):

```
┌─────────────────────────────────────────────────────────────────┐
│  CAPA 1 — Canales de entrada                                    │
│  Email · Portal web · WhatsApp (simulado) · API REST            │
└───────────────────────┬─────────────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────────────┐
│  CAPA 2 — Orquestación (Agente A)                               │
│  LangGraph + ReAct · Gestión de estado por expediente           │
│  Router de agentes · Human-in-the-Loop (HITL)                   │
└───────┬───────┬───────┬──────────┬───────────┬──────────────────┘
        │       │       │          │           │
       [B]     [C]     [D]        [E]         [G]
        │       │       │          │           │
┌───────▼───────▼───────▼──────────▼───────────▼──────────────────┐
│  CAPA 3 — Agentes especializados                                 │
│  B: Validación documental    C: Extracción VLM                  │
│  D: Cobertura RAG            E: Resolución autónoma             │
│  G: Fraude y cumplimiento                                        │
└───────────────────────┬─────────────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────────────┐
│  CAPA 4 — Datos y conocimiento                                  │
│  ChromaDB (pólizas, RAG) · MariaDB (log decisiones, HITL)       │
└───────────────────────┬─────────────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────────────┐
│  CAPA 5 — Integración simulada                                  │
│  Mock APIs Python: pagos · notificaciones · sistemas legacy      │
└─────────────────────────────────────────────────────────────────┘

  TRANSVERSAL T1: Seguridad (anonimización, control de acceso, auditoría)
  TRANSVERSAL T2: Observabilidad (trazas CoT, métricas, dashboard Streamlit)
```

### Flujo de una reclamación

**Principio clave:** el Agente A es el **único punto de comunicación** entre agentes.
Ningún agente habla directamente con otro; todo pasa por el orquestador.

```
Cliente envía reclamación (email / WhatsApp / API)
        │
        ▼
[A] Orquestador — hub central, único router entre agentes
        │
        ▼
[B] Agente B — Fase 1: lee TODO el texto
        │  · Extrae doc_ids del mensaje y adjuntos textuales
        │  · Consulta ArNes (vigencia póliza, prima, cobertura)
        │  · Detecta imágenes adjuntas → las pone en images_pending
        │
        ├─ Si hay imágenes ──────────────────────────────────────────┐
        │                                                            │
        │       [A] Orquestador enruta a C                         │
        │               │                                           │
        │               ▼                                           │
        │       [C] Agente C — lector puro de imágenes             │
        │               · Recibe imagen, describe en texto lo que ve│
        │               · No conoce el expediente, no decide nada   │
        │               · Devuelve image_descriptions al orquestador│
        │               │                                           │
        │       [A] Orquestador devuelve descripciones a B ◄────────┘
        │
        ▼
[B] Agente B — Fase 2: validación completa
        │  · Incorpora descripciones de C como texto más
        │  · Valida todos los docs (texto + imagen) contra checklist
        │  · Cribado cumplimiento/fraude (Agent G)
        │  · Emite veredicto con CoT reasoning
        │
        ├──► REQUEST_MORE_INFO    → solicitud automática al cliente
        ├──► STOP_COMPLIANCE_FLAG → bloqueo (OFAC/fraude)
        ├──► ESCALATE_HITL        → revisión humana
        └──► PROCEED_TO_RESOLUTION
                    │
                    ▼
             [D] Verificación cobertura (RAG) ← pendiente
                    │
                    ▼
             [E] Resolución autónoma ← pendiente
                    ├── Importe ≤ umbral → PAGO automático
                    ├── Importe > umbral → HITL (revisión humana)
                    └── Sin cobertura   → RECHAZO justificado
```

---

## 2. Stack tecnológico

| Componente | Tecnología | Versión |
|---|---|---|
| LLM / VLM | Claude (Anthropic) | claude-sonnet-4-20250514 |
| Framework agéntico | LangGraph + LangChain | 0.1.14 / 0.2.6 |
| Vector DB (RAG) | ChromaDB | 0.5.3 |
| Base de datos | MariaDB | 11.3 |
| Backend API | FastAPI + Uvicorn | 0.111.0 |
| Frontend demo | Streamlit | 1.36.0 |
| Lenguaje | Python | 3.11 |
| Contenerización | Docker + Compose | 25+ / 5.0+ |
| ORM | SQLAlchemy + Alembic | 2.0.31 |
| Driver BD async | aiomysql | 0.2.0 |
| OCR (fallback) | Tesseract | sistema |

---

## 3. Estructura del repositorio

```
TFM/                            # Raíz del repositorio Git
│
├── docker-compose.yml          # Orquestación de los 5 servicios
├── .env.example                # Plantilla de variables de entorno
├── .env                        # Variables reales (NO commitear)
├── .gitignore
├── setup.sh                    # Script de inicialización
├── README.md                   # Este documento
│
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── data/
│   │   ├── checklist_danos_propios.json  # Checklist SP-PCS-009.1 ✅
│   │   └── mock_arnes.json               # Pólizas de demo para ArNes ✅
│   ├── app/
│   │   ├── main.py             # Entrypoint FastAPI
│   │   ├── agents/
│   │   │   ├── orchestrator.py # Agente A — hub central, routing B↔C ✅
│   │   │   ├── agent_b.py      # Agente B — Validación documental ✅
│   │   │   ├── agent_c.py      # Agente C — VLM lector imágenes (PENDIENTE — routing listo)
│   │   │   ├── agent_d.py      # Agente D — Cobertura RAG (pendiente)
│   │   │   ├── agent_e.py      # Agente E — Resolución autónoma (pendiente)
│   │   │   └── agent_g.py      # Agente G — Fraude y cumplimiento (pendiente)
│   │   ├── tools/
│   │   │   └── claim_tools.py  # Mock APIs (9 tools) ✅
│   │   ├── rag/
│   │   │   ├── ingest.py       # Ingesta de pólizas a ChromaDB (pendiente)
│   │   │   └── retriever.py    # Retriever semántico (pendiente)
│   │   ├── db/
│   │   │   ├── models.py       # Modelos SQLAlchemy ✅
│   │   │   └── session.py      # Gestión de conexión async ✅
│   │   └── routers/
│   │       ├── claims.py       # POST /api/v1/claims ✅
│   │       ├── agents.py       # GET  /api/v1/agents/status ✅
│   │       └── health.py       # GET  /health ✅
│   └── db/
│       └── init.sql            # Schema inicial + seed de demo ✅
│
├── frontend/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app.py                  # Dashboard Streamlit (skeleton) ✅
│
├── data/
│   ├── synthetic/              # Dataset sintético de siniestros (.json)
│   └── policies/               # Documentos de pólizas para RAG (.pdf/.txt)
│
├── scripts/
│   ├── seed_dataset.py         # Genera el dataset sintético (pendiente)
│   └── ingest_policies.py      # Ingesta pólizas en ChromaDB (pendiente)
│
└── tests/
    ├── test_agents.py
    ├── test_tools.py
    └── test_rag.py
```

---

## 4. Prerrequisitos

### Software necesario

| Herramienta | Versión mínima | Verificación |
|---|---|---|
| Docker Desktop | 25.0 | `docker --version` |
| Docker Compose | 5.0 | `docker compose version` |
| Git | 2.40 | `git --version` |
| VSCode | cualquiera | — |
| Extensión WSL (si usas Windows) | — | Marketplace de VSCode |

### Clave de API de Anthropic

1. Ve a [console.anthropic.com](https://console.anthropic.com) y regístrate
2. **API Keys** → **Create Key** → nombre: `smart-claims-tfm`
3. Copia la clave — **solo se muestra una vez**

Formato: `sk-ant-api03-XXXX...`

### Importante: dónde instalar el proyecto (Windows + WSL)

Si trabajas en **Windows con WSL2**, instala el proyecto **dentro del filesystem de Linux**, no en `/mnt/c/...`. El rendimiento de Docker con volúmenes sobre el filesystem de Windows es muy bajo.

```bash
# ✅ Correcto — dentro de WSL
~/proyectos/TFM/

# ❌ Incorrecto — filesystem de Windows montado en WSL
/mnt/c/Users/tu_usuario/proyectos/TFM/
```

Para abrir el proyecto en VSCode desde WSL:

```bash
cd ~/proyectos/TFM
code .   # Requiere extensión WSL instalada en VSCode
```

---

## 5. Configuración del entorno

### 5.1 Clonar el repositorio

```bash
mkdir -p ~/proyectos
cd ~/proyectos
git clone https://github.com/[org]/TFM.git
cd TFM
```

### 5.2 Crear el fichero de variables de entorno

```bash
cp .env.example .env
```

Edita `.env` y rellena como mínimo:

```bash
ANTHROPIC_API_KEY=sk-ant-api03-...   # Obligatorio
DB_ROOT_PASSWORD=root_dev             # Válido para dev
DB_PASSWORD=claims_dev                # Válido para dev
```

> ⚠️ **Nunca commitees el fichero `.env`**. Está incluido en `.gitignore`.

### 5.3 Crear ficheros que Git no versiona

Git no versiona directorios vacíos ni ficheros `__init__.py`. Ejecuta este bloque una sola vez tras clonar:

```bash
# __init__.py para que Python reconozca los módulos
touch backend/app/__init__.py \
      backend/app/agents/__init__.py \
      backend/app/tools/__init__.py \
      backend/app/rag/__init__.py \
      backend/app/db/__init__.py \
      backend/app/routers/__init__.py

# Directorios de datos y scripts
mkdir -p data/synthetic data/policies tests scripts
```

> ⚠️ **Si ves `ModuleNotFoundError: No module named 'app.X'`** al arrancar el backend, significa que el fichero no existe en disco. Créalo directamente desde el terminal de WSL con `cat`:
> ```bash
> cat > backend/app/db/session.py << 'EOF'
> # contenido del fichero
> EOF
> ```
> No copies ficheros desde Windows arrastrando — pueden quedar en la ruta incorrecta.

### 5.4 Verificar Docker Desktop con WSL (solo Windows)

Docker Desktop → Settings → Resources → WSL Integration → activa tu distribución Ubuntu.

```bash
docker info | grep "Operating System"
# Debe mostrar: Operating System: Docker Desktop
```

---

## 6. Puesta en marcha con Docker

### Primera vez

```bash
# Construye las imágenes (~5 minutos)
docker compose build

# Arranca todos los servicios en segundo plano
docker compose up -d

# Verifica el estado
docker compose ps
```

Salida esperada:

```
NAME            STATUS                   PORTS
sca-adminer     running                  0.0.0.0:8082->8080/tcp
sca-backend     running                  0.0.0.0:8000->8000/tcp
sca-chromadb    running                  0.0.0.0:8080->8000/tcp
sca-frontend    running (healthy)        0.0.0.0:8501->8501/tcp
sca-mariadb     running (healthy)        0.0.0.0:3306->3306/tcp
```

### Verificación rápida

```bash
curl http://localhost:8000/health
# {"status":"ok","version":"0.2.0"}
```

### Comandos del día a día

```bash
docker compose logs -f                        # Logs de todos los servicios
docker compose logs -f backend                # Solo backend
docker compose down                           # Para servicios (conserva datos)
docker compose down -v                        # Para + elimina volúmenes ⚠️
docker compose up -d --build backend          # Rebuild tras cambiar requirements
docker exec -it sca-mariadb mariadb \
  -u claims_user -pclaims_dev smart_claims    # Acceso directo a la BD
```

### Problemas frecuentes

| Síntoma | Causa probable | Solución |
|---|---|---|
| `Can't connect to MySQL` | MariaDB aún inicializando | Esperar 20-30 s |
| Puerto 3306 ocupado | MySQL local corriendo | `sudo systemctl stop mysql` |
| `ModuleNotFoundError: No module named 'app.X'` | Fichero no creado en disco | Crear con `cat > fichero.py << 'EOF'` desde WSL |
| Build tarda más de 30 minutos | `llama-index` en requirements | Verificar que **no** está en `backend/requirements.txt` |
| Hot-reload muy lento | Proyecto en `/mnt/c/...` | Mover al filesystem de WSL |
| `docker: unknown command: docker composer` | Typo | Es `docker compose` sin 'r' al final |
| ChromaDB pierde datos | Se usó `down -v` | Usar siempre `down` sin `-v` |

---

## 7. Servicios y URLs

| Servicio | URL | Credenciales |
|---|---|---|
| **API REST** (Swagger UI) | http://localhost:8000/docs | — |
| **Frontend** (Streamlit) | http://localhost:8501 | — |
| **ChromaDB** (API) | http://localhost:8080 | — |
| **Adminer** (explorador DB) | http://localhost:8082 | servidor: `mariadb` · usuario: `claims_user` · pass: `claims_dev` · BD: `smart_claims` |

---

## 8. Agentes implementados

### Agente A — Orquestador (hub central) ✅

**Fichero:** `backend/app/agents/orchestrator.py`

**Rol:** es el ÚNICO punto de comunicación entre agentes. Ningún agente habla directamente con otro; todo pasa por aquí. Gestiona el estado compartido (`ClaimState`) y el routing entre nodos del grafo LangGraph.

- **Patrón:** ReAct (Reason → Act → Observe) via LangGraph
- **Estado:** `ClaimState` (TypedDict) — compartido por todos los agentes
- **HITL:** se activa vía `route_after_agent_b` cuando B devuelve `ESCALATE_HITL`
- **MOCK_LLM:** si `MOCK_LLM=true`, el triage salta el LLM y va directamente a Agent B

**Routing implementado:**

| Desde | Condición | Hacia |
|---|---|---|
| triage | siempre (o tool `validate_documents`) | agent_b |
| agent_b | `images_pending` no vacío | agent_c |
| agent_b | `PROCEED_TO_RESOLUTION` / `REQUEST_MORE_INFO` / `STOP_COMPLIANCE_FLAG` | END |
| agent_b | `ESCALATE_HITL` | hitl |
| agent_c | siempre | agent_b (Fase 2) |

**Campos nuevos en `ClaimState`:**

```python
arnes_result: dict | None        # resultado ArNes calculado por B en Fase 1
images_pending: list[str]        # imágenes que B detectó y envía a C
image_descriptions: dict | None  # descripciones en texto que C devuelve a B
```

---

### Agente B — Validación documental ✅

**Fichero:** `backend/app/agents/agent_b.py`

Primer filtro de calidad del expediente. Trabaja **siempre sobre texto**. Cuando encuentra imágenes, las delega al Agente C a través del orquestador y espera la descripción textual para incorporarla a su validación.

**Arquitectura en dos fases:**

**Fase 1 — Texto puro:**
1. Separa adjuntos textuales (PDF, formularios) de imágenes (JPG, PNG...)
2. Extrae doc_ids del mensaje del cliente y adjuntos de texto (LLM o keywords en MOCK_LLM)
3. Consulta ArNes — verifica 7 validaciones de póliza (vigencia, prima, cobertura...)
4. Si hay imágenes → pone `images_pending` en el estado y devuelve al orquestador
5. Si no hay imágenes → pasa directamente a la Fase 2

**Fase 2 — Validación completa** (tras recibir descripciones de C):
6. Extrae doc_ids adicionales de las descripciones textuales de C (mismo keyword matching)
7. Valida expediente completo contra `checklist_danos_propios.json` (7 obligatorios + 2 condicionales)
8. Cribado fraude/cumplimiento (Agent G) — si flag → `STOP_COMPLIANCE_FLAG`
9. Genera Chain-of-Thought reasoning (LLM o determinista en MOCK_LLM)
10. Emite veredicto con salida estructurada

**Mock ArNes — `backend/data/mock_arnes.json`:**

| client_id | Póliza | Estado |
|---|---|---|
| CLIENT-TEST | SP-2024-TEST-001 | Todo OK, vigente hasta 2026-12-31 |
| CLIENT-A | SP-2024-A-001 | OK, vigente hasta 2025-12-31 |
| CLIENT-B | SP-2024-B-001 | OK, bajo financiamiento, 6.800€ restantes |
| CLIENT-C | SP-2023-C-001 | EXPIRADA (hasta 2024-01-01), prima sin pagar |

**Salida estructurada:**

```json
{
  "is_valid": true,
  "missing_docs": [],
  "pending_conditional": [],
  "data_validation": {
    "poliza_vigente": "pass",
    "prima_pagada": "pass",
    "siniestro_reportado": "pass",
    "cobertura_aplica": "pass",
    "conductor_vs_titular": "pass",
    "cobertura_restante": "pass",
    "deducible_aplicable": "pass"
  },
  "next_action": "PROCEED_TO_RESOLUTION",
  "reasoning": "...(CoT)...",
  "image_descriptions_summary": {"foto_danos.jpg": "Fotografía del vehículo..."},
  "arnes_poliza": "SP-2024-TEST-001",
  "arnes_cobertura_restante_euros": 10000,
  "arnes_deducible_euros": 300
}
```

**Pain points cubiertos:** dependencia de procesos manuales · controles no integrados · solicitudes de info sin seguimiento · validación de póliza manual.

---

### Agente C — Lector puro de imágenes (VLM) ⚠️ PENDIENTE DE IMPLEMENTACIÓN

**Fichero:** `backend/app/agents/agent_c.py` — **por crear**

**El routing ya está implementado** en el orquestador. Agent C es actualmente un stub (`_stub("agent_c")`). Solo hay que implementar el nodo.

**Qué debe hacer Agent C (spec para el compañero que lo implemente):**

- Recibe `state["images_pending"]` — lista de nombres de fichero de imagen
- Para cada imagen: llamar a Claude Vision y obtener descripción en texto de lo que ve
- Devolver `{"image_descriptions": {"foto.jpg": "Fotografía de..."}, "images_pending": []}`
- **NO** conoce el expediente. **NO** valida nada. **NO** decide nada.
- Es una capa de percepción: convierte píxeles en texto para que B pueda razonar

**Interfaz del nodo (lo que B espera recibir):**

```python
def agent_c_node(state: ClaimState) -> dict:
    images: list[str] = state.get("images_pending") or []
    # ... llamar a VLM para cada imagen ...
    return {
        "image_descriptions": {filename: description_text, ...},
        "images_pending": [],   # IMPORTANTE: limpiar la cola
    }
```

**Pain points:** subjetividad en evaluación técnica · transcripción manual de documentos visuales.

### Agente D — Verificación de cobertura (RAG) *(pendiente)*

**Fichero:** `backend/app/agents/agent_d.py`

Consulta ChromaDB con las pólizas de Seguros Pepín para determinar cobertura, importe máximo y franquicia. Devuelve el importe neto a pagar.

**Pain points:** falta de criterios estandarizados · controles manuales.

### Agente E — Resolución autónoma *(pendiente)*

**Fichero:** `backend/app/agents/agent_e.py`

Toma la decisión final y ejecuta la acción via Mock APIs. Registra el razonamiento completo (CoT) en MariaDB.

**Reglas:** cubierto + bajo umbral → pago · cubierto + alto umbral → HITL · no cubierto → rechazo · docs incompletos → solicitud.

### Agente G — Fraude y cumplimiento (LA/FT) *(pendiente)*

**Fichero:** `backend/app/agents/agent_g.py`

Verifica listas OFAC/ONU y calcula score de riesgo. Se invoca como **filtro de entrada**, alineado con política PEPIN-POL-CP-0006.

**Pain points:** compliance como filtro de salida · brecha en debida diligencia temprana.

---

## 9. Base de datos

### Schema (MariaDB 11.3)

**`claims`** — Expedientes

| Campo | Tipo | Descripción |
|---|---|---|
| `id` | VARCHAR(36) | ID del expediente (PK) |
| `client_id` | VARCHAR(64) | Identificador del cliente |
| `claim_type` | VARCHAR(64) | Tipo de siniestro |
| `channel` | ENUM | Canal de entrada (email/web/whatsapp) |
| `status` | ENUM | Estado actual |
| `amount_requested` | DECIMAL | Importe reclamado |
| `amount_approved` | DECIMAL | Importe aprobado |

**`agent_decisions`** — Log CoT

| Campo | Tipo | Descripción |
|---|---|---|
| `claim_id` | VARCHAR(36) | FK → claims |
| `agent` | VARCHAR(32) | Identificador del agente |
| `action` | VARCHAR(128) | Acción ejecutada |
| `reasoning` | TEXT | Razonamiento completo |
| `confidence` | FLOAT | Nivel de confianza |
| `hitl_required` | BOOLEAN | Si requirió revisión humana |

**`hitl_feedback`** — Revisión humana

| Campo | Tipo | Descripción |
|---|---|---|
| `decision_id` | BIGINT | FK → agent_decisions |
| `reviewer` | VARCHAR(128) | Identificador del revisor |
| `original_action` | VARCHAR(128) | Decisión original del agente |
| `final_action` | VARCHAR(128) | Decisión final tras revisión |
| `override_reason` | TEXT | Motivo del cambio |

### Acceso y consultas

```bash
docker exec -it sca-mariadb mariadb -u claims_user -pclaims_dev smart_claims

SELECT id, status, amount_requested FROM claims;
SELECT claim_id, agent, action, confidence FROM agent_decisions ORDER BY created_at DESC LIMIT 20;
```

### Migraciones (Alembic)

```bash
docker exec -it sca-backend alembic revision --autogenerate -m "descripcion"
docker exec -it sca-backend alembic upgrade head
docker exec -it sca-backend alembic current
```

---

## 10. RAG y base de conocimiento

Documentos de referencia en `data/policies/`:
- `SP-PCS-009` — Procedimiento reclamación estándar
- `SP-PCS-022` — Reclamación judicializada
- `SP-PCS-003` — Fianzas judiciales
- `PEPIN-POL-CP-0006` — Política de debida diligencia

```bash
# Ingesta inicial (una vez colocados los PDFs en data/policies/)
docker exec -it sca-backend python scripts/ingest_policies.py
curl http://localhost:8080/api/v1/collections
```

- **Colección:** `pepin_policies`
- **Embedding:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Chunk size:** 512 tokens · solapamiento: 50

---

## 11. Mock APIs

**Fichero:** `backend/app/tools/claim_tools.py`

| Tool | Quién la usa | Descripción |
|---|---|---|
| `validate_documents` | Orquestador (triage) | Verifica documentación básica — legacy, B usa la suya propia |
| `extract_multimodal` | Orquestador (triage) | Extrae datos de imágenes via VLM — Agent C lo reemplazará |
| `query_arnes` | Agent B | Consulta el sistema core ArNes: vigencia, prima, cobertura, deducible |
| `check_policy` | Agent D (pendiente) | Consulta cobertura y límites via RAG |
| `approve_payment` | Agent E (pendiente) | Simula emisión de transferencia bancaria |
| `send_rejection` | Agent E (pendiente) | Simula envío de email de rechazo |
| `request_more_info` | Agent B | Simula solicitud de documentación adicional al cliente |
| `check_fraud` | Agent B | Verifica OFAC y calcula score de riesgo (Agent G embebido) |
| `log_decision` | Agent B | Registra decisión y CoT en MariaDB |

**`query_arnes` — detalle:**

```python
query_arnes(claim_id, client_id, incident_date)
# → { found: bool, validaciones: {poliza_vigente, prima_pagada,
#     siniestro_reportado, cobertura_aplica, conductor_vs_titular,
#     cobertura_restante, deducible_aplicable}, cobertura_restante_euros, deducible_euros }
```

Los datos vienen de `backend/data/mock_arnes.json` (4 pólizas de demo). En producción se sustituiría por la llamada HTTP al sistema ArNes real.

---

## 12. Frontend Streamlit

**Fichero:** `frontend/app.py`

Dashboard de demostración con Chain of Thought visible, timeline de agentes, panel HITL y métricas de sesión.

```bash
open http://localhost:8501
docker compose logs -f frontend   # Hot-reload automático al guardar
```

---

## 13. Testing

### Modo MOCK_LLM — pruebas sin clave de API

Activar `MOCK_LLM=true` permite probar todo el flujo sin llamar a la API de Anthropic:
- Agent B usa keyword matching en lugar del LLM para identificar documentos
- Agent B genera el CoT de forma determinista
- El triage del orquestador salta el LLM y va directamente a Agent B

```bash
# En backend/.env (o como variable de entorno)
MOCK_LLM=true
```

### Pruebas con curl (PowerShell)

**Escenario 1 — Happy path: todos los docs, póliza vigente**
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/claims/ `
  -ContentType "application/json" `
  -Body '{
    "claim_id": "TEST-001",
    "client_id": "CLIENT-TEST",
    "claim_type": "danos_propios",
    "text": "Buenos dias, tuve un accidente el dia 8. Adjunto el acta policial, aviso de accidente, carnet de conducir, matricula, cedula del propietario, cotizacion del taller y fotos del vehiculo.",
    "amount_requested": 3200.0,
    "incident_date": "2025-06-08",
    "reclamante_es_propietario": true,
    "vehiculo_bajo_financiamiento": false,
    "attachment_metadata": ["acta.pdf","aviso_accidente.pdf","carnet.pdf","matricula.pdf","cedula.pdf","cotizacion.pdf","foto_danos_1.jpg","foto_danos_2.jpg"]
  }'
# Resultado esperado: next_action = PROCEED_TO_RESOLUTION, is_valid = true
# Nota: las fotos irán a Agent C (stub), B las procesará con image_descriptions={}
```

**Escenario 2 — Docs faltantes**
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/claims/ `
  -ContentType "application/json" `
  -Body '{
    "claim_id": "TEST-002",
    "client_id": "CLIENT-TEST",
    "claim_type": "danos_propios",
    "text": "Hola, tuve un accidente. Adjunto mi carnet y una foto del coche.",
    "amount_requested": 1500.0,
    "incident_date": "2025-06-08",
    "attachment_metadata": ["carnet.pdf","foto.jpg"]
  }'
# Resultado esperado: next_action = REQUEST_MORE_INFO, missing_docs = [acta_policial, aviso_accidente, matricula, cedula_propietario, cotizacion_reparacion]
```

**Escenario 3 — Póliza expirada (CLIENT-C)**
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/claims/ `
  -ContentType "application/json" `
  -Body '{
    "claim_id": "TEST-003",
    "client_id": "CLIENT-C",
    "claim_type": "danos_propios",
    "text": "Buenos dias, adjunto acta policial, aviso de accidente, carnet, matricula, cedula, cotizacion y fotos del vehiculo danado.",
    "amount_requested": 2000.0,
    "incident_date": "2025-03-15",
    "reclamante_es_propietario": true,
    "vehiculo_bajo_financiamiento": false,
    "attachment_metadata": ["acta.pdf","aviso.pdf","carnet.pdf","matricula.pdf","cedula.pdf","cotizacion.pdf","foto.jpg"]
  }'
# Resultado esperado: is_valid = false (poliza_vigente: fail, prima_pagada: fail, cobertura_aplica: fail)
# next_action = REQUEST_MORE_INFO o ESCALATE_HITL
```

**Escenario 4 — Condicional desconocido (propietario no informado)**
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/claims/ `
  -ContentType "application/json" `
  -Body '{
    "claim_id": "TEST-004",
    "client_id": "CLIENT-TEST",
    "claim_type": "danos_propios",
    "text": "Adjunto acta policial, aviso accidente, carnet, matricula, cedula, cotizacion y fotos.",
    "amount_requested": 1800.0,
    "incident_date": "2025-06-08",
    "attachment_metadata": ["acta.pdf","aviso.pdf","carnet.pdf","matricula.pdf","cedula.pdf","cotizacion.pdf","foto.jpg"]
  }'
# reclamante_es_propietario = null → pending_conditional = [acto_venta_notarizado]
```

### Estado de agentes
```powershell
Invoke-RestMethod http://localhost:8000/api/v1/agents/status
# agent_a: implemented | agent_b: implemented | agent_c..g: stub
```

### Escenarios de validación
| Escenario | Cliente | Resultado esperado |
|---|---|---|
| Happy path (docs + póliza OK) | CLIENT-TEST | `PROCEED_TO_RESOLUTION`, `is_valid=true` |
| Docs incompletos | CLIENT-TEST | `REQUEST_MORE_INFO`, lista `missing_docs` |
| Póliza expirada | CLIENT-C | `is_valid=false`, `poliza_vigente=fail` |
| Sin cobertura daños propios | CLIENT-C | `cobertura_aplica=fail` |
| Propietario no informado | cualquiera | `pending_conditional=[acto_venta_notarizado]` |
| Vehículo bajo financiamiento | CLIENT-B | `pending_conditional=[certificacion_financiera]` (si no se aporta) |

---

## 14. Flujo de trabajo del equipo

### Ramas Git

```
main          ← rama estable, solo merge con PR aprobado
develop       ← rama de integración continua
feature/XXX   ← una rama por tarea
```

### Convención de commits

```
feat(agent-b): implementar validación documental
fix(rag): corregir chunking de PDFs escaneados
docs(readme): actualizar sección de setup
test(e2e): añadir caso de fraude OFAC
```

### Distribución de responsabilidades

| Rol | Tareas principales | Estado |
|---|---|---|
| Dev1 — LangGraph | **Agente C** (lector VLM) · Agente E · Schema MariaDB | Agent C pendiente — ver spec en §8 |
| Dev2 — APIs & Tools | ~~Agentes B, G~~ · Mock APIs | **Agent B completado** ✅ |
| RAG — Data Eng. | Dataset sintético · ChromaDB · Agente D | Pendiente |
| Frontend — UI | Streamlit app · Dashboard CoT | Skeleton ✅ |
| Doc — Técnico | Memoria E2 · Catálogo herramientas · Manual | En curso |
| Lead — QA | Integración E2E · Demo · Coordinación | — |

> **Para Dev1 (Agent C):** el routing B→C→B ya está cableado en el orquestador. Solo hay que implementar `agent_c_node` en `backend/app/agents/agent_c.py` según la spec de la sección §8. La interfaz del nodo está definida.

### Hitos de la Entrega 2

| Fecha | Hito |
|---|---|
| 25 mayo | Infraestructura operativa + Agente A funcionando |
| 15 junio | Code freeze: todos los agentes implementados |
| 22 junio | Demo grabada (vídeo ≤ 4 min) |
| **26 junio 23:59 CET** | **Entrega 2 en plataforma OBS** |

---

## 15. Variables de entorno

```bash
# ── LLM ──────────────────────────────────────────────────────
ANTHROPIC_API_KEY=              # Clave API de Anthropic (obligatoria)

# ── MariaDB ──────────────────────────────────────────────────
DB_ROOT_PASSWORD=root_dev
DB_NAME=smart_claims
DB_USER=claims_user
DB_PASSWORD=claims_dev
DB_HOST=mariadb                 # Nombre del servicio Docker
DB_PORT=3306

# ── ChromaDB ─────────────────────────────────────────────────
CHROMA_HOST=chromadb            # Nombre del servicio Docker
CHROMA_PORT=8000
CHROMA_COLLECTION=pepin_policies

# ── Backend ──────────────────────────────────────────────────
BACKEND_URL=http://backend:8000

# ── Lógica de negocio ────────────────────────────────────────
HITL_AMOUNT_THRESHOLD=5000.0    # Importe (€) que activa revisión humana

# ── General ──────────────────────────────────────────────────
ENVIRONMENT=development
LOG_LEVEL=INFO
```

---

## 16. Decisiones de diseño

| Decisión | Alternativas | Motivo |
|---|---|---|
| LangGraph sobre LangChain LCEL | LCEL · Autogen | Gestión de estado por expediente y HITL nativo |
| ChromaDB local | Pinecone · Weaviate | Sin coste, reproducible, sin dependencias cloud |
| MariaDB sobre SQLite | SQLite · PostgreSQL | Más cercana a producción, soporte DECIMAL para importes |
| `aiomysql` como driver BD | `pymysql` síncrono | FastAPI es async; `aiomysql` evita bloquear el event loop |
| Mock APIs sobre integraciones reales | — | Reproducibilidad en entorno académico, sin datos reales |
| Claude Sonnet sobre GPT-4o | GPT-4o · Mistral | Mejor rendimiento en español, tool use más estable |
| HITL por umbral de importe | HITL por confianza del modelo | Criterio auditable y comprensible por el negocio |
| `llama-index` excluido del build inicial | Incluirlo desde el inicio | Añade ~2 GB al build; se incorporará en S3 al implementar la ingesta RAG |

---

## 17. Registro de cambios

### v0.2.0 — Entrega 2 *(en curso)*

**Arquitectura B↔C + ArNes — 18/06/2026**

*Principio de diseño establecido:* el orquestador (A) es el único hub de comunicación. Ningún agente habla directamente con otro.

- **`orchestrator.py` — reescrito:**
  - `ClaimState` ampliado con `images_pending`, `image_descriptions`, `arnes_result`
  - `triage_node` soporta `MOCK_LLM=true` (salta LLM, va directo a agent_b)
  - `route_after_agent_b`: si `images_pending` → agent_c; si veredicto final → END/hitl
  - `route_after_agent_c`: siempre → agent_b (Fase 2)
  - Agent C registrado como stub con routing ya cableado — solo hay que implementar el nodo
  - `process_claim` inicializa los nuevos campos del estado

- **`agent_b.py` — reescrito con arquitectura 2 fases:**
  - Fase 1: separa adjuntos texto/imagen, extrae doc_ids del texto, consulta ArNes, detecta imágenes → `images_pending`
  - Fase 2: incorpora `image_descriptions` de C (keyword matching sobre texto), valida todo, emite veredicto
  - `MOCK_LLM=true`: keyword matching en extracción de docs + CoT determinista (sin API)
  - `next_action` actualizado: `PROCEED_TO_RESOLUTION` en lugar de `PROCEED_TO_AGENT_C`
  - Salida incluye resumen de descripciones de imágenes y datos ArNes

- **`claim_tools.py` — añadida tool `query_arnes`:**
  - 7 validaciones: `poliza_vigente`, `prima_pagada`, `siniestro_reportado`, `cobertura_aplica`, `conductor_vs_titular`, `cobertura_restante`, `deducible_aplicable`
  - Lee `backend/data/mock_arnes.json` — sustituible por HTTP call real en producción

- **`mock_arnes.json` — creado:**
  - 4 pólizas de demo: CLIENT-TEST (vigente OK), CLIENT-A (vigente OK), CLIENT-B (financiamiento), CLIENT-C (expirada, sin cobertura)

- **`claims.py` — añadido `incident_date`:**
  - Nuevo campo `incident_date: str | None` en `ClaimRequest`
  - Se pasa a `claim_context` → lo usa `query_arnes` para verificar vigencia

---

**Agente B — Validación documental — 07/06/2026**
- Creado `backend/app/agents/agent_b.py` — implementación completa con enfoque híbrido (LLM + Python determinista)
- LLM clasifica documentos desde texto libre del cliente → IDs del checklist SP-PCS-009.1
- Validación determinista: 7 documentos obligatorios + 2 condicionales
- Cribado temprano de cumplimiento (OFAC/fraude) vía `check_fraud`
- Solicitud automática de docs faltantes al cliente vía `request_more_info`
- CoT visible generado por LLM, persistido en `agent_decisions.reasoning`
- Actualizado `orchestrator.py`, `claims.py`, `claim_tools.py`, `models.py`, `init.sql`, `agents.py`

**Infraestructura — completado 15/05/2026**
- Docker Compose con 5 servicios operativos (backend, frontend, chromadb, mariadb, adminer)
- Schema MariaDB: tablas `claims`, `agent_decisions`, `hitl_feedback` + seed de demo
- FastAPI operativo: `/health`, `/api/v1/claims`, `/api/v1/agents/status`
- Modelos SQLAlchemy async · Agente A LangGraph ReAct · Mock APIs (9 tools) · Frontend Streamlit skeleton

**Pendiente**
- Agente C — lector VLM de imágenes (routing listo, nodo pendiente — ver spec §8)
- Agentes D, E, G
- Dataset sintético de siniestros
- Ingesta de pólizas en ChromaDB
- Dashboard Streamlit completo
- Tests E2E

### v0.1.0 — Entrega 1 *(entregada 08/05/2026)*
- Diagnóstico AS-IS del proceso de Seguros Pepín
- Diseño conceptual de la arquitectura agéntica
- Catálogo de agentes A–H con trazabilidad a pain points
- Stack tecnológico definido
- Roadmap del TFM
