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

```
Cliente envía reclamación
        │
        ▼
[A] Orquestador — triaje y enrutamiento
        │
        ├──► [G] Verificación OFAC/fraude (filtro temprano)
        │
        ├──► [B] Validación documental
        │         └── ¿Faltan documentos? → solicitar al cliente
        │
        ├──► [C] Extracción VLM (fotos, facturas, actas)
        │
        ├──► [D] Verificación de cobertura via RAG
        │
        └──► [E] Decisión autónoma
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
│   ├── app/
│   │   ├── main.py             # Entrypoint FastAPI
│   │   ├── agents/
│   │   │   ├── orchestrator.py # Agente A — LangGraph ReAct ✅
│   │   │   ├── agent_b.py      # Agente B — Validación documental ✅
│   │   │   ├── agent_c.py      # Extracción multimodal VLM (pendiente)
│   │   │   ├── agent_d.py      # Verificación cobertura RAG (pendiente)
│   │   │   ├── agent_e.py      # Resolución autónoma (pendiente)
│   │   │   └── agent_g.py      # Fraude y cumplimiento (pendiente)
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
│   ├── db/
│   │   └── init.sql            # Schema inicial + seed de demo ✅
│   └── data/
│       ├── checklist_danos_propios.json  # Checklist SP-PCS-009.1 (fuente de verdad) ✅
│       └── mock_arnes.json               # Mock sistema core ArNes (4 pólizas demo) ✅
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

### Agente A — Orquestador (LangGraph ReAct) ✅

**Fichero:** `backend/app/agents/orchestrator.py`

Cerebro central del sistema. Recibe la reclamación, analiza el contenido y decide qué agente especializado debe intervenir. Gestiona el estado de cada expediente y activa el mecanismo HITL cuando el importe supera el umbral configurado.

- **Patrón:** ReAct (Reason → Act → Observe → Reason...)
- **Estado:** `ClaimState` (TypedDict con LangGraph)
- **HITL:** se activa cuando `amount > HITL_AMOUNT_THRESHOLD`

### Agente BC — Validación Documental + Extracción VLM ✅

> **Rama `feature/agent-bc`** — Propuesta de fusión de Agent B y Agent C en un único nodo.
> En `main`, Agent B y Agent C están separados. Esta rama los fusiona para eliminar
> la costura arquitectónica B→C→B (segunda pasada de validación) y permitir una
> validación real de contenido en una sola pasada.

**Fichero:** `backend/app/agents/agent_bc.py`

Valida la documentación del expediente en una única pasada: lee el mensaje del cliente, extrae el contenido de cada adjunto mediante visión multimodal (VLM), verifica la póliza en ArNes y emite una decisión justificada con Chain-of-Thought completo.

**Diferencia clave respecto a main (Agent B separado):**

| | `main` (Agent B + C separados) | `feature/agent-bc` (Agent BC) |
|---|---|---|
| Validación documental | Solo comprueba que el cliente *menciona* tener los docs | Lee el contenido real de cada adjunto |
| Fraude documental | No detecta (un JPG cualquiera pasa como "foto de daños") | Detecta: valida que la foto MUESTRE daños visibles |
| Nodos en el grafo | 2 (B → C) + segunda pasada | 1 (BC directo) |
| Nota en código | "Pendiente Entrega 3" | Implementado |

**Fases de ejecución:**

```
Fase 1 — Identificación     LLM lee el email y mapea expresiones a doc_ids del checklist
                             Mock: coincidencia por palabras clave
                                   │
Fase 2 — ArNes              Consulta mock_arnes.json: póliza vigente, prima, cobertura
                                   │
Fase 3 — Extracción VLM     Para cada adjunto identificado, extrae datos estructurados
                             Mock: plantillas sintéticas personalizadas con datos de ArNes
                             Real: Claude Vision lee el fichero byte a byte
                                   │
Fase 4 — Validación         Presencia (¿están todos los docs?) +
         completa           Contenido (¿la licencia está vigente? ¿el acta está certificada?
                                       ¿las fotos muestran daños?) +
                            ArNes (¿póliza vigente? ¿prima pagada? ¿cobertura aplica?)
                                   │
Fase 5 — Fraude             check_fraud → STOP_COMPLIANCE_FLAG si risk_score > 0.30
                                   │
Fases 6-9                   next_action · CoT reasoning · request_more_info · log_decision
```

**Validaciones de contenido implementadas:**

| Documento | Qué valida el agente |
|---|---|
| `acta_policial` | ¿Está certificada con sello policial? ¿La fecha del acta coincide con la del siniestro? |
| `licencia_conducir` | ¿Está vigente (fecha de vencimiento > hoy)? |
| `fotos_danos` | ¿Las imágenes muestran daños visibles e identifican el vehículo? |
| `cotizacion_reparacion` | ¿El importe de la cotización es > 0? |
| `aviso_accidente` | ¿Está firmado por el asegurado? |
| `certificacion_financiera` | ¿Tiene sello, firma y legalización PGR? |
| `acto_venta_notarizado` | ¿Está legalizado por la PGR? |

**Next actions posibles:**

| next_action | Cuándo | Siguiente nodo |
|---|---|---|
| `PROCEED_TO_RESOLUTION` | Docs presentes, contenido válido, ArNes OK | `agent_d` |
| `REQUEST_MORE_INFO` | Docs faltantes o con contenido inválido | `END` (espera respuesta cliente) |
| `STOP_COMPLIANCE_FLAG` | Fraude/OFAC detectado | `END` |
| `ESCALATE_HITL` | ArNes falla (póliza expirada, sin cobertura...) | `hitl_node` |

**Pain points cubiertos:** dependencia de procesos manuales · controles no integrados · subjetividad en evaluación técnica · fraude documental · solicitudes de info sin seguimiento.

### Agente C — Extracción multimodal (VLM) *(absorbido por Agent BC en esta rama)*

En la rama `main`, Agent C es un nodo independiente que extrae datos de adjuntos con visión.
En `feature/agent-bc`, esta funcionalidad está integrada en Agent BC (Fase 3).
Si el equipo prefiere mantener la separación, volver a `main` y completar `agent_c.py`.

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

| Tool | Descripción |
|---|---|
| `validate_documents` | Verifica documentación requerida (señal de enrutamiento al Agente B) |
| `extract_multimodal` | Extrae datos de imágenes y documentos via VLM |
| `check_policy` | Consulta cobertura y límites via RAG |
| `approve_payment` | Simula emisión de transferencia bancaria |
| `send_rejection` | Simula envío de email de rechazo |
| `request_more_info` | Simula solicitud de documentación adicional al cliente |
| `query_arnes` | Consulta el sistema core ArNes: vigencia póliza, prima, cobertura, deducible |
| `check_fraud` | Verifica OFAC/ONU y calcula score de riesgo (Agent G) |
| `log_decision` | Registra decisión y CoT en MariaDB |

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

### 13.1 Cómo se cargan los documentos

En este sistema, los documentos **no se suben como ficheros reales** al servidor. El flujo es:

```
Cliente envía email con adjuntos
        │
        ▼
API recibe:
  · text            → el cuerpo del email en texto libre
  · attachment_metadata → lista de nombres de los adjuntos
                          ej: ["acta.pdf", "carnet.jpg", "foto_danos_1.jpg"]
        │
        ▼
Agent BC fase 1: LLM lee el texto y los nombres → identifica doc_ids
Agent BC fase 3: VLM "lee" el contenido de cada adjunto
```

**En modo MOCK_LLM=true (sin API):**
El VLM no llama a Claude. Devuelve datos sintéticos predefinidos para cada tipo de documento (plantillas en `agent_bc.py`). Los nombres de archivo son irrelevantes para el contenido — lo que importa es que el nombre contenga una palabra clave que permita identificar el `doc_id`.

**En producción (con API real):**
Se añadiría un endpoint `POST /api/v1/claims/upload` que acepta `multipart/form-data`. Cada fichero se codifica en base64 y se pasa a Claude Vision dentro del message content. La lista `attachment_metadata` se completaría automáticamente con los nombres de los ficheros subidos.

**Palabras clave que activan cada documento (modo mock):**

| Documento | Palabras clave en texto o nombre de archivo |
|---|---|
| `acta_policial` | acta policial · acta.pdf · policial |
| `aviso_accidente` | aviso de accidente · aviso.pdf · pepin-frm |
| `licencia_conducir` | carnet de conducir · carnet.jpg · licencia · carnet |
| `matricula` | matricula · matricula.pdf |
| `cedula_propietario` | cedula · cedula.pdf · cédula |
| `cotizacion_reparacion` | cotizacion · cotizacion.pdf · presupuesto · taller |
| `fotos_danos` | fotos · foto · .jpg · .jpeg · foto1 · danos |
| `acto_venta_notarizado` | acto de venta · notarizado |
| `certificacion_financiera` | certificacion financiera · financiera |

---

### 13.2 Arrancar el servidor (sin Docker)

> Requisito: estar en la rama `feature/agent-bc` y tener el venv activado.

```powershell
# 1. Verificar rama
git branch
# debe mostrar: * feature/agent-bc

# 2. Ir al directorio del backend
cd backend

# 3. Activar el entorno virtual
.\venv\Scripts\activate

# 4. Configurar modo mock (sin gastar créditos de API)
$env:MOCK_LLM = "true"
$env:ANTHROPIC_API_KEY = "sk-ant-api03-PON-AQUI-TU-CLAVE"

# 5. Arrancar el servidor
uvicorn app.main:app --reload --port 8000
```

El servidor está listo cuando ves:
```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

Verifica en el navegador: http://localhost:8000/health → `{"status":"ok"}`

---

### 13.3 Pruebas paso a paso (PowerShell)

#### Test 1 — Happy path: docs completos, póliza vigente ✅

`CLIENT-TEST` tiene póliza vigente hasta 2026, prima pagada, cobertura daños propios.

```powershell
Invoke-RestMethod -Method POST -Uri "http://localhost:8000/api/v1/claims/" `
  -ContentType "application/json" `
  -Body '{
    "claim_id": "TEST-BC-001",
    "client_id": "CLIENT-TEST",
    "claim_type": "danos_propios",
    "text": "Buenos días, tuve un accidente el día 1 de junio. Adjunto el acta policial certificada, el aviso de accidente (formulario PEPIN-FRM-LR-0003), mi carnet de conducir, la matrícula del vehículo, la cédula del propietario, la cotización del taller por 3.200€ y fotos de los daños.",
    "amount_requested": 3200.0,
    "incident_date": "2025-06-01",
    "reclamante_es_propietario": true,
    "vehiculo_bajo_financiamiento": false,
    "attachment_metadata": ["acta.pdf", "aviso_accidente.pdf", "carnet.jpg", "matricula.pdf", "cedula.pdf", "cotizacion_taller.pdf", "foto_danos_1.jpg", "foto_danos_2.jpg"]
  }'
```

**Resultado esperado:**
```json
{
  "claim_id": "TEST-BC-001",
  "status": "extracting",
  "message": "Agent BC: PROCEED_TO_RESOLUTION",
  "doc_validation": {
    "is_valid": true,
    "missing_docs": [],
    "pending_conditional": [],
    "content_issues": {},
    "data_validation": {
      "poliza_vigente": "pass",
      "prima_pagada": "pass",
      "siniestro_reportado": "pass",
      "cobertura_aplica": "pass",
      "conductor_vs_titular": "pass",
      "cobertura_restante": "pass",
      "deducible_aplicable": "pass"
    },
    "arnes_poliza": "PEPIN-AUTO-2025-042",
    "arnes_cobertura_restante_euros": 10000,
    "arnes_deducible_euros": 300,
    "next_action": "PROCEED_TO_RESOLUTION"
  }
}
```

---

#### Test 2 — Documentación incompleta: faltan 3 documentos ⚠️

```powershell
Invoke-RestMethod -Method POST -Uri "http://localhost:8000/api/v1/claims/" `
  -ContentType "application/json" `
  -Body '{
    "claim_id": "TEST-BC-002",
    "client_id": "CLIENT-TEST",
    "claim_type": "danos_propios",
    "text": "Hola, tuve un accidente. Adjunto mi carnet de conducir y fotos del coche.",
    "amount_requested": 1500.0,
    "incident_date": "2025-06-01",
    "reclamante_es_propietario": true,
    "vehiculo_bajo_financiamiento": false,
    "attachment_metadata": ["carnet.jpg", "foto_danos.jpg"]
  }'
```

**Resultado esperado:** `next_action: REQUEST_MORE_INFO`, `missing_docs` con los 5 docs que faltan.

---

#### Test 3 — Póliza expirada (CLIENT-C) ❌

`CLIENT-C` tiene póliza expirada el 01/01/2024 y prima sin pagar.

```powershell
Invoke-RestMethod -Method POST -Uri "http://localhost:8000/api/v1/claims/" `
  -ContentType "application/json" `
  -Body '{
    "claim_id": "TEST-BC-003",
    "client_id": "CLIENT-C",
    "claim_type": "danos_propios",
    "text": "Buenos días, adjunto el acta policial, aviso de accidente, carnet, matrícula, cédula, cotización y fotos de los daños.",
    "amount_requested": 2000.0,
    "incident_date": "2024-06-01",
    "reclamante_es_propietario": true,
    "vehiculo_bajo_financiamiento": false,
    "attachment_metadata": ["acta.pdf", "aviso.pdf", "carnet.jpg", "matricula.pdf", "cedula.pdf", "cotizacion.pdf", "foto1.jpg"]
  }'
```

**Resultado esperado:** `next_action: ESCALATE_HITL`, `data_validation.poliza_vigente: "fail"`, `data_validation.prima_pagada: "fail"`.

---

#### Test 4 — Vehículo bajo financiamiento (CLIENT-B) ⚠️

`CLIENT-B` tiene el vehículo bajo financiamiento → requiere `certificacion_financiera`.

```powershell
Invoke-RestMethod -Method POST -Uri "http://localhost:8000/api/v1/claims/" `
  -ContentType "application/json" `
  -Body '{
    "claim_id": "TEST-BC-004",
    "client_id": "CLIENT-B",
    "claim_type": "danos_propios",
    "text": "Adjunto el acta policial, aviso de accidente, carnet, matrícula, cédula, cotización y fotos.",
    "amount_requested": 2500.0,
    "incident_date": "2024-06-01",
    "reclamante_es_propietario": true,
    "vehiculo_bajo_financiamiento": true,
    "attachment_metadata": ["acta.pdf", "aviso.pdf", "carnet.jpg", "matricula.pdf", "cedula.pdf", "cotizacion.pdf", "foto1.jpg"]
  }'
```

**Resultado esperado:** `next_action: REQUEST_MORE_INFO`, `missing_docs: ["certificacion_financiera"]`.

---

#### Test 5 — Cliente no registrado en ArNes

```powershell
Invoke-RestMethod -Method POST -Uri "http://localhost:8000/api/v1/claims/" `
  -ContentType "application/json" `
  -Body '{
    "claim_id": "TEST-BC-005",
    "client_id": "CLIENT-UNKNOWN",
    "claim_type": "danos_propios",
    "text": "Adjunto el acta policial, aviso de accidente, carnet, matrícula, cédula, cotización y fotos.",
    "amount_requested": 1000.0,
    "incident_date": "2025-06-01",
    "reclamante_es_propietario": true,
    "vehiculo_bajo_financiamiento": false,
    "attachment_metadata": ["acta.pdf", "aviso.pdf", "carnet.jpg", "matricula.pdf", "cedula.pdf", "cotizacion.pdf", "foto1.jpg"]
  }'
```

**Resultado esperado:** `arnes_found: false`, `data_validation` todo `"unknown"`, `next_action: ESCALATE_HITL`.

---

#### Test 6 — Verificar estado de agentes

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/agents/status"
```

**Resultado esperado:** `agent_bc` aparece como `"implemented"` (nota: el endpoint puede seguir mostrando `agent_b` — actualizar si procede).

---

### 13.4 Qué mirar en los logs del servidor

Cuando ejecutes los tests, en la consola del servidor verás la traza completa:

```
INFO  Agent BC iniciado — expediente TEST-BC-001
INFO  Agent BC fase 1: docs en mensaje → ['acta_policial', 'aviso_accidente', ...]
INFO  Agent BC ArNes: póliza=PEPIN-AUTO-2025-042, vigente=pass
INFO  Agent BC fase 3: contenido extraído de 7 adjuntos
INFO  Agent BC completado — expediente TEST-BC-001 → PROCEED_TO_RESOLUTION
```

Si ves `STOP_COMPLIANCE_FLAG` en el Test 1, es normal (el mock de fraude genera un score aleatorio y a veces supera 0.30). Vuelve a ejecutar el mismo curl — en la siguiente ejecución el score será diferente.

---

### 13.5 Comparar esta rama con main

Para ver la diferencia entre ambas arquitecturas ejecuta el mismo test en las dos ramas:

```powershell
# En main: Agent B responde con PROCEED_TO_AGENT_C (presencia de docs)
git checkout main
# arrancar servidor y ejecutar Test 1 → next_action: "PROCEED_TO_AGENT_C"

# En esta rama: Agent BC responde con PROCEED_TO_RESOLUTION (validación completa)
git checkout feature/agent-bc
# arrancar servidor y ejecutar Test 1 → next_action: "PROCEED_TO_RESOLUTION"
# Además, doc_validation incluye content_issues y content_extracted
```

---

## 14. Flujo de trabajo del equipo

### Ramas Git

```
main               ← rama estable — Agent B + C separados (arquitectura original)
feature/agent-bc   ← PROPUESTA — Agent B y C fusionados en un único nodo (ver sección 8)
develop            ← rama de integración continua
feature/XXX        ← una rama por tarea
```

> Para revisar la propuesta de fusión: `git checkout feature/agent-bc` y leer la sección 8 y 13 de este README.

### Convención de commits

```
feat(agent-b): implementar validación documental
fix(rag): corregir chunking de PDFs escaneados
docs(readme): actualizar sección de setup
test(e2e): añadir caso de fraude OFAC
```

### Distribución de responsabilidades

| Rol | Tareas principales |
|---|---|
| Dev1 — LangGraph | Agentes A, C, E · Schema MariaDB |
| Dev2 — APIs & Tools | Agentes B, G · Mock APIs |
| RAG — Data Eng. | Dataset sintético · ChromaDB · Agente D |
| Frontend — UI | Streamlit app · Dashboard CoT |
| Doc — Técnico | Memoria E2 · Catálogo herramientas · Manual |
| Lead — QA | Integración E2E · Demo · Coordinación |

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

**Agente B — Validación documental — 07/06/2026**
- Creado `backend/app/agents/agent_b.py` — implementación completa del Agente B con enfoque híbrido (LLM + Python determinista)
- LLM clasifica documentos desde texto libre del cliente y los mapea a los IDs del checklist SP-PCS-009.1
- Validación determinista de 7 documentos obligatorios + 2 condicionales contra `checklist_danos_propios.json`
- Creado `backend/data/checklist_danos_propios.json` — fuente de verdad del proceso SP-PCS-009.1 (docs obligatorios, condicionales y validaciones de datos)
- **Mock ArNes:** creado `backend/data/mock_arnes.json` con 4 pólizas ficticias de demo (CLIENT-A, CLIENT-B, CLIENT-C, CLIENT-TEST); simula el sistema core asegurador legacy
- **Tool `query_arnes`** añadido a `claim_tools.py`: consulta el mock ArNes y devuelve `pass`/`fail`/`unknown` para las 7 validaciones de datos (`poliza_vigente`, `prima_pagada`, `siniestro_reportado`, `cobertura_aplica`, `conductor_vs_titular`, `cobertura_restante`, `deducible_aplicable`)
- `data_validation` en la salida de Agent B ahora contiene valores reales de ArNes en lugar de `"unknown"`; un `fail` en cualquier validación ArNes bloquea el avance del expediente
- Cribado temprano de cumplimiento (OFAC/fraude) vía `check_fraud` antes de invocar al Agente C
- Solicitud automática de documentación faltante al cliente vía `request_more_info`
- Chain-of-Thought visible generado por LLM y persistido en `agent_decisions.reasoning`; incluye resultado de ArNes, docs faltantes y score de fraude
- Actualizado `orchestrator.py`: `ClaimState` ampliado con `doc_validation` y `agent_b_next_action`; stub reemplazado por `agent_b_node`; añadido router condicional `route_after_agent_b`; `process_claim` acepta `claim_context`
- Actualizado `claims.py`: `ClaimRequest` con campos `incident_date` (fecha del siniestro, YYYY-MM-DD), `reclamante_es_propietario`, `vehiculo_bajo_financiamiento`, `attachment_metadata`; endpoint POST conectado al orquestador; `ClaimResponse` devuelve `doc_validation`
- Actualizado `claim_tools.py`: corregidos los 7 IDs de documentos obligatorios en `validate_documents`; añadido `query_arnes` (9 tools en total)
- Actualizado `models.py` e `init.sql`: añadido estado `compliance_flagged` al enum `ClaimStatus`
- Actualizado `agents.py`: Agente B marcado como `implemented`
- Añadido modo `MOCK_LLM=true` en `.env`: permite ejecutar el sistema completo sin créditos de API usando extracción por palabras clave y CoT por plantilla

**Infraestructura — completado 15/05/2026**
- Docker Compose con 5 servicios operativos (backend, frontend, chromadb, mariadb, adminer)
- Schema MariaDB: tablas `claims`, `agent_decisions`, `hitl_feedback` + seed de demo
- FastAPI operativo: `/health`, `/api/v1/claims`, `/api/v1/agents/status`
- Modelos SQLAlchemy async (`session.py`, `models.py`)
- Agente A — Orquestador LangGraph ReAct
- Mock APIs completas (8 tools `@tool` LangChain)
- Frontend Streamlit skeleton operativo

**Pendiente**
- Agentes C, D, E, G
- Ingesta de pólizas en ChromaDB y dataset sintético de siniestros
- Dashboard Streamlit completo con CoT visible
- Tests E2E
- Entrega 3: integración Agent B ↔ Agent C (validación de contenido de adjuntos via VLM)

### v0.1.0 — Entrega 1 *(entregada 08/05/2026)*
- Diagnóstico AS-IS del proceso de Seguros Pepín
- Diseño conceptual de la arquitectura agéntica
- Catálogo de agentes A–H con trazabilidad a pain points
- Stack tecnológico definido
- Roadmap del TFM
