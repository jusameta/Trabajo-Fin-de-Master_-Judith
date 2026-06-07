# Checklist de validación documental — Daños Propios

**Agente B · Validación documental** · Proceso SP-PCS-009.1 (Daños Propios de vehículo de motor)

**Fuente oficial:** Seguros Pepín, S.A. — *"Documentos Necesarios para Reclamar Daño Propio"* (anexo del Procedimiento de Reclamaciones PEPIN-PRD-LR-0001). Las validaciones de datos derivan de la actividad 7.2 del procedimiento y de las reglas de negocio SP-PCS-09.

> Alcance: **solo Daños Propios** (decisión de equipo para la entrega del 9 de junio). DPA y RC quedan fuera del PoC.

---

## 1. Documentos obligatorios

Estos siete son exigidos siempre por Pepín para abrir una reclamación de daño propio:

1. **Acta policial certificada**
2. **Aviso de accidente** del asegurado y/o conductor (formulario PEPIN-FRM-LR-0003)
3. **Copia de licencia de conducir** (verificar vigencia)
4. **Copia de la matrícula** del vehículo
5. **Copia de la cédula del propietario** del vehículo
6. **Cotización de la reparación**
7. **Fotos del vehículo** donde se visualicen los daños

## 2. Documentos condicionales

Solo se exigen si se cumple el disparador:

| Documento | Se exige cuando… |
| --- | --- |
| Acto de venta notarizado y legalizado por la PGR | El vehículo **NO** está a nombre del reclamante |
| Certificación de la financiera (reciente, sellada, firmada, notarizada y legalizada por la PGR) | El vehículo está **bajo financiamiento** |

Esta lógica condicional es la parte interesante del agente: no basta con comprobar "están los 7", hay que evaluar la titularidad y el financiamiento para saber qué condicionales aplican.

## 3. Validaciones de datos (no son documentos, pero el agente las comprueba)

| Validación | Origen |
| --- | --- |
| Póliza vigente en la fecha del siniestro | Procedimiento 7.2-B |
| Prima pagada / al día | Procedimiento 7.2-D |
| Siniestro reportado (en plazo) | Procedimiento 7.2-C |
| Cobertura aplica al daño reclamado (verificación fina → Agente D) | Procedimiento 7.2-F |
| Conductor vs. titular: si el conductor no es el dueño, el cheque sale a nombre del propietario | Regla R-SP-PCS-09-002 |
| Cobertura restante si hubo reclamación previa | Regla R-SP-PCS-09-003 |
| Deducible aplicable | Regla R-SP-PCS-09-004 |

Varias de estas validaciones necesitan un **mock de ArNes** para consultar póliza activa y prima (pendiente de construir, según el Plan de Datos del equipo).

## 4. Comportamiento del Agente B

- **Clasifica** la entrada separando texto del cliente y adjuntos.
- **Deriva los documentos visuales al Agente C** (extracción multimodal) para leer su contenido.
- **Invoca al Agente G** (cumplimiento, listas OFAC/ONU) *antes* de pasar al Agente C; si hay coincidencia, **detiene el flujo**.
- Puede **pedir información adicional al cliente** directamente si falta algo.
- **Recomienda, no decide**: bajo Human-in-the-Loop, la decisión final es humana.

## 5. Salida estructurada esperada

El agente devuelve un objeto con: `is_valid`, `missing_docs`, `pending_conditional`, `data_validation`, `next_action` (`PROCEED_TO_AGENT_C` / `REQUEST_MORE_INFO` / `STOP_COMPLIANCE_FLAG` / `ESCALATE_HITL`) y `reasoning` (Chain-of-Thought visible para trazabilidad).

---

### Expedientes de ejemplo disponibles en Drive
Para generar casos sintéticos y probar el agente: `0128002-DP.pdf` (daño propio, incendio de vehículo) y los expedientes 127494 / 126822.

### Pendientes a confirmar
- Si la **cotización** y el **acta policial** son exigibles ya en apertura o llegan en fases posteriores del flujo.
- Construcción del **mock de ArNes** (póliza vigente, prima).
