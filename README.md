# Verificación facial robusta a cubrebocas y lentes — pipeline MLOps/GitOps

Sistema de verificación 1:1 ("¿esta persona es quien dice ser?") para control de acceso,
diseñado para seguir funcionando cuando la persona usa **cubrebocas, lentes o ambos**.
El foco del proyecto es el **ciclo de vida en producción**: CI, pruebas de código y datos,
versionado de modelos, despliegue continuo GitOps, monitoreo de deriva y auditoría.

## Arquitectura

```
push/PR ──► CI ─────────────────────────────────────────────────────────────┐
            ├─ ruff (lint)                                                  │
            ├─ pytest: unitarias, contrato de datos, API, punta a punta     │
            └─ build Docker + prueba de humo (modelo sintético)             │
                                                                            ▼ (sólo main, CI en verde)
CD ─► entrenar ─► desplegar-staging ─► validar-staging ─► promover-produccion
      │ LFW + oclusiones      │ imagen Docker versionada     │ replay 14 días     │ aprobación manual
      │ v1 vs v2              │ smoke + carga ligera         │ PSI / FAR / FRR    │ (environment)
      │ compuertas de calidad │ push a GHCR + Release        │ issue si alerta    │ commit GitOps
      │ registro + auditoría  │ commit deploy/staging.yaml   │                    │ production.yaml
Monitoreo programado (semanal) ─► descarga modelo de producción, verifica SHA-256, mide deriva, abre issue
```

| Componente | Archivo |
|---|---|
| Datos, partición por identidad, pares | `src/faceverif/data.py` |
| Contrato de datos (pruebas de datos) | `src/faceverif/data_checks.py` |
| Oclusiones sintéticas | `src/faceverif/occlusion.py` |
| Modelos v1 / v2 | `src/faceverif/model.py` |
| Métricas biométricas (AUC, EER, FAR, FRR) | `src/faceverif/metrics.py` |
| Entrenamiento + compuertas + registro | `src/faceverif/train.py` |
| Registro de modelos (versionado en Git) | `src/faceverif/registry.py`, `registry/models.json` |
| Promoción GitOps | `src/faceverif/promote.py`, `deploy/environments/*.yaml` |
| API (Flask + gunicorn) `/health` `/verify` `/metrics` | `src/faceverif/serve.py` |
| Monitoreo de deriva | `src/faceverif/monitor.py` |
| Auditoría encadenada por hash | `src/faceverif/audit.py`, `audit/pipeline_audit.jsonl` |
| Parámetros versionados | `params.yaml` |

## Uso local

```bash
make install          # dependencias
make test             # 30 pruebas
make train-quick      # pipeline completo con datos sintéticos (sin red)
make train            # pipeline con LFW real
make serve            # API en http://localhost:8080
```

## Limitaciones conocidas

* Modelos clásicos (LBP/HOG + LDA) por restricción de CPU y tiempo de CI; no compiten con
  embeddings profundos (ArcFace). Ruta de evolución documentada en el reporte.
* Las oclusiones son sintéticas; falta validar con fotos reales con cubrebocas.
* Asume rostros ya recortados y alineados; no incluye detección ni prueba de vida (anti-spoofing).
* LFW no trae atributos demográficos: no se pudo auditar sesgo por género o tono de piel.
* Datos biométricos = datos personales sensibles (LFPDPPP): la API no guarda imágenes ni embeddings.
