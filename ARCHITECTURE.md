# InsurAI system architecture

InsurAI is a research prototype that prepares vehicle-claim evidence for
surveyor review. It does not make an insurance decision. The running
application is a FastAPI backend, a React/TypeScript frontend, and an
image-processing pipeline implemented in the canonical `modules/` packages.

## Runtime layout

```text
Browser (React + Vite, port 5173)
       │ HTTP / JSON + multipart image upload
       ▼
FastAPI (backend/app/main.py, port 8000)
  ├── /api/pipeline/run       full sequential assessment
  ├── /api/modules/{id}/...   development module inspection routes
  ├── /api/health             component readiness
  └── /health                 process health
       │
       ▼
PipelineOrchestrator → M0 → M1 → M2 → M3 → M4 → M5 → M6 → M7
```

The API and pipeline are in `backend/app/`. Small Windows-safe adapters under
`backend/app/services/` load canonical implementations under `modules/` by
module name. This avoids relying on Git symlink support. The mapping is recorded
in `runtime_service_adapters.json` and checked by the backend tests. Checkpoint
paths are resolved relative to the repository, not the developer's current directory.

The synchronous pipeline is usable without Redis. Celery and Redis support
exists for configured background claim tasks; it is not required for local
image assessment. The development frontend runs under Vite and proxies/requests
the local API. See [README quick start](README.md).

Both platform launchers fast-forward from the configured Git upstream and
pull Git LFS objects before setup. They refuse to overwrite tracked local
changes or reconcile diverged branches; `INSURAI_SKIP_SYNC=1` runs the current
checkout when offline.

## M0–M7 data flow and boundaries

| Stage | Runtime responsibility | Output boundary |
|---|---|---|
| M0 | Image-quality warnings and face/plate detection/redaction signals | Redaction coverage is unvalidated; never treat this as a privacy guarantee. |
| M1 | ELA and metadata-based authenticity indicators | Heuristic review index only; not a calibrated fraud probability or accusation. |
| M2 | Vehicle category classification | Unknown/low-confidence outputs are surfaced for review; unsupported make/model/year is not inferred. |
| M3 | Vehicle-part segmentation proposals | Masks and labels are model suggestions and can be absent or incorrect. |
| M4 | Visible-damage segmentation proposals and part attribution | Six interim demo classes; predictions require surveyor confirmation. |
| M5 | Monocular depth and geometry analysis over available damage/part regions | Metric magnitudes can be withheld; grades/uncertainty must accompany measurements. Apple DepthPro may download from Hugging Face on first use. |
| M6 | Quote-driven repair line arithmetic when source-linked quote details exist | No fallback market price or claim settlement decision. Missing verified quote data is withheld. |
| M7 | Deterministic evidence summary/report draft | Draft only. An authorized surveyor remains responsible for review and decision. |

`PipelineOrchestrator` threads the original image and structured outputs through
the stages. Failed, skipped, unknown, or unavailable upstream results must not
be presented as successful evidence. Its endpoint response includes stage
status and errors; frontend panels render backend results rather than invented
demo values.

## Model loading and distribution

The required local checkpoints are registered in `model_registry.json` and
stored through Git LFS. `scripts/setup_models.py` validates exact size and
SHA-256 and creates the M4 compatibility alias. Runtime model services load
weights lazily and cache loaded model instances. Optional training checkpoints
are not required for a clean clone. M5's external DepthPro snapshot is pinned in
the M5 config and remains outside the Git LFS bundle.

## Frontend

The frontend contains an assessment desk, full image assessment view, and
module-review panels. The overview avoids unstated model capabilities and
prominently explains human approval. Frontend modules are under
`frontend/src/components/`; M0/M1/M3/M4/M6 renderers live beside their canonical
module packages. The browser keeps the upload preview in memory. The development
image endpoint is not a production claim-record workflow.

## Known system constraints

- The M0 redaction detectors have not been evaluated for recall on a labeled,
  representative privacy dataset.
- M1 is heuristic and uncalibrated; no fraud accuracy or probability is
  established.
- No independent held-out dataset supports release accuracy claims for M2–M7.
- M5 uses a separately downloaded external model and may be slow on CPU.
- Public-facing deployment needs institution-approved privacy notice, legal
  basis, retention/deletion, access-control, security, and vendor arrangements.
- The DPDP readiness report is an engineering assessment, not certification or
  legal advice. See `docs/system_audit/DPDP_READINESS_2026-12-20.md`.

Detailed source mapping and limitations are recorded in
`docs/system_audit/SYSTEM_ARCHITECTURE_AUDIT.md` and the module reports.
