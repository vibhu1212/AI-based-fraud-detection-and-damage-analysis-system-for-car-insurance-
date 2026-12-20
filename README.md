# InsurAI — Vehicle Insurance Damage Assessment

**AI drafts; a human surveyor approves.** InsurAI is a research prototype for evidence collection and vehicle-damage assessment. It does not approve or reject claims, calculate payable settlements, or replace an authorized surveyor.

## Quick start

Install Git LFS once, then clone and set up the repository:

```bash
git lfs install
git clone https://github.com/vibhu1212/AI-based-fraud-detection-and-damage-analysis-system-for-car-insurance-.git
cd AI-based-fraud-detection-and-damage-analysis-system-for-car-insurance-
python scripts/bootstrap.py
```

The bootstrap verifies the five required model files, creates an isolated backend environment, installs CPU PyTorch by default, installs backend/frontend dependencies, creates `backend/.env` from the example if needed, and runs diagnostics. It needs internet access for package installation. Start both services with `./start.sh` on Linux/macOS or `start.bat` on Windows.

For NVIDIA CUDA 12.4 on Linux or Windows, choose the CUDA build during setup:

```bash
python scripts/bootstrap.py --cuda
```

The launchers preserve the selected CPU/CUDA build. CPU inference is the default; M5 depth inference may be very slow on CPU. M5 uses Apple DepthPro from Hugging Face, outside the LFS bundle, and may download it on first use. Its institutional license review is still open.

**Minimum software:** Python 3.10+, Node.js 18+, npm, and Git LFS. The five required checkpoints total approximately 230 MB. This fresh installation and service flow has been tested on Linux x86_64 only. Windows, macOS, Apple MPS, and an empty-cache M5 download have not yet been verified.

## What the modules do

| Module | Current implementation | Human-review boundary |
|---|---|---|
| M0 — Image quality and privacy | Image quality warnings, face/plate detection and redaction | Privacy performance has not been independently revalidated for this release |
| M1 — Fraud screening | ELA/EXIF heuristics; optional EfficientNet weights are not shipped or enabled | Screening signal only, not a calibrated fraud probability |
| M2 — Vehicle identification | YOLO vehicle classifier | Unknown or low-confidence outputs require review |
| M3 — Part segmentation | YOLO11l-seg candidate part masks | Segmentation is not confirmed part identity |
| M4 — Damage segmentation | YOLO11x-seg six-class demo checkpoint: crack, dent, glass shatter, lamp broken, scratch, tire flat | Candidate regions require surveyor confirmation; benchmark results are not claim-level accuracy |
| M5 — Depth and geometry | Apple DepthPro monocular depth and geometry analysis | Metric measurements may be withheld; calibration and physical inspection remain necessary |
| M6 — Valuation | Decimal arithmetic on a human-supplied, source-linked workshop/OEM quote | No automatic market-price or settlement estimate |
| M7 — Assessment report | Evidence-grounded deterministic report draft | Human surveyor review is required; no automatic approve/reject decision |

M0 face/plate redaction is not independently validated and must not be treated as a privacy guarantee or compliance control. The development upload flow explains this limitation and requires an authorization acknowledgement. Claim-photo uploads store originals; institutional retention, privacy notice, access, and deletion policies must be approved before live use. See the [DPDP privacy readiness and data-flow audit](docs/system_audit/DPDP_READINESS_2026-12-20.md).

The backend is FastAPI; the frontend is React, TypeScript, and Vite. The full pipeline endpoint is available at `/api/pipeline/run` in development mode. API documentation is served at `http://127.0.0.1:8000/api/docs` while the backend is running.

## Models

[`model_registry.json`](model_registry.json) records model paths, sizes, SHA-256 checksums, runtime metadata, and distribution notes. Required weights are stored with Git LFS. A normal clone with Git LFS installed fetches the payloads automatically. Run model setup once to verify the weights and create the M4 compatibility alias:

```bash
python scripts/setup_models.py
```

After model setup, `python scripts/setup_models.py --audit-only` performs a read-only checksum audit.

For approved offline transfer, place registered model filenames at the ZIP root and install them with:

```bash
python scripts/setup_models.py --offline-bundle /path/to/insurai-models.zip
```

See [model distribution and licensing notes](docs/system_audit/MODEL_DISTRIBUTION.md). The weights have owner authorization for repository submission; upstream framework/data terms and the external M5 model license are recorded separately.

## Verification

```bash
cd backend
python -m pytest -q tests
cd ../frontend
npm ci
npm run lint
npm run build
```

GitHub Actions runs backend tests, frontend lint/build, and registry/LFS checks. Some backend tests skip when optional research checkpoints or datasets are absent. CI is source-only and intentionally does not download the LFS payloads.

Run diagnostics with:

```bash
python scripts/diagnose.py
python scripts/diagnose.py --check-health
```

## Configuration and deployment

`backend/.env.example` lists configuration keys. The bootstrap copies it to the ignored `backend/.env` only when that file does not exist. Review all values before use. Production startup requires a unique JWT secret and explicit CORS origins. Redis is optional for the synchronous pipeline and required only for configured background tasks.

Docker deployment, Windows/macOS runtime testing, institutional ownership transfer, a stable release, and production deployment have not yet been completed.

## Project documentation

- [Architecture](ARCHITECTURE.md)
- [Master execution plan](docs/system_audit/MASTER_EXECUTION_PLAN.md)
- [Progress tracker and test evidence](docs/system_audit/PROGRESS_TRACKER.md)
- [Repository handover audit](docs/system_audit/REPOSITORY_HANDOVER_AUDIT_2026-12-20.md)
- [Model registry and distribution](docs/system_audit/MODEL_DISTRIBUTION.md)

The repository does not yet declare a root project license. Do not infer an open-source project license from the public GitHub repository or the owner’s permission to distribute the trained weights; institutional ownership and licensing still need to be recorded.
