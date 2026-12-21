# InsurAI — Vehicle Insurance Damage Assessment

**AI drafts; a human surveyor approves.** InsurAI is a research prototype for evidence collection and vehicle-damage assessment. It does not approve or reject claims, calculate payable settlements, or replace an authorized surveyor.

## Quick start

Install Git LFS once, then make a shallow clone and launch the application. The
shallow clone avoids downloading the repository's older development history;
Git LFS still fetches the required model payloads automatically.

```bash
git lfs install
git clone --depth 1 https://github.com/vibhu1212/AI-based-fraud-detection-and-damage-analysis-system-for-car-insurance-.git
cd AI-based-fraud-detection-and-damage-analysis-system-for-car-insurance-
```

Launch with one command; the launcher bootstraps dependencies, validates model
checksums, and starts the backend and frontend:

```bash
# Linux or macOS
./start.sh
```

On Windows, double-click `start.bat` or run it from Command Prompt. Each launch
first fast-forwards the current branch from its configured Git upstream and
pulls the current Git LFS objects, then verifies the five required model files,
creates an isolated backend environment, installs CPU PyTorch by default,
installs backend/frontend dependencies, creates `backend/.env` from the example
if needed, and runs diagnostics. Internet access is needed for Git/LFS sync and
package installation. Sync stops safely when tracked local edits exist or the
local branch has diverged. Set `INSURAI_SKIP_SYNC=1` to launch the current local
revision without contacting Git; required model files must already be present.

For NVIDIA CUDA 12.4 on Linux or Windows, choose the CUDA build during setup:

```bash
python scripts/bootstrap.py --cuda
```

The launchers preserve the selected CPU/CUDA build. CPU inference is the default. The normal assessment defers M5 so a CPU-only/offline run does not unexpectedly download or load the large Apple DepthPro model. The frontend has an explicit M5 opt-in; the first opt-in run may download the external model and take several minutes on CPU. Its institutional license review is still open.

**Minimum software:** Python 3.10, 3.11, or 3.12; Node.js 18+, npm, and Git LFS. Python 3.13 is not supported by the currently pinned ML dependencies. If `start.bat` is launched with Python 3.13, it will use Python 3.12 automatically when the Windows Python launcher (`py -3.12`) can find it; otherwise install Python 3.12 and rerun. The five
required checkpoints total approximately 230 MB. Fresh install, backend tests,
health endpoints, and frontend build passed on Linux, Windows, and macOS GitHub
Actions runners (CI run `50660117457`, Python 3.12 and Node 20). GPU/CUDA and
Apple MPS inference, other OS versions/architectures, and M5 first-use model
download are not verified.

## What the modules do

| Module | Current implementation | Human-review boundary |
|---|---|---|
| M0 — Image quality and privacy | Image quality warnings, face/plate detection and redaction | Privacy performance has not been independently revalidated for this release |
| M1 — Fraud screening | ELA/EXIF heuristics; no trained EfficientNet checkpoint is present in Git, LFS, or the local repository history examined for this handover | Screening signal only, not a calibrated fraud probability; M1 health reports `heuristic_only` until a compatible checkpoint is supplied |
| M2 — Vehicle identification | YOLO vehicle classifier | Unknown or low-confidence outputs require review |
| M3 — Part segmentation | YOLO11l-seg candidate part masks | Segmentation is not confirmed part identity |
| M4 — Damage segmentation | YOLO11x-seg six-class demo checkpoint: crack, dent, glass shatter, lamp broken, scratch, tire flat | Candidate regions require surveyor confirmation; benchmark results are not claim-level accuracy |
| M5 — Depth and geometry | Apple DepthPro monocular depth and geometry analysis | Metric measurements may be withheld; calibration and physical inspection remain necessary |
| M6 — Valuation | Decimal arithmetic on a human-supplied, source-linked workshop/OEM quote | No automatic market-price or settlement estimate |
| M7 — Assessment report | Evidence-grounded deterministic report draft | Human surveyor review is required; no automatic approve/reject decision |

M0 face/plate redaction is not independently validated and must not be treated as a privacy guarantee or compliance control. The development upload flow explains this limitation and requires an authorization acknowledgement. Claim-photo uploads store originals; institutional retention, privacy notice, access, and deletion policies must be approved before live use. See the [DPDP privacy readiness and data-flow audit](docs/system_audit/DPDP_READINESS_2026-12-20.md).

The backend is FastAPI; the frontend is React, TypeScript, and Vite. The default pipeline runs M0–M4 and M6–M7. M5 can be requested explicitly with the frontend option or by passing `?modules=M0,M1,M2,M3,M4,M5,M6,M7` to `/api/pipeline/run` in development mode. API documentation is served at `http://127.0.0.1:8000/api/docs` while the backend is running.

The M1 missing-model warning is not a path bug: the EfficientNet-B4 trained checkpoint is not part of the delivered artifacts. The detector now reports its exact expected path and that the heuristic fallback is active. If the original checkpoint is recovered and verified, set `FRAUD_DETECTOR_MODEL_PATH` in `backend/.env` to its path; the checkpoint must match the repository's EfficientNet-B4 two-class state-dict/JIT format. Until that artifact is supplied, the repository cannot run trained M1 inference and must not describe heuristic results as model predictions.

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

GitHub Actions runs source backend tests, frontend lint/build, registry/LFS
checks, and clean Windows/macOS installation tests that fetch the required LFS
payloads.

Run diagnostics with:

```bash
python scripts/diagnose.py
python scripts/diagnose.py --check-health
```

If an assessment exceeds the API timeout or another run is still active, the
backend can return a compact `error` or `busy` response without module result
arrays. The frontend now shows that message as a pipeline error instead of
trying to render it as a completed assessment. On a CPU-only computer, leave
the optional M5 setting off for the standard pipeline; M5 remains an explicit,
potentially slow depth-model run.

## Configuration and deployment

`backend/.env.example` lists configuration keys. The bootstrap copies it to the ignored `backend/.env` only when that file does not exist. Review all values before use. Production startup requires a unique JWT secret and explicit CORS origins. Redis is optional for the synchronous pipeline and required only for configured background tasks.

Docker deployment, institutional ownership transfer, a stable release, and
production deployment have not yet been completed.

## Project documentation

- [Final handover status and open gates](docs/FINAL_HANDOVER_STATUS_2026-12-21.md)
- [Local end-to-end smoke evidence](docs/system_audit/LOCAL_E2E_SMOKE_2026-12-21.md)
- [Architecture](ARCHITECTURE.md)
- [Master execution plan](docs/system_audit/MASTER_EXECUTION_PLAN.md)
- [Progress tracker and test evidence](docs/system_audit/PROGRESS_TRACKER.md)
- [Repository handover audit](docs/system_audit/REPOSITORY_HANDOVER_AUDIT_2026-12-20.md)
- [Model registry and distribution](docs/system_audit/MODEL_DISTRIBUTION.md)
- [Cleanup report](docs/system_audit/CLEANUP_REPORT_2026-12-21.md)

The repository does not yet declare a root project license. Do not infer an open-source project license from the public GitHub repository or the owner’s permission to distribute the trained weights; institutional ownership and licensing still need to be recorded.
