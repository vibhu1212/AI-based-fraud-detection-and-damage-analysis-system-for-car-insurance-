# System Architecture Audit — Initial Evidence

Date: 2026-12-08

## Runtime topology

- ASGI application: FastAPI in `backend/app/main.py`.
- API surfaces: claim/auth/policy/storage/ICVE and module/pipeline routes under `backend/app/api/`.
- Module routes: `POST /api/modules/{module_id}/process`, sample-gallery routes, and `POST /api/pipeline/run`.
- Full pipeline: `backend/app/pipeline/orchestrator.py`, synchronous sequential orchestration called from the async API through a thread-pool executor.
- Frontend: Vite + React + TypeScript in `frontend/`; scripts expose dev/build/lint/preview but no dedicated test script.
- Canonical model logic: Python packages in `modules/m*`; Windows-safe adapters under `backend/app/services/` import the active implementations. The adapter map is in `runtime_service_adapters.json`. The repository also contains parallel legacy/research directories and frontends, so directory names alone do not identify active code.

## Observed module responsibilities

| Module | Runtime responsibility observed in code | Important boundary |
|---|---|---|
| M0 | IQA-like metrics plus PII masking/redaction; pipeline uses redacted image downstream | Quality gate currently records pass/fail but pipeline continues after failure; quality signals need validation against human labels |
| M1 | EXIF analysis, ELA features, NGIML CASIA v2 image-forgery localization map summarized into an uncalibrated review index | Advisory manipulation evidence only; no vehicle-claim validation or fraud probability; ELA/EXIF fallback if model load/inference fails |
| M2 | YOLO classification into broad vehicle categories | Current service is not the make/model/year identifier described in some older docs; unknown labels currently map to `CAR` |
| M3 | Part segmentation and optional internal-part inference | Active implementation loaded through a Windows-safe service adapter |
| M4 | Damage segmentation, severity, part attribution | Active implementation loaded through a Windows-safe service adapter |
| M5 | Monocular/metric depth and damage/part geometry | Requires uncertainty-aware interpretation; output validity and scientific measurement claims need the M5 phase audit |
| M6 | Rule-based repair-cost estimate | Core estimator and API module route differ; module route currently hardcodes vehicle details and has fallback amounts |
| M7 | Structured report, overlay, optional OpenRouter-generated insights | Full pipeline provides context; independent M7 route re-runs the entire pipeline |

## Data and coordinate flow

Uploads are read as bytes and decoded by OpenCV using `IMREAD_COLOR` into BGR arrays. M0 output includes a redacted image; the orchestrator passes that image to M2–M7 while M1 receives original image pixels and original bytes. M3/M4 detection contracts carry boxes/polygons and confidence; M5 consumes part/damage geometry. Coordinate scale/origin and mask serialization are not uniformly declared in one versioned schema; current Pydantic result types are partly typed and partly `Dict[str, Any]`.

## Integration paths and non-isolated module tests

- Full pipeline default order is M0, M1, M2, M3, M4, M5, M6, M7; the fast list omits M5.
- The module-test endpoint's M4 handler runs M3 before M4 for attribution.
- M5 handler runs M3, M4 and M2 before depth inference.
- M6 handler runs M3, M4 and M5; it currently seeds vehicle information with Maruti Suzuki Swift, three years old, and contains fallback costs. This is not a reliable isolated valuation path.
- M7 module-test handler calls `PipelineOrchestrator.run`, so selecting M7 executes the full pipeline rather than report generation alone.
- `/api/pipeline/run` processes uploaded files in a serial loop. Synchronous pipeline execution is moved to an executor, but the timeout and worker cancellation behavior needs targeted validation.

## Evidence limitations

This is an initial source-level map, not a complete contract verification. Root architecture docs contain claims that do not match current runtime behavior (for example fine-grained M2 recognition, multiple router paradigms, and RAG components). Existing test failures further show stale M3/M4 expectations. Reports and checkpoints for protected modules are read-only evidence and are not used to change their implementation.
