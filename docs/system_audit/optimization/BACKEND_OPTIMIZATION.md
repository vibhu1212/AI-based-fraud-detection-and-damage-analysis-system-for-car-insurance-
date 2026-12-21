# Backend/API Reliability and Optimization

Updated: 2026-12-08

## Full-pipeline API changes

`backend/app/api/pipeline_api.py` now enforces:

- JPEG/PNG only (declared content type and decoded file signature/format);
- 10 MiB maximum per file, 40 megapixels maximum, and 10 files per request;
- valid, unique M0–M7 module IDs and supported M3 model names;
- one active full-pipeline job per backend process, with a short admission wait;
- timeout-safe admission: an asyncio timeout does not cancel the underlying thread, so GPU capacity stays reserved until the real worker completes;
- `asyncio.get_running_loop()` and background execution for the synchronous model pipeline.

The health endpoint no longer says M5 is available merely because the Python class imports; it avoids initializing/downloading the depth model during health checks. It also reports M0 PII asset presence separately from privacy validation, M6 price provenance as illustrative, and M7 LLM as disabled.

## Verification

`backend/tests/test_pipeline_api_guards.py` and `test_pipeline_api_route.py`: **17 passed**. Tests exercise valid decode, content/type mismatch, corrupted images, byte/pixel bounds, file-count cap, module validation, a fake-orchestrator API path, and cancellation while the synchronous worker continues. No model inference was run by these route tests.

No latency or throughput speedup is claimed. Baseline API latency and P95 concurrency have not yet been measured using production-like claim data. Admission control improves contention safety but deliberately serializes full pipeline work per process; deployment worker count and GPU sharing still need operational configuration.

## Remaining integration risks

- The current orchestrator and module-testing route are pre-existing dirty concurrent work and still contain fallback/hardcoded behavior documented in `CENTRAL_ISSUE_TRACKER.md`.
- A pipeline timeout cannot stop a thread safely; it returns an error while the worker continues, keeps capacity reserved, and logs that state. Process termination is still needed for a truly stuck native model call.
- The in-memory semaphore is process-local. Multiple API workers on one GPU can still overlap unless deployment uses one worker or shared GPU admission control.
- Upload bytes are held in memory up to 10 MiB per active request; infrastructure-level request/body limits and authentication/rate limiting remain necessary.
