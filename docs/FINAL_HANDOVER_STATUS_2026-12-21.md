# InsurAI handover status — 2026-12-21

## Status

**Prepared for review; not a complete production certification.** The repository
has a shallow-clone setup path, five required model checkpoints in Git LFS,
cross-platform install CI, a cleaned production tree in progress, and an updated
assessment UI. Remaining model, legal/privacy, credential, and end-to-end
validation limits are listed below for the receiving TIH-IoT team.

## Transfer and startup

Install Git LFS once, then clone the current branch shallowly. LFS fetches the
five required checkpoint payloads. Run `./start.sh` on Linux/macOS or double
click `start.bat` on Windows; each launcher runs bootstrap, diagnostics, and
starts the local backend/frontend.

Verified hosted runner matrix: GitHub Actions run
[`50802445667`](https://github.com/vibhu1212/AI-based-fraud-detection-and-damage-analysis-system-for-car-insurance-/actions/runs/50802445667)
for cleanup commit `d34e34f` passed all five jobs: Linux backend tests,
frontend lint/build, model registry/LFS checks, and clean Windows/macOS
bootstrap, model verification, backend tests, API health checks, and frontend
builds. This is not evidence for every operating-system version or GPU.

The required model payloads are about 230 MB. The five current production model
files are face detector, plate detector, vehicle category classifier, vehicle
part segmentation checkpoint, and M4 interim damage segmentation checkpoint.
All are size/SHA-256 validated. M4 creates a compatibility alias during setup.
An OC-017 M4 research checkpoint plus its validation metrics is preserved on
`archive/pre-production-cleanup-2026-12-21`; it is not the production default
because current validation is low and production readiness is not established.

## What was changed

- Removed 160 tracked research-only, output, planning, presentation, and
  development files from production `main`; exact paths are in
  `system_audit/CLEANUP_MANIFEST_2026-12-21.txt`.
- Pushed a preservation branch containing the pre-cleanup tracked state and
  OC-017 research model evidence. No Git history rewrite or force push occurred.
- Rewrote the architecture and frontend overview to match active code. Removed
  unsupported make/model/year, RAG, dual-model, VLM, and auto-decision claims.
- Changed the M7 interface to say draft/surveyor review, removed the benchmark
  and M3 playground routes, removed external font-CDN use, and improved mobile
  layout after browser screenshot review.
- Removed package dependencies with no imports in the shipped runtime or test
  suite: Kaggle API, scikit-learn, imagehash, and websocket-client.
- Kept the M0 privacy page explicit: redaction is not validated as a privacy
  guarantee and is not a substitute for institutional controls.

## Verification evidence

- Local isolated backend suite after cleanup: **221 passed, 36 warnings**.
- Frontend `npm run lint` and `npm run build`: passed.
- Local `./start.sh`: bootstrap and diagnostics passed; backend and Vite started.
- Local browser renders at 1440 px and 390 px were reviewed. `/health` and
  `/api/health` both returned HTTP 200.
- `scripts/setup_models.py --audit-only`: present local registered weights and
  generated M4 alias passed size/hash checks.
- CI run `50802445667` passed after the cleanup commit. Hosted tests cover the
  configured runners and CPU setup only; they do not establish every hardware
  combination or full browser upload-to-report behavior.

## Required receiving-team decisions and unresolved limits

1. **Privacy/legal:** This is not a statement of DPDP Act compliance. The
   institution must confirm fiduciary/processor roles, purpose/lawful basis,
   notices, rights handling, retention/deletion, backup policy, encryption,
   access logging, incident handling, and vendor terms. M0 redaction recall is
   not measured on a labeled set.
2. **Credentials:** Historical OpenRouter and Kaggle exposures remain in Git
   history. The owner must rotate/revoke them and review provider usage. No
   history rewrite was performed. Local credential files are removed as part
   of the workspace cleanup; deletion does not revoke credentials.
3. **Licensing/provenance:** Owner permission covers project weights. Upstream
   data terms, Ultralytics framework terms, CarDD evidence, and the external
   Apple DepthPro license need institutional review. No root project license
   is declared.
4. **Model validation:** M0/M1/M2/M5/M6/M7 do not have representative,
   adjudicated held-out sets for accuracy/calibration claims. OC-017 M4 results
   are below the recorded target and not from a held-out test set.
5. **M5:** Apple DepthPro is outside the Git LFS bundle and can download on
   first use. Empty-cache setup, Apple MPS, and practical full CPU pipeline
   timing are not verified. GPU performance evidence is local-only.
6. **System flow:** Windows/macOS CI checks install, backend tests, health, and
   frontend build. It does not upload real images through the browser to a
   final report. Redis/Celery deployment and institutional ownership transfer
   are also unverified.
7. **Release:** No stable release tag, formal GitHub Release, destination
   organization migration, or institutional owner transfer has been completed.

See [central tracker](system_audit/CENTRAL_ISSUE_TRACKER.md), [progress
tracker](system_audit/PROGRESS_TRACKER.md), [DPDP readiness
report](system_audit/DPDP_READINESS_2026-12-20.md), [security audit
](system_audit/SECURITY_AUDIT_2026-12-20.md), and [cleanup report
](system_audit/CLEANUP_REPORT_2026-12-21.md) for details.
