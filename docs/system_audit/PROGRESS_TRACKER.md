# Progress Tracker

Last updated: 2026-12-20

## Cross-platform clean-install verification (commit `bfb95bd`)

- CI run [`50659732283`](https://github.com/vibhu1212/AI-based-fraud-detection-and-damage-analysis-system-for-car-insurance-/actions/runs/50659732283) passed all five jobs: Linux backend source suite, frontend lint/build, model registry/LFS checks, and fresh Windows and macOS installs.
- The Windows/macOS jobs checked out required Git LFS payloads, ran `scripts/bootstrap.py` in clean Python 3.12/Node 20 environments, ran the complete backend suite, started the backend and checked `/health` plus `/api/health`, and linted/built the frontend.
- Fixed two Windows portability issues found during this sequence: invoking npm's `.cmd` shim through `cmd.exe` (`d63f7a5`) and removing non-ASCII startup/shutdown console output that crashed ASGI startup under the Windows code page (`bfb95bd`). A test assertion was also made platform-neutral (`2c694a1`); the smoke checker now includes startup logs on failure (`02290da`).
- This verifies the CI runner configurations only. GPU/CUDA, Apple MPS inference, all OS versions/architectures, M5 empty-cache provisioning, and real image-to-report flow on Windows/macOS remain unverified. Handover is still blocked by the other open tracker items.

## Latest update (2026-12-20, commits `9de687d`–`bc37254`)

- The public README now reflects the tested quick start, model behavior, and known limitations (`9de687d`). The root Kaggle credential file was removed from the current Git tree and added to `.gitignore` (`bc37254`); it remains in historical Git objects. The credential was not printed. Rotate/revoke Kaggle credentials, and rotate/revoke the historical OpenRouter credential already recorded below. No history rewrite was performed.
- Pre-existing untracked `.sisyphus/handoff.md` also contains OpenRouter and Roboflow credential strings. It was not staged or pushed; `.sisyphus/` is now ignored in `6d5bc14`. Revoke/rotate those credentials as well.
- GitHub Actions for `bc37254` is running at time of this update. Previous CI for `9de687d` passed; do not mark this update green until the current run completes.

## M0 follow-up verification

- Source review found that PII output metadata always set `ocr_validated=true`, including when PaddleOCR was unavailable and plate checks used detector/character-structure confidence fallback.
- M0 now reports whether OCR is available and a `plate_validation_mode` describing the actual fallback; regression tests cover both paths (**2 passed**).
- This corrects reporting semantics only. Face/plate recall, damage overlap behavior, and privacy performance remain unmeasured on labeled data; M0 remains partial.

## M1 follow-up verification

- The active M1 service emitted categorical findings including `high_probability_tampering` from uncalibrated ELA/EXIF heuristics. No held-out labeled fraud set or calibrated probability evidence is present.
- M1 retains the legacy bounded `fraud_score` field for API compatibility but now identifies it as `uncalibrated_review_index`, returns `fraud_probability: null`, and emits the neutral category `manual_review_indicators`.
- Focused service tests passed (**2 passed**), including invalid empty-image handling. Detection precision/recall, calibration, and cross-device behavior remain unmeasured; M1 is partial pending an adjudicated dataset.
- M1 renderer now labels the output an uncalibrated review index rather than a fraud percentage/probability. Active EXIF responses contain presence indicators instead of raw capture/device values; targeted privacy/service checks passed (**3 passed**), and the full backend suite passed (**210 passed, 34 warnings**). No accuracy or calibration metrics are claimed.

## M2 follow-up verification

- Rechecked M2 class mapping and current orchestration. Model-unavailable/error paths already produce `UNKNOWN`; low-confidence results set `needs_review`.
- Added a pipeline gate that skips car-specific M3/M4 when M2 is missing, unknown, non-car, or requires review; M6 already withholds valuation when M2 requires review or M4 is unavailable.
- M2 classifier, gate, and app-wiring tests passed (**26 passed**). The full backend suite initially exposed a misleading M6 reason when both M2 review and M4 skip applied; guard ordering was corrected and the final suite passed (**203 passed, 34 warnings**).
- CI for the first M1 commit exposed a test import path that only worked when pytest started at repository root. The test now adds the repository root explicitly; the full suite was rerun from `backend/`, matching CI, and passed with the same **203 passed, 34 warnings**.
- This is contract/guardrail verification, not classification accuracy. No independently labeled M2 dataset was found.

## M3/M4 integration follow-up

- Added an orchestrator regression test proving that a confident non-car result (BUS) skips both car-specific M3 and M4 services and returns empty part/damage evidence rather than running those models.
- Focused polygon, part-attribution, pipeline-safety, and M2 gate checks passed. After the new end-to-end gate test, the full backend suite passed **204 tests, 34 warnings** from the CI working directory (`backend/`).
- Existing local GPU smoke evidence reports successful M3/M4 checkpoint loading and execution on several vehicle-damage images, but no annotations were available; detection quality is not measured. M3/M4 model source/labels remain protected pending separate provenance and validation work.

## M5–M7 focused verification

- M5 measurement, risk-semantics, and ROI/polygon tests plus M6 quote/guardrail tests passed (**69 passed, 4 warnings**). These verify code contracts and synthetic geometry, not real-car physical measurement or pricing accuracy.
- M7 report, pipeline safety, and claim-task contract tests passed (**12 passed, 3 warnings**). Reports remain drafts requiring human review; no adjudicated report-factuality set is available.
- M5’s depth-estimator source is already modified in the shared worktree and was not overwritten. Existing GPU smoke evidence used a cached DepthPro revision; CPU completion, cold-cache institutional provisioning, and measurement ground truth remain unverified.

## M0 privacy/DPDP engineering follow-up

- Removed the unsupported DPDP compliance claim from the frontend. M0 redaction coverage is explicitly unvalidated and user-facing output requires inspection.
- M0 no longer skips detected faces or validated plates when they overlap damage. Regression tests confirm both detections are blurred. Detector availability and `pii_redaction_coverage_verified=false` are returned; missing detectors produce an incomplete status.
- Development pipeline logs/responses use generated `image_N` labels instead of source filenames. Persistent claim-photo object keys no longer embed source filenames. The development upload UI now explains potential face/plate/EXIF processing and requires an authorization acknowledgement.
- PaddleOCR setup respects host cache/home configuration. M1 parses original EXIF in memory but returns only minimized presence indicators; persistent originals may still retain metadata and require an institution-approved retention/access policy.
- Added `DPDP_READINESS_2026-12-20.md` with source-backed data flow, phased commencement note, implemented safeguards, and institutional blockers. Focused backend checks passed (**10 passed, 1 warning**); the full backend suite passed (**208 passed, 34 warnings**); frontend lint/build passed.
- No legal compliance claim is made: the Data Fiduciary/purpose/notice/grievance contact, retention and backup deletion schedule, production access/encryption controls, and representative PII recall validation remain open.

## Latest security and privacy update (2026-12-20; commits `71dfaf4`–`f2b8aa4`)

- Active M1 now returns derived EXIF indicators instead of raw tag values and labels its uncalibrated score as a review index. M0 respects host cache settings, does not suppress PII blur on damage overlap, and reports redaction coverage as unverified.
- Claim-photo uploads use a bounded read, validate actual JPEG/PNG bytes against MIME type, and reject images above 40 megapixels. Local storage reads now enforce claim ownership for customers while allowing surveyor/admin access.
- Full backend suite: **215 passed, 34 warnings**. Frontend lint/build and GitHub Actions backend/frontend/model-registry checks passed.
- M0/M1 accuracy, PII recall, retention/backup deletion, institutional DPDP notices/rights workflows, and production infrastructure controls remain unverified or institution-blocked.
- GitHub secret scanning still reports one open OpenRouter credential alert. Provider rotation/review is still required; no secret value was retrieved, and no history rewrite was performed.

## Latest privacy validation (2026-12-20)

- Debug module upload responses/logs no longer contain user-supplied filenames; bundled sample processing returns a generic label. Module-test output now declares upstream dependency scope. Focused route tests pass, and the full backend suite now passes **218 tests, 34 warnings**.

## Latest model/install verification (2026-12-20)

- A clean shallow clone of `38cb239` fetched all five required Git LFS payloads (~219 MiB). Normal model setup verified their registry hashes and materialized the M4 compatibility alias; a follow-up audit passed.
- Removed the unused tracked pnpm lockfile. Bootstrap and CI use npm and `package-lock.json`.
- This check verifies model delivery on Linux, not a full dependency bootstrap. Existing full Linux install evidence remains documented; Windows/macOS are not tested.
- Added a Windows/macOS CI matrix that fetches LFS models, runs the real bootstrap, backend tests, frontend lint/build, and backend health smoke. The first cross-platform CI run is pending; no platform support claim is upgraded until it passes.

## Latest update (2026-12-20, commits `fd2f6e3`–`9bc74ea`)

- Owner explicitly authorized submission of the five required project-trained weights. Git LFS uploaded five objects (~230 MB) in `fd2f6e3`; a clean shallow GitHub clone fetched actual payloads and verified registry hashes. Setup generated the M4 alias.
- Clean clone of commit `f0c1f55`: backend suite **169 passed, 20 skipped** using the pinned HTTPX test environment; `scripts/bootstrap.py --check-only` passed on Linux and diagnostics reported all required models ready. Optional model/data tests were skipped.
- GitHub Actions for `9bc74ea` passed all three jobs: backend **168 passed, 21 skipped**, frontend lint/build, and registry/LFS checks. This is the first green isolated CI run. Earlier red runs were due to unpinned framework drift (route registration), LFS pointer handling in source-only CI, and a missing root M6 JSON reference table; the commits above address them.
- Full `scripts/bootstrap.py` completed in a fresh shallow clone on Linux x86_64 with Python 3.12.3 and Node 20.19.4. It created `.env` from the template, installed PyTorch 2.5.1 CPU, installed requirements and frontend packages, and diagnosed all five required models as ready. The same host had a pre-existing Hugging Face DepthPro cache, so M5 external model provisioning was not tested from an empty cache.
- Fresh install environment regression: `backend/venv/bin/python -m pytest -q backend/tests` passed **173, skipped 20**; `npm ci`, lint, and production build passed; npm audit reports **0 vulnerabilities** after lockfile repair. Launching `./start.sh` served frontend `/` and backend `/health`, `/api/health`, and `/api/pipeline/health`; pipeline health reported 7/8 available with M5 deliberately `not_probed`. Models M2/M3/M4 loaded from LFS on CPU. App processes shut down cleanly.
- The broad initial PyTorch resolver attempted about 10 GB of CUDA wheels. Bootstrap now defaults to the official CPU PyTorch 2.5.1 wheel (~175 MB) and offers explicit NVIDIA CUDA 12.4 via `--cuda`; this preserves CPU-friendly installation while keeping a GPU option. The CUDA bootstrap itself has not been run from a clean environment.
- The full fresh Linux install and service smoke gates now pass. Windows/macOS install, Apple MPS, empty-cache DepthPro provisioning, full CPU M5 inference, and fresh-clone real-image M0–M7 submission remain unverified. Existing GPU real-image pipeline evidence is documented separately.


- Owner explicitly authorized submission of the five required project-trained weights. Git LFS upload succeeded: five objects, approximately 230 MB, pushed in `fd2f6e3`.
- Fresh shallow clone fetched all five LFS payloads. `python scripts/setup_models.py` verified required hashes and created the M4 alias; `python scripts/setup_models.py --audit-only` then exited 0. Optional research checkpoints are intentionally absent.
- Frontend lint/build and model-registry/LFS CI jobs passed for `5eb8d2d`. Backend CI still fails on mismatches between tests and source not yet committed; the latest backend result and uncommitted runtime changes are being reconciled. Do not claim the whole backend suite is green.
- Required-weight submission permission is recorded in `model_registry.json`. Separate third-party framework/data terms and M5 Apple AMLR review remain documented; no conclusion about those terms is inferred from owner authorization.

## Repository-level audit update (2026-12-20)

- Baseline checkout: `be2ba96729bc5cc4425244865c74ea84b69149ad` (`main`, `origin/main`); requested reference commit remains unspecified.
- The checkout was already substantially dirty on entry. No pre-existing edit was reverted, staged, committed, pushed, or deleted.
- Added `REPOSITORY_HANDOVER_AUDIT_2026-12-20.md` with the current repository/model inventory, confirmed blockers, and evidence limits.
- Observed disk usage: root about 74 GB, `.git` about 2.8 GB, `backend/models` about 613 MB, `frontend/node_modules` about 109 MB. Only one model path is tracked by Git; visible runtime model files are otherwise ignored or untracked.
- Newly recorded issues: model distribution/provenance and license unresolved; M4 service expected alias not present in the visible model directory; M3 production model selection not explicit; installer/model provisioning and fresh-clone verification are absent; stale README references; large mixed research/runtime tree.
- **No handover phase is complete.** Model delivery, cleanup, secret-history remediation, fresh install, full performance/E2E benchmark, platform validation, stable release, and ownership handover remain unverified or blocked.
- Added `model_registry.json` (12 observed checkpoints; SHA-256/size recorded) and `scripts/setup_models.py` for integrity audit and offline ZIP installation. `python3 scripts/setup_models.py --audit-only` passed for all 12 local files. Subsequent module smoke tests loaded the required M0/M2/M3/M4 models and M5; fresh-machine download was later verified through Git LFS as recorded above.
- Confirmed the M4 interim filename is a local symlink to the CarDD checkpoint; corrected the prior report finding. Setup materializes this alias after an approved install. M5 Hugging Face cache provisioning remains outside this registry.
- Added `docs/system_audit/MODEL_DISTRIBUTION.md` documenting supported commands and current blockers.
- The first full suite run using the host's unconstrained HTTPX 0.28.1 failed only during Starlette `TestClient` setup (181 passed, 1 error). Constrained `backend/requirements.txt` to `httpx>=0.26.0,<0.28.0`; reran in a temporary venv with HTTPX 0.27.2: **182 passed, 35 warnings in 12.43 s**. This venv reused system site packages, so a full clean dependency install remains pending.
- Frontend `npm run build` passed (Vite production bundle 301.60 kB JS, 24.79 kB CSS); `npm run lint` passed. These used existing `node_modules`, not a fresh npm install.
- Initial installer source audit found a hardcoded Windows venv, stale missing-script calls, absent macOS launcher, Linux port-killing, skipped model setup, and both npm/pnpm lockfiles. Refactored launchers to shared bootstrap; model-source and platform validation remain open.
- Security/portability scan found a likely OpenRouter token format in historical `backend/.env` at `dff665b2f1c4`; no secret value was printed. The local ignored `backend/.env` contains a custom-looking OpenRouter value. Rotation/revocation is a critical owner action; history rewriting was not done. Added `SECURITY_AUDIT_2026-12-20.md` and updated SEC-001/SEC-002.
- Removed hardcoded developer-home paths from the M3 dataset preparation script and M5 benchmark/research scripts; M3 archive locations are now root-relative defaults with environment-variable overrides. These Python files passed `py_compile`.
- Added `scripts/diagnose.py` for read-only platform/package/model-registry checks and optional backend health probing. It reports only whether a local `.env` exists, never its contents. `py_compile`, model audit (12 files plus M4 alias), and diagnostic execution passed; health correctly reported unreachable because no backend was running. Removed pnpm probing after Corepack's shim indicated it could initiate a network download.
- Added `scripts/bootstrap.py`; it preflights models before installing, creates/updates the repository-local backend venv based on a requirements hash, uses `npm ci` keyed to `package-lock.json`, creates `.env` only if absent, and runs diagnostics. Replaced `start.sh`/`start.bat` to use the shared bootstrap and avoid killing existing port owners. README no longer references absent `start.command` and now states the fresh-clone model blocker.
- Launcher verification: `bash -n start.sh`, Python compilation, `scripts/bootstrap.py --ports-only`, and `scripts/bootstrap.py --check-only` passed on the current Linux checkout. No dependency installation or service launch was performed. Windows batch execution and macOS execution remain unverified; M5 Hugging Face provisioning remains separate and may require first-run network access.
- Module model-load/E2E smoke evidence is in `MODULE_RUNTIME_SMOKE_2026-12-20.md`. M0 face/plate, M2, M3, M4 weights loaded on CPU; M1 remained intentionally heuristic-only. M5 DepthPro loaded offline and inferred on GPU. Actual vehicle close-up ran M0–M7 successfully on RTX 3050 (10.94 s, 4,231 MiB peak VRAM); two consecutive runs completed in 11.78 s then 4.51 s. M6 withheld price and M7 required human review.
- A first test fixture was a paper chart, not a vehicle. Its pipeline success and false semantic outputs exposed M0's current non-vehicle gap and were explicitly excluded from valid-vehicle evidence (M0-005). Full CPU pipeline exceeded 5:32 in M5 DepthPro and was interrupted (PERF-002). These findings prevent claims of all-platform readiness.
- Launcher regression found/fixed: M0 sets `HOME=/tmp` during OCR setup, so the launchers must export `HF_HOME` before backend startup for M5 cache reuse. Restored that pin in both wrappers. With `HF_HOME` set and HF offline, three additional actual damage photos completed full M0–M7 runs with M5 DepthPro success (13.00 s, 3.42 s, 4.37 s; no failed modules). The current interpreter lacks PaddleOCR, so M0 logged its contour/YOLO plate-validation fallback. No labels were available; this remains a small descriptive smoke set.
- M5 is now pinned in code and registry to cached Hugging Face revision `de816c8ce7168afcb231f96d501d72b869d0beda`; focused inference passed in HF offline mode on the available GPU. Apple AMLR license status is recorded as institutional review required; no fresh-clone provisioner or redistribution approval exists yet.
- Hardened the offline ZIP model installer against duplicate root entries and confirmed it does not overwrite a checksum-valid installed model. Focused temporary-directory checks covered valid install, corrupt archive payload, duplicate entries, and preserving verified model files; Linux `bootstrap.py --check-only` also passed.
- Added Git LFS attributes for model-weight formats and allow-listed the five required local checkpoints from `.gitignore`. Extended the master plan with model delivery and cross-platform handover gates. The five checkpoints total 229,933,300 bytes (~230 MB); initially remained unstaged while rights and remote transfer were checked; they were later authorized and uploaded as LFS objects in `fd2f6e3`.
- Installed Git LFS 3.8.1 into the user-local executable path after verifying the upstream release SHA-256, then ran `git lfs install` globally and locally. A disposable repository test confirmed `.pt` staging creates a canonical LFS pointer and local LFS object. `git check-attr` confirms project model paths resolve to the LFS filter. Authenticated GitHub API reports push permission on the current public origin; this does not reveal LFS quota or prove model upload/download. At the time of this historical entry no project model payload had been staged or pushed; the later `fd2f6e3` update records the completed transfer.
- Committed the LFS/configuration, model registry/setup tools, and selected plan/distribution documents as `e185a65` and pushed it to `origin/main`; remote `refs/heads/main` matches. No model binaries were included in these configuration commits; required weights were later uploaded in `fd2f6e3`, while unrelated pre-existing working-tree changes remain untouched.
- Loaded all five required YOLO checkpoints with Ultralytics to record task, classes, training metadata, and inference defaults in the registry. The M2 prepared data path is absent; M3 training script/run metadata exist; M0 source datasets are not identified. All checkpoint metadata reports AGPL-3.0. No root project `LICENSE` or complete dataset rights record exists, so added critical LIC-001 and kept redistribution disabled. CarDD official terms and Ultralytics license guidance are linked in the distribution report; institutional review is required.
- Removed the ignore rule that prevented backend tests from reaching Git, changed private-dataset/weight checks to skip or verify when assets are present, and added portable registry/offline-bundle regression tests. Added GitHub Actions jobs for backend tests, frontend lint/build, and registry/LFS syntax. Local backend suite: **189 passed, 34 warnings in 21.36 s**; frontend lint and build passed. GitHub-hosted CI and a source-only clean-clone run remain pending.

## Current state

- Active phase: Module audits after Phase 0 baseline; M0 partial, M1 blocked/partial, M2 partial.
- Current state: Module and pipeline guardrails are improved, and a review-only claim task is wired. M0/M1/M2/M5 remain accuracy/privacy-blocked; M6 price accuracy is blocked on source-backed quote data and benchmark labels. No production-ready or real-world accuracy claim is made.
- Protected scope: M3/M4 are read-only.
- Training/model execution: none started by this audit.
- Current worktree: substantial pre-existing modified, deleted, and untracked files. No reset/checkout/cleanup was performed.

## Phase 0 observations

- FastAPI application is `backend/app/main.py`; active module API routes are `backend/app/api/modules.py` and `backend/app/api/pipeline_api.py`.
- `backend/app/services` contains symlinks to implementations in `modules/m0_quality`, `modules/m1_fraud`, `modules/m2_vehicle`, `modules/m3_segmentation`, `modules/m4_damage`, `modules/m5_depth`, `modules/m6_cost`, and `modules/m7_report`.
- Separate directories such as `modules/m0_quality_gate`, `modules/m1_fraud_detection`, `modules/m2_vehicle_identification`, `modules/m5_depth_estimation`, `modules/m6_icve_pricing`, and `modules/m7_report_generator` contain additional implementations/renderers/experiments. Active references must be checked before editing these copies.
- M0 currently combines handcrafted quality metrics and PII redaction. M1 currently combines EXIF/ELA heuristics and an optional EfficientNet path. M2 currently performs vehicle-category classification; its service does not implement make/model/year identification.
- The full pipeline is sequential M0→M7 in `PipelineOrchestrator`; M5 is absent from the fast-track list. The module test endpoints are not consistently isolated: M4 invokes M3, M5 invokes M2/M3/M4, M6's former image-only estimator has been disabled, and M7 runs the full pipeline.
- Initial baseline suite: `backend/venv/bin/pytest -q backend/tests` → **116 passed, 4 failed, 33 warnings, 53.30 s**. All four failures assert superseded M3/M4 class or checkpoint expectations. This is recorded, not fixed in protected code.
- Latest full suite: **175 passed, 4 failed, 33 warnings, 14.87 s**. All four failures are stale assertions against the concurrently updated M3/M4 taxonomy/checkpoint paths. No M3/M4 code or tests were changed by this audit.
- Hardware snapshot: Intel Core i7-4790 (4 cores/8 threads), 15 GiB RAM; NVIDIA GeForce RTX 3050, 6,144 MiB VRAM. At observation: 586 MiB GPU memory used, 15% utilization; system RAM 4.9 GiB used / 10 GiB available. No benchmark inference was run.
- Baseline model accuracy, fraud rates, M0 false accept/reject, pipeline latency, and frontend timings: **not measured in this pass**. Existing claims in root docs are not treated as new baselines.

## Worktree protection snapshot

At start, modified paths included `backend/app/api/modules.py`, `backend/app/config.py`, `backend/app/pipeline/orchestrator.py`, `backend/app/pipeline/schemas.py`, M0 PII code, M1 fraud service, M4 service, and M5 depth code, plus frontend and documentation. There were also deleted reports/images and large untracked artifacts. This tracker does not assign ownership; it treats all pre-existing dirty paths as externally owned until confirmed otherwise.

## Change log

| Date | Phase/module | Work | Verification | Status |
|---|---|---|---|---|
| 2026-12-08 | 0 | Repository/runtime path survey, test baseline, hardware snapshot | Existing pytest suite | In progress |
| 2026-12-08 | M0 | Replaced uncalibrated pseudo-BRISQUE/NIQE and vehicle-coverage gate with transparent warning-only image measurements; nullified legacy calibrated score; added tests and report | `backend/tests/test_app_wiring.py`: 17 passed; 99-image local behavior benchmark (not accuracy) | Partial; privacy/calibration open |
| 2026-12-08 | M1 | Read-only audit of active service, EXIF, ELA, model metadata, frontend risk rendering; no safe non-overlapping implementation path while active service is pre-existing dirty and no labeled set exists | No accuracy tests claimed; report written | Blocked/partial |
| 2026-12-08 | M2 | Unknown labels no longer map to CAR; case-insensitive mapping; root-relative checkpoint resolution; remove unsupported accuracy claims; add unit tests | `test_m2_vehicle_classifier.py` + wiring tests: 20 passed; checkpoint class names inspected; one CPU smoke prediction | Partial; validation/integration open |
| 2026-12-08 | M3/M4 | Read-only contract inspection; documented coordinates, polygon provenance, fallback geometry, and six-class M4 integration requirements | Source-level contract review only; no protected file changed | Complete for current integration inventory; final checkpoint integration pending |
| 2026-12-08 | M5 | Reframed unvalidated hidden-damage probability/binary outputs as review-priority index; updated M5 UI; added contract test; researched metric-depth scope | M5 regression tests: 55 passed; frontend build and lint passed | Partial; real measurement labels absent; M6 still consumes risk index |
| 2026-12-08 | M6 | Removed severity/internal-risk markup, confidence discount, unsupported fallback price, fuzzy matching, and age-only depreciation in service; unknown labels left unpriced; added pricing/settlement status | `test_m6_cost_guardrails.py`: 6 passed | Partial; route remains hardcoded/concurrently edited; no price/invoice GT |
| 2026-12-08 | M7 | Removed auto-approve/reject logic; disabled unvalidated LLM; changed output to surveyor-reviewed draft; suppress unverified prices and mark M5 index semantics | `test_m7_report_guardrails.py`: 4 passed | Guardrails implemented; real-case validation open |
| 2026-12-08 | API | Added upload MIME/signature/size/pixel checks, request count/module validation, per-process admission control, truthful M5 health status; reserve admission while timed-out or client-cancelled worker threads finish | Full suite: 151 passed / 4 protected M3/M4 contract failures; cancellation regression test included | Multi-process GPU coordination, infrastructure request limits, and real API latency remain unmeasured |
| 2026-12-08 | Frontend audit | Inspected navigation, module descriptions, CSS, test scripts, and M5 view; documented unsupported advertised capabilities and missing browser tests | Build and lint passed; no browser-run visual validation | Redesign deferred until API/module contracts stabilize; see FRONTEND_AUDIT.md |
| 2026-12-08 | Claim pipeline | Added and registered missing Celery claim-analysis task; persists per-image draft evidence, strips image payload blobs, preserves P0 locks, and routes to surveyor review | Celery registry check; temporary SQLite persistence/failure tests; one real local fast-track model smoke run | No live Redis worker run; accuracy is not measured; M5 deferred; P0 lock completion remains human-owned |
| 2026-12-08 | M6 | Disabled generic-price totals in V3 and legacy preview; removed zero-cost error/skip values and legacy vehicle/damage defaults; retained quote-line Decimal arithmetic with caller provenance explicitly unverified; settlement remains human/policy reviewed | M6 quote/guardrail/pipeline/task tests: 25 passed; frontend build/lint passed; full backend suite 175 passed / 4 protected M3/M4 failures | Automatic market-price accuracy blocked: no adjudicated invoice/quote benchmark; quote authenticity and settlement are not verified |
| 2026-12-08 | Security | Production startup now fails for default/short JWT secret or wildcard CORS; unauthenticated model-test routes disabled outside debug; untracked local `.env` from index | Production config and route guard tests; file remains local and ignored | Credential history review/rotation remains open; production deployment not attempted |

## Next work

1. Obtain held-out, human-adjudicated datasets for M0, M1, M2, M5, M6, and M7; current QuickShare photos are unlabeled and cannot support accuracy claims.
2. Complete credential/history review and resolve remaining production privacy controls (retention, backup deletion, access/logging, encryption, and institutional notice/rights ownership) before deployment.
3. Validate one end-to-end claim through a deployed Redis/Celery worker and surveyor workflow after source-backed M6 quote data is configured; then complete frontend browser and accessibility validation.
