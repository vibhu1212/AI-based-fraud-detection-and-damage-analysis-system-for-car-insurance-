# Repository Handover Audit — 2026-12-20

## Scope and integrity

This report began against checkout `be2ba96729bc5cc4425244865c74ea84b69149ad` (`main`, `origin/main`); the supplied reference commit remains unspecified. The worktree already contained numerous modified, deleted, and untracked files. Subsequent authorized commits delivered model LFS support, bootstrap/launchers, CI, runtime contract fixes, README refresh, and secret-file removal. Pre-existing research edits remain in the working tree and are not part of those narrowly staged commits. Current HEAD is `4eedb4b`; CI for this commit is pending at report update time.

## Baseline inventory

- Root checkout disk usage: approximately **74 GB**. This includes ignored/generated material and is not the Git clone size.
- `.git`: approximately **2.8 GB**; Git reports a 2.59 GiB pack plus loose objects. Git also reports one 308 KiB garbage temporary object. This is a repository-maintenance finding; no Git maintenance or history rewrite was attempted.
- `backend/models`: approximately **613 MB**. The visible files include M1 EfficientNet, M0 face/plate detectors, multiple M3 checkpoints, two M4 candidates/aliases, and non-production/unclear-purpose checkpoints. Exact checksums, lineage, licenses, and distribution permissions remain to be established.
- `frontend/node_modules`: approximately **109 MB**, generated install output that should not be part of a clean handover checkout.
- Initial baseline `git ls-files`: 313 files; this predates current committed changes. Current repository contains 353 tracked paths. Five required checkpoints are committed as Git LFS pointers; fresh-clone payload fetch and registry checksum verification passed (see `MODEL_DISTRIBUTION.md`).
- Frontend has `package.json`, `package-lock.json`, and `pnpm-lock.yaml`. Runtime launchers are `start.sh` and `start.bat`; no cross-platform installer existed at the initial audit snapshot. A shared bootstrap has since been added; model distribution still blocks a clean-clone setup.
- Backend uses a broad `requirements.txt` including database, Redis/Celery, Paddle OCR, Ultralytics, Transformers, and dataset acquisition tooling. A separate M4 requirements file exists. Clean CPU/GPU installation has not been verified.

## Active runtime map

- FastAPI entry point: `backend/app/main.py`; configuration: `backend/app/config.py`.
- Pipeline and module APIs: `backend/app/api/pipeline_api.py`, `backend/app/api/modules.py`; orchestrator: `backend/app/pipeline/orchestrator.py`.
- Canonical module packages are under `modules/`; active backend service paths use Windows-safe adapters listed in `runtime_service_adapters.json`. Several similarly named folders contain legacy/research implementations and must not be removed by name alone.
- Frontend: Vite, React, TypeScript under `frontend/`.
- M0/M1/M2/M3/M4/M5/M6/M7 each have a canonical package, but the responsibility and readiness claims in top-level README and architecture documents require reconciliation with implementation and module evidence. Existing `docs/system_audit/` files already document extensive source-level findings and prior focused verification; this audit does not re-label those as independently re-run.

## Newly confirmed handover issues

| ID | Severity | Finding and evidence | Root cause / impact | Status and next action |
|---|---|---|---|---|
| DIST-001 | Critical | Five required runtime checkpoints are Git LFS tracked and fetchable; other local checkpoints are not part of the runtime bundle. | LFS storage requires ongoing account quota and institutional control; downloadable access and exact weights are now part of fresh clone when LFS is installed. | Core transfer/hash gate passed. Long-term quota/ownership confirmation and institutional repository migration remain open. |
| DIST-002 | High | M4 implementation references `backend/models/m4_interim_demo_yolo11x_seg.pt`. | The alias must exist after clone for M4 loading. | `scripts/setup_models.py` materializes alias from the registered CarDD checkpoint; fresh clone setup verified. |
| DIST-003 | Medium | Runtime model selection is explicit for the five bundled checkpoints; optional/research alternatives remain outside the registry. | Historical checkpoints and candidate lineage are not fully archived/documented. | Runtime bundle tested. File-by-file research archive and full model provenance documentation remain open. |
| DIST-004 | High | `backend/app/config.py` defaults point to `./models/...`; correctness depends on process working directory and the files present. | Launch from repository root or another working directory can change resolution. | Investigating. Convert to repository-root or explicit configured paths after checking all consumers and current uncommitted changes. |
| REPO-001 | High | Git history is large and the developer worktree contains untracked research trees and generated outputs. | Full-history downloads remain large; local untracked files remain separate from a clean production clone. | Partial. 160 tracked research/output paths were removed from `main`; a recoverable archive branch and exact manifest exist. No history rewrite. |
| REPO-002 | Medium | README and architecture docs had stale setup and capability claims. | New maintainers could follow broken directions or misread research claims. | Partial. README now uses shallow clone + launcher; architecture and frontend overview rewritten. Release notes and remaining documents need final review. |
| INSTALL-001 | Medium | Bootstrap and diagnostics now exist and pass on Linux, Windows, and macOS hosted CI configurations. | GPU options, other OS/hardware versions, and M5 cold-cache setup remain unverified. | CI run `50660117457` passed clean Windows/macOS bootstrap/backend tests/health smoke/frontend build plus Linux source and frontend/registry gates. CUDA/MPS and cold M5 provisioning remain open. |
| SEC-001 | Critical | Historical `backend/.env` revisions contained a likely OpenRouter credential format. A tracked root `kaggle.json` also contained non-empty credential fields and was removed from current tree in `bc37254`. | Historical credentials remain in Git objects and should be treated as exposed. | Current-tree removal and ignore rules committed. Owner must rotate/revoke credentials. No history rewrite or rotation performed. See `SECURITY_AUDIT_2026-12-20.md`. |

## Model inventory observed (not a production selection)

| File | Size | Apparent use from code references | Distribution readiness |
|---|---:|---|---|
| `cardd_yolo11x_seg.pt` | 124,885,473 B | M4 interim / CarDD candidate; alias mismatch requires resolution | Not ready: no approved durable download URL/license record |
| `efficientnet_b4_fraud.pt` | 211,649,125 B | M1 optional fraud classifier | Not ready: metadata/provenance and redistribution rights need confirmation |
| `m4_sixclass_oc017_best.pt` | 20,502,244 B | M4 OC-017 candidate | Not ready: candidate differs from interim demo and needs deliberate selection |
| `yolo11l_parts_combined.pt` | 55,850,465 B | M3 combined fallback | Not ready: lineage/selection unclear |
| `yolo11l_parts_combined_v3.pt` | 55,872,929 B | M3 v3 | Not ready: code lookup may prefer absent run-directory candidates |
| `yolo11l_parts_google_video.pt` | 55,850,465 B | M3 specialized candidate | Research/selection unclear |
| `yolo11l_parts_surveyor.pt` | 55,850,465 B | M3 specialized candidate | Research/selection unclear |
| `yolo11m_plates.pt` | 40,490,412 B | M0 plate detector | Not ready: license/provenance and expected model card unresolved |
| `yolo11n_face.pt` | 5,469,715 B | M0 face detector | Not ready: license/provenance unresolved |
| `yolo26m_parts_seg.pt` | 6,558,685 B | M3 candidate/experiment | Purpose and runtime selection unclear |
| `yolo26n_finetuned.pt` | 3,214,771 B | M3 or vehicle experiment; exact runtime reference not established | Unclear |
| `yolov11n_damage_pretrained.pt` | 5,476,762 B | Damage pretrained/initialization asset | Not established as runtime production asset |

Sizes are filesystem observations only. Hashes, architecture versions, exact class maps, training data provenance, and rights must be independently recorded before any model is labelled distributable.

## Runtime recheck — 2026-12-22

The inventory above is a historical observation from the 2026-12-20 audit and
must not be read as the current deliverable manifest. The current tracked/LFS
model bundle contains five required checkpoints and an M4 compatibility alias;
`efficientnet_b4_fraud.pt` is absent from the current filesystem, model
registry, Git tree/history, and LFS inventory. M1 currently uses ELA/EXIF
review indicators and reports that fallback through its health status. The
historical 211,649,125-byte observation needs reconciliation with the owner’s
original system before M1 trained inference can be restored.

The current standard assessment also defers M5 by default. M5 remains
available as an explicit opt-in because it can download/load the external
Apple DepthPro model and exceed the normal CPU request budget on a cold cache.

## Follow-up implementation

- Added root `model_registry.json` with observed file sizes and computed SHA-256 values for 12 current model files. Each entry records unresolved provenance/license state and has no download URL until institutional access and redistribution rights are confirmed.
- Added `scripts/setup_models.py`: checks file size and SHA-256, can install from a ZIP containing registered filenames at archive root, reports missing authorized download URLs, and creates the M4 alias by hardlink/copy where needed. It does not load models into their ML frameworks.
- A fresh-clone network setup is therefore intentionally **not ready**. Interrupted-download resume is also not implemented; no authorized source exists to validate that behavior.

## Verification performed

- Read-only source/config/dependency/reference inventory and Git status/history inspection.
- Existing audit reports and prior recorded test results were reviewed, not rerun in this repository-level update.
- `python3 scripts/setup_models.py --audit-only` verified size and SHA-256 for all 12 currently present registry files.
- No offline bundle round-trip was attempted because it would require an approved distribution bundle; model-load validation was not run.
- No fresh clone, dependency install, model load, inference, performance benchmark, Windows/macOS run, secret-history scan, or clean-worktree test was performed.

## Updated gate decision

**Handover readiness: not established.** Git LFS transfer, Linux CPU bootstrap, service smoke, and prior CI have passed. Outstanding gates include latest CI completion, historical credential rotation, Windows/macOS and GPU validation, M5 cold-cache provisioning/CPU behavior, fuller module and E2E evidence, research archive/cleanup, license/provenance review for upstream components, and release/ownership handover. The working tree remains materially dirty; preserve its uncommitted content while auditing it. No history rewrite has been performed.

## 2026-12-20 cleanup/security follow-up

- Rechecked tracked output/research paths before cleanup. `output/batch_audit/` contains 99 per-image results and a summary referenced by `docs/issue_register.md`, `docs/experiment_inventory.md`, `docs/paper_claims_register.csv`, and paper extracts. Classification: research/evaluation evidence, not runtime; retain until moved to a reviewed research archive because current claims depend on it.
- The tracked weekly schedule and monthly review presentations are institutional/project records, not runtime. They are candidates for a separate archive, but no archive destination or confirmation of which records must ship has been established. No deletion was made.
- The M3 generated visualization under `backend/backend/output/m3_test/` is not referenced by runtime imports, but it is visible as a pre-existing deletion in the working tree and may be user-owned work. It was not staged or altered by this pass.
- Found credential strings in pre-existing untracked `.sisyphus/handoff.md` (OpenRouter and Roboflow). The file was not staged or pushed; `.sisyphus/` is now ignored. Rotate/revoke those credentials. Historical Kaggle and OpenRouter findings are recorded in the security audit; no history rewrite or rotation was performed.
- Earlier CI entries above are superseded by cross-platform run `50660117457` for `1025467`, which passed all five jobs before the 2026-12-21 cleanup. Cleanup changes require a fresh post-cleanup CI run.

## Cross-platform installer follow-up

- Fresh-install CI run `50659732283` passed all five jobs on commit `bfb95bd`. Linux source tests, frontend lint/build, and model registry checks passed. Windows and macOS CI runners each fetched LFS models, completed bootstrap, ran backend tests, passed `/health` and `/api/health` smoke checks, and built the frontend.
- The matrix found and fixed Windows `.cmd` invocation and console encoding failures. This is evidence for the specific hosted runner configurations, not a guarantee for every Windows/macOS release or GPU type. CUDA, Apple MPS model inference, M5 first-use download, and complete real-claim UI flow across those systems remain open.
- No model-quality metrics or real-world accuracy claims are established by installation CI. Handover remains incomplete pending privacy/legal controls, credential rotation/history disposition, institutional licensing, unresolved module validation, research cleanup, and release/ownership tasks.

## Production branch cleanup follow-up (2026-12-21)

- `main` removes 160 tracked development-only files after runtime references were checked. Runtime source, configuration, five required LFS model objects, installer, tests, and handover docs remain. Windows-safe service adapters now replace Git symlinks under `backend/app/services/`; see `runtime_service_adapters.json` and `CLEANUP_REPORT_2026-12-21.md`.
- Tracked pre-cleanup files and tracked user edits are preserved on `archive/pre-production-cleanup-2026-12-21`. The archive branch is not needed for a shallow production clone.
- The 74 GB local working directory includes untracked research data, environments, caches, and output that are absent from production Git. Local removal is tracked separately; no local data was assumed to be part of the GitHub handover.
- Frontend shell/overview and architecture docs were revised against actual source behavior. UI now defaults to human-review language and removes unsupported RAG/make-model claims. Lint/build and the 220-test isolated backend suite pass; post-cleanup CI remains the gate before this cleanup is considered verified.
