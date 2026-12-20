# Repository Handover Audit — 2026-12-20

## Scope and integrity

This is a repository-level evidence update against checkout `be2ba96729bc5cc4425244865c74ea84b69149ad` (`main`, `origin/main`). The supplied reference commit remains unspecified. At inspection time the worktree already contained numerous modified, deleted, staged-deleted, and untracked files, including active M0/M1/M2/M4/M5/M6/M7 code, backend orchestration, frontend components, model weights, audit reports, and research artifacts. No pre-existing change was reverted, staged, committed, pushed, or deleted during this audit. The existing audit package under `docs/system_audit/` was present and preserved.

## Baseline inventory

- Root checkout disk usage: approximately **74 GB**. This includes ignored/generated material and is not the Git clone size.
- `.git`: approximately **2.8 GB**; Git reports a 2.59 GiB pack plus loose objects. Git also reports one 308 KiB garbage temporary object. This is a repository-maintenance finding; no Git maintenance or history rewrite was attempted.
- `backend/models`: approximately **613 MB**. The visible files include M1 EfficientNet, M0 face/plate detectors, multiple M3 checkpoints, two M4 candidates/aliases, and non-production/unclear-purpose checkpoints. Exact checksums, lineage, licenses, and distribution permissions remain to be established.
- `frontend/node_modules`: approximately **109 MB**, generated install output that should not be part of a clean handover checkout.
- `git ls-files`: 313 files. Tracked model count is 1; the visible model files are otherwise ignored or untracked. Consequently, the current checkout does not establish that the runtime weights will be present in a fresh clone.
- Frontend has `package.json`, `package-lock.json`, and `pnpm-lock.yaml`. Runtime launchers are `start.sh` and `start.bat`; no cross-platform installer existed at the initial audit snapshot. A shared bootstrap has since been added; model distribution still blocks a clean-clone setup.
- Backend uses a broad `requirements.txt` including database, Redis/Celery, Paddle OCR, Ultralytics, Transformers, and dataset acquisition tooling. A separate M4 requirements file exists. Clean CPU/GPU installation has not been verified.

## Active runtime map

- FastAPI entry point: `backend/app/main.py`; configuration: `backend/app/config.py`.
- Pipeline and module APIs: `backend/app/api/pipeline_api.py`, `backend/app/api/modules.py`; orchestrator: `backend/app/pipeline/orchestrator.py`.
- Canonical module packages are under `modules/`; active backend service paths include symlinked or mirrored implementations. Several similarly named folders contain legacy/research implementations and must not be removed by name alone.
- Frontend: Vite, React, TypeScript under `frontend/`.
- M0/M1/M2/M3/M4/M5/M6/M7 each have a canonical package, but the responsibility and readiness claims in top-level README and architecture documents require reconciliation with implementation and module evidence. Existing `docs/system_audit/` files already document extensive source-level findings and prior focused verification; this audit does not re-label those as independently re-run.

## Newly confirmed handover issues

| ID | Severity | Finding and evidence | Root cause / impact | Status and next action |
|---|---|---|---|---|
| DIST-001 | Critical | Only one model path is tracked by Git, while the runtime model directory contains about 613 MB of files, most ignored/untracked. | Fresh clones can omit required model files; setup currently cannot provide a deterministic clean install. | Open. Establish model-by-model runtime references, legal redistribution, durable public institutional URLs, and hashes before implementing downloadable registry. |
| DIST-002 | High | M4 implementation references `backend/models/m4_interim_demo_yolo11x_seg.pt`; this path exists locally as a symlink to `cardd_yolo11x_seg.pt`, but both target and alias are ignored/untracked for a fresh clone. | A local working tree can run while a fresh clone lacks the M4 artifact. | Alias relationship confirmed. `scripts/setup_models.py` now materializes the alias after an authorized model install; distribution remains blocked pending institutional source/rights. |
| DIST-003 | High | M3 runtime lookup includes v2/v3 naming, but the available top-level model files are combined, combined_v3, google_video, surveyor, and other experimental candidates; exact selected checkpoint depends on fallback order. | Fresh-install artifact set and chosen production model are not explicit. | Open. Select candidate based on valid evidence and mark all alternatives research-only. |
| DIST-004 | High | `backend/app/config.py` defaults point to `./models/...`; correctness depends on process working directory and the files present. | Launch from repository root or another working directory can change resolution. | Investigating. Convert to repository-root or explicit configured paths after checking all consumers and current uncommitted changes. |
| REPO-001 | High | Checkout size and Git history are large; the tree contains experiment artifacts and generated M5 outputs under `modules/storage/`, plus untracked `M4/`, `results/`, `output/`, `vendor/`, papers, and evaluation outputs. | Runtime and research data are mixed; broad deletion risks destroying provenance and user work. | Open. Build an exhaustive path inventory and archive manifest; no deletion until references, ownership, and recovery location are established. |
| REPO-002 | High | Existing root README has stale references and aspirational runtime claims, including an absent October guide and conflicting module status/metric statements. | New maintainers can follow broken setup links or mistake historical/research results for active behavior. | Open. Reconcile docs against verified runtime and existing module reports after gates. |
| INSTALL-001 | High | Root startup scripts exist, but no generalized isolated installer or diagnostic entry point was found. | Current quick start relies on platform-specific/manual setup and does not prove model provisioning. | Open. Installer awaits dependency lock strategy, model access/rights, and supported platform matrix. |
| SEC-001 | Critical | A local `backend/.env` path is currently staged for deletion and the audit package records it was historically tracked; contents and full Git history have not been inspected in this pass. | Potential historical credentials may remain in Git objects. | Open pending secret-safe history scan and owner rotation; do not print secret values. No history rewrite or credential rotation performed. |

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

## Gate decision

**Handover readiness: not established.** The checkout is materially dirty, model distribution/rights are unresolved, one M4 filename mismatch is visible, clean-clone reproducibility is unverified, and the supplied reference commit is still a placeholder. Proceed with reversible, additive implementation only until user-owned dirty files and model provenance are reconciled. Do not prune the research tree, rewrite Git history, publish a release, push, or transfer ownership based on this snapshot.
