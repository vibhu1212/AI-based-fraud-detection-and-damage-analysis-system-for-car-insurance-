# InsurAI System Audit and Improvement Plan

Started: 2026-12-08
Latest verified update: 2026-12-20 (LFS, Linux bootstrap, security, and M0 metadata follow-up; current CI is pending)
Scope: full M0–M7 application, backend/frontend integration, model delivery, installation, security, and institutional handover. M3/M4 source changes require explicit evidence and regression verification because their existing working-tree edits and research assets predate this audit.

## Execution gates

| Phase | Scope | Entry evidence | Exit gate | Status |
|---|---|---|---|---|
| 0 | Repository, architecture, worktree, test and hardware baseline | Repository inspection | Current runtime paths, protected paths, known issues, and measurable baseline recorded | Complete; 116 passed, 4 legacy protected-contract failures |
| 1 | M0 image quality and PII | Phase 0 complete | Structured accept/warn/recapture/unusable decisions; tested behavior and privacy boundaries | Partial; quality path corrected and OCR availability metadata now truthful (2 focused tests); privacy recall/calibration blocked |
| 2 | M1 authenticity/fraud screening | M0 gate | Evidence-based risk output with calibrated, non-accusatory decisions | Partial; output semantics now neutral and explicitly uncalibrated (2 focused tests); labeled fraud set and performance evaluation blocked |
| 3 | M2 vehicle category/identity | M1 gate or documented blocker | Unknown/unsupported handling and verified output contract | Partial; unknown/error handling and car-only M3/M4 gate verified (26 focused tests); independent accuracy evaluation open |
| 4 | M3/M4 compatibility only | M2 gate | Adapters and downstream consumers verified without touching protected resources | Non-car skip path verified; polygon/part-attribution/pipeline tests pass. Model accuracy and labeled integration evaluation remain open |
| 5 | M5 depth/geometric risk | Contract gate | Claims limited to validated measurement capability and uncertainty | Partial; risk semantics corrected, metric ground truth absent |
| 6 | M6 valuation | M5 gate | Deterministic, sourced calculations with no fabricated defaults | Partial; service guardrails implemented, route blocked |
| 7 | M7 reports | M6 gate | Report facts and numbers trace to structured upstream evidence | Guardrails implemented; data-backed validation pending |
| 8 | Pipeline/backend integration and optimization | Module gates | Reproducible before/after latency and failure behavior without unacceptable quality loss | Pending |
| 9 | Frontend redesign and UX validation | Stable contracts | Real backend workflow usable, accessible, responsive, and visually reviewed | Pending |
| 10 | E2E evaluation | All applicable gates | Realistic scenarios and cross-module consistency documented | Pending |
| 11 | Security/reproducibility readiness | E2E findings | Secrets, uploads, data handling, setup, and model provenance audited | Partial; credential cleanup and M0 privacy safeguards documented; institutional DPDP notice/retention/security and PII evaluation remain open |
| 12 | Model distribution and Git LFS | Rights/provenance inventory; repository-owner LFS capacity confirmed | Approved required weights are LFS pointers in Git, LFS payload fetch tested from a clean clone, offline bundle verified, checksums/load tests pass | Required five weights uploaded in `fd2f6e3`; a fresh shallow clone fetched 219.28 MiB of LFS payloads and setup plus audit verified all required hashes/alias. Offline bundle tested in unit tests; framework-load and broad quota longevity remain open |
| 13 | Cross-platform fresh install and release handover | Approved model sources, stable module contracts, clean candidate tree | Linux/Windows/macOS clean-install evidence, CI, documented limitations, versioned release and authorized push | Linux CPU fresh install and service smoke pass; CUDA option implemented but not fresh-tested; Windows/macOS, MPS, and release gates remain open |

## Operating rules

- Work module-by-module in the order above. A failed gate is documented before moving on.
- M3/M4 datasets, labels, checkpoints, class maps, training configs, inference implementation, and reports are protected. Read-only inspection is allowed; compatibility work belongs in adapters/orchestration/downstream modules.
- Do not overwrite files with uncommitted changes. The initial worktree is heavily dirty; see `PROGRESS_TRACKER.md`.
- Do not report unavailable ground-truth metrics. Use `not measured` when no labeled evaluation set exists.
- Treat Git LFS as unverified until remote upload and clean-clone payload fetch both succeed; both passed for the five required weights. Long-term account quota/ownership and third-party license terms remain separate handover checks.
- Training, public uploads, deletion, and model downloads are outside this plan unless needed and authorized. The owner permits model downloads if they are required and have credible performance evidence; no download has been necessary so far.
- Preserve failed experiments and test evidence.

## Current critical constraints

1. Four tests fail at baseline because they encode old M3/M4 taxonomy/checkpoint contracts. Protected module assets must not be altered to make the old tests pass.
2. No independently labeled M0/M1/M2 real-world evaluation set has been identified yet; false-acceptance/false-rejection and fraud metrics cannot currently be claimed.
3. Runtime code exists in canonical packages under `modules/` and is exposed through backend symlinks; other similarly named directories are not necessarily active.
4. Some current module-test routes repeat upstream inference or use fallback/hardcoded values. These are confirmed audit targets, not yet changed.
5. Current local hardware is an 8-logical-core Intel i7-4790, 16 GiB RAM and RTX 3050 6 GiB. GPU utilization was nonzero during the initial check; no model benchmark was launched.
6. The existing `.git` pack is about 2.6 GiB. LFS attributes do not migrate old history; migration is not authorized. The required local model files total about 230 MB. GitHub LFS allowance and usage are owned by the remote repository account and must be checked before pushing.

## Completion record

Each phase must append actual code changes, tests, metrics, unresolved blockers, and the next gate to `PROGRESS_TRACKER.md` and the relevant module report. No phase is marked complete based only on implementation presence. Phase 12 now passes its core LFS upload/fetch/hash gates. Offline bundle round-trip, all-weight framework load, durable institutional account ownership, and third-party license review remain explicit handover checks.
