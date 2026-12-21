# InsurAI System Audit and Improvement Plan

Started: 2026-12-08
Latest verified update: 2026-12-21 (post-cleanup cross-platform CI run `50802445667` passed)
Scope: full M0–M7 application, backend/frontend integration, model delivery, installation, security, and institutional handover. Refer to `PROGRESS_TRACKER.md` for current evidence and blockers.

## Execution gates

| Phase | Scope | Entry evidence | Exit gate | Status |
|---|---|---|---|---|
| 0 | Repository, architecture, worktree, test and hardware baseline | Repository inspection | Current runtime paths, protected paths, known issues, and measurable baseline recorded | Baseline captured; see `BASELINE_BENCHMARKS.md` |
| 1 | M0 image quality and PII | Phase 0 complete | Structured accept/warn/recapture/unusable decisions; tested behavior and privacy boundaries | Partial; quality path corrected and OCR availability metadata now truthful (2 focused tests); privacy recall/calibration blocked |
| 2 | M1 authenticity/fraud screening | M0 gate | Evidence-based risk output with calibrated, non-accusatory decisions | Partial; output semantics now neutral and explicitly uncalibrated (2 focused tests); labeled fraud set and performance evaluation blocked |
| 3 | M2 vehicle category/identity | M1 gate or documented blocker | Unknown/unsupported handling and verified output contract | Partial; unknown/error handling and car-only M3/M4 gate verified (26 focused tests); independent accuracy evaluation open |
| 4 | M3/M4 compatibility only | M2 gate | Adapters and downstream consumers verified without touching protected resources | Non-car skip path verified; polygon/part-attribution/pipeline tests pass. Model accuracy and labeled integration evaluation remain open |
| 5 | M5 depth/geometric risk | Contract gate | Claims limited to validated measurement capability and uncertainty | Partial; risk semantics corrected, metric ground truth absent |
| 6 | M6 valuation | M5 gate | Deterministic, sourced calculations with no fabricated defaults | Partial; service guardrails implemented, route blocked |
| 7 | M7 reports | M6 gate | Report facts and numbers trace to structured upstream evidence | Guardrails implemented; data-backed validation pending |
| 8 | Pipeline/backend integration and optimization | Module gates | Reproducible before/after latency and failure behavior without unacceptable quality loss | Partial; smoke evidence only, broad performance gates open |
| 9 | Frontend redesign and UX validation | Stable contracts | Real backend workflow usable, accessible, responsive, and visually reviewed | UI redesign and visual review done; full browser workflow/accessibility automation open |
| 10 | E2E evaluation | All applicable gates | Realistic scenarios and cross-module consistency documented | Pending |
| 11 | Security/reproducibility readiness | E2E findings | Secrets, uploads, data handling, setup, and model provenance audited | Partial; credential cleanup and M0 privacy safeguards documented; institutional DPDP notice/retention/security and PII evaluation remain open |
| 12 | Model distribution and Git LFS | Rights/provenance inventory; repository-owner LFS capacity confirmed | Approved required weights are LFS pointers in Git, LFS payload fetch tested from a clean clone, offline bundle verified, checksums/load tests pass | Required five weights uploaded in `fd2f6e3`; a fresh shallow clone fetched 219.28 MiB; setup and checksum audit passed. Offline bundle tests pass. Framework-load and long-term quota/account ownership review remain open |
| 13 | Cross-platform fresh install and release handover | Approved model sources, stable module contracts, clean candidate tree | Linux/Windows/macOS clean-install evidence, CI, documented limitations, versioned release and authorized push | Post-cleanup CI run `50802445667` passed Linux, Windows, and macOS configured runner checks. CUDA/MPS, full UI claim flow, release, and transfer remain open |

## Operating rules

- Work module-by-module in the order above. A failed gate is documented before moving on.
- M3/M4 runtime weights and current inference code are retained. Development-only training scripts and datasets are absent from production `main`; preservation branch and cleanup manifest record the previous tracked tree.
- Do not overwrite files with uncommitted changes. The initial worktree is heavily dirty; see `PROGRESS_TRACKER.md`.
- Do not report unavailable ground-truth metrics. Use `not measured` when no labeled evaluation set exists.
- Treat Git LFS as unverified until remote upload and clean-clone payload fetch both succeed; both passed for the five required weights. Long-term account quota/ownership and third-party license terms remain separate handover checks.
- The user authorized repository cleanup, model transfer, testing, and GitHub commits/pushes. No destructive Git history rewrite or organization ownership transfer is included.
- Preserve failed experiments and test evidence.

## Current critical constraints

1. Historical test baseline had four failures from superseded M3/M4 contracts; current local suite passes 221 tests. Current cleanup commit still requires hosted CI.
2. No independently labeled M0/M1/M2 real-world evaluation set has been identified yet; false-acceptance/false-rejection and fraud metrics cannot currently be claimed.
3. Runtime code exists in canonical packages under `modules/` and is exposed through Windows-safe backend service adapters listed in `runtime_service_adapters.json`; other similarly named directories are not necessarily active.
4. Some current module-test routes repeat upstream inference or use fallback/hardcoded values. These are confirmed audit targets, not yet changed.
5. Local GPU smoke evidence is descriptive and does not establish general hardware performance. CPU M5 inference was too slow in one negative-input run; CUDA/MPS and cold-cache M5 provisioning remain open.
6. Existing Git history is large. A shallow clone limits transfer size; no history rewrite was performed. The five required model payloads are available from Git LFS; long-term institutional account ownership/quota remains to be confirmed.

## Completion record

Each phase must append actual code changes, tests, metrics, unresolved blockers, and the next gate to `PROGRESS_TRACKER.md` and the relevant module report. No phase is marked complete based only on implementation presence. Phase 12 now passes its core LFS upload/fetch/hash gates. Offline bundle round-trip, all-weight framework load, durable institutional account ownership, and third-party license review remain explicit handover checks.
