# Baseline Benchmarks — Initial Snapshot

Date: 2026-12-08. Hardware was not reserved; the GPU showed 15% utilization at the sampled instant. No model inference or training was started for this audit.

## Test suite

Command: `backend/venv/bin/pytest -q backend/tests`

- Result: **116 passed, 4 failed, 33 warnings in 53.30 s**.
- Failures:
  1. `test_data_contracts.py::test_m4_damage_classes_are_seven_and_unchanged` — active protected M4 service includes an extra `surface-damage` class.
  2. `test_m4_retrain_integration.py::test_retrain_checkpoint_takes_precedence_when_present` — expected old local/retrain paths; active resolver selects the CarDD demo checkpoint.
  3. `test_m4_retrain_integration.py::test_loader_paths_exist_or_are_documented_as_pending` — expects `m4_yolo11l_seg_c2`, current active path is six-class OC-017.
  4. `test_m4_retrain_integration.py::test_prepared_data_yaml_matches_module_class_contract` — test data and active M4 class list disagree under the old contract.
- The four failures are protected M3/M4 contract drift; they are recorded and not changed in this task.
- Warnings include Pydantic/SQLAlchemy/FastAPI deprecations and a Requests dependency warning.

## Hardware snapshot

| Resource | Observed |
|---|---|
| CPU | Intel Core i7-4790, 4 cores / 8 logical CPUs |
| System memory | 15 GiB total; 4.9 GiB used, 10 GiB available at sampling |
| GPU | NVIDIA GeForce RTX 3050, 6,144 MiB VRAM |
| GPU at sampling | 586 MiB used, 15% utilization |

These are point-in-time values, not a load or throughput benchmark.

## Functional/model metrics

| Metric | Baseline |
|---|---|
| M0 false accept / false reject | Not measured; no human-labeled quality benchmark identified |
| M1 precision / recall / FPR | Not measured; no independently labeled forensic set identified |
| M2 accuracy / calibration | Not measured in this pass; prior documentation claims are not adopted as current evidence |
| M3/M4 | Protected; existing reports are read-only references, not re-evaluated |
| M5 physical measurement error | Not established from independent physical ground truth in this pass |
| M6 valuation MAE | Not measured; verified repair invoices/estimates not yet assembled |
| M7 factuality/consistency | Not measured on a frozen scenario suite |
| Pipeline median/P95 latency | Not measured |
| Frontend render/workflow timing | Not measured |

## Measurements to establish later

Use fixed hardware, versions, warm-up policy, inputs, and output paths. Record cold start separately from warm inference, median and P95, peak VRAM/RAM, and every failure/timeout. Accuracy metrics require ground truth and a split not used for tuning.

## Verification update — 2026-12-20

After pinning `httpx>=0.26.0,<0.28.0` in `backend/requirements.txt`, the full existing backend suite was run in a temporary venv with system site packages and HTTPX 0.27.2:

- Command: `/tmp/insurai-audit-venv/bin/python -m pytest -q backend/tests`
- Result: **182 passed, 35 warnings in 12.43 s**.
- The initial system interpreter run with HTTPX 0.28.1 had **181 passed, 1 error** during `TestClient` setup (`Client.__init__()` rejected `app=`). This identified the compatibility defect addressed by the constraint.
- Warnings still include Pydantic/SQLAlchemy/FastAPI deprecations, deprecated `datetime.utcnow()`, and HTTPX's deprecation warning for Starlette's legacy `app=` shortcut. They are not test failures but indicate dependency/API modernization work remains.
- This was not a fresh installation: the temporary venv reused the host's installed packages. It verifies the HTTPX compatibility correction and existing backend suite only; it does not verify the complete requirements resolver, model downloads, frontend, or pipeline inference.
