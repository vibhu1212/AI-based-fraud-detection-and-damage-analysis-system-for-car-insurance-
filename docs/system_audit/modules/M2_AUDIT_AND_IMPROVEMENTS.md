# M2 Audit and Improvements

Updated: 2026-12-08
Status: **Category-classifier behavior improved; full module gate open**

## 1. Intended function and active implementation

The active service is `modules/m2_vehicle/service.py`. Despite broader project wording, the inspected checkpoint is an Ultralytics **classification** model. Loading `backend/models/yolo26n_finetuned.pt` on CPU confirmed task `classify` and names `{bus, car, motorbike, threewheel, truck, van}`. It does not provide vehicle localization, manufacturer/model/year identification, or an explicit out-of-distribution score.

## 2. Issues and root causes

- Previously, any model class name absent from the mapping defaulted to `CAR`, which could direct unsupported objects through car-specific downstream logic.
- Relative model resolution tried several paths based on the current working directory, creating ambiguous startup behavior.
- Source docstrings asserted 100% accuracy on damaged-car images without a corresponding evaluation result in the implementation or test artifacts.
- No independent labeled M2 evaluation set was found; accuracy, calibration, rejection behavior, and generalization are not measured.
- Pipeline exception/model-unavailable paths still use a `CAR` fallback in the already-modified orchestrator. Since that file is concurrent work, it was not edited here. M2-level unknown handling is fixed, but end-to-end unsupported handling remains blocked until the orchestration owner updates the fallback.
- Per-request service construction can repeatedly load the checkpoint. Lifecycle caching is deferred until inference concurrency and ownership are coordinated.

## 3. Changes implemented

In `modules/m2_vehicle/service.py`:

- Relative default model paths are resolved from repository root; absolute overrides are preserved.
- Known labels are mapped case-insensitively.
- Unsupported labels map to `UNKNOWN`, never `CAR`.
- Low-confidence and unknown predictions set `needs_review`.
- Unsupported 100% accuracy claims were removed.

The actual local checkpoint was inspected and one CPU smoke inference was run on a QuickShare image (top-1 `car`, confidence `1.0`). This is a single prediction only, **not** an accuracy measurement and not an independent test.

## 4. Verification

Added `backend/tests/test_m2_vehicle_classifier.py` covering unknown labels, case-insensitive aliases, and low-confidence review flags.

`backend/venv/bin/pytest -q backend/tests/test_m2_vehicle_classifier.py backend/tests/test_app_wiring.py` → **20 passed**, 33 pre-existing warnings, 4.36 s.

## 5. Remaining completion work

- Create a group-aware, held-out labeled vehicle-category set representative of Indian-market cars, motorcycles, three-wheelers, buses, trucks, vans, non-vehicles, closeups, and unsupported vehicle types.
- Measure top-1/top-k accuracy, per-class precision/recall, confusion matrix, calibration, and abstention/review behavior. The existing model’s training-data provenance and claimed results need verification.
- Ensure backend orchestration preserves `UNKNOWN`/unavailable state instead of defaulting to `CAR`; reconcile ownership of the currently dirty orchestrator before editing.
- Verify M3/M4 are not invoked for unsupported vehicle types, using adapters/orchestration only and without modifying protected module code.
- Make model lifecycle caching a measured optimization with concurrency-safe inference and memory profile.

M2 is not declared fully complete because independent validation and end-to-end unknown handling remain open.
