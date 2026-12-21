# M0 Audit and Improvements

Updated: 2026-12-20  
Status: **Partial; quality-signal path corrected, PII/privacy and calibration remain open**

## 1. Intended function and active implementation

M0 is the initial image intake gate. The active service is `modules/m0_quality/service.py`, imported through `backend/app/services/m0_quality_service.py`. It assesses technical visibility and calls a PII redaction path. The separate `modules/m0_quality_gate` tree is not the active import path identified in Phase 0.

## 2. Findings and root cause

The prior `validate_photo` path treated hand-written approximations as BRISQUE/NIQE, estimated JPEG quality from decoded scene edges, and inferred vehicle coverage from edge/color heuristics. It also used fixed unvalidated thresholds in a blocking decision. These values were not model-backed or calibrated on representative insurance images. On the local 99-image QuickShare convenience gallery, this path blocked 23 images, including 13 `NO_VEHICLE` results. Visual inspection of the rejection contact sheet showed all 13 were usable vehicle/part closeups. This is evidence of a defective heuristic, not a formal false-rejection rate: the gallery has no human quality labels.

The active PII masker is a high-priority review item. Its damage-overlap suppression could leave detected faces/plates unblurred, detector availability was not surfaced truthfully, and PaddleOCR initialization overwrote process-wide cache/home variables with Linux-only paths.

## 3. Research and decision

BRISQUE requires a trained model/SVM and support files; the local approximation was not the standard method ([OpenCV BRISQUE API](https://docs.opencv.org/4.5.2/d8/d99/classcv_1_1quality_1_1QualityBRISQUE.html)). NIQE is a no-reference natural-scene quality model with a pristine-image statistical model, not a distance from two hand-selected image statistics ([NIQE paper](https://ieeexplore.ieee.org/abstract/document/6353522/authors)). Since there is no validated local model or labeled calibration set, the active path now reports transparent raw measurements and warning-only thresholds. It does not claim a calibrated score or vehicle detection.

No model was downloaded. The user permits suitable model downloads if needed; none was necessary for this corrective change.

## 4. Implemented changes

`validate_photo` now:

- validates decoded array shape and dimensions;
- computes luminance percentiles, clipped-pixel ratios, dynamic range, and Laplacian variance at a capped analysis resolution;
- emits warnings and `review_recommended` / `recapture_recommended` for visibly extreme conditions while keeping valid decoded images processable;
- removes the edge/color proxy from the active decision and reports vehicle coverage as not measured;
- leaves unsupported BRISQUE, NIQE, JPEG-quality, and color metrics unavailable (`None`);
- returns `quality_score: null` until calibration data exists, with a separately named `quality_review_index` explicitly marked uncalibrated;
- identifies all thresholds as warning-only and unvalidated.

The separate `IQAEngine` legacy methods remain in the repository but are not used by this active `validate_photo` path. Their removal or replacement requires call-site audit first. Persistent claim-photo upload now uses a bounded read and validates actual image format and dimensions before storage.

The active PII path was also updated: faces and validated plates are blurred even when their boxes overlap damage; unavailable face/plate detectors are reflected in an explicit incomplete status; coverage remains `false`/unverified; upload labels and storage keys no longer expose source filenames; and PaddleOCR respects host cache/home configuration. These are safeguards, not proof of redaction completeness. Detection recall has not been measured on labeled faces/plates.

## 5. Baseline and current behavior

Local convenience sample: 99 images, all decodable; no human suitability annotations.

| Measure | Old active gate | Corrected warning-only path |
|---|---:|---:|
| Images processable | 76/99 | 99/99 |
| Gate pass fraction | 76/99 (not accuracy) | 99/99 (transport/processable, not accuracy) |
| Review/no-major-warning | Not equivalent in old path | 20 review; 79 no major warning |
| Median per-image service time | 919.35 ms | 9.21 ms |
| P95 per-image service time | 974.56 ms | 12.74 ms |
| Maximum | 1013.42 ms | 23.15 ms |

The time reduction is measured on this one local CPU/gallery run and is not a general deployment benchmark. The old gate's 13 vehicle-coverage failures were visually invalid for the gallery. The corrected 99/99 processing result must not be read as 100% quality accuracy.

## 6. Tests

`backend/venv/bin/pytest -q backend/tests/test_app_wiring.py` → **17 passed** (33 existing dependency/deprecation warnings; 4.57 s on that run). Privacy tests cover detector availability, overlap masking, and host cache configuration. Claim upload validation tests cover MIME/format match, byte limit and pixel limit. The current full backend suite passes **218 tests** with 34 warnings.

The baseline full test suite had 116 passed and 4 failures, all asserting superseded M3/M4 taxonomy/checkpoint contracts. Protected modules were not edited. Re-run the full suite at a later integration checkpoint to verify no new regressions.

## 7. Remaining issues and completion gate

- **Calibration is blocked by missing labels.** Need human annotations for image usability/recapture and stratification by image type, device, lighting, damage scale, and compression before tuning thresholds or reporting error rates.
- **PII redaction is not verified.** Detector availability and overlap behavior now have regression coverage, but known face/plate samples, privacy recall/false-negative review, and representative held-out evaluation are still required.
- **Frontend presentation:** Current assessment UI labels image-quality output as a warning/review signal and does not present the uncalibrated index as a validated score. Full browser workflow and accessibility automation remain open.
- **Pipeline policy needs confirmation in integration:** recapture recommendations should not destroy or silently block claim evidence.

M0 is therefore **not declared complete**. The technical-quality intake subcomponent is corrected and locally tested; privacy and empirical calibration are outstanding. Work can proceed to independent modules while those externally owned or data-dependent issues are tracked.

## 8. Files changed

- `modules/m0_quality/service.py`
- `backend/tests/test_app_wiring.py`
- `modules/m0_quality/pii_masker.py`
- `backend/tests/test_m0_pii_metadata.py`
- `backend/tests/test_storage_privacy.py`
- `backend/tests/test_pipeline_api_route.py`
- `docs/system_audit/DPDP_READINESS_2026-12-20.md`
- `docs/system_audit/evidence/m0_quickshare_after.json`
- `docs/system_audit/evidence/m0_no_vehicle_rejections.jpg`
- `docs/system_audit/modules/M0_AUDIT_AND_IMPROVEMENTS.md`

