# M0–M7 Runtime Smoke Evidence — 2026-12-20

## Scope

Local smoke tests used a vehicle-damage close-up from a local convenience gallery. Source images were not included in the handover repository. GPU tests used the available NVIDIA GeForce RTX 3050 6 GiB and the local M5 Hugging Face cache, with hub offline flags set. These are functional execution checks, not accuracy, calibration, or safety validation.

## Model and module checks

| Module | Evidence | Result | Boundary |
|---|---|---|---|
| M0 | Loaded face and plate detector weights; completed pipeline quality/redaction path on the 1600×1200 vehicle close-up. | Both detector loads succeeded; M0 passed in E2E. | This interpreter lacked PaddleOCR despite its requirements entry, so plate validation logged a fallback to character-contour/YOLO structure. A document/chart image also passed M0. Vehicle presence is not reliably enforced. |
| M1 | Instantiated fraud service and inspected runtime state. | Checkpoint present, model disabled by metadata, `heuristic_only`. | No EfficientNet inference or fraud accuracy measured. EXIF/ELA result is screening evidence only. |
| M2 | Loaded `yolo26n_finetuned.pt` with six model classes. | Loaded successfully; vehicle close-up returned `CAR`, confidence 1.0, `needs_review=false`. | Confidence is not calibrated; one close-up cannot establish class accuracy. On a non-vehicle chart/document, M2 returned `TRUCK`, showing the need for an upstream non-vehicle guard. |
| M3 | Loaded combined-v3 segmentation checkpoint. | Loaded as `yolo_seg`; close-up E2E returned 3 part detections. | No part-level labels/ground truth were available to score the 3 detections. |
| M4 | Loaded active interim alias `m4_interim_demo_yolo11x_seg.pt`. | Loaded; close-up E2E returned 6 damage detections. | No annotation comparison or false-positive review was conducted; this is not an accuracy result. |
| M5 | Loaded Apple DepthPro locally with HF offline flags; direct GPU smoke inference on the chart image returned a finite 667×1140 depth map. The actual vehicle E2E also returned M5 success. | Load about 19.9 s in the direct isolated process; total load+inference about 23.1 s; peak allocated VRAM about 3,759 MiB. Full E2E succeeded on GPU. | The direct chart depth output is not vehicle evidence. Metric depth and deformation are not validated against measured ground truth. CPU full-pipeline attempt exceeded 5 minutes and was interrupted in DepthPro forward inference. |
| M6 | Ran through E2E after M2/M4/M5. | `estimate_status=unavailable`, total cost `null`. | This is the intended guardrail until source-linked, vehicle-specific quotes are available; automatic valuation is not operational. |
| M7 | Ran through E2E. | Report status `draft_requires_human_review`. | Report factuality/consistency was not assessed against an adjudicated report set. |

## End-to-end results

1. On the actual vehicle-damage close-up, the full M0–M7 pipeline returned `success`, no failed modules, and completed in 10.94 s wall time on GPU. Peak allocated VRAM was 4,231 MiB. M0 passed; M1 was heuristic-only; M2 was `CAR` at confidence 1.0; M3 produced 3 parts; M4 produced 6 damage instances; M5 used DepthPro; M6 withheld price; M7 produced a review-required draft.
2. Two consecutive GPU runs on the same input returned no failed modules. The first took 11.78 s and the second 4.51 s. Both returned 6 M4 detections, M5 success, and a human-review M7 draft.
3. A prior test mistakenly used a paper chart image. The pipeline still returned success, with M0 passing and M2 predicting `TRUCK`; M3/M4 returned detections. This is logged as a negative-input finding, not a valid vehicle case.
4. The full CPU pipeline on a 667×1140 paper chart did not complete within 5:32 and was interrupted. The traceback was in M5 DepthPro forward inference. The documented API timeout is 300 seconds. CPU model loading succeeded, but practical full-pipeline CPU support is not established.
5. Three additional real damage images were run sequentially with `HF_HOME` explicitly pinned before startup and the Hugging Face hub in offline mode. All returned full-pipeline success with no failed modules and M5 `depthpro` success: 13.00 s / 5 parts / 2 damages, 3.42 s / 6 parts / 3 damages, and 4.37 s / 5 parts / 7 damages. M6 withheld price and M7 required human review for all three. These counts have not been compared with labels.

## Cache pinning finding

M0's OCR initialization sets process `HOME=/tmp`. M5's cached DepthPro load therefore depends on `HF_HOME` being exported before backend startup. A first rewrite of the launchers dropped that export; an offline batch then showed M5 degraded and unable to find the cache. Restoring `HF_HOME` initialization in both `start.sh` and `start.bat` fixed the same three-image offline check. The Windows behavior remains unexecuted.

## Readiness judgment

- **Verified locally:** model files load for M0 face/plate, M2, M3, M4; M5 loads from the local cache and runs on GPU; M0–M7 orchestration can complete on one close-up; consecutive GPU runs work; M6/M7 apply the expected unavailable/review guardrails.
- **Not verified:** representative accuracy for any module, robustness across vehicle/damage/lighting conditions, calibrated confidence, report correctness, browser upload-to-report usability, Redis/Celery deployment, GPU/CUDA or Apple MPS inference, and CPU completion. Clean setup, backend tests, API health, and frontend build are verified on the CI Windows/macOS configurations by run `50660117457`; end-to-end real-image UI flow is not.
- **Required follow-up:** add a defensible non-vehicle rejection/review gate that does not reject legitimate close-ups, gather labeled test images, benchmark each stage separately on CPU/GPU, and test the complete app through the API/browser.
