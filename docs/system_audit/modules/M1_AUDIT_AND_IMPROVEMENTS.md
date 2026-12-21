# M1 Audit and Improvements

Updated: 2026-12-20  
Status: **Partial; no calibrated fraud assessment can currently be supported**

## Active implementation and flow

The active backend is `modules/m1_fraud/service.py`, exposed through a Windows-safe backend service adapter. It produces an ELA rendering, derives EXIF presence/software indicators, combines handcrafted ELA/metadata heuristics, and may optionally load a locally promoted EfficientNet checkpoint. The M1 renderer used by ModuleTestPanel remains under modules/m1_fraud_detection/frontend. The parallel backend under modules/m1_fraud_detection/backend is not the active import path.

## Issues and changes

- ELA re-encodes an image at fixed JPEG quality and computes hand-selected global statistics. Scene texture, prior compression, image format, and camera pipeline all affect the result; no labeled validation or calibration set was found.
- The active service preserves fraud_score for API compatibility but explicitly returns fraud_probability: null, score_semantics: uncalibrated_review_index, and fraud_type: manual_review_indicators. It must not drive a fraud finding or claim decision.
- The renderer previously expressed the index as a percentage and used probability/tampering language. It now labels the value as a review index, uses neutral color, and states that the output is not a fraud probability or finding.
- EXIF values could include timestamps, GPS, camera identifiers, and maker-note data. The active analyzer now returns presence indicators only, and software-tag anomalies use generic wording. Raw values are not included in the response.
- Missing EXIF, software tags, and ELA patterns remain weak, context-dependent indicators. Legitimate editing, export, messaging-app processing, and stripped metadata are not proof of fraud.
- The EfficientNet path is optional; sidecar defaults are experimental and no external held-out confusion matrix or calibration evidence has been established. Checkpoint presence is not evidence of fraud-detection performance.

## Baseline and verification

No independently labeled genuine/manipulated image set was identified. Precision, recall, false-positive rate, false-negative rate, calibration, and real-world reliability are **not measured**.

- backend/venv/bin/python -m pytest -q tests/test_m1_exif_privacy.py tests/test_m1_review_semantics.py: **3 passed**.
- Frontend lint and production build passed after renderer changes.
- Full backend suite: **218 passed, 34 warnings** after claim-photo, storage-access, and module-upload privacy changes.

## Remaining work

M1 is **not complete**. Build a frozen, representative labeled set covering genuine, edited, recompressed, screenshot, and metadata-stripped images; establish performance and calibration; review model provenance and redistribution; and keep all results advisory until those gates pass.
