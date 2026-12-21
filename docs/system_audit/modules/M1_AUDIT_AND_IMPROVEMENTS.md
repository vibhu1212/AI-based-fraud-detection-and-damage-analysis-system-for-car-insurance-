# M1 Audit and Improvements

Updated: 2026-12-22
Status: **Partial; no calibrated fraud assessment can currently be supported**

## Active implementation and flow

The active backend is `modules/m1_fraud/service.py`, exposed through a Windows-safe backend service adapter. It produces an ELA rendering, derives EXIF presence/software indicators, combines handcrafted ELA/metadata heuristics, and loads the NGIML CASIA2-EffNet pixel-level manipulation localizer from the required model bundle. The score is an uncalibrated review index. The M1 renderer used by ModuleTestPanel remains under modules/m1_fraud_detection/frontend. The parallel backend under modules/m1_fraud_detection/backend is not the active import path.

## Issues and changes

- ELA re-encodes an image at fixed JPEG quality and computes hand-selected global statistics. Scene texture, prior compression, image format, and camera pipeline all affect the result; no labeled validation or calibration set was found.
- The active service preserves fraud_score for API compatibility but explicitly returns fraud_probability: null, score_semantics: uncalibrated_review_index, and fraud_type: manual_review_indicators. It must not drive a fraud finding or claim decision.
- The renderer previously expressed the index as a percentage and used probability/tampering language. It now labels the value as a review index, uses neutral color, and states that the output is not a fraud probability or finding.
- EXIF values could include timestamps, GPS, camera identifiers, and maker-note data. The active analyzer now returns presence indicators only, and software-tag anomalies use generic wording. Raw values are not included in the response.
- Missing EXIF, software tags, and ELA patterns remain weak, context-dependent indicators. Legitimate editing, export, messaging-app processing, and stripped metadata are not proof of fraud.
- The NGIML model was trained on CASIA v2 and has not been evaluated on vehicle-claim images. Its upstream dataset metrics do not establish claim-level performance or calibration.

## Baseline and verification

No independently labeled genuine/manipulated image set was identified. Precision, recall, false-positive rate, false-negative rate, calibration, and real-world reliability are **not measured**.

- backend/venv/bin/python -m pytest -q tests/test_m1_exif_privacy.py tests/test_m1_review_semantics.py: **3 passed**.
- Frontend lint and production build passed after renderer changes.
- Full backend suite: **218 passed, 34 warnings** after claim-photo, storage-access, and module-upload privacy changes.

## Remaining work

M1 is **not complete**. Build a frozen, representative labeled set covering genuine, edited, recompressed, screenshot, and metadata-stripped images; establish performance and calibration; review model provenance and redistribution; and keep all results advisory until those gates pass.

## 2026-12-22 handover recheck

The Windows startup log reported that the promoted EfficientNet-B4 file was
not found. This was checked against the current filesystem, Git history, LFS
inventory, and active service wiring. The active service is correctly
cross-linked through `backend/app/services/fraud_detector.py` to
`modules/m1_fraud/service.py`, but no EfficientNet checkpoint is present in
the deliverable. `model_registry.json` does not register one, and the only
M1 implementation currently available is the ELA/EXIF heuristic fallback.
An older repository inventory in `REPOSITORY_HANDOVER_AUDIT_2026-12-20.md`
recorded a 211,649,125-byte checkpoint during an earlier filesystem snapshot;
that file is absent now and was not found in Git/LFS history. Do not treat
that historical observation as proof that the checkpoint is distributable.

The active loader now accepts `FRAUD_DETECTOR_MODEL_PATH`, and M1 health
reports `heuristic_only`, the expected path, and `fallback_active: true` when
the checkpoint is absent. The setting does not create or download weights.
Recovering the exact trained file, verifying its architecture/sidecar and
checksum, and deciding whether it belongs in LFS remain blocked on locating
the original artifact. Until then, model-based M1 inference is unavailable.

## Public model replacement review (2026-12-22)

I searched the local filesystem, current Git history, and Git LFS inventory for
the missing EfficientNet checkpoint and for compatible replacements. No M1
checkpoint was found. A stock ImageNet EfficientNet-B4 cache file is present,
but it is not trained for manipulation detection and is not a valid substitute.

Candidate review:

- **CAT-Net v2** is the closest task match found: its authors describe it as
  image-manipulation detection/localization. The official repository currently
  states Apache-2.0 for code and CC-BY-4.0 for weights, but its documented
  runtime is Python 3.6 / PyTorch 1.1, its weight download is a manually
  maintained Google Drive bundle, and original image/dependency terms still
  require review. It cannot be dropped into the current EfficientNet two-class
  loader or claimed as a verified M1 replacement without adapting and testing
  that stack.
- **TruFor** also matches image-forgery localization, but its upstream license
  restricts use to informational and nonprofit purposes. That is not a clear
  fit for institutional transfer and deployment.
- The surfaced Hugging Face ViT candidate targets deepfake / AI-generated
  images and reports results on OpenForensics. It does not establish
  performance on edited vehicle-claim photos. Its model card also contains
  inconsistent license statements (page metadata says MIT while the card body
  says Apache 2.0), so it is not a safe replacement for this project.

## Replacement implemented

The original EfficientNet-B4 binary fraud checkpoint remains unavailable. As a
task-matched replacement for image manipulation evidence, the runtime now uses
NGIML `CASIA2-EffNet-42`, an image-level forgery localization checkpoint
trained on CASIA v2 according to its upstream model card. The checkpoint is
stored as `backend/models/ngiml_casia2_effnet.pt`, distributed with Git LFS,
and verified by the model registry SHA-256. The upstream Apache-2.0 license
text is included with the vendored inference implementation.

The M1 service loads NGIML once and runs it on CPU or CUDA. It reports a
pixel-response mean, maximum, and fraction above the upstream threshold as
localization evidence. That fraction contributes to the legacy uncalibrated
review index with ELA/EXIF indicators. It is **not** a fraud probability,
vehicle-claim performance is unvalidated, and claim decisions remain human.
Inference uses `torch.load(..., weights_only=True)`; checkpoint key mismatch
fails closed to the ELA/EXIF fallback. An unhydrated Git LFS pointer is
detected and reported unavailable before it reaches PyTorch.

Smoke verification on the vendored source and downloaded checkpoint succeeded
on CPU: checkpoint load completed with zero missing/unexpected/mismatched
keys; inference on the upstream sample image returned a finite 448×448
localization map in approximately 0.31 seconds after loading on this Linux
workspace. This is a runtime smoke check, not an accuracy result. Evaluation
on the local vehicle dataset can show behavior but cannot establish labels or
vehicle-domain performance without independently annotated manipulation data.

Other reviewed candidates were not promoted: CAT-Net uses a legacy documented
runtime; TruFor has restrictive upstream terms; and the surfaced ViT model
targets deepfake/AI-generated images rather than vehicle-image manipulation.
