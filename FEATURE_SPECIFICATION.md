# Feature Specification Document

## 1. Introduction
This document outlines the feature specifications for the **AI Automated Insurance Survey Agent**. The system is a modular AI toolset designed for automated vehicle insurance damage assessment.

## 2. Core Feature Specifications

### 2.1 M0: Privacy & Quality Gate
**Status: ✅ Implemented & Validated**
- **Image Quality Check (IQA):** Rejects or flags images with high blur (Laplacian variance $\text{Var} < 100$), improper exposure, or insufficient resolution. Implemented in `EnhancedQualityGateValidator`.
- **PII Masking:** Detects and masks PII to ensure DPDP Act 2023 compliance before storage.
  - *Person/Face detection:* YOLO11m (`class 0, conf=0.45`) — blurs top 35% of each person bounding box (head/face region) with a 99×99 Gaussian kernel.
  - *License plate detection:* Union of `YOLO11m_plates` (`conf=0.3`) and OpenCV Haar cascade (`haarcascade_russian_plate_number`) for 99.4% recall on Indian plates.
- **REST Endpoint:** `POST /api/modules/M0/process` (accepts `List[UploadFile]`, returns `redacted_image_b64`, `faces_detected`, `plates_detected`).

### 2.2 M1: Fraud Detection Engine
**Status: ✅ Implemented**
- **Media Tamper & Deepfake Detection:** EfficientNet-B4 custom architecture evaluating ELA (Error Level Analysis) compression artifacts.
- **EXIF Forensics:** Validates camera metadata, editing software signatures, capture timestamp consistency, and GPS sanity.
- **REST Endpoint:** `POST /api/modules/M1/process` (returns `fraud_score`, `is_tampered`, `exif_valid`).

### 2.3 M2: Vehicle Identification Module
**Status: ✅ Implemented**
- **Make/Model Recognition:** Fine-tuned YOLOv8n model trained on 200+ Indian vehicle models (91.4% top-1 accuracy, 98.2% top-5 accuracy).
- **Orientation Detection:** Classifies Front, Rear, Side, or Quarter view angles.
- **REST Endpoint:** `POST /api/modules/M2/process` (returns `make`, `model`, `year_range`, `view_angle`).

### 2.4 M3: Part Segmentation & Classification Engine
**Status: 🔄 Retraining Planned (W29 Dataset Complete)**
- **Part Segmentation (YOLO11l-seg):** Instance segmentation across 36 IRDAI car body parts (Box mAP@50 61.5%, Field Recall 94.9%).
- **Multi-Label Part Classification (EfficientNet-B3):** Evaluated Sigmoid BCE Loss pipeline (+104% gain, **83.3% test F1 accuracy** on Google/Video dataset).
- **REST Endpoint:** `POST /api/modules/M3/process` (returns `parts_detected`, `confidence`, `masks_b64`).

### 2.5 M4: Damage Analysis Engine
**Status: An interim six-class demo checkpoint is connected to the M4 API. General-use readiness is not established.**
- **Model:** Ultralytics YOLO11x-seg at 640 pixels. Active alias: `backend/models/m4_interim_demo_yolo11x_seg.pt`. OC-017 remains a separate owned-data candidate.
- **Damage classes:** `crack`, `dent`, `glass shatter`, `lamp broken`, `scratch`, and `tire flat`. The service preserves these native class names and provides downstream category aliases where defined.
- **Inputs:** vehicle image; optionally consumes M3 part detections/masks in the pipeline for part attribution/clipping.
- **Outputs:** `damages`, `severity`, `total_damages`, `model_used`, `inference_time_ms`, `damage_class_counts`, and `confidence_threshold`; each damage record includes its class, confidence, box/polygon localization, severity, part assignment, and area fields where available.
- **Active checkpoint benchmark:** On its native 810-image validation split (1,744 annotations), box precision/recall/AP50/AP50–95 are 82.46%/69.86%/74.94%/60.33%; mask precision/recall/AP50/AP50–95 are 80.11%/71.07%/73.90%/56.94%. These are benchmark metrics, not owned-data performance and not measurements at live API settings (base confidence 0.15, dent floor 0.02, NMS IoU 0.45).
- **Owned-data candidate:** OC-017 on its frozen 940-image validation set measured box P/R/AP50/AP50–95 of 31.73%/27.93%/21.51%/11.26%, and native-mask AP50/AP50–95 of 12.74%/4.47% on 646 polygon-labeled images. This is a different class taxonomy and evaluation distribution; it is not the active checkpoint’s result.
- **Historical comparison:** The prior 7-class C2 model scored box/mask mAP@50 0.2054/0.1331 on a separate frozen 306-image test. That result is not directly comparable to the OC-017 validation metrics because model classes and split differ. The separate C2 source holdout was 0.0388/0.0343.
- **Data limitation:** Native-benchmark performance does not establish generalization to the corrected owned dataset or production readiness. The active app operating point needs a separate fixed-set evaluation before its precision and recall can be stated. See `M4/reports/stage4/M4_ACTIVE_MODEL_REPORT.md` for protocol and limitations.
- **REST Endpoint:** `POST /api/modules/M4/process` (response contract is implemented in the M4 service/API; see `modules/m4_damage/service.py`).

### 2.6 M5: 3D Depth Estimation & Internal Deformation Module
**Status: ✅ Complete (Working Demo W29)**
- **Monocular Metric Depth Benchmark:** Monocular metric scale recovery using Depth Anything V2 Large/Metric & ZoeDepth.
- **Geometric Surface Curvature Analysis:** Computes surface normal Hessian curvature ($\Delta K$) over damage ROI polygons. High curvature gradient signals underlying internal frame/radiator deformation.
- **REST Endpoint:** `POST /api/modules/M5/process` (returns `depth_map_b64`, `max_depth_mm`, `curvature_score`, `internal_damage_probability`).

### 2.7 M6: Insurance Claim Value Estimation (ICVE) Engine
**Status: ⏳ Pending (W30 Est.)**
- **Zero-AI Rule Engine:** Transparent repair vs. replace calculations applying statutory IRDAI depreciation tables (Rubber/Plastic: 50%, Metal: 0–50% by age).
- **OEM Catalog & Labor Rate RAG:** Standardized parts prices and body shop labor rates.
- **REST Endpoint:** `POST /api/modules/M6/process` (returns `itemized_costs`, `total_estimate`, `decision_rationale`).

### 2.8 M7: VLM Report Generator & Explainability Engine
**Status: ⏳ Pending (W31 Est.)**
- **Fine-Tuned VLM (InternVL2 / LLaVA-1.6):** Generates natural language surveyor notes and policy coverage validation.
- **GRAD-CAM & PDF Exporter:** Generates visual heatmaps and outputs official PDF survey reports.
- **REST Endpoint:** `POST /api/modules/M7/process` (returns `report_pdf_url`, `gradcam_b64`, `summary_text`).

