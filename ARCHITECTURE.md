# AI Automated Insurance Survey Agent — Hybrid Pipeline Architecture

**Project:** AI Automated Insurance Survey Agent (TIH-IoT CHANAKYA Fellowship 2025)  
**Scope:** Modular ML tools / standalone models for integration into existing insurer systems  
**Architecture:** Custom Hybrid Pipeline — Best of 5 Paradigms  

---

## Design Philosophy

This hybrid pipeline combines the **strongest elements** from five distinct architectural paradigms into one cohesive, modular system:

| Element | Source Pipeline | What We Take |
|---------|---------------|--------------|
| **Sequential modular JSON I/O** | Pipeline 1 (Linear Chain) | Clean module interfaces, independent testability, REST API integration |
| **Dynamic routing & self-correction** | Pipeline 2 (LangGraph Agents) | Supervisor-based triage, retry loops, fraud escalation paths |
| **Knowledge-grounded decisions** | Pipeline 3 (RAG-Augmented) | Policy terms, parts catalogs, historical fraud patterns |
| **Fast/Deep dual-track processing** | Pipeline 4 (Dual-Stream Triage) | Lightweight fast path for 80% of claims, heavy path for complex cases |
| **M4 damage segmentation** | Damage assessment pipeline | YOLO11x-seg, six native classes; interim demo checkpoint connected to API/frontend |

---

## Hybrid Pipeline — Full Architecture

```mermaid
flowchart TD
    INPUT([📱 Input: Multi-Photo Upload + Policy Metadata]) --> TRIAGE

    subgraph TRIAGE_LAYER ["🔀 Dynamic Triage Router"]
        TRIAGE[🎯 Claim Complexity Scorer\nMobileNetV3 + Rule Engine\nFeatures: image count · vehicle value · claim history]
        TRIAGE --> TRIAGE_DECISION{Complexity\nScore}
        TRIAGE_DECISION -->|"< 0.4 Simple"| FAST_TRACK
        TRIAGE_DECISION -->|"0.4-0.8 Complex"| FULL_TRACK
        TRIAGE_DECISION -->|"> 0.8 Critical"| FULL_TRACK_WITH_3D
    end

    subgraph M0 ["M0 — Privacy & Quality Gate"]
        QA[🔍 Image Quality Assessor\nEnhancedQualityGateValidator\nBlur · Exposure · Resolution]
        QA --> PII[🔒 PII Masking Engine\nYOLO11m person + YOLO11m_plates + Haar cascade\nGaussian blur 99x99 · DPDP Act 2023 Compliant]
    end

    subgraph M1 ["M1 — Forensics & Fraud Detection"]
        FRAUD_MAIN[🕵️ Deepfake & Tamper Detector\nCustom EfficientNet-B4 From Scratch\nGAN Fingerprint + EXIF Analysis]
        FRAUD_RAG[📚 Historical Fraud Match\nStatic DB: Similar fraud signatures\nContext-enriched fraud scoring]
        FRAUD_MAIN --> FRAUD_RAG
        FRAUD_RAG --> FRAUD_SCORE{Fraud Score}
        FRAUD_SCORE -->|"> 0.75"| ESCALATE[🚨 Human Escalation\nInterrupt + Fraud Report]
        FRAUD_SCORE -->|"≤ 0.75"| CONTINUE[✅ Continue]
    end

    subgraph M2 ["M2 — Vehicle Identification"]
        VEH_DETECT[🚗 Indian Vehicle Detector\nYOLOv8n Fine-tuned\nMake · Model · Year · Trim\n200+ Indian Models]
        VEH_RAG[📚 Vehicle Spec Query\nVerify detected model vs policy\nFetch part geometries + depreciation]
        VEH_DETECT --> VEH_RAG
    end

    subgraph M3 ["M3 — Part Segmentation"]
        PART_SEG[🏷️ Part Segmentation Engine\nSegFormer-B5 Fine-tuned\nDoor · Hood · Bumper · Fender · Windshield\nDataset: CarDD + COCO-Vehicles + Custom]
    end

    subgraph M4 ["M4 — Damage Analysis (YOLO11s-seg)"]
        DAMAGE_SEG[YOLO11s-seg instance segmentation\n6 damage classes · 736 px input]
        DAMAGE_POST[Class-name mapping · mask/box extraction\npart attribution · severity mapping]
        DAMAGE_SEG --> DAMAGE_POST
        DAMAGE_POST --> DMG_OUT[Damage detections · polygons · severity]
    end

    subgraph M5 ["M5 — 3D Depth Estimation (Optional)"]
        DEPTH_CHECK{Multi-view\nImages?}
        DEPTH_CHECK -->|"Yes 3+"_DEFERRED| NERF[🌐 3D Gaussian Splatting Fallback\nInstant-NGP\nDamage Volume + Point Cloud]
        DEPTH_CHECK -->|"No / Default"| MONO[📐 Monocular Metric Depth ZoeDepth/DepthAnythingV2\nFallback Volume Engine]
        NERF --> DEPTH_OUT[Depth-enriched Damage JSON\nVolume in cm³ · Depth in mm]
        MONO --> DEPTH_OUT
    end

    subgraph M6 ["M6 — ICVE Pricing Engine (Zero AI)"]
        ICVE[🧾 Rule-Based Cost Engine\nPart ID + Severity + Vehicle Age]
        PARTS_RAG[📚 Parts Catalog Query\nOEM Prices + Aftermarket Options]
        LABOR_RAG[📚 Labor Rate Query\nIRDAI-Approved Regional Rates]
        POLICY_RAG[📚 Policy Clause Query\nDeductibles + Coverage Limits]
        ICVE --> PARTS_RAG
        PARTS_RAG --> LABOR_RAG
        LABOR_RAG --> POLICY_RAG
        POLICY_RAG --> COST_OUT[💰 Cost Breakdown\nPer-part: Repair/Replace/Depreciation\nTotal with Confidence Bounds\nEvery Price Cited to Source]
    end

    subgraph M7 ["M7 — Explainable Report Generator"]
        VLM[📝 VLM/Template Report Generator\nInternVL2 / LLaVA-1.6 or Template Fallback\nImages + Damage JSON + Cost JSON + Query Context]
        XAI[🔬 GRAD-CAM Overlay Generator\nDamage Region Heatmaps]
        CITE[✅ Citation Verifier\nAll facts traced to KB source\nZero hallucination guard]
        VLM --> XAI
        XAI --> CITE
        CITE --> REPORT_OUT[📋 Survey Report\nJSON + PDF\nAudit Hash · Timestamps · Model Versions]
    end

    subgraph RAG_KB ["📚 Insurance Knowledge Layer"]
        VECTOR_DB[(Knowledge Base\nStatic/Relational DB)]
        KB_POLICY[Insurance Policy Terms\nIRDAI Guidelines]
        KB_PARTS[OEM Parts Catalog\nPart Numbers + Prices]
        KB_FRAUD[Historical Fraud Patterns\nAnomaly Signatures]
        KB_LABOR[Labor Rate Cards\nRegional IRDAI Rates]
        KB_VEHICLE[Vehicle Spec DB\n200+ Indian Models]
        KB_POLICY --> VECTOR_DB
        KB_PARTS --> VECTOR_DB
        KB_FRAUD --> VECTOR_DB
        KB_LABOR --> VECTOR_DB
        KB_VEHICLE --> VECTOR_DB
    end

    FAST_TRACK --> M0
    FULL_TRACK --> M0
    FULL_TRACK_WITH_3D --> M0

    M0 --> M1
    M1 --> M2
    M2 --> M3
    M3 --> M4
    M4 -->|"Full Track"| M5
    M4 -->|"Fast Track"| M6
    M5 --> M6
    M6 --> M7

    VECTOR_DB -.-> FRAUD_RAG
    VECTOR_DB -.-> VEH_RAG
    VECTOR_DB -.-> PARTS_RAG
    VECTOR_DB -.-> LABOR_RAG
    VECTOR_DB -.-> POLICY_RAG

    M7 --> HITL[👤 Human-in-the-Loop Review\nSurveyor / Underwriter Approval\nAll Citations Visible]
    HITL --> FINAL([✅ Final Claim Decision\nApprove · Reject · Partial · Escalate])

    FINAL -.->|"Settlement Feedback"| CALIBRATION[(📊 Calibration DB\nEstimate vs Actual Delta)]

    style TRIAGE_LAYER fill:#1a0a2e,stroke:#f59e0b,color:#fff
    style M0 fill:#1a1a2e,stroke:#e94560,color:#fff
    style M1 fill:#16213e,stroke:#f5a623,color:#fff
    style M2 fill:#0f3460,stroke:#00b4d8,color:#fff
    style M3 fill:#1a1a2e,stroke:#06d6a0,color:#fff
    style M4 fill:#281a0a,stroke:#fbbf24,color:#fff
    style M5 fill:#16213e,stroke:#a855f7,color:#fff
    style M6 fill:#0f3460,stroke:#f72585,color:#fff
    style M7 fill:#1a1a2e,stroke:#4cc9f0,color:#fff
    style RAG_KB fill:#0a1628,stroke:#818cf8,color:#fff
```

---

## Module Specifications

### M0 — Privacy & Quality Gate

| Attribute | Detail |
|-----------|--------|
| **Purpose** | Filter low-quality images; mask PII for DPDP/IRDAI compliance |
| **Input** | Raw images (JPEG/PNG), `List[UploadFile]` — all images processed per request |
| **Output** | `{ quality_score, blur_score, exposure_score, passed, pii_found, faces_detected, plates_detected, faces_boxes, plates_boxes, redacted_image_b64 }` |
| **Models** | `EnhancedQualityGateValidator` (quality), YOLO11m class 0 conf=0.45 (person/face), YOLO11m_plates conf=0.3 + Haar cascade union (plates) |
| **Redaction** | Gaussian blur 99×99 on top 35% of person bbox (head) and full plate bbox |
| **Build Type** | Fine-tuned + Custom |
| **Status** | ✅ Implemented |
| **Track** | Both Fast and Deep |

### M1 — Forensics & Fraud Detection

| Attribute | Detail |
|-----------|--------|
| **Purpose** | Detect manipulated/deepfaked images; flag suspicious claims |
| **Input** | Sanitized images, EXIF metadata |
| **Output** | `{ fraud_score, fraud_type, exif_analysis, rag_similar_frauds[], escalation_required }` |
| **Models** | Custom EfficientNet-B4 (from scratch), EXIF analyzer, RAG fraud pattern retriever |
| **Build Type** | From Scratch (research model) |
| **Track** | Deep only (Fast Track skips this) |
| **Innovation** | RAG-grounded historical fraud comparison from Pipeline 3 |

### M2 — Vehicle Identification

| Attribute | Detail |
|-----------|--------|
| **Purpose** | Identify Indian vehicle make, model, year, trim level |
| **Input** | Sanitized images |
| **Output** | `{ make, model, year, trim, confidence, variant, body_type, policy_match_verified }` |
| **Models** | YOLOv8n fine-tuned (Deep), YOLOv8n-Nano (Fast) |
| **Dataset** | Custom scraped: Maruti, Tata, Hyundai, Mahindra + CarDekho |
| **Build Type** | Fine-tuned Benchmark |
| **Innovation** | Query-grounded policy verification — detected vehicle cross-checked against policy database |

### M3 — Part Segmentation

| Attribute | Detail |
|-----------|--------|
| **Purpose** | Segment individual car parts for damage localization |
| **Input** | Sanitized images, vehicle identification JSON |
| **Output** | `{ parts[]: { name, mask, bounding_box, confidence } }` |
| **Models** | SegFormer-B5 fine-tuned |
| **Dataset** | CarDD + COCO-Vehicles + Custom annotated (40+ part classes) |
| **Build Type** | Fine-tuned Benchmark |
| **Track** | Deep only (Fast Track skips this) |

### M4 — Damage Analysis (YOLO11x-seg interim demo)

| Attribute | Detail |
|-----------|--------|
| **Purpose** | Detect and classify vehicle damage and provide localization for downstream assessment |
| **Input** | Vehicle image; optional M3 part detections/masks in the pipeline |
| **Output** | M4 service response containing damage classes, confidence, boxes/masks, severity and part attribution fields |
| **Model** | Ultralytics YOLO11x-seg; active alias `backend/models/m4_interim_demo_yolo11x_seg.pt` |
| **Training / class set** | Interim demo checkpoint with native classes crack, dent, glass shatter, lamp broken, scratch, tire flat; input size 640 px. OC-017 remains a separate owned-data candidate with a different taxonomy. |
| **Evaluation** | Native 810-image validation: box P/R/AP50/AP50–95 0.8246/0.6986/0.7494/0.6033; mask P/R/AP50/AP50–95 0.8011/0.7107/0.7390/0.5694. This is not owned-data performance. Serving uses base confidence 0.15, dent floor 0.02, and NMS IoU 0.45; serving P/R have not been measured on a fixed evaluation set. |
| **Integration** | `modules/m4_damage/service.py` prioritizes the interim alias and returns the native class name plus defined downstream aliases. OC-017 is kept separate as an owned-data candidate. |
| **Limitations** | Native benchmark scores do not establish generalization or production readiness. The service’s severity mapping and downstream valuation remain subject to calibration and human review. |
| **Damage Classes** | crack, dent, glass shatter, lamp broken, scratch, tire flat |
| **Severity Levels** | negligible, minor, moderate, severe |

### M5 — 3D Depth Estimation (Optional)

| Attribute | Detail |
|-----------|--------|
| **Purpose** | Estimate damage depth/volume from multi-view or monocular images |
| **Input** | Sanitized images (3+ for NeRF, 1 for monocular) |
| **Output** | `{ depth_map, deformation_depth_mm, damage_volume_cm3, point_cloud_path }` |
| **Models** | ZoeDepth / Depth Anything V2 Metric (monocular fallback), Instant-NGP + 3D Gaussian Splatting (multi-view fallback/deferred) |
| **Build Type** | Existing + Custom from scratch |
| **Track** | Deep only, triggered by triage router when multi-view available |

### M6 — ICVE Pricing Engine (Zero AI)

| Attribute | Detail |
|-----------|--------|
| **Purpose** | Calculate repair/replace costs using rule-based engine with grounded data |
| **Input** | Damage JSON, vehicle info, part IDs |
| **Output** | `{ line_items[]: { part, damage_type, repair_cost, replace_cost, depreciation, source_citation }, total, confidence_bounds }` |
| **Engine** | Pure rule-based — NO AI in pricing path |
| **Data Sources** | Grounded: OEM parts catalog, IRDAI labor rates, policy clauses, depreciation tables (local SQL/JSON databases) |
| **Build Type** | Custom built |
| **Innovation** | Pipeline 3's citations — every price traceable to source document |

### M7 — Explainable Report Generator

| Attribute | Detail |
|-----------|--------|
| **Purpose** | Generate human-readable survey report with XAI overlays or template fallback |
| **Input** | All prior module outputs + original images |
| **Output** | `{ report_pdf, report_json, grad_cam_overlays[], audit_hash, citations[] }` |
| **Models** | InternVL2 / LLaVA-1.6 fine-tuned VLM (with template fallback) |
| **Build Type** | Fine-tuned VLM / Template |
| **Innovation** | Citation verifier ensures every fact is query-grounded; GRAD-CAM damage heatmaps |

---

## Modular Code Wiring & Symlinks

To keep each pipeline module modular, reusable, and independently packageable, the source code and configuration for modules M0 through M7 reside in the root `/modules/` directory.

In the active backend application, these are symlinked into the backend services tree for direct importing:
* `backend/app/services/pii_masker.py` -> `modules/m0_quality_gate/backend/pii_masker.py`
* `backend/app/services/quality_gate_enhanced.py` -> `modules/m0_quality_gate/backend/quality_gate_enhanced.py`
* `backend/app/services/fraud_detector.py` -> `modules/m1_fraud_detection/backend/fraud_detector.py`
* `backend/app/services/vehicle_classifier.py` -> `modules/m2_vehicle_identification/backend/vehicle_classifier.py`
* `backend/app/services/part_segmenter.py` -> `modules/m3_part_segmentation/backend/part_segmenter.py`
* `backend/app/services/damage_analyzer_enhanced.py` -> `modules/m4_damage/service.py` (interim M4 demo alias: `backend/models/m4_interim_demo_yolo11x_seg.pt`; OC-017 remains a separate owned-data candidate)
* `backend/app/services/depth_estimator.py` -> `modules/m5_depth_estimation/backend/depth_estimator.py`
* `backend/app/services/cost_estimator_v3.py` -> `modules/m6_icve_pricing/backend/cost_estimator_v3.py`
* `backend/app/services/report_generator_enhanced.py` -> `modules/m7_report_generator/backend/report_generator_enhanced.py`

This ensures that model development and API exposure remain cleanly segregated, while the core sequential or dynamic orchestration pipelines can invoke the models as standard Python services.

---

## Cross-Cutting Architecture Components

### Triage Router (from Pipeline 4)

Routes claims into **Fast Track** or **Full Track** based on complexity:

| Track | Latency | Modules Used | Coverage |
|-------|---------|-------------|----------|
| **Fast** | < 5 sec | M0 → M2 (Nano) → M4 (lightweight) → M6 (simplified) → M7 (template) | ~80% claims |
| **Full** | 30-120 sec | M0 → M1 → M2 → M3 → M4 (YOLO11s-seg) → M5 (optional) → M6 (full query) → M7 (VLM) | ~20% claims |

**Arbitration**: When both tracks run, outputs are compared. If estimates differ by >15%, the Deep output is used.

### Knowledge Layer

A shared database powering multiple modules:
- **M1** queries historical fraud patterns
- **M2** verifies vehicle against policy records  
- **M6** retrieves OEM prices, labor rates, policy clauses
- **M7** grounds every report fact in cited sources

### Cross-Training Engine (from Pipeline 5)

The core research framework:
1. **Dual inference** — Benchmark and from-scratch models run on every batch
2. **Metric comparison** — mAP, IoU, F1 tracked via local logs
3. **Knowledge distillation** — Winner's predictions become soft labels for the loser (designed setup)
4. **Active learning / drift monitoring** — Future enhancements to implement automated retraining triggers

---

## Technology Stack

### Core Vision Models
| Model | Architecture | Build Type | Purpose |
|-------|-------------|-----------|---------|
| YOLO11m | YOLO family | Pre-trained | Person/face detection (M0) |
| YOLO11m_plates | YOLO family | Fine-tuned | License plate detection (M0) |
| YOLOv8n | YOLO family | Fine-tuned Benchmark | Vehicle detection (M2) |
| SegFormer-B5 | Transformer segmentation | Fine-tuned Benchmark | Part segmentation (M3) |
| YOLO11x-seg | Instance segmentation | Interim M4 demo checkpoint | Damage detection — active M4 demo checkpoint |
| Custom EfficientNet-B4 | EfficientNet | From Scratch | Fraud/forensics (M1) |
| Custom Depth UNet | UNet variant | From Scratch | Monocular depth estimation (M5) |
| Instant-NGP + 3DGS | Neural radiance fields | Existing | 3D reconstruction (M5 - fallback) |

### Language & Multimodal Models
- **VLM**: InternVL2-26B / LLaVA-1.6-34B (report generation)
- **Database Lookups**: Local structured database (SQLite / JSON) for regional rates and policy records

### Infrastructure
- **Backend**: FastAPI (core pipeline executes synchronously on API call, with optional Celery + Redis background tasks for PDF generation and ICVE calculation)
- **Database**: SQLite (for standard claim metadata, policy records, and regional rates)
- **MLOps & Metrics**: Custom local logging and metrics tracking (Label Studio/CVAT and other heavy MLOps tools are not active in the current deployment)
- **Training**: PyTorch (local training scripts)

### Datasets
- **Vehicle**: Custom Indian vehicles (CarDekho scraped + manual annotation)
- **Damage**: CarDD + COCO-Vehicles + Custom annotated
- **Fraud**: FaceForensics++ + DEFACTO + Custom insurance fraud
- **Parts/Pricing**: IRDAI-compliant OEM catalog + regional labor rates
- **3D**: ShapeNet (pretrain) + custom multi-view insurance images

---

## Module Interface Contract

Every module exposes a standard REST API:

```
POST /api/modules/{module_id}/process
Content-Type: multipart/form-data

Request:
  files: List[UploadFile]   # one or more images

Response (single image):
{
  "module_id": "M0",
  "filename": "image.jpg",
  "processing_time_ms": 120,
  "output": { /* module-specific structured JSON */ }
}

Response (multiple images): array of the above objects
```

---

## Data Flow Summary

```
Input Images → Triage Router → [Fast/Full Track Selection]
                                    │
         ┌──────────────────────────┴──────────────────────────┐
         │ FAST TRACK                                          │ FULL TRACK
         │ M0 → M2(Nano) → M4(light) → M6(simple) → M7(tmpl) │ M0 → M1 → M2 → M3 → M4(dual) → M5? → M6(query) → M7(VLM)
         └──────────────────────────┬──────────────────────────┘
                                    │
                        Arbitration (if both ran)
                                    │
                          Human-in-the-Loop Review
                                    │
                             Claim Decision
                                    │
                    Settlement Feedback → Calibration DB
```

---

## Comparison: Hybrid vs Individual Pipelines

| Criterion | Hybrid Pipeline | Best Individual |
|-----------|----------------|-----------------|
| Integration simplicity | ⭐⭐⭐⭐ | Pipeline 1 (⭐⭐⭐⭐⭐) |
| Research novelty | ⭐⭐⭐⭐⭐ | Pipeline 5 (⭐⭐⭐⭐⭐) |
| Explainability | ⭐⭐⭐⭐⭐ | Pipeline 3 (⭐⭐⭐⭐⭐) |
| Speed | ⭐⭐⭐⭐ | Pipeline 4 (⭐⭐⭐⭐⭐) |
| Scalability | ⭐⭐⭐⭐ | Pipeline 4 (⭐⭐⭐⭐⭐) |
| Regulatory compliance | ⭐⭐⭐⭐⭐ | Pipeline 3 (⭐⭐⭐⭐⭐) |
| Model improvement | ⭐⭐⭐⭐⭐ | Pipeline 5 (⭐⭐⭐⭐⭐) |
| 10-month feasibility | ⭐⭐⭐⭐ | Pipeline 1 (⭐⭐⭐⭐⭐) |d Pipeline | Best Individual |
|-----------|----------------|-----------------|
| Integration simplicity | ⭐⭐⭐⭐ | Pipeline 1 (⭐⭐⭐⭐⭐) |
| Research novelty | ⭐⭐⭐⭐⭐ | Pipeline 5 (⭐⭐⭐⭐⭐) |
| Explainability | ⭐⭐⭐⭐⭐ | Pipeline 3 (⭐⭐⭐⭐⭐) |
| Speed | ⭐⭐⭐⭐ | Pipeline 4 (⭐⭐⭐⭐⭐) |
| Scalability | ⭐⭐⭐⭐ | Pipeline 4 (⭐⭐⭐⭐⭐) |
| Regulatory compliance | ⭐⭐⭐⭐⭐ | Pipeline 3 (⭐⭐⭐⭐⭐) |
| Model improvement | ⭐⭐⭐⭐⭐ | Pipeline 5 (⭐⭐⭐⭐⭐) |
| 10-month feasibility | ⭐⭐⭐⭐ | Pipeline 1 (⭐⭐⭐⭐⭐) |
