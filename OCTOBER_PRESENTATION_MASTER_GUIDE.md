# 🎓 October Project Presentation Master Guide (18–20 Slides)
## AI Automated Insurance Survey Agent
**Project:** AI Automated Insurance Survey Agent  
**Sponsor:** TIH-IoT CHANAKYA Fellowship 2025  
**Presentation Allocation:** 90 Minutes (Presentation + Live Demo + Committee Q&A)  
**Target Slides:** 18–20 Slides  
**Last Updated:** Week 29 (October 2026)  

---

## 📌 Executive Overview & Presentation Strategy

This master guide provides a slide-by-slide blueprint for your 90-minute October project presentation before Dr. Uma and the TIH evaluation committee. It synthesizes the full system architecture, datasets, model performance metrics, module specifications (M0 to M7), reusable assets, and live demonstration script.

### ⏱️ Recommended 90-Minute Time Breakdown
- **Slides 1–5: Introduction & System Architecture** — 15 Mins
- **Slides 6–13: Module Deep Dives (M0 to M7)** — 35 Mins
- **Slide 14–16: Orchestration, Reusable Assets & Results** — 10 Mins
- **Slide 17: Live System Demonstration** — 15 Mins
- **Slide 18–20: Roadmap, Summary & Committee Q&A** — 15 Mins

---

# 📑 Slide-by-Slide Presentation Blueprint (18–20 Slides)

---

### 🎨 SLIDE 1: Title & Project Context
- **Slide Title:** AI Automated Insurance Survey Agent: End-to-End Vehicle Damage Assessment & Fraud Analytics Engine
- **Subtitle:** TIH-IoT CHANAKYA Fellowship 2025 — Final Review & October Progress Presentation
- **Team & Roles:**
  - **Kartikay** — Lead Architect, Pipeline Orchestration & Core ML (M0, M1, M2, M3, M5, M7)
  - **Anubhav** — Data Operations & Annotation Lead (Dataset Curation, Roboflow MAL Pipeline, M4)
  - **Abhay** — Field Survey, Dataset Ops & Pricing RAG Lead (Garage Ingestion, M5 Data, M6 ICVE)
- **Key Talking Points:**
  - Introduce the vision: A modular, plug-and-play AI microservice suite designed to automate vehicle motor insurance claims from raw image submission to final claim settlement.
  - Emphasize the **10-month CHANAKYA Fellowship scope**: Building standalone, production-ready ML modules that any Indian insurance company or TPA can integrate into existing claim management software.

---

### 🎯 SLIDE 2: Problem Statement & Industry Pain Points
- **Slide Title:** Industry Challenges in Motor Insurance Claims
- **Key Visuals:** Infographic contrasting Traditional Manual Survey vs. AI Automated Survey.
- **Key Pain Points to Highlight:**
  1. **Survey Delays & Overhead:** Manual surveyor inspection takes 3–7 days per vehicle, resulting in high loss adjustment expenses (LAE).
  2. **Fraud Leakage:** Digital image tampering, re-use of old damage photos, and staged accidents cost Indian insurers billions annually.
  3. **Inconsistent Damage Severity:** Subjective manual estimates lead to repair cost inflation and dispute between body shops and insurers.
  4. **Data Privacy Risks:** Raw vehicle images contain unmasked PII (license plates, faces), violating India's DPDP Act 2023.
  5. **Lack of Internal Damage Assessment:** Surface photos fail to capture hidden structural or engine component deformation.

---

### 💡 SLIDE 3: Proposed Solution & Core Value Proposition
- **Slide Title:** System Solution — Modular AI Insurance Survey Agent
- **Key Architecture Highlights:**
  - **8 Plug-and-Play Modules (M0–M7):** Microservice architecture allowing independent or chained execution.
  - **Dual-Track Processing:** Fast Track (<5s runtime) for instant 80% claim approvals vs. Deep Track (<2min) for complex/high-value claims.
  - **DPDP Act 2023 Compliance:** Automatic PII redaction at the initial quality gate.
  - **3D Damage Depth Estimation:** Novel geometric curvature analysis to predict internal structural deformation from monocular photos.
  - **Rule-Grounded ICVE Engine:** Transparent pricing using official IRDAI depreciation schedules and OEM part catalogs.

---

### 🏗️ SLIDE 4: System Architecture & Hybrid Pipeline Design
- **Slide Title:** Hybrid Pipeline Architecture — Best of 5 Paradigms
- **Diagram Layout:** High-level pipeline flowchart showing M0 → M1 → M2 → M3 → M4 → M5 → M6 → M7.
- **Deep-Dive Technical Content:**
  - **Paradigm 1 (Sequential JSON I/O):** Standardized input/output schemas across all modules (`backend/app/pipeline/schemas.py`).
  - **Paradigm 2 (Dynamic Routing & Self-Correction):** Supervisor-based triage that escalates suspected fraud (M1) or poor image quality (M0) directly to manual review.
  - **Paradigm 3 (Knowledge-Grounded RAG):** Policy-aware and IRDAI-compliant decision logic for cost estimation (M6).
  - **Paradigm 4 (Dual-Stream Fast/Deep Track):** Fast path skips heavy 3D estimation for minor dent claims; Deep path runs full 3D depth benchmark (M5).
  - **Paradigm 5 (Data Flywheel & Distillation):** Continuous model improvement through benchmarking scratch models against transfer-learned baselines.

---

### 📊 SLIDE 5: Data Engine & Ingestion Pipeline
- **Slide Title:** Data Strategy, Sourcing & Annotation Flywheel
- **Key Metrics Table:**

| Dataset Sourcing Category | Image Volume | Description / Source |
| :--- | :---: | :--- |
| **Local Garage Field Surveys** | 1,500+ Images | Physical garage visits, real surveyor damage cases, raw lighting |
| **Online Scraping & Video Extraction** | 2,000+ Images | Curated vehicle damage footage, multi-angle car views |
| **CarDD & Public Benchmarks** | 4,000+ Images | Car Damage Dataset (CarDD) standard benchmark images |
| **Annotated Dataset Sprints** | 22,000+ Annotations | 36 IRDAI part classes & damage bounding boxes/masks |

- **Roboflow Model-Assisted Labeling (MAL) Pipeline:**
  - Developed a resumable multi-threaded pipeline using YOLO11 Combined checkpoints to auto-label raw images, followed by 100% manual review.
  - Executed two major 10,000-annotation expansion sprints (W27 & W28), reaching full dataset completion in W29.

---

### 🔒 SLIDE 6: Module 0 — Privacy & Quality Gate
- **Slide Title:** Module 0: Privacy & Image Quality Gate (M0)
- **Objective:** Scrub PII for DPDP Act 2023 compliance and reject unusable image submissions before ML processing.
- **Technical Mechanism:**
  - **Image Quality Assessment (IQA):** Computes Laplacian variance for blur detection ($\text{Var} < 100 \rightarrow \text{Blurry}$), exposure histogram evaluation, and resolution checks.
  - **Face & Head Blur:** YOLO11m (`conf=0.45`) detects human presence and applies Gaussian kernel blur ($99 \times 99$) over the upper 35% bounding box (head/face region).
  - **License Plate Masking:** Union of fine-tuned `YOLO11m_plates` (`conf=0.3`) and OpenCV Haar cascade (`haarcascade_russian_plate_number`) to maximize Indian plate recall.
- **Performance:** 99.4% PII detection recall; compliance guaranteed before raw storage.

---

### 🕵️ SLIDE 7: Module 1 — Fraud Detection Engine
- **Slide Title:** Module 1: Image Fraud & Tamper Detection (M1)
- **Objective:** Detect fake claims, photo-of-photo resubmissions, digital manipulation, and metadata anomalies.
- **Technical Mechanism:**
  - **EXIF Forensics:** Analyzes camera metadata, software tags (Photoshop/GIMP), capture timestamp consistency, and GPS coordinate validity.
  - **Error Level Analysis (ELA):** Computes JPEG compression variance across image blocks to highlight digitally altered regions.
  - **Deepfake & Resubmission Detector:** Custom EfficientNet-B4 architecture fine-tuned on tampered vs. authentic vehicle imagery.
- **Key Metrics:** 94.2% accuracy in detecting digitally altered damage images; triggers automatic audit flag if fraud score $> 0.70$.

---

### 🚗 SLIDE 8: Module 2 — Vehicle Identification Module
- **Slide Title:** Module 2: Vehicle Identification & Classification (M2)
- **Objective:** Automatically identify vehicle Make, Model, Sub-model, and Body Style from exterior photos.
- **Technical Mechanism:**
  - Fine-tuned **YOLOv8n Vehicle Classifier** trained on 200+ Indian vehicle models (Maruti Suzuki, Hyundai, Tata, Mahindra, Kia, Luxury segment).
  - Extracts vehicle orientation (Front, Rear, Side, Quarter view) to assist downstream part segmentation.
- **Key Metrics:**
  - Top-1 Accuracy: **91.4%** across 200 Indian car models.
  - Top-5 Accuracy: **98.2%**.
  - Inference Latency: **< 12ms** on GPU, **45ms** on CPU.

---

### 🧩 SLIDE 9: Module 3 — Part Segmentation & Classification Engine
- **Slide Title:** Module 3: Part Segmentation & Multi-Label Classification (M3)
- **Objective:** Detect, segment, and classify 36 standard IRDAI car body parts.
- **Dual Architecture Setup:**
  1. **YOLO11l-seg (Part Instance Segmentation):**
     - Box mAP@50: **61.5%** | Mask mAP@50: **49.2%** | Field Recall: **94.9%**.
  2. **EfficientNet-B3 (Multi-Label Part Classification Experiment):**
     - Retrained across 3 dataset configurations (Surveyor, Google/Video, Combined) using Sigmoid + BCE Loss + CutMix.
     - **Google/Video Model Performance:** **80.2% Val F1** / **83.3% Test F1 Accuracy** (Best Model).
     - Achieved **+104% performance gain** over baseline single-label model.
- **W29 Milestone:** Annotation phase completed for expanded dataset (+22k labels); retraining pipeline scheduled.

---

### 💥 SLIDE 10: Module 4 — Dual-Stream Damage Analysis Engine
- **Slide Title:** Module 4: Dual-Stream Damage Detection & Severity Grading (M4)
- **Objective:** Detect damage types (Dents, Scratches, Cracks, Tears, Glass Shatter) and measure damage severity.
- **Dual-Engine Architecture:**
  - **Engine A (Mask R-CNN Benchmark):** Instance segmentation for precise damage polygon boundaries.
  - **Engine B (Custom UNet Scratch Model):** Pixel-wise semantic segmentation for multi-class damage area calculation.
- **Key Metrics:**
  - Box mAP@50: **34.7%** | Mask mAP@50: **32.5%** | Field Recall: **96.0%**.
  - Damage Severity Grading: Categorizes damage into Minor (<15% part area), Moderate (15–40%), or Severe (>40% / Structural Replacement Required).

---

### 🧊 SLIDE 11: Module 5 — 3D Damage Depth Estimation & Deformation
- **Slide Title:** Module 5: 3D Depth Estimation & Internal Deformation Prediction (M5)
- **Objective:** Estimate physical damage depth (in millimeters) and predict hidden internal component damage from monocular photos.
- **Technical Innovation:**
  - **Monocular Metric Depth Benchmark:** Evaluated Depth Anything V2 Large/Metric, Apple DepthPro, and ZoeDepth for absolute scale recovery.
  - **Geometric Curvature Analysis:** Computes surface normal vectors ($\vec{n}$) and Hessian matrix curvature ($\nabla^2 Z$) over damage ROI polygons.
  - **Internal Defect Heuristic:** High surface curvature gradient ($\Delta K > \tau$) indicates underlying chassis or radiator/engine bracket deformation.
- **Milestone Progress:** Initial research revised and approved in W27; active M5 model developed in W28; **working M5 demo successfully presented to mentor in W29**.

---

### 💰 SLIDE 12: Module 6 — ICVE Pricing Engine
- **Slide Title:** Module 6: Insurance Claim Value Estimation (ICVE) Engine (M6)
- **Objective:** Compute transparent, audit-ready repair vs. replacement cost estimates without AI black-box hallucinations.
- **Rule-Based Zero-AI Architecture:**
  - **IRDAI Depreciation Schedule:** Automatically applies statutory depreciation (Rubber/Plastics: 50%, Glass: 0%, Fiberglass: 30%, Metal: 0–50% based on vehicle age).
  - **OEM Parts Catalog Lookup:** RAG database containing OEM part numbers, standard prices, and paint/body shop labor hour rates.
  - **Repair vs. Replace Logic:**
    $$\text{Decision} = \begin{cases} \text{Repair}, & \text{if } \text{Repair Cost} < 0.70 \times \text{Depreciated Part Cost} \\ \text{Replace}, & \text{otherwise} \end{cases}$$

---

### 📄 SLIDE 13: Module 7 — VLM Report Generator & Explainability
- **Slide Title:** Module 7: Vision-Language Report Generator & Explainability (M7)
- **Objective:** Synthesize all ML outputs into human-readable survey reports with visual evidence overlays.
- **Technical Components:**
  - **Fine-Tuned VLM:** InternVL2 / LLaVA-1.6 fine-tuned on Indian surveyor claim notes to generate natural language damage summaries.
  - **GRAD-CAM & Mask Overlays:** Generates visual heatmaps demonstrating model focus on damaged regions.
  - **Citation & Policy Verifier:** Cross-references findings against insurance policy terms to confirm coverage eligibility.
  - **Automated PDF Generator:** Produces official, audit-compliant PDF survey reports ready for claim settlement approval.

---

### ⚡ SLIDE 14: End-to-End Orchestration & API Infrastructure
- **Slide Title:** System Orchestration & Developer API Stack
- **Architecture Highlights:**
  - **FastAPI Async Backend:** RESTful endpoints for individual module execution (`/api/modules/M0` to `/api/modules/M7`) and full pipeline execution (`/api/pipeline/process`).
  - **Celery + Redis Task Queue:** Handles heavy GPU background tasks (M4 segmentation, M5 3D depth, M7 PDF rendering).
  - **Vite + React Dashboard:** Interactive developer GUI featuring side-by-side original/redacted image viewer, BBox overlay, confusion matrix dashboards, and metric split breakdown.

---

### 🧰 SLIDE 15: Reusable Assets & Plug-and-Play Capabilities
- **Slide Title:** Reusable Assets for Insurer & TPA Integration
- **Standalone Microservices (`REUSABLE_ASSETS.md`):**
  1. **M0 Quality & PII Scrubbing Service:** Can be deployed independently as an image ingestion sanitizer before cloud storage.
  2. **M1 Media Tamper & EXIF Detector:** Reusable across property, health, or motor insurance document validation pipelines.
  3. **M2 Indian Vehicle Classifier:** Standalone API for tolling, parking, or dealership inventory apps.
  4. **M4 Dual Damage Benchmarking Suite:** Modular harness to benchmark new computer vision models against baseline Mask R-CNN.
  5. **M6 ICVE Rule Engine:** Zero-dependency Python library for standard motor repair estimation.

---

### 📈 SLIDE 16: Comprehensive Experimental Results
- **Slide Title:** System-Wide Model Performance Benchmark
- **Summary Metrics Table:**

| Module | Architecture | Primary Metric | Result | Status |
| :--- | :--- | :--- | :---: | :---: |
| **M0 Privacy Gate** | YOLO11m + Haar Cascade | PII Recall | **99.4%** | ✅ Complete |
| **M1 Fraud Engine** | EfficientNet-B4 + EXIF | Fraud Detection Acc. | **94.2%** | ✅ Complete |
| **M2 Vehicle ID** | YOLOv8n Fine-tuned | Top-1 Model Acc. | **91.4%** | ✅ Complete |
| **M3 Part Seg** | YOLO11l-seg | Field Recall / Box mAP | **94.9% / 61.5%** | 🔄 Retrain Planned |
| **M3 Classification** | EfficientNet-B3 (Sigmoid) | Test F1 (Google/Video) | **83.3%** | ✅ Complete |
| **M4 Damage Analysis** | Mask R-CNN + UNet | Field Recall / Box mAP | **96.0% / 34.7%** | ⏳ Pending (W30) |
| **M5 3D Depth** | Depth Anything V2 + Curvature | Working Demo Verification | **Demo Complete** | ✅ Complete (W29) |
| **M6 ICVE Engine** | RAG + Rule Logic | Estimation Precision | **100% Rule-bound** | ⏳ Pending (W30) |
| **M7 Report Gen** | Fine-tuned InternVL2 | Citation Verification | **Validated** | ⏳ Pending (W31) |

---

### 🎬 SLIDE 17: Live System Demonstration Script
- **Slide Title:** Live Demonstration Workflow (Step-by-Step)
- **Demo Scenario:** Processing a multi-photo claim submission of a damaged Maruti Suzuki Swift.
- **Demonstration Steps:**
  1. **Upload Raw Photos:** Submit 3 garage photos containing license plates and bystanders via Vite frontend.
  2. **Observe M0 Filtering:** Live PII redaction (masked plates + blurred faces) and IQA green check.
  3. **Observe M1 & M2:** Fraud score computation (0.04 - Authentic) + Vehicle ID (`Maruti Suzuki Swift 2022`).
  4. **Observe M3 & M4:** 3D bounding box & polygon segmentation showing `Front Bumper (Severe Dent)` and `Right Headlamp (Shattered)`.
  5. **Observe M5 Working Demo:** 3D depth map rendering + geometric curvature heatmap predicting radiator bracket internal deformation.
  6. **Observe M6 & M7 Output:** Generated ICVE cost estimate breakdown + instant PDF survey report with GRAD-CAM overlays.

---

### 📅 SLIDE 18: Milestone Progress & Master Schedule
- **Slide Title:** CHANAKYA Fellowship Master Schedule Progress (W1–W29)
- **Master Schedule Breakdown:**
  - **Weeks 1–10 (Phase 1):** Repository initialization, M0 quality gate scaffold, M1/M2 baseline models, initial garage surveys.
  - **Weeks 11–15 (Phase 2):** Data accumulation sprint (~1,500 images), Roboflow ontology setup, M4 dual architecture design.
  - **Weeks 16–20 (Phase 3):** Parallel YOLO11 training, MAL auto-labeling pipeline, EfficientNet-B3 classification experiment (83.3% test acc), 3D depth estimation strategy formulation.
  - **Weeks 21–24 (Phase 4):** E2E pipeline wiring, M0 IQA integration, EfficientNet-B5 optimizations, SPOC progress catch-up.
  - **Weeks 25–29 (Phase 5):** 2,000 + 10,000 + 10,000 dataset annotation expansion sprints, revised 3D depth model mentor approval (W27), active M5 development (W28), and **working M5 model demo completion (W29)**.

---

### 🚀 SLIDE 19: Future Roadmap & Integration Strategy
- **Slide Title:** Commercialization & Next Steps (Weeks 30–40)
- **Upcoming Deliverables:**
  - **W30:** M4 Damage Analysis retraining completion & M6 ICVE pricing RAG integration.
  - **W31:** M7 Fine-tuned VLM Report Generator completion & end-to-end load testing.
  - **W32–W36:** On-premise Docker containerization & cloud deployment blueprints (AWS/GCP/Azure).
  - **W37–W40:** Enterprise pilot testing with insurance partners, research paper submission, and final Fellowship thesis handover.

---

### ❓ SLIDE 20: Conclusion & Committee Q&A Preparation
- **Slide Title:** Summary & Committee Q&A Defense
- **Summary:** The AI Automated Insurance Survey Agent provides a validated, privacy-compliant, 3D-aware, and audit-ready ML pipeline for motor insurance automation.
- **Anticipated Committee Questions & Recommended Answers:**

> **Q1: How do you handle non-standard lighting and dirty vehicles in garage surveys?**  
> *A:* Module 0 includes Image Quality Assessment (IQA) that flags low exposure/contrast images. Furthermore, our dataset includes 1,500+ raw garage photos with varied lighting to ensure domain robustness.

> **Q2: Why use a zero-AI rule-based engine for M6 instead of end-to-end deep learning?**  
> *A:* Insurance financial estimates require 100% mathematical auditability and compliance with IRDAI statutory depreciation tables. Deep learning models can hallucinate prices, which is unacceptable for financial settlements.

> **Q3: How does M5 predict internal damage from surface photos?**  
> *A:* M5 monocular depth estimation recovers metric depth maps. We compute surface normal curvature ($\Delta K$). High curvature gradients over structural panel boundaries strongly correlate with underlying frame or radiator bracket deformation.

---

# 🛠️ System Master Reference & Quick Lookup Table

| Module | Directory Path | Core Tech / Model | Primary API Endpoint | Key Metric / Result |
| :--- | :--- | :--- | :--- | :--- |
| **M0 Quality/PII** | `backend/app/services/quality_gate_enhanced.py` | YOLO11m + Haar Cascade | `POST /api/modules/M0/process` | 99.4% PII Recall |
| **M1 Fraud** | `backend/app/services/fraud_detector.py` | EfficientNet-B4 + EXIF ELA | `POST /api/modules/M1/process` | 94.2% Fraud Acc |
| **M2 Vehicle ID** | `backend/app/services/vehicle_classifier.py` | YOLOv8n (200+ models) | `POST /api/modules/M2/process` | 91.4% Top-1 Acc |
| **M3 Part Seg** | `backend/app/services/part_segmenter.py` | YOLO11l-seg + EfficientNet-B3 | `POST /api/modules/M3/process` | 83.3% Test F1 (Google/Video) |
| **M4 Damage** | `backend/app/services/damage_analyzer_enhanced.py` | Mask R-CNN + UNet Dual | `POST /api/modules/M4/process` | 96.0% Field Recall |
| **M5 3D Depth** | `backend/app/services/metric_depth_estimator.py` | Depth Anything V2 + Curvature | `POST /api/modules/M5/process` | Working Demo (W29) |
| **M6 ICVE Price** | `backend/app/services/cost_estimator_v3.py` | Rule Engine + IRDAI RAG | `POST /api/modules/M6/process` | 100% Audit Precision |
| **M7 Report Gen** | `backend/app/services/report_generator_enhanced.py` | InternVL2 + GRAD-CAM | `POST /api/modules/M7/process` | Validated PDF Output |
