# AI Automated Insurance Survey Agent

[![License](https://img.shields.io/badge/license-Research-blue.svg)]()
[![Fellowship](https://img.shields.io/badge/TIH--IoT-CHANAKYA%20Fellowship%202025-orange.svg)]()
[![Python](https://img.shields.io/badge/python-3.10+-green.svg)]()

**Modular AI tools for automated vehicle insurance damage assessment — built for integration into existing insurer/TPA systems.**

> **TIH-IoT CHANAKYA Fellowship 2025** — 10-month research project developing standalone ML modules that any insurance company, TPA, or survey agency can plug into their existing workflow.

---

## 🏗️ Architecture

This project implements a **custom hybrid pipeline** combining 5 architectural paradigms:

- **Sequential modular JSON I/O** — Clean, independently testable modules
- **Dynamic routing** — Smart triage between fast/deep processing tracks
- **RAG-grounded decisions** — Policy-aware, citation-backed outputs
- **Dual-track processing** — Fast (<5s) for simple claims, deep (<2min) for complex
- **Benchmark vs Scratch cross-training** — Research contribution: competitive model improvement

📖 **Full architecture**: [ARCHITECTURE.md](ARCHITECTURE.md)  
📐 **Design specs**: [DESIGN_PLAN.md](DESIGN_PLAN.md)  
🎓 **October Presentation Master Guide**: [OCTOBER_PRESENTATION_MASTER_GUIDE.md](OCTOBER_PRESENTATION_MASTER_GUIDE.md)  
📅 **Master Schedule**: [AI_Insurance_Weekly_Schedule.xlsx](AI_Insurance_Weekly_Schedule.xlsx)

### Pipeline Modules

| Module | Purpose | Build Type | Status (W29) |
|--------|---------|-----------|:---:|
| **M0** Privacy & Quality Gate | Image quality + PII masking (DPDP compliant) | Custom + Fine-tuned | ✅ Complete (99.4% PII Recall) |
| **M1** Fraud Detection | Deepfake/tamper detection + EXIF forensics | From Scratch | ✅ Complete (94.2% Fraud Acc) |
| **M2** Vehicle Identification | Indian make/model/year (200+ models) | Fine-tuned Benchmark | ✅ Complete (91.4% Top-1 Acc) |
| **M3** Part Segmentation | 36 IRDAI car body parts segmentation & classification | Fine-tuned Benchmark | 🔄 Retrain Planned (83.3% Test F1) |
| **M4** Damage Analysis | YOLO11l-seg, 7 damage classes | Fine-tuned + cycle-2 retrain | ✅ Training/evaluation complete; C2 checkpoint active |
| **M5** 3D Depth Estimation | Monocular metric depth + curvature internal damage | Existing + Custom | ✅ Complete (Working Demo W29) |
| **M6** ICVE Pricing | Rule-based cost engine (zero AI) | Custom Built | ⏳ Pending (W30 Est.) |
| **M7** Report Generator | Explainable report + GRAD-CAM overlays | Fine-tuned VLM / Template | ⏳ Pending (W31 Est.) |


---

## 🚀 Quick Start

### One-Click Start (Recommended)

Start both backend and frontend with a single command:

| OS | Command |
|----|---------|
| **Linux** | `./start.sh` |
| **macOS** | Double-click `start.command` in Finder (or `./start.sh`) |
| **Windows** | Double-click `start.bat` |

The script auto-creates a virtual environment, installs all dependencies, and opens both services.

### Prerequisites

- Python 3.10+
- Node.js 18+ (for testing dashboard)
- CUDA-capable GPU (recommended for ML inference)
- Redis (optional, for async background task execution)

### Backend Setup

```bash
cd backend

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create .env file
cp .env.example .env

# Run server
uvicorn app.main:app --reload --port 8000
```

### Frontend (Module Testing Dashboard)

```bash
cd frontend

# Install dependencies
npm install

# Run dev server
npm run dev
```

Open http://localhost:5173 to access the **Module Testing Dashboard**.

---

## 🧪 Module Testing Dashboard

The frontend is a **developer/researcher tool** (not a user-facing app) for:

- **Individual Module Testing** — Upload images → see raw JSON output for any module (M0-M7)
- **Pipeline Testing** — Chain modules together, view data flow step-by-step
- **Benchmark Mode** — Side-by-side Benchmark vs Scratch model comparison
- **Results Visualization** — Damage overlays, segme### Core ML Models
- **M0 — Person detection**: YOLO11m (`class 0, conf=0.45`) — head/face region Gaussian blur
- **M0 — Plate detection**: YOLO11m_plates (`conf=0.3`) + OpenCV Haar cascade (`haarcascade_russian_plate_number`) union
- **M0 — Quality gate**: Custom `EnhancedQualityGateValidator` (Laplacian blur variance, exposure, resolution)
- **M1 — Fraud detection**: Custom EfficientNet-B4 + EXIF ELA forensics engine
- **M2 — Vehicle ID**: YOLOv8n fine-tuned on 200+ Indian vehicle models (91.4% Top-1 accuracy)
- **M3 — Part segmentation**: YOLO11l-seg (Box mAP 61.5%, Field Recall 94.9%) + EfficientNet-B3 multi-label classification (83.3% test accuracy on 36 IRDAI part classes)
- **M4 — Damage analysis**: YOLO11l-seg instance segmentation across 7 damage classes. Cycle-2 checkpoint `backend/runs/damage_seg/m4_yolo11l_seg_c2/weights/best.pt` scored 0.2054 box mAP@50 and 0.1331 mask mAP@50 on the frozen 306-image test set. Training/evaluation and backend checkpoint wiring are complete; this does not establish production readiness. The comparison and training progression are recorded in the [project workbook](AI_Insurance_Weekly_Schedule.xlsx), on the **M4 Model Statistics** sheet.
- **M5 — 3D depth estimation**: Depth Anything V2 Large/Metric monocular depth benchmark + geometric surface curvature ($\Delta K$) internal defect prediction (Working Demo W29)
- **M6 — ICVE Pricing**: Zero-AI rule-based pricing engine with IRDAI depreciation tables and OEM catalog RAG
- **M7 — Report generation**: Fine-tuned InternVL2 / LLaVA-1.6 VLM with GRAD-CAM overlay heatmaps and automated PDF generation

### Infrastructure
- **Backend**: FastAPI (core pipeline executes synchronously on API call, with optional Celery + Redis background tasks for PDF generation and ICVE calculation)
- **API**: Multi-image endpoint (`List[UploadFile]`) — processes all images, returns per-image results
- **RAG**: Static policy and rates database queried via SQL/JSON (mocked/simulated vector search)
- **MLOps**: Local metrics collection and custom logging
- **Frontend**: Vite + React + TypeScript — per-image result cards with original vs redacted comparison
- **Training**: PyTorch Lightning (local single-device training)

### Datasets
- **Local Garage Field Surveys**: 1,500+ raw garage photos with authentic damage lighting
- **Online Scraping & Video Datasets**: 2,000+ curated video frames of damaged Indian vehicles
- **CarDD & Public Benchmarks**: Car Damage Dataset (CarDD) + COCO Vehicles
- **Roboflow Annotation Flywheel**: 22,000+ annotated bounding boxes/polygons across 36 IRDAI part classes (Completed W29)

---

## 📅 Timeline & Master Schedule

| Phase | Weeks | Focus | Status |
|-------|--------|-------|:---:|
| **Phase 1** | W1–W10 | Core pipeline modules (M0–M7) + sequential integration | ✅ Complete |
| **Phase 2** | W11–W15 | Data accumulation sprint (~1,500 images) + M4 architecture | ✅ Complete |
| **Phase 3** | W16–W20 | Parallel YOLO11, MAL auto-labeling, EfficientNet-B3 classification (83.3%) | ✅ Complete |
| **Phase 4** | W21–W24 | E2E pipeline wiring, M0 IQA integration, EfficientNet-B5 optimization | ✅ Complete |
| **Phase 5** | W25–W29 | 22k Annotation Expansion, M5 3D Depth Model Demo & Retrain Plan | ✅ Complete (W29) |

📋 **Detailed plans**: [OCTOBER_PRESENTATION_MASTER_GUIDE.md](OCTOBER_PRESENTATION_MASTER_GUIDE.md) · [AI_Insurance_Weekly_Schedule.xlsx](AI_Insurance_Weekly_Schedule.xlsx) · [MONTHLY_GOALS.md](MONTHLY_GOALS.md)

---

## 📁 Project Structure

```
├── ARCHITECTURE.md                  # Hybrid pipeline architecture
├── DESIGN_PLAN.md                   # Module specs & interfaces
├── FEATURE_SPECIFICATION.md         # Detailed module specs & API contracts
├── REUSABLE_ASSETS.md               # Standalone plug-and-play ML microservices
├── OCTOBER_PRESENTATION_MASTER_GUIDE.md # 18-20 slide master presentation blueprint
├── AI_Insurance_Weekly_Schedule.xlsx # Master schedule, meeting logs, Gantt chart
├── WEEKLY_STATUS_REPORT.md          # Chronological meeting status report
├── backend/                         # FastAPI + ML modules
│   ├── app/
│   │   ├── api/                     # REST endpoints
│   │   ├── modules/                 # M0-M7 pipeline modules
│   │   ├── services/                # Core ML services (PII, Fraud, Vehicle ID, Depth, Cost)
│   │   └── core/                    # Schemas & base orchestrator
│   ├── models/                      # Pretrained model weights (yolo11l-seg.pt, etc.)
│   └── datasets/                    # Training datasets
├── modules/                         # Standalone modular packages M0-M7
├── frontend/                        # Vite + React testing dashboard
└── configs/                         # Pipeline configuration
```

> [!NOTE]
> **Modular Architecture & Symlink Wiring**: To preserve independent deployability, each module's core logic lives inside the `/modules` root subdirectory. In the running application, these are symlinked into `backend/app/services/` and `backend/app/modules/`.

---

## 🔬 Research Contributions

1. **M4 Damage Segmentation Retraining** — YOLO11l-seg trained and evaluated on the project's 7-class vehicle-damage dataset, with frozen-set comparisons and documented label-quality limits
2. **3D Damage Depth & Geometric Curvature Analysis** — Novel monocular depth benchmark combined with surface normal Hessian curvature ($\Delta K$) to predict internal structural deformation
3. **RAG-Grounded Insurance AI** — Every pricing and report output is citation-backed from verified IRDAI statutory schedules and OEM catalogs
4. **Indian Vehicle & IRDAI Specialization** — Custom fine-tuned models for 200+ Indian vehicle models across 36 standard IRDAI body part classes
dels with regional pricing

---
. **RAG-Grounded Insurance AI** — Every pricing and report output is citation-backed from verified sources
4. **Indian Vehicle Specialization** — Custom datasets for 200+ Indian car models with regional pricing

---
