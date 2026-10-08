# 🗓️ Monthly Goals & Roadmap
## AI-Based Insurance Fraud Detection & Damage Analysis System

---

### 📌 Project Overview
This roadmap outlines the critical phases for the development and delivery of the AI-powered insurance survey system. The project focuses on high-accuracy damage assessment, fraud detection, and automated report generation.

---

### 🗺️ Execution Timeline

| 🏷️ Phase | 📅 Start Date | 🏁 End Date | 📊 Status |
| :--- | :--- | :--- | :---: |
| **Phase 1: Foundation & Core Pipeline** | Mar 13, 2026 | May 22, 2026 | 🟢 Complete |
| **Phase 2: Data Accumulation & Ontology** | May 25, 2026 | Jun 19, 2026 | 🟢 Complete |
| **Phase 3: Model Training & MAL Pipeline** | Jun 22, 2026 | Jul 24, 2026 | 🟢 Complete |
| **Phase 4: Pipeline Integration & IQA** | Jul 27, 2026 | Aug 28, 2026 | 🟢 Complete |
| **Phase 5: 3D Depth & 22k Data Expansion** | Aug 31, 2026 | Oct 02, 2026 | 🟢 Complete (W29) |
| **Phase 6: Retraining, RAG & Packaging** | Oct 05, 2026 | Nov 15, 2026 | 🟡 Active Sprint |

---

### 🎯 Key Objectives by Phase

#### 📥 Phase 1: Foundation & Core Pipeline (W1–W10)
- Initialized GitHub repository and deployed local backend/frontend testing environment.
- Implemented M0 Privacy & Quality Gate (YOLO11m face blur + YOLO11m_plates + Haar cascade union).
- Developed baseline M1 Fraud Detector (EfficientNet-B4 + EXIF ELA) and M2 Vehicle Classifier (YOLOv8n on 200+ models).

#### 🏷️ Phase 2: Data Accumulation & Ontology (W11–W15)
- Accumulated ~1,500 real-world garage images and 2,000 video frames.
- Established Roboflow annotation ontology across 36 standard IRDAI car part classes.
- Formulated M4 dual-model architecture (Mask R-CNN vs. Custom UNet).

#### 🧠 Phase 3: Model Development & MAL Pipeline (W16–W20)
- Built automated Model-Assisted Labeling (MAL) pipeline in Roboflow.
- Conducted EfficientNet-B3 multi-label classification experiment (**83.3% test F1 score** on Google/Video dataset).
- Formulated monocular 3D damage depth estimation & internal defect strategy.

#### ⚡ Phase 4: Pipeline Integration & Optimization (W21–W24)
- Completed end-to-end FastAPI microservice wiring and Vite testing dashboard integration.
- Integrated Image Quality Assessment (IQA) into Module 0 (blur, exposure, resolution gate).
- Evaluated EfficientNet-B5 classification optimization and held SPOC review.

#### 🧊 Phase 5: 3D Depth & 22k Data Expansion (W25–W29)
- Executed 2,000 + 10,000 + 10,000 annotation expansion sprints, reaching dataset completion (+22,000 labels).
- Received mentor approval for revised 3D depth estimation model approach (W27).
- Actively developed M5 module (W28) and **successfully demonstrated working M5 3D depth model to mentor (W29)**.

---

### 📈 Current Progress
**Overall Completion:** `75%`
![Progress Bar](https://geps.dev/progress/75)

---
*Last Updated: Week 29 (October 2, 2026)*

