# Reusable Assets Directory

This document lists the core components and modules of the **AI Automated Insurance Survey Agent** that have been designed as reusable, plug-and-play modules for existing insurance systems.

## 1. Machine Learning Models & Microservices
These modules are designed as plug-and-play microservices that can be integrated independently or chained together in third-party insurer/TPA platforms:

- **M0: Image Quality & Privacy Gate Microservice**
  - Path: `backend/app/services/quality_gate_enhanced.py` (`modules/m0_quality/`)
  - Reusable Use Case: General-purpose DPDP Act 2023 compliant PII scrubbing (faces/heads + license plates) and image quality pre-filtering before cloud storage.
- **M1: Media Fraud & EXIF Forensics Engine**
  - Path: `backend/app/services/fraud_detector.py` (`modules/m1_fraud/`)
  - Reusable Use Case: Digital tampering, EXIF manipulation, and photo-of-photo resubmission detection for motor, health, or property insurance claims.
- **M2: Indian Vehicle Classifier (200+ Models)**
  - Path: `backend/app/services/vehicle_classifier.py` (`modules/m2_vehicle_id/`)
  - Reusable Use Case: Automated Make/Model/Year/Orientation identification (91.4% top-1 accuracy) for tolling, parking, or inventory systems.
- **M3: IRDAI Car Part Segmentation & Multi-Label Classifier**
  - Path: `backend/app/services/part_segmenter.py` (`modules/m3_part_seg/`)
  - Reusable Use Case: Segmentation and classification of 36 standard IRDAI body part classes (83.3% test F1 accuracy on Google/Video dataset).
- **M4: Dual-Stream Damage Detection & Severity Engine**
  - Path: `backend/app/services/damage_analyzer_enhanced.py` (`modules/m4_damage/`)
  - Reusable Use Case: Benchmarking framework comparing Mask R-CNN instance segmentation vs. Custom UNet semantic segmentation on damage polygons.
- **M5: 3D Depth Estimation & Internal Deformation Predictor**
  - Path: `backend/app/services/metric_depth_estimator.py` (`modules/m5_depth/`)
  - Reusable Use Case: Monocular metric depth estimation (Depth Anything V2 Large/Metric) and Hessian curvature ($\Delta K$) analysis to predict internal chassis/engine damage from surface photos.
- **M6: Rule-Grounded ICVE Cost Estimator**
  - Path: `backend/app/services/cost_estimator_v3.py` (`modules/m6_pricing/`)
  - Reusable Use Case: Zero-AI, mathematically auditable repair vs. replace calculator applying statutory IRDAI depreciation tables and OEM parts catalogs.
- **M7: Vision-Language Report Generator & Explainability Engine**
  - Path: `backend/app/services/report_generator_enhanced.py` (`modules/m7_report/`)
  - Reusable Use Case: Fine-tuned InternVL2 / LLaVA-1.6 VLM generating survey reports with GRAD-CAM overlay heatmaps and automated PDF rendering.

## 2. Infrastructure & Utility Modules
- **FastAPI Async Pipeline Framework**
  - Path: `backend/app/pipeline/` & `backend/app/core/`
  - Description: Standardized REST microservices, Pydantic data contracts, dynamic routing triage, and optional Celery + Redis background task queues.
- **RAG Policy & Parts Catalog Indexer**
  - Path: `backend/app/services/schema.py`
  - Description: Indexing tools to parse statutory IRDAI depreciation tables and OEM part catalogs for citation-backed cost estimation.

## 3. Frontend Dashboard Components
- **Module Runner & JSON Inspector**
  - Path: `frontend/src/components/ModuleRunner.tsx`
  - Description: Developer React component for individual module testing, raw JSON response inspection, and side-by-side original vs. PII-redacted image comparison.
- **Damage Mask & BBox Overlay Visualizer**
  - Path: `frontend/src/components/DamageVisualizer.tsx`
  - Description: Interactive visual canvas displaying part segmentation masks, damage polygons, 3D depth maps, and confusion matrix analytics.

## 4. Datasets & Model Artifacts
- **22,000+ Annotated Car Damage Dataset**
  - Reusable Use Case: Multi-source dataset (1,500 garage images, 2,000 video frames, CarDD) annotated across 36 IRDAI part classes and damage severity levels.
- **Pretrained Model Checkpoints**
  - Path: `backend/models/` (`yolo11l-seg.pt`, `yolo26n.pt`, EfficientNet checkpoints)
  - Reusable Use Case: Ready-to-deploy weights for instant inference on Indian vehicle damage tasks.

