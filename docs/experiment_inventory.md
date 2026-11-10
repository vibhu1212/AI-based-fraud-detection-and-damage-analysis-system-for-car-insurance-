# Experiment & Model Inventory — classification (Phase 0, item 3)

Legend: **PRODUCTION** = loaded or executed by the live pipeline · **EXPERIMENT** = playground/research artifact, not used at runtime · **UNKNOWN** = listed for the owner instead of deleted.

Verified by tracing imports from `backend/app/pipeline/orchestrator.py` → `backend/app/services/*` (symlinks) → `modules/*`, plus `backend/app/api/*`.

---

## 1. Model weights (`.pt`)

| Path | Size | Class | Why |
|---|---|---|---|
| `backend/models/yolo11l_parts_combined.pt` | 55.9 MB | **PRODUCTION (M3, current)** | Loaded by `modules/m3_segmentation/service.py` when `model_select=combined`. **Keep until the new M3 passes Phase 2 acceptance.** |
| `backend/models/yolo11l_parts_surveyor.pt` | 55.9 MB | **PRODUCTION (M3, current)** | Loaded for `model_select=surveyor`. Same retention rule. |
| `backend/models/yolo11l_parts_google_video.pt` | 55.9 MB | **PRODUCTION (M3, current)** | Loaded for `model_select=google`. Same retention rule. |
| `backend/models/yolo26m_parts_seg.pt` | 6.6 MB | **PRODUCTION (M3 fallback)** | First entry of the M3 fallback chain. |
| `backend/models/yolo26n_finetuned.pt` | 3.2 MB | **PRODUCTION (M2)** | Default arg at `modules/m2_vehicle/service.py:68`. |
| `backend/models/yolo11n_face.pt` | 5.5 MB | **PRODUCTION (M0)** | Face detector in `modules/m0_quality/pii_masker.py`. |
| `backend/models/yolo11m_plates.pt` | 40.5 MB | **PRODUCTION (M0)** | Plate detector in `modules/m0_quality/pii_masker.py`. |
| `backend/models/yolov11n_damage_pretrained.pt` | 5.5 MB | **PRODUCTION (M4 fallback)** | Detection-only fallback at `modules/m4_damage/service.py:103`. |
| `backend/runs/damage_seg/yolo11l_damage_seg_local/weights/best.pt` | (in 21 GB run dir) | **PRODUCTION (M4)** | Loaded at `modules/m4_damage/service.py:98`. **Not an experiment — keep.** |
| `backend/models/efficientnet_b4_fraud.pt` | 211.6 MB | **PRODUCTION (M1, optional/off)** | Fraud CNN, opt-in only; default production path is ELA+EXIF heuristics. Keep (paper must disclose it as optional). |
| `yolo11l-seg.pt` (repo root) | 56.1 MB | **PRODUCTION (training asset)** | Pretrained init for `backend/scripts/train_m3_v2.py`. Needed to retrain. |
| `backend/scripts/yolo11l-seg.pt` | 56.1 MB | **EXPERIMENT (duplicate)** | Byte-same role as root copy; keep only one. |
| `backend/scripts/yolo26n.pt` | 5.5 MB | **PRODUCTION (training asset)** | Pretrained init for the M2 classifier. |
| `modules/m3_segmentation/weights/yolo11l-seg-finetuned.pt` | 56.1 MB | **EXPERIMENT** | Never referenced by any import or config. Safe to delete after manifest. |
| `backend/models/hf_cache/` | large | **PRODUCTION (M5 depth, out of paper scope)** | DepthPro / Depth-Anything caches used by `modules/m5_depth`. Not part of Phases 1–3 scope; **do not delete.** |

## 2. Training run folders (`backend/runs/`)

| Path | Size | Class | Why |
|---|---|---|---|
| `backend/runs/part_segmentation/yolo11l_parts_combined_v2/` | 1.4 GB | **PRODUCTION (M3 weights source) + EXPERIMENT (results)** | Produces `yolo11l_parts_combined.pt`. Keep `weights/` until Phase 2 end; `results.csv`/`args.yaml` are the only reproducibility record we have for the paper's current M3 numbers. |
| `backend/runs/part_segmentation/yolo11l_parts_surveyor_v2/` | 1.4 GB | same | as above (surveyor) |
| `backend/runs/part_segmentation/yolo11l_parts_google_video_v2/` | 1.4 GB | same | as above (google) |
| `backend/runs/part_segmentation/yolo11l_parts_combined/` (v1, 12 epochs) | 750 MB | **EXPERIMENT** | Superseded by v2; not in the M3 lookup chain. Deletion candidate. |
| `backend/runs/part_segmentation/yolo11l_parts_surveyor/` (v1) | 750 MB | **EXPERIMENT** | Deletion candidate. |
| `backend/runs/part_segmentation/yolo11l_parts_google_video/` (v1) | 750 MB | **EXPERIMENT** | Deletion candidate. |
| `backend/runs/damage_seg/yolo11l_damage_seg_local/` | 21 GB | **PRODUCTION (M4) + paper evidence** | `weights/best.pt` is live; `results.csv` is the source of the verified 34.67 %/32.54 % paper numbers. **Keep `best.pt`, `last.pt`, `results.csv`, `args.yaml`, plots**; the 130+ per-epoch `epoch*.pt` checkpoints (≈20 GB) are safe to delete after manifest. |
| `backend/runs/damage_segmentation/`, `backend/runs/fraud_detection/` | 4 KB each | **EXPERIMENT (empty)** | Deletion candidate. |
| `runs/segment/` (root) | 8 KB | **EXPERIMENT (empty)** | Deletion candidate. |

## 3. Classification / EfficientNet experiments (surveyor · google · combined)

| Path | Class | Why |
|---|---|---|
| `backend/classification_experiment/` (`train.py`, `evaluate_and_update.py`, `update_sheet10.py`, `processed/`, `stats/`, `evaluation/*.json`, `training_logs/`) | **EXPERIMENT** | EfficientNet-B5 multi-label playground; its results feed only the weekly schedule spreadsheet and `ClassificationExperiment.tsx`. Not imported by the pipeline orchestrator. Deletion candidate **except** if the owner still wants the dashboard. |
| `backend/classification_experiment/evaluation/{multilabel_metrics,full_splits_metrics}.json` | **EXPERIMENT** | Results of the above. |
| `classification_experiment/` (root: `checkpoints/`, `datasets/`, `evaluation/`) | **EXPERIMENT (empty)** | Deletion candidate. |
| `classification_experiment_results.xlsx` (root) | **UNKNOWN → proposed EXPERIMENT** | Exported results of the above. Ask before deleting if it is wanted for the weekly report. |
| `modules/m3_part_segmentation/backend/classification_experiment/*` (8 scripts + `monitor.sh`) | **EXPERIMENT** | Imported by `backend/classification_experiment/evaluate_and_update.py:55,168` — i.e. only by other experiment code, never by the pipeline. Deletion candidate together with the above. |
| `run_retraining_pipeline.sh` (root, **dangling symlink**) | **EXPERIMENT** | Points at a file that does not exist. Deletion candidate. |

## 4. Other experiment / analysis artifacts

| Path | Class | Why |
|---|---|---|
| `output/batch_audit/` (99 JSON + `batch_summary.csv`) | **EXPERIMENT / evidence** | The only field-run record; is the *contradicting* source for D-06/D-07. Keep (small) until the paper's field numbers are regenerated. |
| `output/images/fig1…fig9*.png` | **EXPERIMENT / evidence** | Current paper figures. Keep until Phase 3 regenerates them. |
| `output/{m1_evaluation,m1_quickshare_evaluation,quickshare_contact_sheets,m2_validation_report.json,efficientnet_damaged_test.json,ensemble_damaged_test.json}` | **EXPERIMENT** | Deletion candidates. |
| `output/{train_m3_v2.log,monitor_m3_v2.log,yolo_v2_training_resume.log}` (17 MB) | **EXPERIMENT** | Training logs of the runs being replaced. Deletion candidates. |
| `backend/output/{m4_test,quickshare_test}` | **EXPERIMENT** | Deletion candidates. |
| `modules/output/{m5_depth_benchmark,m5_govt_benchmark,m5_reassessment}` | **EXPERIMENT (M5)** | Out of scope for Phases 1–3 (M5 is planning-only in Phase 4). **Listed, not deleted.** |
| `modules/storage/m5_outputs/` | **EXPERIMENT (M5)** | Stale M5 images. **Listed, not deleted.** |
| `backend/datasets/labeled_garage/` (3.0 GB, 40 classes) | **PRODUCTION (training data)** | Source that was uploaded to Roboflow. Needed as a cross-check for Phase 2 dedup. Keep until the three Roboflow downloads are verified. |
| `datasets/QuickShare_2603162320/` (99 images) | **PRODUCTION (sample gallery)** | Served by `/api/modules/{id}/samples` (`backend/app/api/modules.py:101`). **Do not delete.** |
| `backend/datasets/prepared/` | **MISSING** | Referenced by every `args.yaml` — root cause of C-02. |
| `data/repair_costs_inr.json`, `backend/data/repair_costs_inr.json` | **PRODUCTION (M6)** | Two copies → C-12; keep one. |
| `backend/weights/`, `backend/runs/{damage_segmentation,fraud_detection}/`, `classification_experiment/{checkpoints,datasets,evaluation}` | **EXPERIMENT (empty dirs)** | Deletion candidates. |
| `api/`, `pipeline/` (root) | **UNKNOWN** | Empty/legacy directories, not imported. Listed rather than deleted pending owner confirmation. |

## 5. Summary of what Phase 1 will delete vs keep

**Delete in Phase 1 (after manifest + grep verification):** all v1 part-segmentation runs, the ~130 per-epoch damage checkpoints (keeping `best.pt`/`last.pt`/`results.csv`/`args.yaml`), `modules/m3_segmentation/weights/`, root `classification_experiment/`, `backend/classification_experiment/` + `modules/m3_part_segmentation/backend/classification_experiment/`, experiment logs and `output/*` evaluations, empty run dirs, the dangling `run_retraining_pipeline.sh`.

**Keep:** every PRODUCTION weight above, `datasets/QuickShare_2603162320/`, `backend/datasets/labeled_garage/`, `results.csv`/`args.yaml` of all runs that back a paper number, `output/batch_audit/`, `output/images/`, `data/repair_costs_inr.json`, and everything M5.

**Explicitly not deleted until the end of Phase 2:** the three current M3 production models and their v2 run folders (owner rule: keep the old production model until the replacement passes acceptance).
