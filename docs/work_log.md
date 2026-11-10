# Work Log

Reproducibility ledger for the "retrain M3 / clean repo / fix paper / plan M5" programme.
Newest entries at the bottom of each phase. Every command that mattered is recorded here.

---

## Ground rules in force

1. Honesty over good-looking numbers — every number in the paper must come from a saved result file produced by a script in this repo.
2. Safety before deletion — branch + tag/zip backup, deletion manifest, repo-wide grep/import check, then delete.
3. Log everything — this file, plus seeds, configs, `pip freeze`, commit hashes.
4. Reproducibility — fixed seeds, versioned dataset manifest, one config per run, CLI-runnable scripts.
5. Secrets — Roboflow key only from `ROBOFLOW_API_KEY`; never hardcode or print; ask if missing.
6. The paper must contain **no mention of the M5 module** (3-D damage depth estimation).
7. Ask only when truly blocked; otherwise state the assumption here and continue.
8. Phase report + exit-gate check at the end of every phase.

---

## Environment (verified 2026-09-30)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3050, **6 GB** VRAM, driver 580.178.04, CUDA 13.0 |
| Python | 3.12.3 (`/usr/bin/python3`) |
| System site-packages | `ultralytics 8.4.14`, `roboflow 1.3.13`, `torch 2.10.0`, `torchvision 0.25.0`, `numpy 1.26.4`, `opencv-python 4.13.0.92`, `pandas 2.1.4`, `scikit-learn 1.4.1.post1`, `matplotlib 3.6.3` |
| `backend/venv` | `ultralytics 8.4.53`, `roboflow 1.2.16`, `torch 2.10.0`, `fastapi 0.135.1`, `numpy 1.26.4`, `pandas 3.0.1`, `scikit-learn 1.9.0`, `opencv-python 4.11.0.86` |
| Disk | 468 GB total, **203 GB free** (55 % used) |
| `ROBOFLOW_API_KEY` | **NOT SET** (see Blocked questions) |
| Test suite | **None exists** — `backend/tests/` is empty and git-ignored; `pytest` not installed (issue C-01) |

*Note:* system Python and the backend venv disagree on `ultralytics` (8.4.14 vs 8.4.53) and `roboflow` (1.3.13 vs 1.2.16). Training will be run with the **venv** interpreter (`backend/venv/bin/python`) because that is what `start.sh` uses to serve the app, so training and serving must agree. `pip freeze` for both will be saved before training.

---

## PHASE 0 — RECONNAISSANCE (2026-09-30)

### Commands run
```
git status --short ; git log --oneline -10
nvidia-smi ; python3 --version ; df -h /home/kartikay
pip list | grep -E "ultralytics|roboflow|torch|..."   # and the same inside backend/venv
python3 -c "import zipfile,docx ..."   # extracted fully.docx -> /tmp/opencode/fully_text.txt, fully_tables.txt
grep -rniE "hqtaq|2-5hpya|auto-labeled|workspace" ...
du -sh backend/runs/* backend/datasets/* datasets/* output/*
grep -A3 "^names:" backend/runs/damage_seg/.../args.yaml
# read: backend/scripts/{prepare_m3_datasets,train_m3_v2,upload_to_roboflow}.py
# read: modules/{m0_quality/pii_masker,m1_fraud/service,m4_damage/service,m6_cost/service,m3_segmentation/service}.py
```

### What was done

**1. Repo map.** Produced in `docs/experiment_inventory.md` (§ map summary) — 16 `modules/` trees of which 8 flat `mX_*` dirs are live through a symlink farm in `backend/app/services/`, the 8 nested `mX_*_{…}` trees are mostly dead except their `frontend/` renderers (imported by `ModuleTestPanel.tsx`) and three M5 files. Frontend is 9 TSX files; it calls `:8000/api` directly (no proxy). Live entry points: `POST /api/pipeline/run` → `backend/app/api/pipeline_api.py` → `backend/app/pipeline/orchestrator.py` (`DEFAULT_MODULES = ["M0".."M7"]`, `FAST_TRACK_MODULES = ["M0".."M4","M6","M7"]`) → symlinked services.

**2. Manuscript read in full.** `fully.docx`: 147 paragraphs (124 non-empty), **6 tables**, **12 embedded images**, ~6,381 words, core properties `author = "Un-named"`. All numeric claims extracted into **`docs/paper_claims_register.csv`** (113 rows).

Headline findings from the register:
- **Verified from files:** Damage-Seg box mAP@50 34.67 %, mask 32.54 %, P 0.517, R 0.3496, 133 epochs — exactly `backend/runs/damage_seg/yolo11l_damage_seg_local/results.csv`. Fraud score formula, M0 confidences (0.25/0.20/0.08, 99×99 blur, 1280 imgsz, IoU 0.25), GST 28/18, auto-approve ₹50,000, 40-class list, 7 damage classes — all match code.
- **Contradicted:** Part-Seg 61.5 %/49.2 % (best saved run is 59.08 %/49.53 %; combined_v2 is 48.6 %/42.3 %); Table 6 Part-Seg row; damage class `Crumpled` (code says `major-damage`); 202 field instances (batch audit = 187, different classes); 150+21+19+8 = 198 ≠ 202; 3,054 ms latency (batch audit mean 334 ms); PRISMA 48−32 = 16 but text says 15; Table 1 "20 screened" vs §4.2 "111 screened"; 14,898 used both as dataset size and as train split; MobileNetV3 triage router absent from the code; "seven modules M0–M6" vs code's eight M0–M7.
- **Unverified (no source file anywhere):** 96.0 % and 94.9 % image-level recall, 64.8 % F1, 100.0 % field recall, 98.1 % vehicle accuracy, Table 6 field-recall column, all Fig. 10/11/12 values, 45→5 min report time, every economic statistic in §1, every literature-review number.

**3. Experiment inventory & classification.** `docs/experiment_inventory.md` — every weight, run folder, experiment tree and artifact labelled PRODUCTION / EXPERIMENT / UNKNOWN with the reason and the retention rule. Headline: 8 production weight files, 4 production run artifacts, ~28 GB of deletable experiment checkpoints (of which ~20 GB is per-epoch M4 checkpoints), and a list of UNKNOWNs (`api/`, `pipeline/`, `classification_experiment_results.xlsx`) that will be **listed to the owner, not deleted**.

**4. Environment.** Table above. Nothing missing except the Roboflow key.

**5. Issue register.** `docs/issue_register.md` — **27 paper issues (D-01…D-27) + the six owner issues (P-01…P-06) + 13 code issues (C-01…C-13)**, each with severity, evidence (file:line) and planned fix.

### Decisions and reasons

- **D1 — Backup shape.** Because `.gitignore` excludes `*.pt`, `backend/models/`, `backend/runs/`, `backend/datasets/`, `datasets/`, `data/` and `backend/tests/`, a branch+tag alone would not preserve what Phase 1 deletes. So the backup is: (a) git branch `cleanup/retrain-m3`, (b) git tag `backup/pre-phase1-2026-09-30`, **and** (c) a full working-tree tar.
- **D2 — Working tree has 60 uncommitted modifications.** Not committed (the owner did not ask for a commit); they are captured by the tar instead. Flagged here so nothing is lost.
- **D3 — Backup exclusions**: `.git`, `frontend/node_modules`, `backend/venv`, `backend/models/hf_cache`, `__pycache__`. Rationale: reproducible by reinstall, and `hf_cache` is re-downloadable model cache for M5 which is out of scope.
- **D4 — M3 scope.** Interpreted "the M3 segmentation model" as the **part-segmentation module** (`modules/m3_segmentation/service.py`, 40 IRDAI-aligned classes), because (i) the owner's note says the rare classes are "IRDAI approved classes", and the paper calls the 40 part classes IRDAI-validated (O4, §4.8) while it never calls the 7 damage classes IRDAI classes; (ii) the code, the paper and the module IDs all agree M3 = part segmentation; (iii) rare classes such as CV Axle Joint / Oil Pan Sump / Warning Triangle Holder exist only in the 40-class list. The 40-class list itself contains `Damage Crack/Dent/Missing/Scratch/Shatter`, so damage-focused wording in Phase 2.5 ("false positives on clean panels") still applies. **Will be re-confirmed by inspecting the three Roboflow projects as soon as the key is available, and re-asked if they turn out to contain only 7 damage classes.**
- **D5 — M5 wording in the paper.** The paper currently uses the token `M5` to mean *Cost Estimation*, while in the codebase M5 = 3-D depth estimation (the module the owner forbids mentioning). Assumption: renumber the paper's Cost → **M6** and Report → **M7** to match the code, never print `M5`, and avoid printing any contiguous module range that implies M5 exists. **Asked for confirmation** (see below) because the Phase 3 exit gate is a literal `M5 mentions = 0`.

### Problems found

- `ROBOFLOW_API_KEY` absent → **blocked for Phase 2.1**.
- No test suite at all → Phase 1/2 "tests pass" gates must be met by creating one first (C-01).
- Training data (`backend/datasets/prepared/`) is gone and the source zips are gone → the current training is unreproducible (C-02); Phase 2 must rebuild from Roboflow.
- Two secrets are committed in the repo (`kaggle.json`, `.sisyphus/handoff.md`) → **C-10**, recommend rotation. Values are never reproduced in this log.

### Backups created

| Artefact | Location | Verification |
|---|---|---|
| Git branch | `cleanup/retrain-m3` (at `332c225`) | `git branch` ✔ |
| Git tag | `backup/pre-phase1-2026-09-30` (at `332c225`) | `git tag` ✔ |
| Full working-tree tar | `/home/kartikay/Desktop/car_detection_backups/full_backup_2026-09-30.tar` (44 GB) | `tar -tf` exit 0, **75,714 entries**, no stderr ✔ |

### Phase 0 report

- **Artifacts:** `docs/paper_claims_register.csv` (113 claims), `docs/issue_register.md` (46 issues), `docs/experiment_inventory.md`, `docs/work_log.md` (this file).
- **Metrics:** 0 — no model was trained or evaluated in Phase 0.
- **Open issues:** C-04 (Roboflow key), C-01 (no tests), D-04 (M3 scope), D-05 (M5 labelling), C-10 (committed secrets).

### Exit gate — PHASE 0

- [x] Register files written (`paper_claims_register.csv`, `issue_register.md`, `experiment_inventory.md`)
- [x] Environment verified (GPU/CUDA, Python, ultralytics, roboflow, disk)
- [x] Backup branch **and** tag created (plus a verified 44 GB tar because git-ignored assets would otherwise be lost)

**PHASE 0 GATE: MET.**

---

## PHASE 1 — CLEANUP (2026-09-30)

### Owner decisions obtained before deleting (4 questions, one round)

| # | Question | Owner answer |
|---|---|---|
| Q1 | Where does the Roboflow key come from? | **Use the key already in `.sisyphus/handoff.md`** (workspace `anubhav-kumar-singh`), loaded into the process environment, never printed or re-written. |
| Q2 | What is "the M3 segmentation model"? | **Part segmentation, all 40 IRDAI classes** — no class may be dropped for being rare. |
| Q3 | How to get `M5 mentions = 0` in the paper? | **Renumber to match the code: Cost = M6, Report = M7.** |
| Q4 | Remove the EfficientNet experiment's API + dashboard too? | **Yes — delete code, frontend and data.** |

### Commands run
```
# reference check before deleting
grep -rn "classification_experiment|ClassificationExperiment|yolo11l-seg-finetuned|..." backend/app frontend/src modules start.sh README.md ARCHITECTURE.md
python3 <build manifest>   -> docs/deletion_manifest.csv (27 entries)
python3 <execute manifest> -> 27 entries + 133 epoch checkpoints, 0 errors
# post-delete reference check
grep -rn <removed paths> --include=*.{py,ts,tsx,js,json,sh,bat,yaml,md}  -> NO REFERENCES REMAIN
# tests
cd backend && ./venv/bin/python -m pytest tests/ -q -p no:warnings   -> 39 passed
# live service check
uvicorn app.main:app --port 8000 &   ;   npm run dev -- --port 5173 &
curl /api/health ; /api/pipeline/health ; POST /api/pipeline/run ; POST /api/modules/M3/process
cd frontend && npm run build         -> tsc -b && vite build OK
```

### What was done

**Deletion manifest** — `docs/deletion_manifest.csv` (path, size, why safe, referenced-by, backup location). **27 entries, 25.25 GB removed, 0 errors**, every one of them preceded by a repo-wide grep/import check that returned no live references.

Highlights:
- Entire EfficientNet surveyor/google/combined experiment: `backend/classification_experiment/` (530 MB), `modules/m3_part_segmentation/backend/classification_experiment/`, root `classification_experiment/`, `classification_experiment_results.xlsx`, its API router and its React dashboard tab.
- M3 v1 runs (12 epochs @ 480 px) ×3 = 2.36 GB; `modules/m3_segmentation/weights/` (unreferenced `yolo11l-seg-finetuned.pt`); duplicate `backend/scripts/yolo11l-seg.pt`.
- 133 per-epoch M4 checkpoints = 22.2 GB (**retained `best.pt`, `last.pt`, `results.csv`, `args.yaml`** — production model + paper source).
- Experiment logs (17 MB), `output/{m1_*,m2_*,efficientnet_*,ensemble_*}`, `backend/output/`, empty run dirs, dangling `run_retraining_pipeline.sh`.

**Two edits to remove the deleted experiment's wiring:**
- `backend/app/main.py` — dropped `from app.api import classification_experiment` + its `include_router`.
- `frontend/src/App.tsx` — dropped the import, the `'cls_experiment'` union member, the switch case and the sidebar button.

**Test suite created (issue C-01 — none existed):** `backend/tests/{conftest,test_app_wiring,test_data_contracts,test_repo_hygiene}.py`.
- `test_app_wiring.py` — app imports, `/api/health`, pipeline + module routes registered, **the classification router is gone**, every live service imports, orchestrator module lists unchanged.
- `test_data_contracts.py` — the 7 damage class names pinned against `modules/m4_damage/service.py` *and* the COCO converter; **the 40 IRDAI part classes pinned with an `ast` parse and asserted to include all five `Damage *` labels** (owner rule: never drop them); M0 thresholds; the fraud formula literals; the cost DB GST; M3 model path configurable; the 99-image sample gallery still present.
- `test_repo_hygiene.py` — no production source may reference a removed path, no dangling symlinks, production assets survived, the manifest exists, git still resolves, and C-10 (committed secrets) stays documented.

**Evidence preserved before deletion:** `output/m2_validation_report.json` → `docs/evidence/` (it is the only record contradicting the paper's 98.1 % vehicle-accuracy claim, issue D-14).

**Live verification (all after deletion):**
| Check | Result |
|---|---|
| `GET /api/health` | `200 healthy` |
| `GET /api/pipeline/health` | `modules_available 8 / 8`, M3 model `yolo11l_parts_combined_v2` |
| `POST /api/pipeline/run` (real QuickShare image) | `200`, `status=success`, **M0–M7 all executed, 0 failed**, 28,254 ms, 2 parts / 3 damages / ₹47,756.80 / report generated |
| `POST /api/modules/M3/process` | `200`, `model_used=yolo_seg`, 9 parts, overlay image produced, 871 ms |
| `GET :5173/` | `200` (vite) |
| `npm run build` (`tsc -b`) | passed |
| `pytest` | **39 passed** |

### Problems found and fixes
- **No test suite existed** (C-01) → created one; 39 tests. Assumption logged (rule 7): "run the existing suite" becomes "create the suite, then run it".
- **The first hygiene test failed** because it scanned `.sisyphus/handoff.md` (agent metadata, and the key store) and the tests themselves → the scan is now explicitly scoped to production roots (`backend/app`, `backend/scripts`, `modules`, `frontend/src`, `api`, `pipeline`, root scripts/docs), with `.sisyphus`/`docs`/`tests` excluded. Not a silent widening: the exclusion is written into the test.
- **`uvicorn` started with `&` died with its parent shell** → restarted with the harness's persistent background shell; both services have stayed up.
- **Field name is `files`, not `file`** on `/api/pipeline/run` and `/api/modules/{id}/process` (422 otherwise). Recorded — Phase 2.8 e2e tests must use `files`.

### Retained on purpose (would have been deletable otherwise)
`backend/datasets/labeled_garage/` (3.0 GB) until the Roboflow download is verified; `output/batch_audit/` + `output/images/` (paper evidence); the three v2 M3 runs and their production weights **until Phase 2 acceptance**; all M5 material (out of scope); `datasets/QuickShare_2603162320/` (live sample gallery); `.sisyphus/handoff.md` (still holds the Roboflow key needed for Phase 2 — owner should rotate and delete it afterwards).
UNKNOWNs **listed, not deleted**: root `api/`, `pipeline/`, `AI_Insurance_Survey_Agent_IEEE main.docx`, `reseach paper new.docx`.

### Phase 1 report
- **Artifacts:** `docs/deletion_manifest.csv`, `backend/tests/*` (4 files, 39 tests), edits to `backend/app/main.py` and `frontend/src/App.tsx`, `docs/evidence/m2_validation_report.json`.
- **Metrics:** 25.25 GB reclaimed (468 GB disk: 184 GB free); 39/39 tests green; pipeline 8/8 modules; 28.25 s end-to-end.
- **Open issues:** C-04 (key handling), C-10 (rotate committed secrets), C-02 (training data still missing → Phase 2 rebuilds it).

### Exit gate — PHASE 1
- [x] Clean repo (27 manifest entries removed, no live references remain)
- [x] Deletion manifest saved (`docs/deletion_manifest.csv`)
- [x] Pipeline starts and answers real requests (`/api/pipeline/run` → success, 8/8 modules)
- [x] Frontend starts and builds (`:5173` 200, `tsc -b && vite build` OK)
- [x] Tests pass (**39 passed**, suite created because none existed)

**PHASE 1 GATE: MET.**

---

## PHASE 2 — RETRAIN M3: **PAUSED** (2026-09-30)

Phase 2.1 (Roboflow download) was attempted and **blocked**. Evidence collected:

| Check | Result |
|---|---|
| `GET /{ws}/{pid}` for the three projects | all HTTP 200, exist, `public: true`, `CC BY 4.0` |
| Image counts | `my-first-project-hqtaq` 2,066 · `my-first-project-2-5hpya` 1,400 · `auto-labeled-car-damage-segmentation` 1,023 = **4,489** |
| `GET /{ws}/{pid}` → `versions` list | **`[]` for all three** (`project.versions` count says 1/1/0 — stale/unreachable) |
| `GET /{ws}/{pid}/{v}` for v = 0…6 | `404 Version … does not exist or cannot be loaded due to missing permissions` |
| `POST /{ws}/{pid}/generate` (SDK `generate_version`) | **`INSUFFICIENT_CREDITS — creditsRemaining: 0`** for all three (`creditsNeeded` 0.051 / 0.103 / 0.070 ≈ **0.22 credits total**) |
| `generate` on a **0-image** project (`imagev-extrator`) | also fails, `creditsNeeded: 0, creditsRemaining: 0` → balance is exactly 0 |
| Download endpoints without a version (`/{v}/download/{fmt}`, `/{v}/{fmt}`, `/images`, `/media`) | `404 Endpoint not found` |
| `universe.roboflow.com/{ws}/my-first-project-hqtaq` | `403` |
| Local copies of `surveyor.zip` / `google_vid extraction.yolov11.zip` | **not on disk, not in git history, not in the 44 GB backup** |

**Local fallback dataset quantified** (the only segmentation data on disk): `backend/datasets/labeled_garage/`
— 2,099 images / 2,099 label files, **1,164 non-empty**, 935 empty, **5,101 polygons, 0 malformed**, 40 declared classes,
but **6 IRDAI classes have zero instances** (Front Control Arm, Plug in Hybrid Electric Vehicle, Shock Absorber Strut,
Ultrasonic Parking Sensors, Warning Triangle Holder, Weather Stripping) and instance counts span 836 (Alloy Wheel) → 1 (Cooling Fan).

**Owner decision (2026-09-30):** Roboflow credits reset tomorrow → **pause Phase 2 and pause Phase 3 (paper fix)**.
Both are frozen at their current state; `fully.docx` remains untouched and no retraining has started.

---

## PHASE 4 — M5: RESEARCH, PLAN, IMPLEMENT, PRODUCTIONISE

### Owner instruction (supersedes the earlier "STOP after the plan" gate)
> "lets just pause both of this and continue with the research, planning and implementation of the module 5, getting it
> ready for production deployment and proper working demo available in the frontend, with full e2e pipeline integrated
> and individual as well so i can test it properly"

This is the explicit go-ahead for M5 code: research → plan document → **implementation** → pipeline integration →
frontend demo (e2e *and* per-module) → hardening. Phase 4 is no longer planning-only.

### M5 inventory (Phase 4.0 recon)

**Two trees exist.**
- `modules/m5_depth/` — the **live** implementation (4 real files, no `__init__.py`), reached through the symlink farm
  `backend/app/services/`.
- `modules/m5_depth_estimation/` — a **legacy** variant (`backend/` scripts + `frontend/M5DepthRenderer.tsx`).

**Live path.** `modules/m5_depth/service.py` → symlinked as `backend/app/services/metric_depth_estimator.py`;
`depth_estimator.py` → `app.services.depth_estimator`; `m5_config.py` → `app.services.m5_config`;
`metric_volume_engine.py` → `app.services.metric_volume_engine`.
Three further links — `monocular_depth.py`, `volume_engine.py`, `gaussian_splat_reconstructor.py` — are **dangling links
to code nothing imports** (verified: they reference `app.services.m5_config` but never appear in any grep).

**Integration.** `backend/app/pipeline/orchestrator.py:286–360` runs M5 inside `DEFAULT_MODULES`
(`M0…M7`) and `FAST_TRACK_MODULES` (`M0..M4, M6, M7`), so M5 already executes in the full pipeline and is
*excluded* from fast-track. A real e2e run on 2026-09-30 returned `modules_executed = [M0…M7]`, `modules_failed = []`,
with a `depth_estimation` key in the result.

**Individual endpoint.** `backend/app/api/modules.py` exposes `POST /api/modules/M5/process`; the frontend renders it via
`modules/m5_depth_estimation/frontend/M5DepthRenderer.tsx`, wired into
`frontend/src/components/ModuleTestPanel.tsx`.

### Remaining Phase 4 steps
4.1 Read `M5_3D_Damage_Depth_Estimation_Benchmark_Report.docx` + `M5_…_Explained_Simple_Guide.docx` (extracted to
`/tmp/opencode/m5/*.txt`) and the live M5 source in full.
4.2 Deep research: monocular metric-depth models (Depth Pro / Depth-Anything-Metric / Metric3D), automotive damage
depth/volume estimation, camera-parameter-free metric scale, IRDAI damage-severity mapping to millimetre depth.
4.3 Write **`M5_master_implementation_plan.docx`** (production deployment + demo requirements included).
4.4 Implement per plan, wire pipeline + frontend (e2e and individual), test repeatedly, harden.

---

## PHASE 4 — M5 IMPLEMENTATION (2026-10-01)

All numbers below are either (a) read back from a saved artifact, (b) printed by a script in this
session, or (c) marked UNSOURCED. Nothing is carried over from the two `m5*.docx` documents unless a
traceability row in the recon register says VERIFIED.

### 4.5 Plan document

`M5_master_implementation_plan.docx` — 66,013 bytes, 43 headings, 24 tables / 241 rows. Generator:
`/tmp/opencode/make_m5_plan.py`. It is the working spec for everything below; each work package (W01…W17)
in it maps to a section of this log.

### 4.6 Work packages completed

| W | File | What |
|---|------|------|
| W07 | `modules/m5_depth/m5_config.py` | single canonical config (~1,250 lines); symlink `backend/app/services/m5_config.py` repointed |
| W05 | `modules/m5_depth/roi.py` | `DamageROI`, `polygon_mask`, `bbox_mask`, `vehicle_mask`, `build_damage_roi`, `build_part_mask` |
| W01/02/04/06 | `modules/m5_depth/metric_volume_engine.py` | `GeometryMeasurement`, `measure_damage()`, `_fit_reference_surface_ring()`; legacy `calculate_damage_metrics` kept for compat |
| — | `modules/m5_depth/features.py` | `Measurement`, `combine_sigma`, `interval_95`, `grade()`, `confidence_score`, `normalised_features`, `worst_grade` |
| W03 | `modules/m5_depth/schema.py` | `RENDERER_KEYS`, `SCHEMA_KEYS`, `per_damage_entry`, `build_m5_response()` — the single response emitter |
| — | `modules/m5_depth/depth_estimator.py` | 5-tuple `_estimate_depth`, per-damage `s_px`, `_site_depth()`, bbox in `_analysis_to_dict` |
| — | `modules/m5_depth/service.py` | offline-first load, direct Depth Pro forward (bypasses the HF pipeline `postprocess`) |
| W08 | `backend/app/api/modules.py` `_run_m5` | runs `VehicleClassifier` for `vehicle_info`; **no longer overwrites** `result["status"]` |
| W14/15 | `frontend/src/components/M5DepthRenderer.tsx` | new v4 renderer (grade chips, interval labels, "—" for withheld) |
| — | `frontend/src/components/PipelineTestMode.tsx` | `depth_estimation` type extended; new **3D Damage Measurement** block |

### 4.7 Defects found *during* implementation (each fixed, each with a regression test)

**D1 — M5 could not be imported by the pipeline at all.** `depth_estimator.py` does
`from .roi import …`, which resolves to `app.services.roi`. Three new files (`roi`, `features`,
`schema`) had **no symlinks** in `backend/app/services/`. They imported cleanly from `modules/` and
would have raised `ModuleNotFoundError` the moment the pipeline ran M5. Fixed by adding the three
symlinks to match the existing convention. Guarded by
`test_every_m5_source_is_reachable_through_the_backend_package`.

**D2 — the overall grade was M5's *best* link, not its worst.** `worst_grade()` and the copy inside
`build_m5_response()` did `min(ORDER.index(…))` while `M5Grade.ORDER` runs best → worst
(`MEASURABLE … UNAVAILABLE`). Observed directly in the e2e log: a response of `grade=MEASURABLE`
printed alongside two `QUALITATIVE` per-damage rows. Fixed to `max`, with an unrecognised grade
treated as worse than `UNAVAILABLE`. Tests: `test_grade_order_is_worst_first`,
`test_overall_grade_is_the_weakest_link`.

**D3 — a flat panel published noise as a measurement.** The significance gate compared the
**p99 of a whole region** against a **point-wise** `1.96·σ`. A flat panel perturbed by 3 mm of
Depth Pro noise has p99 ≈ 8.8 mm; `1.96·σ` = 6.6 mm; it passed and was published as SCREENING.
Fixed: the peak is now compared against the *same percentile of the noise distribution*,
`z = Φ⁻¹((1+p)/2) = 2.576` for p = 99 (`features._z_peak`). Interval stays at 1.96·σ, which is
correct for a point estimate. Test: `test_flat_panel_with_depth_noise_still_publishes_nothing`.

**D4 — a diseased reference ring could validate itself.** The p95–p5 spread was computed *after*
MAD trimming, so a band wrapping a step or a smooth ramp rejected its own outlying half and passed
the panel check. Now computed on the **raw** band, before trimming, matching the evidence the 0.40 m
ceiling was derived from (healthy 0.226 / 0.263 m; failing 0.875 / 0.879 / 1.005 m). Test:
`test_reference_band_spanning_a_depth_step_is_refused`.

**D5 — the volume integral counted noise.** `affected_area_mm2` was simply `roi.sum() × s²` (i.e.
the M4 detection box, not the deformed footprint), and `damage_volume_cm3` summed the *absolute*
deviation, which is strictly positive even where nothing is deformed — a flat panel with 3 mm noise
integrated to 36 cm³ of metal that was never missing. Both now mask at
`max(rms_of_the_reference_fit, MIN_DEFORMATION_MM)`. Tests:
`test_reported_quantities_use_the_documented_units`, `test_volume_is_zero_where_nothing_is_deformed`,
`test_residual_volume_from_noise_is_never_published`.

**D6 — focal length silently reported as 0.0.** `np.array(cuda_tensor)` raised and was swallowed by
an empty `except`, so every response said `focal=0.0`. Now `.detach().cpu().numpy()`.
Verified live: `focal=1354.0` (e2e) / `focal=1602.0` (API), `scale_source=pinhole_Z_over_f`.

**D7 — `model_type` named a branch that did not exist.** `DepthEstimator._init_metric_depth` passed
`"zoedepth"`, which matched no branch in `MetricDepthEstimator`, fell through to Depth Pro while
logging something else. Changed to `"depthpro"`.

### 4.8 Validity gates in force (all in `m5_config.py`)

| Gate | Value | Type | Why |
|------|-------|------|-----|
| `MAX_REFERENCE_SPREAD_M` | 0.40 m | hard withhold | measured: healthy 0.226/0.263 m vs failing 0.875/0.879/1.005 m. Exceeding produced a 1111 mm "dent" at MEASURABLE ±27 mm |
| `MAX_DEFORMATION_MM` | 100.0 mm | hard withhold | physically impossible for a panel dent; a 15 cm/10 mm dent is already ~1180 cm³ |
| `IMPOSSIBLE_VOLUME_CM3` | 20 000 cm³ | hard withhold | 20 litres of missing sheet metal does not exist |
| `MAX_VOLUME_CM3` | 500 cm³ | **soft** flag | kept as "confirm with a gauge", *not* an impossibility ceiling (a 15 cm × 10 mm dent ≈ 1180 cm³) |
| noise floor | `max(rms, 0.5 mm)` | integration mask | excludes pixels the reference model cannot distinguish from its own error |
| peak significance | `2.576·σ` at p99 | hard withhold | see D3 |
| leverage uncertainty | `rms·√(1+x₀ᵀ(AᵀA)⁻¹x₀)` | replaces ring residual | residual alone understated real error by up to 80× |

Uncertainty composition: `σ_total = sqrt(σ_local² + σ_fit² + σ_edge²)`, `σ_local` from
`M5UncertaintyConfig.SIGMA_LOCAL_M` keyed on the depth model (`depthpro` → 3 mm).
No mm or cm³ leaves `features.grade()` without `interval_mm` + a `grade`. Non-metric sources
(`RELATIVE` / `HEURISTIC` / `UNAVAILABLE`) return `deformation_depth_mm = None`, `grade = QUALITATIVE`
or `UNAVAILABLE`, and `status = degraded` when the source itself failed.

### 4.9 Synthetic validation against known ground truth

Fixture: 400×400 panel at 1.5 m with quadratic curvature and a gaussian dent (σ = 25 px), analytic
depth so the truth is known. `s_px = 0.0015 m/px`. Script `/tmp/opencode/m5_probe.py`.

| true depth | measured p99 | 95 % interval | grade |
|-----------:|-------------:|---------------|-------|
| 5 mm | 4.31 mm | — | QUALITATIVE (withheld) |
| 10 mm | 8.57 mm | [2.67, 14.47] | SCREENING |
| 20 mm | 17.06 mm | [11.16, 22.95] | SCREENING |
| 40 mm | 34.24 mm | [28.35, 40.14] | MEASURABLE |
| 60 mm | 50.96 mm | [45.06, 56.87] | MEASURABLE |
| 80 mm | 67.89 mm | [61.98, 73.80] | MEASURABLE |
| **flat + 3 mm noise** | 8.83 mm | — | **QUALITATIVE (withheld)** |
| **flat, noise-free** | 0.00 mm | — | **QUALITATIVE (withheld)** |
| **flat + 0.8 m ring step** | refused | — | fit rejected by the spread gate |
| 400 mm (impossible) | raw geometry reports it | — | **withheld by the plausibility ceiling** |

Known, logged limitation: the p99 estimator reads **low** for deep narrow dents (60–80 mm true vs
51–68 mm measured, −15 %) because the dent peak occupies < 1 % of the region. The bias is in the
safe direction (under-report), and truth lies inside the reported interval for 10–40 mm but not for
60–80 mm. Recorded rather than tuned away — the alternative (a max statistic) is noise-dominated.

### 4.10 Test suite

```
cd backend && ./venv/bin/python -m pytest tests/ -q -p no:warnings
79 passed in 18.54s
```

39 pre-existing + 40 new in `backend/tests/test_m5_measurements.py`. The new file imports M5 through
**`app.services.*`** deliberately, so the symlink wiring (D1) is what is actually exercised. No test
loads the depth model.

### 4.11 Live verification (2026-10-01)

| Check | Result |
|-------|--------|
| `GET /api/health` | 200, `status: healthy` |
| `GET /api/pipeline/health` | `healthy 8 / 8` |
| `POST /api/modules/M5/process` (field `files`) | HTTP 200, 38.5 s cold (model load), **all 16 contract keys present** |
| `POST /api/pipeline/run` | HTTP 200, **M0–M7 in 8 360 ms warm**, `modules_failed=[]`, `errors=[]` |
| `npm run build` | `tsc -b && vite build` OK — 40 modules, `dist/assets/index-*.js` 291.63 kB |
| M5 health payload | `version 4.0.0`, `depth_model=depthpro`, `device=cuda`, `vram_allocated=1905.8 MB` |

`vram_allocated = 1905.8 MB` is **measured** on this RTX 3050 and replaces the 2250 MB figure that
had no source (UNSRC-10 in the traceability register).

**Per-image result — the honest one.** On `IMG-20260127-WA0001.jpg` M5 publishes *nothing*:

```
measurement_grade = QUALITATIVE   num_damages_measured = 0 / 3
max_deformation_depth_mm = 0.0    max_deformation_interval_mm = [None, None]
warnings:
  - reference region spans 83 cm of depth (ceiling 40 cm) — it is not a single undamaged panel
  - reference region spans 51 cm of depth (ceiling 40 cm) — …
  - reference region spans 91 cm of depth (ceiling 40 cm) — …
  - no polygon supplied; used the damage bounding box, which may include background
```

This is the intended behaviour, not a failure: M4 reports damage regions covering 19–35 % of the
frame, so the band offered as "undamaged panel" wraps a window edge or the ground and spans 0.5–0.9 m
of depth. The alternative is the 1111 mm artefact that triggered D4. `scale_source=pinhole_Z_over_f`,
`focal_length_px=1602.0`, `internal_damage_risk=0.18` are still returned, so the pipeline and both
frontends have something to show while every *magnitude* is withheld.

### 4.12 Known limitations carried forward

1. **`MAX_REFERENCE_SPREAD_M = 0.40` is a threshold, not a proof.** It was derived from 5 measured
   rings (2 healthy, 3 failing) and separates them cleanly today. It has **not** been tuned against
   labelled ground truth — do not raise it without a new measured separation.
2. **Volume is biased high** by roughly `E|noise| ≈ 0.8·σ_local` per pixel inside the deformed
   footprint (~+16 % at σ = 3 mm). The depth interval covers the depth figure; it does **not** extend
   to the volume.
3. **M4 is nondeterministic across runs** (polygons differ run to run), so the ROI and therefore the
   ring differ between runs; a region can pass the spread gate on one run and fail on the next. That
   is an M4 issue, not an M5 one, and it is why thresholds here are gates rather than tuned constants.
4. **No labelled depth ground truth exists in the repo**, so no accuracy figure for M5 can be sourced.
   Any such number would be UNSOURCED.
5. `backend/tests/test_m5_real_geometry.py`, referenced by the plan, **has not been written yet** —
   it needs the 5 measured rings from the recon log pinned as fixtures.

### 4.13 Reproducibility artifacts

- Config: `modules/m5_depth/m5_config.py` is the single source; no value is duplicated in code.
- Scripts: `/tmp/opencode/m5_probe.py` (synthetic ground truth), `/tmp/opencode/m5_e2e.py`,
  `/tmp/opencode/m5_diag.py`; logs `/tmp/opencode/m5_e2e*.log`, `/tmp/opencode/m5_diag*.log`.
- Seeds: `np.random.default_rng(seed)` with `seed=0`/`seed=7` fixed in every fixture.
- Backend env: `backend/venv` — torch 2.10.0+cu128, transformers 5.14.1, numpy 1.26.4, scipy 1.17.1.
- **All Phase 1 and all Phase 4 changes remain uncommitted in the working tree.** Safety net is the
  branch/tag/tar from Phase 1 (`cleanup/retrain-m3`, `backup/pre-phase1-2026-09-30`, 44 GB tar).
  A commit of this work has **not** been made and should be decided explicitly.


## PHASE 2 — RETRAIN M3 (2026-10-01)

Phase 2.1 was unblocked: the Roboflow monthly credit reset landed. Everything below is read back
from saved artifacts (`/tmp/opencode/roboflow_*.json`, `manifest.json`, `eval_*_test.json`).

### 2.1 Roboflow recovery

| Check | Result |
|---|---|
| `POST /{ws}/{pid}/generate` (was `INSUFFICIENT_CREDITS`, balance 0) | **HTTP 200** for all three — `version` 1 / 2 / 2 |
| Projects in workspace `anubhav-kumar-singh` | **6, not 3** — the Phase 0 recon undercounted |
| Never-before-seen projects | `train-6weqq` (1,523 img, obj-det) · `train-hckpa` (513 img, obj-det) |
| Downloads | **5 zips, byte counts exactly equal to the advertised sizes** |

```
auto-labeled-car-damage-segmentation_v1.zip   356,676,718 B   1,023 img  instance-seg
my-first-project-2-5hpya_v2.zip               379,198,289 B   1,400 img  obj-det
my-first-project-hqtaq_v2.zip                 357,243,168 B   2,069 img  obj-det
train-6weqq_v1.zip                             75,556,192 B   1,456 img  obj-det
train-hckpa_v2.zip                             18,736,243 B     513 img  obj-det
```

All five pass `unzip -t`. Only the three that needed regeneration cost credits; the two `Train`
projects already had generated versions, so they were exported for free.

**API notes worth keeping:** the export format goes in the *path* (`/{ws}/{pid}/{ver}/yolov8`),
not as `?format=` — the query form answers ``"download is an invalid format"`` because it reads the
path segment `download` as the format name. The call is async (202 → poll → `export.link`). A
`POST` with `Content-Type: application/json` and an empty body returns 401 unless the key is also in
the body. Every one of these cost a 15-minute blind polling loop before I started reading the first
response body instead of guessing a JSON key.

### 2.2 Audit — all 40 IRDAI classes are recoverable

6,461 images, 37,977 instances, per-project `nc` = 29 / 31 / 37 / 41 / 39.

- **Union of class names = exactly 40/40 IRDAI classes.** Nothing missing.
- The two `Train` projects are what close the gap — without them the corpus falls short.
- All six classes that had **zero instances in local `labeled_garage`** now have data:
  Plug in Hybrid Electric Vehicle 6 · Warning Triangle Holder 14 · Catalytic Converter 17 ·
  Cooling Fan Assembly 23 · Front Control Arm 26 · Shock Absorber Strut 30 · Weather Stripping 48 ·
  Ultrasonic Parking Sensors 222.

Label formats are mixed: 17,099 rows are 4-coordinate **bboxes** that must become polygons, the rest
are already polygons. `prepare_m3_datasets.py` already handles that conversion — it just points at
two archives that do not exist.

### 2.3 De-duplication: two wrong answers and the measured one

The same photograph is stored once per project at a different resolution, so three dedup strategies
gave three different answers:

| Strategy | Duplicates found | Verdict |
|---|---:|---|
| sha256 of image bytes | 26 | **undercounts** — dimensions differ per project |
| normalised filename stem | 1,995 | **overcounts** |
| pixel comparison, 60 sampled same-stem groups | 59 identical (MAD 0.6–5.5), 1 different (69.9) | **stem dedup is correct** |

Content-hash dedup would have left ~1,970 near-duplicates in the corpus, which a random split would
then place on **both** sides of train/val — silently inflating every metric. Stem dedup it is:
**8,560 raw candidates → 5,541 unique photographs.**

### 2.4 `backend/scripts/prepare_m3_roboflow.py` — bugs found before first run

| # | Bug | Consequence had it shipped |
|---|---|---|
| B1 | image filter inverted: `if "/images/" in member: continue` | skips every image, trains on nothing |
| B2 | label path built as `train/labels/images/x.txt` | no label ever matches → **all labels read empty** |
| B3 | "prefer polygons" computed *after* bbox→polygon conversion | preference always ties, silently random |
| B4 | bbox→polygon can emit corners outside `[0,1]` (box on image edge) | 58 malformed polygons in the written labels |
| B5 | rare-class repair only donated *from train* | PHEV (3 instances, split 1/0/2) could never reach val |

B1/B2/B3 were caught by inspection against the real zip layout
(`train/images/x.jpg` ↔ `train/labels/x.txt`). B4 and B5 were caught by validating the *written*
dataset, which reported `out-of-range-class=0 malformed-polygon=58`.

**B4 is fixed in the script but is NOT yet applied to the dataset on disk.** Training began before
the clip fix landed, and `prepare_m3_roboflow.py` opens with `shutil.rmtree(out)` — rebuilding the
directory while the dataloader is reading it would destroy the run. The fix was therefore verified
against a scratch copy instead:

```
--out /tmp/opencode/m3_roboflow_clipcheck
instances=29967  bad_index=0  bad_shape=0  OUT_OF_RANGE=0     # was 58
```

The 58 surviving lines differ by ~5e-6 (≈0.003 px at 640), e.g. `1.000005` / `-0.000004`. Ultralytics
accepts them — `verify_image_label` asserts `points.max() <= 1.01` and `lb.min() >= -0.01` — so
training inputs are numerically identical either way. Split assignment is a pure function of
`(stem, seed=42)`, so rebuilding after training reproduces the same 4,489 files and changes only
those 58 lines. The in-place rebuild is a **pending step**, and
`test_label_files_are_in_range_polygons` will stay red until it is done — deliberately, rather than
being made to pass by relaxing the assertion.

### 2.5 The owner rule: **no IRDAI class may be dropped**

Enforced structurally, not by review:

1. Class indices are mapped **by name**, never by index — the five archives use five different
   index spaces, and `labeled_garage` uses a sixth.
2. `ac` is an abbreviation of `AC Condenser` used *alongside the proper name in the same project*.
   It is **aliased**, preserving 7 IRDAI annotations that the first draft was throwing away.
3. The script **exits 2** if any of the 40 has zero instances after de-duplication, and
   **raises** if any has zero *training* instances after the split.
4. Final dataset: **40/40 IRDAI classes present in train, val *and* test** — 0 absent in any split.

Classes outside the IRDAI 40 are retired with exact counts, never silently:
`Roof` 511 · `Front Radar Sensor` 2 · `frr` 1. They are not IRDAI-approved parts, so for a
40-class IRDAI contract their pixels are correctly background; the counts live in `manifest.json`
so the decision is auditable and reversible.

### 2.6 Empty labels: 1,052 images inspected and removed

1,052 of 5,541 images carry an empty label file. They are **not** true negatives — they are video
walkaround frames whose annotation was skipped. Two were opened and both contain IRDAI parts:

* `...jaguar-f-pace-crashed..._mp4-0046.jpg` — deployed **Dashboard Airbag**, dashboard, door, seat
* `...mercedes-benz-glc-43..._mp4-0081.jpg` — **Hood -Bonnet**, **Radiator**, **AC Condenser**, cooling stack

Training on them supervises the model towards *background* on exactly the parts it must find, which
is worse than having no negative examples at all. Removed explicitly by the prep script and listed
in `removed_empty_labels.txt` (`--keep-empty-labels` restores them) rather than deleted silently by
the trainer's `clean_empty_labels` pass — so the counts in the manifest are the counts that train.

### 2.7 Final dataset

```
backend/datasets/prepared/m3_roboflow
  train 2,870   val 719   test 900      = 4,489 images, 29,967 instances
  40/40 IRDAI classes in every split    nc: 40   images↔labels paired 1:1
```

| | v2 `m3_combined` | v3 `m3_roboflow` |
|---|---:|---:|
| train images | 900 | **2,870** (3.2×) |
| val images | 192 | 719 |
| IRDAI classes with instances | <40 | **40/40 in every split** |

Rarest classes after de-dup: Plug in Hybrid Electric Vehicle **3** · Warning Triangle Holder 10 ·
Catalytic Converter 12 · Front Control Arm 12 · Shock Absorber Strut 14 · Cooling Fan Assembly 17.

### 2.8 Baseline (measured, same evaluator, same test split)

`backend/scripts/eval_m3.py` → `eval_baseline_combined_v2_test.json`, old
`yolo11l_parts_combined_v2` weights on the **new** 900-image test split (5,687 instances):

| | Box | Mask |
|---|---:|---:|
| mAP@50 | 0.4773 | **0.3983** |
| mAP@50-95 | 0.2801 | **0.2149** |
| Precision / Recall | 0.571 / 0.489 | 0.576 / 0.398 |

**2 of 40 IRDAI classes score AP50 = 0**: `Ultrasonic Parking Sensors`,
`Warning Triangle Holder`. The old model never saw them — they were two of the six zero-instance
classes. This is the specific gap the Roboflow recovery closes.

*Honest caveat:* the old model's own run reported Mask mAP@50 0.42097 on a **different** val set
drawn from `surveyor.zip` / `google_vid extraction.yolov11.zip`. Whether that set overlaps the new
test split cannot be checked (those archives are gone), so the baseline may be **optimistic**. The
new model's number is clean by construction — its train/test split is disjoint by construction.

### 2.9 Retrain

`backend/scripts/train_m3_v3.py` → `backend/runs/part_segmentation/yolo11l_parts_combined_v3`.

* `yolo11l-seg.pt` → YOLO11l-seg, `imgsz=640`, `batch=4`, `epochs=80`, `patience=30`,
  AdamW `lr0=0.005` cosine, `seed=42` — **hyper-parameters copied verbatim from v2** so the only
  variable between the two runs is the training data.
* Refuses to start if any IRDAI class has zero instances (dataset gate) or zero *training*
  instances (split gate).
* Writes `config.json` + `environment.txt` (`pip freeze`) into the run dir;
  `final_metrics.json` after evaluating **both** held-out splits.
* Determinism: CUDA atomics in the mask loss are non-deterministic, so a re-run reproduces the
  *configuration*, not bit-exact weights. Recorded, not claimed.

**VRAM (measured).** uvicorn was stopped first: Depth Pro holds 1,905.8 MB, leaving 3,413 MiB used
of 6,144. Killing it dropped usage to **1,004 MiB**. Training then peaked at **4,767 / 6,144 MiB**
with 1.4 GB headroom and 47 % GPU utilisation. Running both together would have OOM'd.

> **The backend is DOWN for the duration of training** (vite `:5173` is unaffected). Restart with
> `cd backend && ./venv/bin/python -m uvicorn app.main:app --port 8000 --host 0.0.0.0` once
> `yolo11l_parts_combined_v3/weights/best.pt` exists.

### 2.10 Pending — the rest of Phase 2 (executes when training lands)

Trainer: `backend/runs/part_segmentation/yolo11l_parts_combined_v3`, 80 epochs max,
`patience=30`, epoch 2/80 observed at 100 % GPU, 4,903 / 6,144 MiB, seg_loss 5.21 → 4.24,
cls_loss 4.97 → 3.13 over epoch 1. ~10 min/epoch on the RTX 3050.

| # | Step | Gate |
|---|---|---|
| 1 | Re-run `prepare_m3_roboflow.py --seed 42` **in place** — applies the B4 clip fix | `test_label_files_are_in_range_polygons` goes green (currently the one expected failure, 88 passed) |
| 2 | `eval_m3.py` on v3 × `{val, test}` → JSON | must beat baseline Mask mAP@50 **0.3983** / mAP@50-95 **0.2149**, and cut the 2 zero-AP classes to 0 |
| 3 | Promote: `select_map["combined"]` + default priority list in `modules/m3_part_segmentation/backend/part_segmenter.py` prepend `yolo11l_parts_combined_v3` | only if step 2 passes — an unverified model does not reach production |
| 4 | Restart uvicorn, `/api/pipeline/health` healthy 8/8, `POST /api/pipeline/run` M0–M7 | `modules_failed=[]`, `errors=[]` |
| 5 | Append results to this log | every number from `final_metrics.json` / `eval_*_test.json` |

Backend `:8000` is down for VRAM (Depth Pro holds 1,905.8 MB; training needs the headroom).
vite `:5173` is up and serving (HTTP 200).

### 2.11 Resumability — bug found, fixed, and proven by SIGKILL

The owner's requirement: *if power is lost or the machine turns off, restart from the last epoch
with no loss.*

**The first implementation would have silently failed that requirement.** Its gate was:

```python
if best.exists() and not args.force and not args.resume:
    print(f"[skip] {best} already exists — pass --force to retrain")
    return 0                      # ← exit code 0 = success
```

`best.pt` is written at the end of **every** epoch (it held 17:42:37 while the run was on epoch 4).
So a power cut at epoch 7, followed by re-running the exact command, would print `[skip] already
exists`, **exit 0**, and report a completed training that had actually stopped. The user would see
a green result and an untrained model.

**Fix** — resume is now the default, not an opt-in:

| Situation | Behaviour |
|---|---|
| `last.pt` exists | **auto-resume** — no flags needed |
| only `best.pt` exists (never happens now, but guarded) | `[skip]`, exit 0 |
| `--fresh` | discard `last.pt`, restart from `yolo11l-seg.pt` |
| `--force` | retrain a run that already completed |

`snapshot_run_config(..., keep=can_resume)` also stops a restart from overwriting the original
`config.json` — previously each resume would have replaced the real training settings with
`{"resume": true}`, destroying the record of what actually ran.

**Proof (not a claim).** Simulated a hard power cut with `SIGKILL` mid-epoch-4, then re-ran the
*identical* command with no flags:

```
[resume] .../yolo11l_parts_combined_v3/weights/last.pt
         checkpoint from the end of epoch 3; Ultralytics restores optimizer + LR schedule
         + epoch counter, so no epoch is replayed and none is lost.
Resuming training .../last.pt from epoch 4 to 80 total epochs
```

- continued from **epoch 4**, did not restart at epoch 1
- Ultralytics arg dump confirms `resume=.../last.pt`, `optimizer=AdamW`, `lr0=0.005`,
  `epochs=80`, `batch=4`, `seed=42`, `patience=30` all restored from the checkpoint
- `epoch0.pt` untouched at **17:28:54**, `best.pt`/`last.pt` at **17:42:37** — no directory wipe
- `config.json` still records the *original* `{'epochs': 80, 'batch': 4, 'resume': False}`
- no `[skip]` line anywhere

**Loss from the kill:** only the unfinished epoch — 238/718 iterations ≈ 2.5 minutes. Ultralytics
commits `last.pt` at each epoch boundary, so the worst case from any power loss is **one epoch
(~9 minutes)**.

**Restart command after a power cut / reboot** (no flags, no decision needed):

```bash
cd "/home/kartikay/Desktop/car detection"
./backend/venv/bin/python backend/scripts/train_m3_v3.py
```

> **VRAM note for the demo.** Backend (`:8000`, Depth Pro 1,905.8 MB) and training (~4,850 MiB)
> cannot share the 6,144 MiB card — 8.3 GB would be needed. Because training is now proven
> resumable, it can be stopped at any moment before the demo and restarted afterwards at zero cost
> beyond the current epoch. **The demo runs M3 v2 and does not depend on v3 finishing.**

### 2.12 Unplanned stop at epoch 12 — cause ruled out, self-heal added

**Epoch state (read from `last.pt`, not from a log tail):**

```
stored epoch (0-based) = 11   →   12 epochs completed   →   next = 13 of 80
best_fitness = 0.23258
```

**What happened.** The background trainer was last written at **18:46:39** (`last.pt`); it was not
running when checked at 19:50 — ~64 minutes of dead time, with no error in the script, no shell
notification, and the shell's `.out` file gone.

**Causes ruled out (evidence, not assumption):**

| Candidate | Verdict | Evidence |
|---|---|---|
| kernel OOM-killer | **no** | `journalctl -k` — no `oom-kill` / `Killed process` record in 6 h |
| `earlyoom` (userspace) | **no** | it fires only when `mem ≤ 10% **AND** swap ≤ 10%`. At 18:32 swap free was **72.10 %**, so the AND could never hold |
| script error / assertion | **no** | exit produced no traceback; `results.csv` ends cleanly at epoch 12 |
| VRAM OOM | **no** | card held ~3.5 GiB of 6 GiB throughout |

So it was terminated from outside the process (shell/harness teardown). **Nothing was lost** — that
is exactly what `last.pt` at every epoch boundary is for.

**Mitigation added: `backend/scripts/train_m3_v3_autoresume.py`**

`train_m3_v3.py` already resumes correctly; it just had nobody to re-invoke it after an external
kill. The wrapper restarts it after any abnormal exit, so a 03:00 crash costs one epoch instead of
a night. It stops when `last.pt` reaches the target epoch, and stops if the trainer exits 0 with no
progress, so it cannot spin forever.

Observed restart:

```
[autoresume] next epoch 13/80 (restarts so far: 0)
Resuming training .../last.pt from epoch 13 to 80 total epochs
      13/80   3.49G   box 1.477  seg 3.114  cls 1.780  dfl 1.428
```

**Live memory at restart** (15,878 MiB total):

```
used 14,519   available 1,358 MiB (8.55%)     swap free 15,339 of 20,735 (73.96%)
top consumer: java (Minecraft) 8,145,724 KB ≈ 8.15 GiB
```

`earlyoom` cannot fire (swap far above its 10 % AND-condition) and kernel OOM needs exhausted swap,
so the run is safe — but **8.15 GiB of the 15.9 GiB machine is Minecraft**. Closing it would give
the dataloader workers ~8 GiB of headroom and remove the only realistic overnight risk.

**Resolution of the RAM risk (same session).** Minecraft closed cleanly, no orphan JVM left behind:

```
                available RAM      swap used      free
  before        1,403 MiB (8.8%)   5,470 MiB      312 MiB
  after         9,532 MiB (60.0%)  2,913 MiB    8,340 MiB     → +8,129 MiB (6.8x)
```

2.5 GiB that had been swapped out was pulled back in. Trainer unaffected throughout — wrapper,
main process and 12 dataloader workers all alive, GPU 4,583 / 6,144 MiB at 100 % util. The only
identified overnight failure mode is now removed.

---

### 2.13 Overnight run plan, ETA, and owner decisions (2026-10-01 20:00–20:55)

**Measured rate** (sampled over 8 min, entirely after Minecraft was closed — so this
is the *clean* rate, not the RAM-starved one):

```
wall-clock per epoch : 8.00 min   (4.96 min train + ~3 min validation)
```

Re-measured at 20:54: **6.4 min/epoch** sustained (21→23 epochs between 20:40 and 20:54).
The dataloader workers are no longer thrashing swap, so the first figure was pessimistic.

| from | epochs done | rate | remaining | ETA |
|---|---|---|---|---|
| 20:03 | 15 | 8.00 min | 65 | ~04:54 |
| 20:54 | 23 | 6.4 min | 57 | **~03:00** |

`patience 30` could halt it earlier (earliest ~epoch 45 → ~00:15) if fitness stops
improving. Metric is still climbing, so a long run is more likely.

**Owner decisions recorded 2026-10-01 (verbatim intent, condensed):**

1. **M5 stays out of the paper.** The research document must contain *nothing* related to
   M5 / depth estimation / 3-D depth. M5 is still to be **completed and demoed separately**
   — individual module run and full e2e — producing properly generated results on raw car images.
2. **Scope = evidence-backed fixes only.** Issues needing a new experiment are deferred with
   an explicit list, not silently skipped.
3. **`fully.docx` *is* the research paper to submit**; it must be true to the codebase and
   keep a proper research-paper format. The co-worker's 6 red issues map exactly onto
   **P-01…P-06** in `docs/issue_register.md`, so the register is the correct worklist.

**Tooling built (so the exit gate is provable, not asserted):**

| script | purpose |
|---|---|
| `backend/scripts/docx_paper.py extract` | dumps paragraphs **and table cells** with indices (table cells are invisible to `document.paragraphs` — Table 4's caption hides an M5) |
| `backend/scripts/docx_paper.py verify` | reports the `M5 mentions = 0` gate, the overclaim sweep, and which module tokens remain; exit 0 only when the gate passes |
| `backend/scripts/revise_paper.py` | applies `results/paper/edit_schedule.json`, writing `fully_revised.docx` **from a fresh read of `fully.docx` every run** so a pass cannot compound (M6→M7 then M7→M8) |

Baseline reproduced Phase 0's counts exactly (`zero-hallucination` ×3, `compliant` ×9,
`production-grade` ×1, `reference implementation` ×1) — independent confirmation the tool
measures what Phase 0 measured.

**Bug caught by the dry run before anything was written.** `_replace_span` computed
`local_end = len(last_text)` on the multi-run branch, which deletes the entire tail of the
final run. The first dry run therefore truncated paragraph `[0009]` in memory, and the
`expected` count caught it (`D19-missing-commas-intro: expected 1, applied 0`). Fixed to
`local_end = end - last_start`. This is why every edit carries an expected count: a silent
0-hit replacement would otherwise have shipped a manuscript with the introduction deleted.

**Result of the first full pass — exit gate MET:**

```
M5 mentions     : 0   (target: 0)          GATE: PASS
module tokens   : M0, M1, M2, M3, M4, M6, M7      (was M0…M6)
zero-hallucination 3 -> 0      compliant  9 -> 0      production-grade 1 -> 0
reference implementation 1 -> 0     fully 1 -> 0     never 1 -> 0     zero- 5 -> 0
41/41 edits landed at their expected counts
integrity: 147 -> 147 paragraphs, none lost, no unexplained shrinkage, 6257 -> 6356 words
```

`compliance` remains **5** after deliberate assessment, not oversight: one keyword
("IRDAI compliance"), three descriptions of *prior work* ("Kuppan et al. do not consider
compliance requirements", etc.), and one PRISMA exclusion reason ("lack of DPDP Act privacy
compliance (3)"). None of them claim *our* system is compliant — rewriting them would make
the paper less accurate, not more.

**Two numbers fixed from a saved file (D-06, D-07).** `output/batch_audit/batch_summary.csv`
(n=99) contradicted the manuscript; computed into `results/paper/field_audit_stats.json`:

```
damage instances : 187   (paper said 202)   images with >=1 damage: 88 / 99
processing_ms    : mean 334.3, median 303.9, p95 480.1   (paper said 3,054)
damage mix       : dent 79, glass_damage 17, crack 12, scratch 5, deformation 4
```

**Deferred — 10 issues that need an experiment, not an edit** (list lives in
`results/paper/edit_schedule.json` under `deferred_issues`): P-01 (the 96.0 % image-level
recall has **no source file**), P-03 (costing needs authoritative IRDAI circulars), P-04
(fraud 0.90 needs a disclosed evaluation set), P-06 and D-16 (≥3-seed baselines ≈36 h of GPU
on this card), D-01/D-13 (await the v3 evaluation), D-08, D-17, D-22 (limitations section
quotes the final v3 numbers, so it is written after evaluation).

**Test suite baseline before any further change: 88 passed, 1 failed** (the deliberate B4
out-of-range-polygon test), 12.46 s.

**Raw car images for the M5 demo** located at `datasets/QuickShare_2603162320/IMG-20260127-WA*.jpg`
— the same photos behind `modules/output/m5_*` benchmarks.

**Also noted:** `m5_config.py` cites `backend/tests/test_m5_real_geometry.py` for the spread-gate
separation. That file does not exist; the assertions are in `backend/tests/test_m5_measurements.py:245-258`.
Stale comment — fix with the M5 pass.

---

### 4.13 Root cause of the withheld M5 magnitudes (2026-10-01 21:00–21:06)

**Why every magnitude was withheld on the real QuickShare image.** Traced end to end:

| stage | what happens | verdict |
|---|---|---|
| M4 model | `_LOCAL_TRAINING_BEST_PATH` **exists** (166,896,560 B) so `seg_loaded=True` — polygons *are* produced | OK |
| M4→M5 handoff | `orchestrator.py:315` passes `context["m4"]["damages"]` whole; `_correlate_m3_m4` stores the whole `dmg` dict (`depth_estimator.py:548`) | OK |
| M3→M5 handoff | `orchestrator.py:317` passes `context["m3"]["parts"]` whole | OK |
| `roi.py:135` | `has_polygon = bool(polygon) and len(polygon) >= 6` | **BUG** |
| `roi.py:254` | `if poly and len(poly) >= 6` in `build_part_mask` | **BUG** |

**The two `>= 6` gates were stricter than the rasteriser they guard.**
`polygon_mask()` only rejects shapes with fewer than **3** points (`roi.py:76`), so a 4- or
5-point contour was thrown away and replaced by the bounding box.

`m4/service.py:406-408` runs `approxPolyDP(pts, 0.005 * perimeter)`, which legitimately
simplifies a smooth damage contour to four points. Nested `[[x,y], …]` from M4 counts *points*
(`len == 4`), so the gate rejected it. The unit test's `circle_polygon()` returns a **flat**
48-float list, where `len == 48` — so the test fixture never exercised the path M4 actually
takes. That is why the suite was green while production fell back.

**Consequence chain:** polygon rejected → ROI = bounding box → M4 reports damage covering
**19–35 % of the frame** → the band offered as "undamaged panel" wraps a window edge or the
ground → spread 0.5–0.9 m > `MAX_REFERENCE_SPREAD_M = 0.40 m` → **every magnitude withheld**
(work log 4.11). The same defect in `build_part_mask` kept `ring &= part_mask` pinned to the
part's *bounding box*, so the ring spilled onto background even when the damage ROI was right.

**Fix (2 sites in `modules/m5_depth/roi.py`):**

1. `>= 6` → `>= 3` at both sites, matching `polygon_mask()`'s own minimum.
2. **Non-regressive fallback.** A polygon can rasterise to empty (flat odd-length list, or
   points collapsed after clipping). The ROI now falls back to the bounding box instead of
   returning an empty mask — the old `>= 6` code would have *dropped* that damage entirely.
   Without this, loosening the threshold could have been strictly worse than before.

The honesty gate is untouched: **`MAX_REFERENCE_SPREAD_M = 0.40 m` still runs** and still
withholds bad geometry. Only the *input* to it improved — M4's own contour instead of a
rectangle drawn around it. Nothing was loosened to make a number appear.

**Tests added (3), suite now 91 passed / 1 failed** (the deliberate B4 test):

- `test_m4_four_point_polygon_is_used_instead_of_the_bounding_box` — 80×80 contour wins over
  the 120×120 box.
- `test_polygon_that_rasterises_empty_falls_back_to_the_bounding_box` — asserts the fallback
  warning fires and the damage is *not* lost.
- `test_part_mask_uses_the_contour_so_the_reference_ring_stays_on_the_panel` — 201×201 contour
  (`fillPoly` includes both endpoints), not the 400×400 full-frame box.

**Not yet verified live.** This is a static trace plus unit tests; the proof that the spread
gate now passes must come from a real `POST /api/modules/M5/process` run once the GPU frees up.
If the spread still exceeds 0.40 m on a real image, the honest answer is still "withheld" and
this analysis was only part of the story — stated here so the claim is falsifiable.

**P-01 / D-08 — the 96.0 % image-level recall is uncomputable from this repo, and now proven so.**
Checked whether a number could be substituted before deferring it:

```
batch_audit 99 images        : IMG-20260127-WA0001..0099  -> present in datasets/QuickShare_2603162320 (99/99 overlap)
backend/datasets/labeled_garage : 4,198 images WITH labels -> overlap with those 99 = 0
```

The 99 field images have predictions but **no ground truth anywhere in the repo**, and the only
labelled set (4,198 images) shares none of them. So "96.0 % image-level recall on real-world
field validation data" cannot be recomputed, corrected, or verified — it can only be
**withdrawn** or **re-measured on a newly labelled field set**. That is an editorial decision
about the abstract's headline claim, so it stays on the deferred list rather than being quietly
deleted or quietly kept.

---

### 2.14 D-01 resolved: the paper's Part-Segmentation numbers were never mAP@50 (2026-10-01 21:18)

Before replacing 61.5 % / 49.2 % with v3's results, checked whether those numbers were correct
*for v2* in the first place. They are not, and the mechanism is identifiable.

All four saved runs in `backend/runs/part_segmentation/`:

| run | epochs | best box mAP50 | best mask mAP50 |
|---|---|---|---|
| `yolo11l_parts_combined_v2` (current production) | 80 | 0.48593 | 0.42334 |
| `yolo11l_parts_google_video_v2` | 80 | **0.59080** | **0.49530** |
| `yolo11l_parts_surveyor_v2` | 80 | 0.47050 | 0.41304 |
| `yolo11l_parts_combined_v3` (training) | — | in progress | in progress |

**No `metrics/mAP50(B)` or `metrics/mAP50(M)` in any run ever equals 0.615 or 0.492.** A search
of every cell of every `results.csv`:

```
0.615 -> metrics/precision(B) = 0.61491, google_video_v2, epoch 13
0.492 -> metrics/precision(M) = 0.49256, surveyor_v2,      epoch 60
```

So the Abstract/§4.8/Table 6 claim *"box mAP@50 of 61.5 % and mask mAP@50 of 49.2 %"* is a
**precision pair, taken from two different runs, published as mAP@50**. The nearest genuine
mAP@50 anywhere is `google_video_v2` (59.1 % / 49.5 %) — a run on a different, smaller dataset.

Status per the claims register: **CONTRADICTED**, not merely unverified. D-01 therefore is not
"swap in the v3 numbers", it is "correct a metric that was mislabelled". This is exactly the
class of error Phase 3 exists to catch, and it was only findable because the rule is *every
number must come from a saved file produced by a repo script*.

**Dataset size is also wrong.** Paper §4.8 and Table (r06) say *"900 training and 192 validation"*
and *"900 / 192"*. Counted directly from disk:

```
backend/datasets/prepared/m3_roboflow  train=2870  val=719  test=900   (images == labels, all three)
```

The old "900" is now the **test** split. Every occurrence must become 2,870 / 719, and the
held-out 900-image test split should be stated explicitly since that is what the baseline and
v3 evaluations are measured on.

### 2.15 Owner decision: expanded dataset deferred until after the demo (2026-10-01 21:26)

**Request:** the owner added ~1,000 more images to Roboflow `my-first-project-hqtaq` and wants
them in training.

**Measured, not assumed** (`p.images` and `get_version_information()`):

```
project total images : 3,518        unannotated: 0        splits train/valid/test = 2144/689/685
last exported version: v2, created 2026-10-01 10:26am, 2,069 images (train 1131 / valid 339... / test 539)
delta awaiting export: 3,518 - 2,069 = +1,449 images, all annotated
```

**Constraint:** YOLO reads its file list once at trainer start, so images cannot be added to a
run in progress — inclusion requires **restarting**. Projected cost:

```
dataset   4,489 -> ~5,900        train split ~2,870 -> ~3,770
epoch     6.4 min -> ~8.5 min    80 epochs ~03:00 -> ~09:00   (+ eval/e2e/tests -> ready ~10:00)
```

**Decision (owner, 21:26): finish the current run first.** v3 completes on the 4,489-image
dataset, everything is verified and the machine is shut down for the morning demo; the +1,449
images are retrained as **v4 after the demo**.

**⚠ Hazard recorded so the deferred retrain cannot corrupt tonight's comparison.**
`prepare_m3_roboflow.py:248` does `RAW_DIR.glob("*.zip")` — it picks up *every* zip in
`backend/datasets/roboflow_raw/` automatically. If the expanded zip were downloaded there
before the post-training rebuild, `prepare_m3_roboflow.py --seed 42` would silently build a
**different dataset than v3 was trained on**, and the v3-vs-baseline evaluation would no longer
be an apples-to-apples comparison on the same 900-image test split.

So until v3's evaluation is complete, `roboflow_raw/` must contain **exactly these 5 zips**:

```
auto-labeled-car-damage-segmentation_v1.zip   356,676,718 B
my-first-project-2-5hpya_v2.zip               379,198,289 B
my-first-project-hqtaq_v2.zip                 357,243,168 B   <- the one to be superseded
train-6weqq_v1.zip                             75,556,192 B
train-hckpa_v2.zip                             18,736,232 B
```

Post-demo v4 sequence: `generate_version()` -> download to a **staging path outside
`roboflow_raw/`** -> swap in -> `prepare_m3_roboflow.py --seed 42` -> fresh train -> eval on
the same deterministic 900-image test split (split is a pure function of `(stem, seed=42)`, so
existing stems keep their buckets).

### 2.16 Owner decision: demo serves v2; v3 is measured, not promoted (2026-10-01 21:40)

Two standing instructions collided:

- *"during the demo, M3 must serve the old v2 model — training must not affect the demo"*
- the Phase 2 plan's *"promote v3 only if it wins the evaluation"*

**Settled by the owner: keep v2 for the demo.** v3 is evaluated, its numbers are reported in
the paper, and promotion is deferred until after the demo.

**Consequences (all simplifying):**

1. **No edit to `part_segmenter.py`.** The default priority list at line 119 still starts with
   `yolo11l_parts_combined_v2`, so restarting the backend loads v2 with no code change — the
   demo requirement is met by doing nothing, which is the safest possible configuration.
2. **`yolo11l_parts_combined_v3` is still evaluated in full** (val + test vs the 0.398277 /
   0.214942 baseline) and, if it wins, its measured numbers are what the paper reports. The
   paper's claim and the demo's weights are temporarily different; promotion after the demo
   makes them consistent again.
3. **v2 stays byte-identical on disk** as the fallback, so a failed v3 can never take the demo down.

**Post-training sequence is now:**

```
prepare_m3_roboflow.py --seed 42   ->  clears the 58 out-of-range polygons (expect 92 passed / 0 failed)
eval_m3.py --split val, --split test ->  ~90 s each, vs 0.398277 / 0.214942
NO promotion edit
restart backend                     ->  loads v2 automatically
POST /api/pipeline/health (8/8) -> POST /api/pipeline/run (M0-M7) -> M5 individual on raw QuickShare images
regenerate Fig 4, 5, 11, 12         ->  from v3 results.csv (script written then; none exists today)
second paper pass                   ->  fully.docx fresh + merged M3 entries -> fully_revised.docx
full suite -> work log -> shutdown
```

### 2.17 Owner decision: pause v3 training before the demo (2026-10-01 ~22:12)

**Owner instruction:** *"pause the training right now, will continue with the training of v3
after the demo."* The overnight plan (train to epoch 80 -> eval -> figures -> M3 numbers) is
therefore split: everything downstream of training moves to **after the demo**, and tonight
becomes demo-preparation + verification.

**Why a plain `kill` of the trainer would not have worked:** the run is wrapped by
`train_m3_v3_autoresume.py`, which restarts the trainer after *any* abnormal exit (up to 60
restarts, 15 s delay). Killing only the trainer would have produced a restart within seconds
and burned VRAM during the demo. So the wrapper was stopped **first**, then the trainer.

**Stop sequence executed (single shell, verified live):**

```
kill -TERM <wrapper 54539>     # supervisor; must go first
sleep 2  -> wrapper still alive (had not reaped yet)
kill -INT  <trainer 54558>     # SIGINT = the signal ultralytics handles gracefully
loop up to 30 s -> trainer exited after 5 s
final ps -> no train_m3_v3 / yolo processes
nvidia-smi -> 456 MiB, 12 %    (was ~4.4 GB, 99 %)
```

The background watcher shell that was polling `pgrep -f train_m3_v3_autoresume.py` exits on
its own once the wrapper is gone (its loop condition becomes false).

**State at pause (verified from disk, not from the console scrollback):**

| artefact | value |
|---|---|
| `weights/last.pt` | `epoch=37` (0-indexed) = **38 epochs completed**, mtime 22:06:34 |
| `last.pt` `best_fitness` | `0.33607` |
| `weights/best.pt` | mtime 21:41:43 = epoch 32 (best box fitness) |
| `results.csv` | 38 rows, epochs 1..38, no gaps, mtime 22:06:33 |
| epoch 39 | in progress at batch 681/718 when interrupted -> **never written to csv, correctly absent** |
| GPU after stop | 403 MiB / 41 % (idle desktop) |

Epoch 39 had reached 95 % of its batches, but `results.csv` and `last.pt` are only written at
epoch end, so the on-disk state is a clean, consistent "38 epochs done" — losing exactly the
partial work of one epoch, which is the intended cost of an interrupt.

**Curve at pause (val split, from `results.csv`):**

- best seg mAP50 = **0.302570 @ epoch 38** (still rising at the interrupt: e15 0.2278 -> e32
  0.3002 -> e38 0.3026), seg mAP50-95 = 0.132030
- best box mAP50 = **0.350870 @ epoch 32**, box mAP50-95 = 0.197050 @ e32
- **Not comparable to the baseline yet**: those are *val* numbers from an in-training run;
  the baseline 0.398277 / 0.214942 is a *test*-split evaluation of v2. The only honest
  comparison is the post-demo `eval_m3.py --split test` run of the finished v3.

**Resume (after the demo), default behaviour, no flags needed:**

```
cd "/home/kartikay/Desktop/car detection" && ./backend/venv/bin/python backend/scripts/train_m3_v3_autoresume.py
```

The wrapper resumes from `last.pt` (epoch 37 -> continues at 38 of 80); `--fresh` would discard
the checkpoint and `--force` would retrain. Neither is wanted.

**Consequence recorded for honesty:** with training paused, **no new v3 numbers can be
produced tonight**, so the paper's M3 headline numbers stay unresolved for now. D-01
(`61.5 % / 49.2 %` are precision values from other runs, not mAP50) remains **CONTRADICTED**
and must not be submitted as-is; it can only be fixed once the finished v3 has been evaluated.

### 4.14 Demo preparation: e2e + M5 verified, and a latent 300 s failure found & fixed (22:12-22:40)

**Backend restarted with zero code change to `part_segmenter.py`** (owner decision 2.16).
`GET /api/pipeline/health` -> **8/8 available**, `M3.model = yolo11l_parts_combined_v2`,
`M5.model = 4.0.0`. The demo therefore serves v2 exactly as decided.

#### E-01 (new, demo-critical): first pipeline run after a reboot would take 300 s and time out

First `POST /api/pipeline/run` (modules M0-M7) **did not complete** — curl hit its 300 s limit
and the server logged `[Pipeline] Timed out after 300s`. Diagnosed from the server log plus a
byte-level cache measurement rather than guessed:

1. M0 plate validation calls `pii_masker._load_ocr_reader()`, which does
   `os.environ["HOME"] = "/tmp"` (so PaddleOCR writes to `/tmp/.paddleocr`). `os.environ` is
   **process-wide**.
2. `HOME` is changed at 22:17:00; the HF request starts at 22:17:18. M5 (Depth Pro) is imported
   lazily *after* that point, so `huggingface_hub` resolves its cache to `$HOME/.cache/huggingface`
   = **`/tmp/.cache/huggingface`**, which is empty on a fresh boot.
3. Measured evidence: `/tmp/.cache/huggingface` was created at 22:17 and grew
   1,679,719,531 -> 1,907,470,073 bytes in 5 s, then stopped at a size matching the real cache
   (`~/.cache/huggingface/hub/models--apple--DepthPro-hf` = 1,904,188,908 B). So it was a
   **1.9 GB re-download**, not a deadlock — the timeout is 300 s and the download alone took
   22:17:18 -> 22:21:58.
4. `curl https://huggingface.co` returned HTTP 200 in 0.56 s, ruling out a network fault.

**Why this would have hit the demo:** I am instructed to shut this machine down when finished, so
tomorrow *is* a fresh boot, `/tmp` is wiped, and the first demo request would re-download 1.9 GB
and fail at exactly 300 s.

**Fix (deployment-level, no Python changed):** `start.sh` now exports
`HF_HOME="${HOME}/.cache/huggingface"` immediately after `PROJECT_DIR` is computed. The export is
evaluated before Python starts, so `huggingface_hub` captures it regardless of the later
`HOME=/tmp` assignment; it points at the cache that already holds Depth Pro.

**Verification is a real experiment, not an assertion:** I renamed `/tmp/.cache/huggingface` to
`/tmp/.cache/huggingface.bak_115712` *before* re-running, so any HF fetch would have to recreate
it and be visible. Result:

| measurement | before fix | after fix |
|---|---|---|
| `POST /api/pipeline/run` M0-M7 | **timed out at 300 s** | **HTTP 200, 34.354 s** |
| `/tmp/.cache/huggingface` after run | created, 1.9 GB | **does not exist** |
| HF Hub warning in log | present | absent |

The restarted server's log contains no HF warning and no download line, confirming the pinned
cache was used.

**Residual (accepted, documented):** PaddleOCR still writes to `/tmp/.paddleocr` because the code
sets `PADDLE_HOME` unconditionally. That cache is 16 MB and took 14 s to fetch, and
`_load_ocr_reader()` already degrades gracefully if OCR fails ("plate validation will trust
character contour & YOLO structure"). Accepted for the demo; a persistent Paddle path would need
a code change and is out of Phase 3's evidence-backed-edit scope for tonight.

#### Demo verification results

- **Health:** 8/8, M3 = `yolo11l_parts_combined_v2`, M5 = `4.0.0`.
- **Full e2e** `POST /api/pipeline/run?modules=M0,...,M7` on
  `datasets/QuickShare_2603162320/IMG-20260127-WA0027.jpg`: `status: success`,
  `modules_executed = [M0..M7]`, `modules_skipped = []`, `modules_failed = []`, `errors = []`,
  `total_time_ms = 34278`. Saved to `results/e2e/e2e_hfhome_check.json`.
- **M5 individual** `POST /api/modules/M5/process` on **12 raw QuickShare images** in one call:
  HTTP 200, 42.83 s total, `status: success` for **12/12**.
  36 damages found, **8 published**, 28 withheld. Saved to `results/m5_demo/m5_batch_12.json`.

**Live confirmation that measurements carry an interval and a grade** (the standing rule):

```
dent / rear_left_door: deformation_depth_mm = 19.289
                       interval_mm = [6.35, 32.22]   sigma_total_mm = 6.6
                       grade = SCREENING, published = true
                       warn: uncertainty ±12.9 mm is wider than 25% of the 19.3 mm measurement
                       warn: measured volume 1924.7 cm3 is unusually large — confirm with a panel gauge
paint_damage / front_left_door: published = false, grade = QUALITATIVE
                       "peak deviation of 5.6 mm does not exceed the 8.9 mm that depth-map noise
                        alone produces at the p99 statistic (2.58 sigma of 3.5 mm)"
```

Nothing is printed without an interval; the withheld ones say *why*. The 2.16-area ROI fix
(`len(poly) >= 3`) did not fire its bbox-fallback message on these 12 images (0 occurrences),
so the live run exercises the normal path — the 4-point-polygon path is covered by the 3
regression tests added in 4.13, not by this batch.

#### Known cosmetic issue (not a failure)

Right after start, a health request can read `M3.model = "none"` even though the log shows
`Part segmenter loaded: yolo_seg (yolo11l_parts_combined_v2)`. Cause: `PartSegmenter.__init__`
sets `self._initialized = True` **before** `_try_load_model()` runs, so a concurrent
`PartSegmenter()` returns an instance still mid-load. It settles: re-querying later returns
`yolo11l_parts_combined_v2`. No demo impact (the pipeline constructs the segmenter itself); noted
rather than papered over.

#### Test suite

`cd backend && ./venv/bin/python -m pytest tests/ -q -p no:warnings` -> **91 passed, 1 failed
in 10.13 s**. The one failure is the deliberate
`test_m3_dataset_contract.py::test_label_files_are_in_range_polygons` (58 coordinates outside
[0,1]), unchanged from before and expected to turn green only when
`prepare_m3_roboflow.py --seed 42` is re-run after training — which the owner deferred to
post-demo (2.17).

#### Deferred (not skipped)

- v3 evaluation, Fig. 4/5/11/12 regeneration, and the second paper pass — blocked on training,
  which is paused by owner decision 2.17.
- D-01 (`61.5 % / 49.2 %` are precision values from other runs) remains **CONTRADICTED** in
  `fully_revised.docx`; it cannot be corrected without finished-v3 statistics.
- Dataset-size corrections in the paper (`900 / 192` -> `2,870 / 719` + test split) are
  evidence-backed and unblocked, but held for the same second pass so the paper is edited once,
  from a fresh `fully.docx`, with a single gate verification.

### 4.15 Demo readiness: CORS, figure generation, and pre-shutdown integrity (22:40-23:00)

#### E-02 (new): the demo would have broken on any second device

`frontend/vite.config.ts` has **no proxy**, and every component builds
`API_BASE = ${location.protocol}//${location.hostname}:8000/api`. The frontend and the API are
therefore always cross-origin. Vite advertised the LAN address
(`➜ Network: http://192.168.29.126:5173/`), but `backend/.env` allowed only
`localhost`/`127.0.0.1` on 3000/5173/5174. Opening the demo from a phone or a second laptop —
origin `http://192.168.29.126:5173` — would have been rejected by CORS.

I deliberately did **not** touch `main.py`, which carries an explicit author comment rejecting
`allow_origin_regex=".*"` as insecure. Instead I used the designed mechanism (the whitelist in
`.env`) and **added** the two origins Vite actually printed. Additive only — no existing entry
was removed or rewritten.

Verified with real preflight requests, including a negative control:

| Origin | Result |
|---|---|
| `http://192.168.29.126:5173` (LAN device) | `200`, `access-control-allow-origin` echoed |
| `http://localhost:5173` (primary path) | `200`, `access-control-allow-origin` echoed |
| `https://evil.example.com` | **`400`, no allow-origin** — still denied |

So the control is relaxed for the demo LAN and demonstrably not opened to the internet.
*Assumption stated:* the demo is either on this machine (localhost, already worked) or on the
same LAN at those two addresses; if DHCP hands out a different address, add it to line 11 of
`backend/.env`.

#### Step 4 of the plan unblocked: the figure script now exists

The repo had **no** figure-generation code anywhere (only M5 scripts import matplotlib), so
`output/images/*.png` (6 Sep) could not be regenerated or audited. Created
`backend/scripts/make_figures.py` for Fig. 4, 5, 11, 12. Design rules:

- **No number is hard-coded.** The original Fig. 4 had dashed lines at 61.5 % / 49.2 %; D-01
  proved those are precision values from other runs, not mAP@50, so they are *not* baked in —
  `--ref-box` / `--ref-mask` exist but default to `None`.
- **Nothing overwrites the user's images.** Output goes to `output/images/m3_regen/`.
- **Missing input fails loudly** rather than synthesising a plot.

To supply Fig. 11/12 inputs I extended `eval_m3.py` **additively**: `per_class` now also carries
`precision`/`recall`/`f1`, and a new `confusion_matrix` block dumps the raw `(41,41)` counts
(`eval_m3.py` still emits `ap50`/`ap50_95` unchanged). Before writing the plotting code I probed
the live ultralytics object rather than guessing its attribute paths.

**Two honesty findings from actually looking at the output:**

1. **Fig. 12 semantics.** The plot initially appeared self-contradictory — `Weather Stripping`
   showed AP@50 = 0.995 but R = 0.000. `ultralytics/utils/metrics.py:877` explains it:
   `i = smooth(f1_curve.mean(0), 0.1).argmax()`, then `p, r, f1 = p_curve[:, i], ...` — all three
   are sampled at **one shared confidence index** chosen over the *mean* F1, whereas AP is
   threshold-free. The arrays are correctly class-aligned (so the x-labels are right), but the
   figure now says so in its title and carries a footnote: `P = 1.0 with R = 0` means *no
   detection at the operating confidence*, not perfect precision. Without that footnote the
   figure would have overstated precision for four classes.
2. **Fig. 11 cannot be reproduced as written.** The manuscript describes the 40 classes
   aggregated into *"8 zone-level groups"* (Front 0.82, Rear 0.79, Light 0.65 …). I searched the
   whole repo for a part -> zone mapping (`zone`, `PART_ZONE`, `ZONE_MAP`, `part_zone`, JSON/YAML,
   frontend, docs): **no such mapping exists**. Rather than invent a grouping that would not
   match the paper's own numbers, the script plots the full 40-class matrix and prints a notice.
   This is an **open contradiction between the paper and the codebase** — added to the deferred
   list below.

Smoke-tested end-to-end on real data and visually inspected all four PNGs:

| fig | input | result |
|---|---|---|
| 4 | `yolo11l_parts_combined_v3/results.csv` (38 epochs) | box → 0.349, mask → 0.303, no invented reference lines |
| 5 | same `results.csv` | 4 loss curves, `int(ep[-1])` = 38 in the title |
| 11 | new eval JSON, (41,41) matrix | row-normalized, 40 classes + background |
| 12 | new eval JSON | 40 classes, P/R/F1 sorted by F1 |

Eval used a **new path** (`eval_fig_smoke_v2_val.json`, labelled *"FIGURE SMOKE TEST only - not a
paper number"*); the baseline JSON was never overwritten. It reproduces v2 on val at mask mAP50
**0.39948** / box **0.45004** (719 images), consistent with the 0.398277 test baseline — a useful
cross-check that the extended script did not perturb the metrics.

#### Frontend

`npm run dev` starts clean: Vite 7.3.1 ready in 366 ms, `GET /` → **HTTP 200 in 35 ms**, title
`InsurAI — Module Testing Dashboard`, bound to `0.0.0.0:5173`.

#### Pre-shutdown integrity check (everything the next session depends on)

| artefact | state |
|---|---|
| `yolo11l_parts_combined_v3/weights/last.pt` | `epoch=37`, `fitness=0.33607`, mtime 22:06:34 — **unchanged** |
| `v3/results.csv` | 38 rows, last epoch 38 — **unchanged** |
| `eval_baseline_combined_v2_test.json` | 17:15, `0.398277 / 0.214942` — **unchanged** |
| `yolo11l_parts_combined_v2/weights/best.pt` | 2026-07-09, 55,874,977 B — **untouched** |
| `backend/datasets/roboflow_raw/*.zip` | exactly **5** — no new zips |
| `part_segmenter.py` | not edited (owner decision 2.16) |
| test suite | **91 passed, 1 failed** (expected: 58-polygon contract test) |
| `docx_paper.py verify` | see final gate run below |

Incidental note: ultralytics wrote default plot output to a repo-root `runs/segment/val{,-2,-3,-4}`
(22 MB, all dated today, gitignored, referenced by nothing). Left in place — regenerable, and
22 MB does not justify a deletion.

#### Deferred — explicitly not skipped

- v3 → epoch 80, `eval_m3.py` on val+test vs `0.398277 / 0.214942`, paper second pass: blocked by
  owner decision 2.17 (pause until after the demo).
- **D-01** stays **CONTRADICTED** (`61.5 % / 49.2 %` are precision values, not mAP@50); Fig. 4's
  dashed reference lines therefore stay absent.
- **Fig. 11's 8-zone aggregation**: part -> zone mapping absent from the repo — paper/codebase
  contradiction, needs a decision (either recover the mapping or reword the caption).
- Dataset-size corrections in the paper (`900 / 192` -> `2,870 / 719` + 900-image test split):
  evidence-backed and unblocked, held for the single second pass.
- PaddleOCR still writes to `/tmp/.paddleocr` (code sets `PADDLE_HOME`); 16 MB / 14 s, degrades
  gracefully. Needs a code change — outside tonight's evidence-backed scope.

### 2.18 Correction to 2.17: the background watcher does NOT self-terminate

2.17 claimed *"The background watcher shell that was polling
`pgrep -f train_m3_v3_autoresume.py` exits on its own once the wrapper is gone (its loop
condition becomes false)."* **That was wrong and is retracted here.**

The watcher's own command line contains the literal string `train_m3_v3_autoresume.py`, and
`pgrep -f` matches *other* processes' command lines — including the watcher's parent shell. So
`pgrep` always matched the watcher itself, the loop condition was never false, and the watcher
would have polled every 60 s forever. It was found still running at 23:00 and killed (PID 102700).

Separately, a shutdown check of mine reported *"TRAINING RUNNING - ABORT"* for the same reason:
the check's own pattern appeared in its own command line. It was a **false positive**, disproved
by three independent methods that cannot self-match:

- `nvidia-smi --query-compute-apps` → only Brave (168 MiB); a live trainer would hold ~4 GB and
  the GPU would not sit at 467 MiB / 7 %.
- `ps -eo pid,cmd` → only `proton.vpn.daemon` and `unattended-upgrades`; no torch/ultralytics.
- direct `/proc/*/cmdline` scan → no trainer, no wrapper.

Lesson recorded because it already cost one mistaken `pkill` earlier tonight: **a pattern taken
from the command being run matches that command.** Use a bracket (`pgrep -f 'train_m3[v]3'`), a
`/proc` scan, or a resource check instead.

### 4.16 E-01 fix validated on a genuine fresh boot (2026-10-01 23:35)

The user rebooted the system (boot 23:06:27), which is the exact condition E-01 was about:
`/tmp` wiped, so the pre-fix code would have re-downloaded Depth Pro. This converts the fix from
"verified in-session by moving the cache aside" into **verified against a real reboot**.

**State after reboot, before touching anything:**

- `/tmp/.cache/huggingface` **gone**, `/tmp/.paddleocr` **gone** — confirming `/tmp` was cleared.
- Persistent cache intact: `~/.cache/huggingface/hub/models--apple--DepthPro-hf` = 1.8 GB.
- v3 resume point intact: `last.pt` `epoch=37`, `fitness=0.33607`, `results.csv` 38 rows.
- Baseline JSON still 17:15 with `0.398277 / 0.214942`; v2 weights still 2026-07-09; 5 zips.
- No run dir written since 22:06 (v3) / 22:50 (my figure eval) — the `train_m3_v3.py` shell that
  the reboot cancelled **wrote nothing**, so it caused no damage.

**Result (backend launched with `HF_HOME` exported, exactly as `start.sh` now does):**

| measurement | pre-fix (first boot) | post-fix (real reboot) |
|---|---|---|
| `/tmp` HF cache before run | absent | absent |
| `POST /api/pipeline/run` M0-M7 | **timed out at 300 s** | **HTTP 200, 43.764 s** |
| `/tmp/.cache/huggingface` after | created, 1.9 GB | **still absent** |
| HF lines in server log | warning + download | **0** |
| timeouts/errors in log | 1 | **0** |
| Paddle downloads | 3 (~14 s) | 3 (~16 MB) — accepted residual |

Response detail: `status: success`, `modules_executed = [M0..M7]`, `skipped/failed/errors` all
empty, `total_time_ms = 43695`, M5 `success / 4.0.0 / depthpro` with 5 damages (0 published —
the same `IMG-20260127-WA0027.jpg` whose 5 damages are correctly withheld by the reference-spread
gate, identical to the pre-reboot run, so no behavioural change).

Health 8/8, `M3.model = yolo11l_parts_combined_v2` (the startup-race `none` settled as recorded
in 4.14), `M5.model = 4.0.0`.

**Conclusion:** the demo path is safe across a reboot with no network dependency on HuggingFace.
Paddle still re-downloads 16 MB on a cold `/tmp` — documented and accepted (it degrades
gracefully); making it persistent needs a `PADDLE_HOME` code change.

### 4.17 Third reboot, both 404s closed, M5 section rebuilt (2026-10-02 13:27–14:00)

**Third reboot of this phase.** Boot `2026-10-02 13:27`; its signature was the cancellation of the
running server shell plus an emptied `/tmp/opencode`. As in 4.16, `/tmp` was wiped, so
`/tmp/opencode/roboflow_key.env` is **still absent** — re-create it (mode 600) before any v4
download. Every probe script and screenshot in `/tmp/opencode` was lost again, so evidence is now
written to `results/frontend_verify/` instead.

**Both services were down after the boot and were restarted with `start.sh`'s exact commands:**

- backend: `uvicorn app.main:app --reload --reload-dir app --port 8000 --host 0.0.0.0`, `HF_HOME` exported
- frontend: `npm run dev -- --host 0.0.0.0 --port 5173`

Both answered within 10 s. Re-checked routes: `/health` 200, `/api/health` 200,
`/api/pipeline/health` 200 (0.095 s, 8/8, `M3.model = yolo11l_parts_combined_v2`), `/` 200,
`/favicon.ico` 200 `image/x-icon`, `/favicon.svg` 200 `image/svg+xml`.

**Training pause survived the boot:** `weights/last.pt` mtime `2026-10-01 22:06:34`, `results.csv`
mtime `22:06:33`, 39 lines = header + 38 epochs (0..37) — byte-identical state to 4.15. No trainer
in `ps`; `nvidia-smi` shows only Brave. No v3 number was produced and none is reported.

#### The two 404s

The CDP probe (`results/frontend_verify/m5_shot.py`) recorded **every**
`Network.responseReceived` for the idle page load *and* for a complete M0–M7 pipeline run. The
only HTTP >= 400 anywhere in the app was **`GET /favicon.ico`**. Zero JS exceptions, zero console
errors, zero broken images. Bare `GET /health` had 215 historical hits but no live in-repo caller
— fixed anyway rather than left as a known dead route.

| 404 | fix | mechanism |
|---|---|---|
| `/favicon.ico` | `frontend/public/favicon.{ico,png,svg}` + three `<link rel="icon">` in `index.html` | new `public/` directory; Vite serves it statically |
| bare `/health` | `backend/app/main.py:39` | `app.include_router(health.router, tags=["Health"])` at root *in addition to* the `/api` prefix — **one handler, two paths, so the two can never drift** |

After: `/health` returns 200 `{"status":"healthy",...,"p0_locks_enforced":true}`; `/api/health`
unchanged; all three favicons 200.

#### M5 section rebuilt as its own component

The inline 249-line M5 block inside `PipelineTestMode.tsx` is now
`frontend/src/components/M5PipelineSection.tsx` (~570 lines). `PipelineTestMode` 888 → ~670
lines and still owns the card, the `PipelineResult` interface and the other module sections.

Every change below is **presentation only** — no measurement was added, removed, rounded or
re-derived, and withheld values stay withheld.

- **Part name resolved through a fallback chain.** `analyses[].part_name` is garbage
  (`"Damage Scratch"`, `"vehicle_body"`), so the label comes from
  `per_damage[].part` → `damages[].part` → `analyses[].part_name`. The card now prints `door`
  instead of the literal `Damage Scratch`.
- **Region labels are HTML chips in % coordinates, not SVG `<text>`.** SVG text scaled down with
  the image and became unreadable; chips hold a constant 11.5 px (measured: 3 labels, 11.5 px).
  Bounding boxes are in the 1200x1600 depth frame while the redacted original is 640x853 — same
  aspect, so % coordinates are exact for both.
- **Colormap orientation verified against the source, not assumed.**
  `modules/m5_depth/depth_estimator.py::_create_depth_visualization` (L1061) maps metric Z
  (`depth_map`, L296/L347) through the frame's 5th–95th percentile, then INFERNO: **dark = near,
  bright = far**. So the `NEAR -> FAR` legend is correct, and the caption
  *“relative depth - min-max normalised to this frame (5th-95th pct) - metric range not
  published”* is what keeps it honest: normalization discards the absolute range, which is why
  there are deliberately **no metre ticks**.
- **`depth_total` excluded from the stage bars** — it is a subtotal of `depth` + `correlate`, and
  charting it would double count.
- **`RISK_COLORS` deleted** (dead, and it referenced CSS variables that never existed). Worse,
  `--success` / `--warning` / `--error` were **never defined** in `:root`, so `SEVERITY_COLORS`
  had been rendering colourless on the M0/M4 cards; added as plain hex so `${color}22` still parses.
- The panel title **“3D Damage Measurement”** was restored after the first pass dropped it: the
  honesty test asserts on that string, and a titled panel is better UI anyway.

#### Measured result (headless Chrome, one full pipeline run, `results/frontend_verify/`)

| metric | before | after |
|---|---:|---:|
| M5 card height | 4528 px | **1574 px** |
| letterbox (stage minus image, horizontal) | 870 px | **2 px** (= the 1 px border x2) |
| stage / image | — | 426x567 / 424x565, natural 1200x1600 |
| summary panel | 2 rows | **1 row**, 5 cells + title, h 183 |
| viewer columns | — | `452.078px 519.922px` |
| region-label font | scaled with image | **11.5 px**, 3 labels |
| wipe PHOTO/DEPTH tags | collided with labels at frame top | bottom of frame, `tagLabelOverlap: false` |
| `HTTP >= 400` | `/favicon.ico` | **`[]`** |
| JS exceptions | 0 | **`[]`** |
| console errors | 0 | **`[]`** |

Tab probe on the same run: `activeTab: "Depth Map", tags 0` -> click ->
`activeTab: "Photo ↔ Depth", tags 2` — the wipe tab really switches, and the earlier screenshot
that appeared to show the wrong tab was a capture-ordering artefact (the PNG is now taken *after*
the state that was measured).

A separate fresh-load probe (`load_check.py`, hard `Page.reload` with `ignoreCache: true`) reports
`mounted: True` with `HTTP>=400 / JS exceptions / console errors / log errors` all `[]`.

**One transient console error is reported here rather than hidden:** the run immediately after the
heading edit logged `[vite] Failed to reload /src/components/M5PipelineSection.tsx`. The two JSX
edits that add the title were ~30 s apart, and Vite transformed the half-open file in between.
`npm run build` run *after both edits* passed (`index-*.js` 298.11 kB, 1.34 s), the same probe run
rendered the finished card, and the subsequent fresh-load probe is clean — so it is an artefact of
editing while the dev server watched, not a defect that ships.

#### Gates re-run after the backend + frontend edits

- `cd backend && ./venv/bin/python -m pytest tests/ -q -p no:warnings` → **91 passed, 1 failed**.
  The one failure is the deliberate `test_label_files_are_in_range_polygons` (58 out-of-range
  polygons; B4 is fixed in the script but not applied to disk until training finishes).
  Identical to 4.15 — the refactor introduced no regression.
- The refactor moved M5 rendering out of `PipelineTestMode.tsx`, which broke
  `test_pipeline_card_shows_grade_and_interval_and_hides_unpublished`. It was **re-pointed, not
  weakened**: it now reads both files, still asserts `published ?`, and *additionally* asserts the
  em-dash branch (`'—'`) and the string `no 95% interval published`. Its
  `3D Damage Measurement` assertion is unchanged (the heading was restored in the UI instead).
- Paper gate re-run: `docx_paper.py --doc fully_revised.docx verify` → **GATE: PASS
  (M5 mentions = 0)**; overclaim sweep all 0 except the deliberate `compliance` x 5.

Evidence persisted in `results/frontend_verify/`: `20_m5_depthmap.png`, `21_m5_wipe.png`,
`22_viewport.png`, `report.json`, `load_check.json`, and both probe scripts (`m5_shot.py`,
`load_check.py`) so they survive the next reboot.

**Addendum to 4.17 — service ownership (2026-10-02 14:12).** The two background servers I started
after the 13:27 boot were killed by SIGKILL (exit 137); both shells reported `Killed`, the vite one
after an `hmr update /src/index.css` at 13:48:16 and the backend one after its last request at
13:56. The owner then re-ran `./start.sh` on pts/1, which at 14:11 started the canonical pair:

- `bash ./start.sh` (pts/1, pid 17009) -> uvicorn pid 17031 (8000, `--reload --reload-dir app`)
  -> vite pid 17060 (5173)

`HF_HOME` is present in pid 17031's environment, so the E-01 cache pin applies to this instance.
Re-verified against the owner's instance, not mine: `/health` 200 in 1.1 ms, `/api/health` 200,
`/api/pipeline/health` 200 in 72 ms with `modules_available: 8 / modules_total: 8`, `/` 200,
`/favicon.ico` 200 `image/x-icon`, `/favicon.svg` 200, `/favicon.png` 200. Exactly one uvicorn and
one vite exist (single-instance confirmed with a `ps` filter — note that an unfiltered
`grep -c uvicorn app.main` reports 3 because the pattern self-matches, the 2.17 trap).

The vite log also supplies the primary evidence for the transient error described above:

```
1:47:30 PM [vite] Internal server error: M5PipelineSection.tsx: Unterminated JSX contents. (602:10)
1:47:53 PM [vite] (client) hmr update /src/components/M5PipelineSection.tsx
```

i.e. Vite failed on the half-open file at 13:47:30 and successfully transformed the same file
23 s later once the closing `</div>` landed — matching the two-edit sequence exactly, so the
"artefact of editing" attribution in 4.17 is confirmed by the server log rather than inferred.

---

## 4.18 Owner decisions (2026-10-02) and the root cause of "Regions Measured 0/3, 0/5"

### .1 Decision — take the damage classes out of M3 and restart v3 from scratch (task **T-01**)

**Request:** *"we dont need any class telling about damage in the m3 dataset, that is completely
wrong … we will re start the m3 v3 training removing all the classes / labels related to damages
… add those 1143 extra images … forget about the current progress … start training after todays
demo."*

Measured against the prepared dataset before agreeing a plan (`data.yaml`, `labels/*`):

```
nc = 40   damage classes (indexes 6-10): Damage Crack, Damage Dent, Damage Missing,
          Damage Scratch, Damage Shatter              -> 35 classes would remain
images: 3,770   instances: 25,267
images containing >= 1 damage-class label: 444
images that become label-empty if those classes are removed: 99
damage-class instances: Crack 151 · Dent 207 · Missing 194 · Scratch 96 · Shatter 191 = 839
```

This **supersedes** the earlier "all 40 IRDAI classes must be kept, none dropped" constraint, for
M3 only, on the owner's explicit instruction; the constraint remains recorded against everything
already published. It also does *not* authorize dropping the classes from M4's damage vocabulary
— only from M3's *part* label space. Recorded as **T-01** in `docs/issue_register.md` §D with the
full seven-step plan (regenerate `UNIFIED_CLASSES` 40 -> 35 and its assert, drop the classes,
export the expansion to a staging path **outside** the repo, re-run the prepare script with
seed 42 so the B4 polygon fix lands in the same pass, restart with `--fresh`, assert `nc = 35` in
`args.yaml`, confirm `last.pt` auto-resume still works).

**Discrepancy flagged, not silently resolved:** the owner said **1,143** extra images; the only
measurement on file says **+1,449** (`work_log` 2.15, 2026-10-01 21:26: project total 3,518 −
2,069 in the v2 export, all annotated). Both cannot be right and neither is re-checkable until
the export runs, so the rule written into T-01 is: **the count the export reports on the day is
the one that goes in the log.** No number is written into the paper or the training config from
either figure before then.

### .2 Decision — a deep-research pass on M4 after training completes (task **T-02**)

**Request:** *"fix and improve the m4 module to properly identify damaged regions … configure
this model to be accurate, and detect proper damage ROI regions for M5 module and separately as
well … run a deep research and fix the m4 module as well after the m3 v3 training is completed."*

Recorded as **T-02**. It is deliberately sequenced *after* T-01's training, and the sweep evidence
that motivates it is already in hand: 252 detections over 88 successful images; M4 reporting
`Damages: 5 | Severity: MODERATE (0.55)` on an image where all five magnitudes are then withheld;
and M5's dominant failure being the geometry of the ROI M4 hands downstream. Scope locked to:
research pass -> instrument the ROI geometry M4 emits (area fraction, part-mask IoU, the ring
spread it produces) -> re-configure thresholds from those measurements -> validate standalone
*and* in the pipeline with a saved JSON. **No M4 accuracy/threshold edits before then**; only
correctness fixes (§.6) are in scope for today.

### .3 Baseline: full end-to-end sweep over the 99 QuickShare images

`backend/scripts/run_e2e_batch.py datasets/QuickShare_2603162320 --out results/e2e/batch`,
fixed first so that it reads M5 from the payload's top-level `depth_estimation` (it had been
looking in a `modules[]` list that this API does not produce, which is why the smoke run
reported `m5_present: 0`).

Evidence: `results/e2e/batch_summary.json` + `.csv` + 99 per-image JSONs, archived before any
change as `batch_summary_baseline_roi_bug.{json,csv}`.

```
images 99   success 88   failed 11 (hard M5 exception)   wall 838.3 s
damages_total 252   measured_total 50   published_rows_total 50
images with >= 1 published magnitude: 33/99      images with 0 measured: 54
risk class: NO_INTERNAL_DAMAGE 75 · INTERNAL_DAMAGE_DETECTED 12 · UNKNOWN 1
```

First-warning histogram, categorised (78 distinct strings):

| n | cause |
|---|---|
| 48 | **reference ring crosses a depth discontinuity** — `reference region spans 40 cm … 2012 cm (ceiling 40 cm)` |
| 9 | deformation above the 100 mm plausibility ceiling |
| 8 | volume above the 500 cm³ reference |
| 8 | signal below the noise floor |
| 7 | M3 part mask missing/misaligned |
| 5 | uncertainty interval wider than 25 % of the measurement |
| 2 | reference ring < 30 px |

### .4 Root cause found: `polygon_mask` classified a polygon by `ndim` alone

The 11 hard failures all carried the identical message,
`M5: setting an array element with a sequence … detected shape was (3,) + inhomogeneous part`.
Reproduced off the GPU by stubbing only the depth stage
(`backend/scripts/debug_m5_crash.py --json … --synthetic`, which runs Stages C-G for real on a
synthetic metric plane) — full traceback, verbatim:

```
File "backend/app/services/depth_estimator.py", line 285, in _run_pipeline
    part_mask = build_part_mask((h, w), parts, item.get("part_name", ""))
File "backend/app/services/roi.py", line 273, in build_part_mask
    contour = polygon_mask((h, w), poly) if poly and len(poly) >= 3 else None
File "backend/app/services/roi.py", line 69, in polygon_mask
    pts = np.asarray(polygon, dtype=np.float64)
ValueError: setting an array element with a sequence. … shape was (3,) + inhomogeneous part.
```

Three defects, one origin. M3 nests its contours one level deeper than M4
(`[[[x, y], …]]`, and several of them with **different lengths** when a part has holes), while
M4 emits a flat point list:

1. **Crash (11/99).** Ragged contours cannot be stacked by numpy, so `np.asarray` raised *out of
   the ROI builder*, killing the whole M5 stage. Probed across the sweep payloads: **100 ragged
   part polygons**, present in passing and failing images alike — which is why the failure looked
   arbitrary.
2. **Silent, and the cause of every `0/3` and `0/5` (48/88).** A *single* nested contour has
   shape `(1, N, 2)`, which matched neither the `ndim == 1` nor the `shape[1] == 1` branch, so
   `polygon_mask` returned an **all-zero mask** — no error, no warning. `build_part_mask` then
   always took its bounding-box fallback (its `len(poly) >= 3` gate also rejected 1- and 2-
   contour parts outright), so `ring &= part_mask` was intersecting the ring with a *rectangle*.
   A door's rectangle contains glass, the far side of the car and the ground, which is exactly
   the 40 cm–20 m spread the gate is built to refuse. The safety gate was correct; its input was
   not.
3. Both are fixed in `modules/m5_depth/roi.py`: a `_as_contours()` normaliser (flat, point-list,
   `(N,1,2)`, `(1,N,2)`, `(K,N,2)` and ragged multi-contour, recursion for the ragged case), a
   `polygon_point_count()` helper so the `>= 3` gates count **points** rather than list entries,
   and `polygon_mask` filling every contour.

### .5 Root cause found: the depth colormap was normalised to the whole frame

Owner report: *"shows no depth in the region … the color of the region is almost same everywhere
where the actual damage is."* Measured on the 49 depth PNGs in `backend/storage/m5_outputs/`:

```
dark half (where the vehicle sits): min 0 max 34 of 255  ·  ~31 distinct values  ·  std ~11
```

i.e. the vehicle and all its damage occupied **~13 % of the colormap**, because
`_create_depth_visualization` normalised on the frame's 5th–95th percentile and the background
owns that range. A 6 cm dent over a 5 m frame span changes the output by ~3 grey levels — one
flat colour over a clearly crushed panel. Fixed in `modules/m5_depth/depth_estimator.py`:
`_depth_color_range()` now spans the **near field** (5th–50th percentile, where the subject
vehicle is), with a fallback to the old range for a near-degenerate depth map, one range shared
by the depth map *and* the contour map, and a fallback if a caller omits it. Only colour mapping
changes — the depth array and every measurement taken from it are untouched. The frontend legend
(`M5PipelineSection.tsx`) now says *"colour spans the near field (5th–50th pct of depth) · metric
range not published"*; no metre ticks, because the normalisation still discards absolute range.

### .6 Root cause found: damage classes were being published as vehicle *parts*

`"Damage Missing"`, and the `vehicle_body` fallback, come from M3's 40-class label space: five of
its classes are damage types, and M4 took the highest-overlapping M3 segment as `part_name`
regardless. Beyond the nonsense label, it is functionally wrong — M5 looks `part_name` up in
`build_part_mask` to hold its reference ring on the **undamaged** panel, so a damage label ties
the "undamaged reference" to the damaged blob. Fixed in `modules/m4_damage/service.py`:
`DAMAGE_CLASS_LABELS` guards both the candidate list and the final assignment, preferring a real
part and falling back to the part implied by the damage class itself. (Dataset-side removal of
those classes is the separate T-01.)

### .7 `/v1/models` 404 — caller never identified, endpoint added anyway

Investigation, all negative: no file in the repo requests that path (grep over
`.py/.ts/.tsx/.js/.html/.env/.sh`, excluding `node_modules`/`venv`); no OpenCode or provider
config points at `127.0.0.1:8000` (`opencode.json`, `cli.json`, `service.json`, `settings.json`,
project config — absent); a decoy HTTP server held open on port **8001** for 75 s received **zero**
requests, so nothing is scanning local ports; live `ss` sampling over 105 s in two windows
(established + time-wait) saw only this machine's own batch script and two idle keep-alive
sockets from `opencode`, and a later 45 s window saw no connections at all. Sibling finding: the
SIGKILLs of 4.17's background servers are explained by `start.sh:123-124`
(`fuser -k 8000/tcp`, `fuser -k 5173/tcp`) — benign, script-intended behaviour.

Since the path is a de-facto standard and the caller is unidentified, the route was added
(`backend/app/main.py`, `GET /v1/models`) returning `{"object":"list","data":[]}` — an **empty**
list on purpose: this service exposes no OpenAI-compatible inference, so an SDK that discovers it
finds zero models and moves on rather than adopting the claim pipeline as a model provider.
Verified `200 {"object":"list","data":[]}` in 1.9 ms; `/health`, `/api/health` and
`/api/pipeline/health` all still 200. *Assumption logged:* the 404 noise is stopped regardless of
who the caller is; the caller's identity remains unknown and is not claimed to be found.

### .8 Fixes, tests

Changed: `modules/m5_depth/roi.py` (contour normaliser + point-count gates),
`modules/m5_depth/depth_estimator.py` (near-field colour range, shared by both depth images),
`modules/m4_damage/service.py` (damage-class guard), `backend/app/main.py` (`/v1/models`),
`frontend/src/components/M5PipelineSection.tsx` (legend text), plus two new scripts
(`debug_m5_crash.py`, `run_modules_standalone.py`).

New tests, all failing before the fixes: `test_m5_roi_polygons.py` (8 — nested contour
rasterises, ragged contour does not raise, M4 flat list unchanged, point-count sees through
nesting, part mask prefers contour over bbox, 2-contour part not dropped, nested damage polygon
accepted) and `test_m5_depth_visualization.py` (3 — near-field range excludes the background,
the dent gains > 3× the grey levels, both depth images share one range), and
`test_m4_part_attribution.py` (2 — the guard equals the dataset's damage classes; the 40-class
label list is untouched by the guard).

`cd backend && ./venv/bin/python -m pytest tests/ -q -p no:warnings` →
**104 passed, 1 failed**, the failure being the pre-existing deliberate
`test_label_files_are_in_range_polygons` (58 out-of-range polygons, B4 — fixed *in the prepare
script*, not yet applied to disk, rebuild deferred until training finishes). Unchanged from the
91/1 baseline by exactly the 13 new tests.

### .9 Second full sweep after the 4.18 fixes (measured 2026-10-07, on the 40-class dataset)

Sources: `results/e2e/batch_summary.json` (post-fix) against the archived
`results/e2e/batch_summary_baseline_roi_bug.json` — same 99 images, both written by
`backend/scripts/run_e2e_batch.py` through `POST /api/pipeline/run`. The withhold histogram in
those files has ~90 near-duplicate keys (every warning carries its own numbers), so a new
reproducible aggregation was added: `backend/scripts/summarize_e2e_withholds.py` →
`results/e2e/withhold_categories.batch_summary.json` and
`results/e2e/withhold_categories.batch_summary_baseline_roi_bug.json`.

| | baseline (4.18) | post-fix |
|---|---|---|
| success | 88 / 99 | **99 / 99** |
| M5 present | 88 | 99 |
| damages seen | 252 | 286 |
| damages measured | 50 | 56 |
| published rows | 50 | 56 |
| images with 0 measured | 54 | **58** |
| wall time | 838.3 s | 472.0 s |
| risk: internal damage | 12 | 19 |
| risk: none | 75 | 79 |

First-warning category, one per image:

| category | baseline | post-fix |
|---|---|---|
| reference ring spans > 40 cm of depth | **48** | **48** |
| volume implausible vs reference | 8 | 13 |
| deformation above the 100 mm ceiling | 9 | 11 |
| damage not inside its M3 part mask | 7 | 10 |
| peak not above the depth-noise floor | 8 | 7 |
| uncertainty wider than 25 % of the value | 5 | 6 |
| reference ring < 30 px | 2 | 3 |
| no damage regions supplied | 1 | 1 |

**The awkward part is left in:** the `roi.py` fix converted all 11 crashes into successes
(88 → 99) and wall time nearly halved — cause of the speed-up *not* established (no
failed-request retries and warm model caches are plausible; not measured) — but the dominant
withhold cause **did not move at all: 48 images, identical to the baseline.**

And zero-measured images went *up*, 54 → 58. Decomposed from the two JSONs rather than guessed:
13 images newly at zero, 9 no longer at zero. Of the 13, **9 were the baseline's crashes**
(`WA0024, 0026, 0031, 0041, 0043, 0045, 0061, 0081, 0086`) — they now execute and are withheld
at M5 — and **4 regressed from 1 published measurement to 0**
(`WA0052, 0057, 0091, 0099`). For those 4 the *first* warning text is the same category in both
runs, so the blocking reason cannot be read off the first warning; diagnosing them is part of
the same follow-up, not something this sweep claims to explain.

Conclusion carried forward: the rectangular bbox-fallback ring is gone, but the **contour** ring
still fails its own 40 cm gate on 48 images, so the diagnosis starts in
`_fit_reference_surface_ring` (`modules/m5_depth/metric_volume_engine.py`). This remains the
top open blocker for published magnitudes (56 of 286 damages published).

---

## 4.19 T-01 executed: 35-class label space, merged expansion, fresh v3 training (2026-10-07)

Owner decision (2026-10-02, `docs/issue_register.md` §D T-01): M3's label space must contain no
damage-telling class → 40 → **35**, the expanded Roboflow images in the *same* run, restart from
scratch. Training was gated on the demo; the demo finished, so this entry runs it end to end.

### .1 Preconditions after the 17:08:45 reboot

No training process, no listeners on :8000/:5173, GPU idle (445 MiB / 6144 MiB), 175 GB free.
Old v3 weights untouched: `last.pt` 2026-10-01 22:06, `best.pt` 21:41, `results.csv` ending at
epoch 38. `backend/datasets/roboflow_raw/*.zip` still holds the five byte-exact 2026-10-01
archives (1.18 GB, 6,461 images).

**Blocked and unblocked:** the reboot had wiped `/tmp/opencode/roboflow_key.env`, and the
expansion was never downloaded, so T-01 could not start. Asked the owner; the key was supplied
and written back to that path with mode 600. The value is never printed or written to any repo
file — the export log records only the fingerprint `GRg…qb (len 20)`.

### .2 Expansion export — new script `backend/scripts/export_m3_expansion.py`

Measured today, not assumed:

```
project images (API today) : 3711   (unannotated 0)
versions                   : v2 = 2069 (2026-10-01 10:26), v3 = 3711 (2026-10-07 15:03)
zip                        : ~/roboflow_expansion/my-first-project-hqtaq_v3_yolov8.zip
                             714,518,273 bytes; 3711 images / 3713 label files / 76 empty
                             splits test, train, valid; testzip -> clean
overlap with the v2 export on disk: 2069 shared, 1642 new, 0 lost  -> supersedes it
```

`generate_version({"preprocessing": {}, "augmentation": {}})` matched v2's own settings
(v2 records empty preprocessing/augmentation), so images and labels are compared like for like.
Generation succeeded — the `INSUFFICIENT_CREDITS` wall of Phase 0 (2026-09-30) no longer applies.
Evidence: `results/m3_expansion/export_report.json`, `results/m3_expansion/download.log`.

**The 1,143 / 1,449 discrepancy is resolved by three dated snapshots, not by picking one:**

| figure | when | basis |
|---|---|---|
| 1,143 extra | 2026-10-02 | owner's statement |
| +1,449 | 2026-10-01 21:26 | `work_log` 2.15: project total 3,518 − exported 2,069 |
| **+1,642** | 2026-10-07 20:41 | today's export: 3,711 − 2,069 |

The project kept growing between statements. Per T-01 the count the export reports on the day
wins: **+1,642 images, 3,711 total in that project.**

### .3 Safety — renamed, never deleted

* run dir → `backend/runs/part_segmentation/yolo11l_parts_combined_v3_40cls_epoch38_archived_2026-10-07`
  (1.3 GB, complete through epoch 38)
* dataset → `backend/datasets/prepared/m3_roboflow_40cls_archived_2026-10-07` (1.1 GB,
  `manifest.json` + `data.yaml` kept — this is the record of what the 40-class build actually was)
* earlier backups untouched: branch `cleanup/retrain-m3`, tag `backup/pre-phase1-2026-09-30`,
  `full_backup_2026-09-30.tar`

*Evidence gap logged, not hidden:* `backend/scripts/prepare_m3_roboflow.py` is **untracked**
(`git status` → `??`), so superseding the 40-class version in place left no git copy of it. Its
behaviour is pinned instead by the archived manifest above. Recommendation for the owner: commit
before the next edit — the working tree still carries Phase 1–3 and today's changes uncommitted
(HEAD `332c2259daf0a743ff27df6d31edfada16721016`, "docs updated with cnn experiment improvements v2").

### .4 The 35-class rebuild — `prepare_m3_roboflow.py`

```
backend/venv/bin/python -u scripts/prepare_m3_roboflow.py --seed 42 \
    --extra-dir ~/roboflow_expansion --skip-zip my-first-project-hqtaq_v2.zip
```

`--extra-dir` is new and required: `roboflow_raw/` must keep holding exactly the five archives a
finished run was measured on (`work_log` 2.15), so the expansion is staged outside the repo.
`--skip-zip` drops the superseded v2 export — legitimate only because the export proved
`0 stems lost`, and both facts are recorded in the manifest (`zip_inputs`, `zip_inputs_skipped`).

Code changes: `UNIFIED_CLASSES` 40 → 35 with `NC = len(...)` replacing every literal `40`;
`DAMAGE_CLASSES_REMOVED`; `resolve_class` gained the `damage-class` reason; per-instance
`retired_damage_class::<name>` counters; `count_damage_labels()`; and the empty-label drop now
records **why** each file was empty (`never_annotated` / `damage_only` / `retired_other`).
New manifest block `label_space` records nc, the rule, the removed classes and how many instances
each removal took. `train_m3_v3.py` no longer prints a hardcoded `nc=40` — it reads the manifest.

Build, measured from `prepared/m3_roboflow/manifest.json` against the archived 40-class manifest:

| | 40-class (archived) | **35-class (new)** |
|---|---|---|
| unique photographs | 5,541 | 7,183 |
| raw candidates | 8,560 | 10,202 |
| images written | 4,489 | **6,016** |
| train / val / test | 2,870 / 719 / 900 | **3,848 / 963 / 1,205** |
| empty-label images dropped | 1,052 | 1,167 (1,070 never-annotated + **97 damage-only**) |
| damage-class instances | **983** | **0** |
| classes | 40 | 35, present in train *and* val *and* test (35/35) |

Seed 42 and the 64/16/20 ratios unchanged, so this is the same deterministic split procedure on a
bigger corpus. The issue register's T-01 estimate (839 damage instances, ~99 images would go
empty) was measured differently; the prepared-set figures above are the ones that shipped —
983 instances and exactly **97** images whose labels became empty *solely* because they held
nothing but damage classes.

*Assumption, reversing an earlier one:* those 97 are dropped, not kept as negatives. Earlier I
planned to keep them; the script's own reasoning settles it — an image whose only annotations
were damage labels still shows a whole car whose parts are unannotated, so it would supervise
"background" over real parts, exactly the hazard documented for the skipped video frames. They
are listed with their reason in `removed_empty_labels.txt`.

Coverage by source, straight from the build log — retired as non-parts: `Roof` 2,349 + 118,
damage classes 874 (`train-6weqq_v1`) + 228 (`train-hckpa_v2`) + 143 (`labeled_garage`), plus
`Curtain Airbags- Roof` 17, `Front Radar Sensor` 9, `frr` 1, `Headlight Washer Jets` 1,
`ADAS Windshield Camera` 1. Alias `ac → AC Condenser` merged 47 instances. Two rare-class split
repairs. Rarest classes now: Plug in Hybrid Electric Vehicle 3, Warning Triangle Holder 10,
Catalytic Converter 15, Cooling Fan Assembly 38 — the first is thin enough that a split move can
make it vanish; flagged, not smoothed over.

### .5 Tests: 106 passed, 0 failed

`cd backend && ./venv/bin/python -m pytest tests/ -q -p no:warnings` → **106 passed in 13.31 s**.

Two things changed since 4.18's 104/1:

* the deliberate B4 failure is **gone** — `test_label_files_are_in_range_polygons` passed,
  because the rebuild applied the prepare script's polygon-clipping fix (the 58 out-of-range
  corners no longer exist on disk);
* the contract that 4.18's tests enforced was itself superseded, so it was *rewritten, not
  weakened*: `EXPECTED_NC` 40 → 35, the literal class list updated, and a new
  `test_damage_classes_are_absent_from_the_label_space` asserts nc, the names, the manifest's
  `label_space`, and every label index < 35. `test_m4_part_attribution` now skips with a
  "stale pre-T-01 build" message instead of asserting the old rule. The legacy
  `prepare_m3_datasets.py` test keeps pinning 40 because it pins the paper's O4 wording as it
  stands today, with a scope note saying which script trains what.

### .6 The service had never served v3

`modules/m3_segmentation/service.py` discovers weights from a hardcoded candidate list — which
contained `yolo11l_parts_combined_v2` (July) but **no v3 entry at all**, in either the
`model_select="combined"` map or the default order. Nothing else in the repo names v3. So every
served request, including both e2e sweeps and the demo, ran the *July* model; retraining could
never have reached the UI. Both lists now lead with `yolo11l_parts_combined_v3`, falling back to
v2 while v3 has no `best.pt` (the loop only accepts paths that exist). Class names come from the
loaded checkpoint's own `model.names`, so the 35-class mapping follows the weights automatically.

### .7 Fresh v3 training, started 2026-10-07 20:53

```
backend/venv/bin/python -u scripts/train_m3_v3_autoresume.py --fresh
  (log: results/training/m3_v3_35cls_2026-10-07.log)
```

Verified from the trainer's own output, not assumed:

```
args.yaml      epochs 80 · batch 4 · imgsz 640 · seed 42
               model yolo11l-seg.pt · data .../prepared/m3_roboflow/data.yaml
model head     Segment [35, 32, 256, 16, ...]      <- 35 classes
transfer       1071/1077 items from pretrained weights
dataset        train 3848, val 963 scanned: 0 corrupt, 0 backgrounds
               (1 duplicate label line removed by the trainer in img_827-jpg2.jpg)
config.json    full hyper-parameters written into the run dir
environment.txt 222 lines of pip freeze (torch 2.10.0, ultralytics 8.4.53)
GPU            3.92 GiB in use, 99 % utilisation
```

Hyper-parameters are byte-identical to `train_m3_v2.py`'s (AdamW, lr0 0.005, lrf 0.01, mosaic 1.0,
copy_paste 0.3, patience 30, save_period 10, device 0, amp) so the only variable is the data.
**Epoch timing — and a correction to two earlier readings of it.** `results.csv`'s `time` column
is *elapsed seconds since that trainer process started*, **not** per-epoch seconds, and it resets
on every restart. Read correctly: row 1 `495.4` = first launch → epoch-1 end (startup included);
row 2 `474.0` = the 21:04:46 detached relaunch → epoch-2 end; everything after is cumulative —
epoch 9's `3399.4` lands at 21:04:46 + 3,399 s = **22:01:45**, and the row appeared at 22:01:59 ✓.
Per-epoch duration is therefore the **delta** between rows:

| epochs | per-epoch duration |
|---|---|
| 3–9 (steady state) | 414.9, 423.8, 405.7, 409.7, 428.9, 430.2, 412.2 → **mean 417.9 s ≈ 7.0 min** |
| epoch 2 (first after resume) | 474.0 s, including process startup |

*Correcting the record:* my 21:25 and 22:0x ETA statements to the owner, and the two paragraphs
below that produced them, read the cumulative column as if it were per-epoch and quoted a
619.4 s mean → "10:40". That was a misreading; the delta-based figure above is the right one.

**Corrected ETA:** 71 epochs left × 417.9 s ≈ 29,700 s ≈ **8.2 h** from 22:02 →
**≈ 06:15 on 2026-10-08**, bounded roughly 06:15–07:00 (the 12 dataloader workers share 8 cores
with the desktop — load average 6.4 at 21:26 — and `close_mosaic=15` speeds up the last 15
epochs, epoch 65 onward).

Trajectory for the record, no claim attached: epoch 9 → box mAP50 **0.3097**, mask mAP50
**0.2546**, up from 0.0988 / 0.0795 at epoch 1.

**23:05 checkpoint (17/80):** per-epoch deltas have drifted up from the 415–430 s of the first
nine to a last-7 mean of **460 s** (451, 426, 465, 502, 454, 478, 444) — cause not established,
variance is the likeliest explanation and CPU contention with the desktop remains possible.
63 epochs left × 460 s ≈ **8.0 h → ETA ≈ 07:08 on 2026-10-08** (all-epoch mean 413 s would give
06:20; mosaic close at epoch 65 pulls back toward the early end). Metrics still climbing:
epoch 17, box mAP50 **0.3443**, mask mAP50 **0.2837**.

**Detached from the session at 21:04 (why and how).** This environment has killed background
trainers on shell teardown before — the incident that created the autoresume wrapper in the
first place — so the run was stopped and relaunched under `setsid nohup`, in its own session
(PID 90593, session 90593, *not* the harness's), **without** `--fresh`, and it resumed from
`last.pt`. Both interruptions tonight exercised the resume path for real:

* kill #1 took the trainer mid-epoch-2 → the surviving wrapper restarted it 15 s later
  (`[autoresume] next epoch 2/80 (restarts so far: 1)` → `[resume] …/weights/last.pt`);
* kill #2 took wrapper and trainer together → the detached relaunch resumed the same way
  (`restarts so far: 0`).

Log evidence in `results/training/m3_v3_35cls_2026-10-07.log`: 2 × `[autoresume] driving`,
2 × `[resume] …last.pt`, 3 × `Starting training for 80 epochs`, and `Transferred 1071/1077`
exactly once (the fresh start) against `Transferred 1077/1077` twice (both resumes — a full
transfer means the checkpoint, not `yolo11l-seg.pt`, was loaded). `results.csv` still holds a
single epoch-1 row, so there was never a second writer. Worst case from either interruption was
the partial epoch in flight, exactly as the wrapper promises. What this does **not** cover: a
machine reboot — after a power cut someone must re-run the same command, which then resumes.

`train_m3_v3_autoresume.py` gained first-launch-only argument forwarding: `--fresh` reaches the
first invocation and can never reach a restart, where it would mean "discard `last.pt`" — the
checkpoint the restart exists to protect. Resume semantics otherwise unchanged: `last.pt` →
auto-resume, worst case from any crash is one epoch.

*Assumption logged:* services stay **down** during training. Loading M3/M4/M2 into a 6 GiB card
next to a yolo11l-seg run risks OOM-killing training, and `best.pt` does not exist until epoch 1
ends — so a mid-training backend would serve a partially-trained model. Per-module runs
(`run_modules_standalone.py`) and fresh-payload frontend verification therefore happen after the
run completes, together with the reference-spread diagnosis from .9.

### .8 Post-training checklist (exact commands, run when the wrapper prints COMPLETE)

The wrapper's final eval is automatic — `train_m3_v3.py` scores `best.pt` on **val and test**
and writes `backend/runs/part_segmentation/yolo11l_parts_combined_v3/final_metrics.json`
(zero-AP classes listed per split). Everything else:

```bash
# 1. confirm the run actually finished and on what
tail -3 results/training/m3_v3_35cls_2026-10-07.log          # [autoresume] COMPLETE — 80/80
cat backend/runs/part_segmentation/yolo11l_parts_combined_v3/final_metrics.json

# 2. like-for-like comparison artifact (same evaluator that made the baseline JSON)
backend/venv/bin/python backend/scripts/eval_m3.py \
    --weights backend/runs/part_segmentation/yolo11l_parts_combined_v3/weights/best.pt \
    --data    backend/datasets/prepared/m3_roboflow/data.yaml \
    --split   test \
    --out     backend/runs/part_segmentation/eval_v3_35cls_test.json \
    --label   "T-01 35-class retrain, seed 42, 6016-image merged corpus"

# 3. bring the stack up (v3 is now first in the weight-discovery list, so M3 serves it)
./start.sh

# 4. per-module run, then frontend with fresh payloads, then the sample-image analysis
backend/venv/bin/python backend/scripts/run_modules_standalone.py
```

**Comparison caveat, stated before anyone reads the two JSONs side by side:** the baseline
(`eval_baseline_combined_v2_test.json`) is the *40-class* model on the *old* 900-image test
split; the new one is 35 classes on a 1,205-image test split. Aggregate mAP across different
label sets and different data is not comparable — `eval_m3.py --label` tags each JSON so the two
are never mistaken for each other, and the honest number is per-class AP over the 35 classes
both models share.

Also re-run at that point: the `summarize_e2e_withholds.py` pair on a fresh sweep, to see whether
the 48 reference-spread firsts moved (T-01 can only help indirectly — a cleaner part mask from a
part-only M3 changes the ring geometry M4 hands to M5; nothing here claims it will).

### .9 Paused by request at 26/80 (2026-10-08 00:11:16) — safe to power off

The owner asked for the machine to be turned off, so training was stopped at an **epoch
boundary**, not mid-epoch:

| fact | value (from file) |
|---|---|
| completed epochs | **26 / 80** (`results.csv` row count) |
| last completed metrics | epoch 26 — box mAP50 **0.39891**, mask mAP50 **0.33314** (both still rising) |
| checkpoint | `weights/last.pt` + `best.pt`, 222,272,560 B each, written 00:09 |
| epoch 27 | had just started (~seconds); that partial work is lost — ≈8 min of GPU time |
| process state at 00:11:16 | wrapper 0, trainer 0, monitor 0; GPU 504/6,144 MiB (desktop only) |

Order of teardown (deliberate): the auto-resume **wrapper first**, so it could not restart the
trainer it was babysitting, then trainer + 13 worker processes. One self-inflicted incident, logged
because it is a repeat of a known trap: the stop script itself contained a plain
`train_m3_v3_autoresume.py` filename string, so its own shell matched the wrapper `pkill` pattern
and died after step one — the trainer was left orphaned (still running) and was killed in a
follow-up command using bracketed patterns only. No checkpoint was harmed: `last.pt` had been
written at the epoch boundary before any kill.

Evidence kept: `results/training/monitor_overnight.log` — epoch-by-epoch monitor lines from
23:38 to 00:10 (timestamp, box/mask mAP50, cumulative time, GPU util); no STALL lines were ever
written, i.e. the run was never stuck while it ran.

**Resume after the PC is back on** (no `--fresh` — that flag is first-launch-only and would
discard 26 epochs; `last.pt` makes the wrapper continue at epoch 27):

```bash
cd ~/Desktop/"car detection"
backend/venv/bin/python backend/scripts/train_m3_v3_autoresume.py
```

Then relaunch the monitor (same command as .7/.9 used overnight) and follow the `.8`
post-training checklist unchanged — including the new
`backend/scripts/compare_m3_checkpoints.py` (written 2026-10-07, compile-checked), which judges
old vs new on the *same* test images via name-remapped labels instead of comparing incomparable
aggregate mAP numbers.

### .10 Restarted after the owner's reboot (2026-10-08 02:02)

Owner turned the machine back on at 01:59 and asked to continue overnight. Relaunched the plain
resume (no `--fresh`), detached with `setsid nohup` as before, log appended to the same
`results/training/m3_v3_35cls_2026-10-07.log`. Verified before walking away:

* `[autoresume] next epoch 27/80 (restarts so far: 0)` — continued from `last.pt`, epochs 1–26 not discarded;
* `Transferred 1077/1077` — the 35-class head matches the checkpoint (a 40-vs-35 mismatch would show 1071);
* exactly one wrapper (PID 12214) and one trainer (PID 12223 + 12 workers), GPU 4,643 MiB / 96 %;
* monitor session 2 appended to `results/training/monitor_overnight.log` (marker line
  `--- session 2 ... 02:03:07 ---`), first epoch line written 02:03:07, epoch 26 baseline
  box mAP50 0.39891 / mask mAP50 0.33314 carried over.

The `.8` post-training checklist and the rest of the overnight plan are unchanged.

### .11 Power cut killed the run at 40/80; M5 demo incident; resumed 12:59 (2026-10-08)

Timeline of the morning (all times IST, evidence in parentheses):

| time | event |
|---|---|
| 03:33:32 | power cut mid-epoch 41 — `results.csv` mtime stops here; `last.pt` holds **40/80** |
| ~09:24 | machine back up (`uptime` showed 2:27 h at 11:51) |
| 11:17 | a depth-test one-liner launched from a *different* IDE (Antigravity `language_server` child, PID 76620) wedges, holding **2,580 MiB** of the 6 GB GPU |
| 11:33 | owner's demo request hits **CUDA OOM in DepthPro** (156 MiB free) → falls back to CPU → never returns → the single uvicorn worker is stuck, **42 connections queue** behind it; frontend :5173 also dead |
| 11:51–11:57 | **fix (owner: "demo, fix M5 now, forget M3")**: killed 76620 (3 GB freed) → wedged worker unrecoverable, so restarted backend (`uvicorn app.main:app :8000`) and frontend (vite :5173) detached with logs in `/tmp/opencode/backend.log`, `/tmp/opencode/vite.log` |
| 11:57 | M5 verified end-to-end: `POST /api/pipeline/run` on `IMG-20260127-WA0010.jpg` → **HTTP 200, 24.6 s**, `depth_estimation.status=success`, `method=depthpro`; 5 damages analysed, `front_left_headlight` **published MEASURABLE 88.3 mm, interval [79.0, 97.5] mm**, 2 withheld QUALITATIVE with the known ring-fit warnings. Payload: `/tmp/opencode/m5_verify.json` |
| 12:58 | owner: resume training. Services stopped (a 4 GB trainer + 2.5 GB service + DepthPro cannot share 6 GB — that was the 11:33 OOM), GPU down to 431 MiB |
| 12:59 | plain resume launched, detached: `[autoresume] next epoch 41/80 (restarts so far: 0)`, `Transferred 1077/1077`, one wrapper + one trainer, GPU 4,570 MiB / 99 % |

Monitor session 3 appended to `results/training/monitor_overnight.log` (marker
`--- session 3 ... 12:59 ---`). Remaining work: 40 epochs ≈ 4.7 h at the observed ~420 s/epoch
→ ETA **~17:40**, plus the automatic val+test `final_metrics.json` and then the `.8` checklist.

Two standing rules this morning confirmed rather than contradicted: *services stay down during
training* (6 GB GPU, either/or), and *`./start.sh` is the swap-back command* when the owner wants
the app again — it takes the trainer down only if asked, not automatically.

## 4.20 T-01 complete: training finished, model judged on equal terms, deployed (2026-10-08)

### .1 Training done, final metrics (file: `final_metrics.json`)

All 80 epochs completed at 17:13 after the12:59 resume; wrapper exited normally. Automatic
val+test evaluation on the 35-class splits:

| split | box mAP50 | box mAP50-95 | seg mAP50 | seg mAP50-95 | zero-AP classes |
|---|---|---|---|---|---|
| val (963) | 0.5107 | 0.2914 | 0.4424 | 0.2205 | Catalytic Converter, PHEV |
| test (1,205) | 0.4960 | 0.2839 | 0.4478 | 0.2271 | PHEV, Warning Triangle Holder |

Zero-AP classes are the 3-image (PHEV), 10-image (Triangle) and 15-image (CatCon) tails —
recorded, not hidden.

### .2 The comparison found **two** bugs in my own eval — both fixed, first verdict retracted

The old checkpoints scored ~0.048 on the new test split — against their own baseline (0.4773)
that was impossible, so the number was treated as a bug until proven otherwise. It was, twice:

1. **Stale `path:` in the archived `data.yaml`.** The archive still pointed its `path:` key at
   `prepared/m3_roboflow` — which after the rename+rebuild is the *new 35-class* dataset. Every
   "sanity" eval through that file silently scored 40-class models against 35-space labels.
   Fixed by generating `results/m3_comparison/old_test_fixed.yaml` (archived evidence left
   untouched). With it, `combined_v2` reproduces the Oct-1 baseline to 4 decimals
   (box 0.477257 / seg 0.398277 → `sanity_v2_old_test_FIXED.json`) — old models healthy.
2. **Image symlinks + ultralytics `.resolve()`.** `check_det_dataset()` resolves split dirs
   (`data/utils.py:512`), following my `test40/images/*` symlinks back into the native dataset —
   so the old checkpoints were being scored against **native 35-space labels** inside the
   "remapped" run. Evidence: `m3_roboflow_test40/labels/test.cache` did not exist after the first
   comparison run (a first-time label scan always writes one). Fixed by hardlinking images in
   `build_remapped()` instead of symlinking.

**Retracted intermediate result** (logged because it was shown and was wrong): "mean AP50
+0.41, wins 28/30, losses 0" — that was a misalignment floor, not a measurement. Independent
check that the fix is real: the remap was verified class-by-class
(`native 35-space idx->name` == `remapped 40-space idx->name`, `REMAP IDENTICAL BY NAME: True`),
the old models' *qualitative* predictions on new images already looked right (e.g. `img_26.jpg`
GT Rear Door/Front Door/Alloy Wheel → v2 predicts Rear Door 0.90, Front Door 0.88, Alloy Wheel
0.84), and the rerun created `test40/labels/test.cache` at 17:34.

### .3 The measured verdict (file: `results/m3_comparison/compare.json`)

Identical 1,205 test images; each model scored in its own label space; per-class AP50 over the
35 shared names:

| checkpoint | seg mAP50 (own space) | mean shared-class AP50 | new-vs-old |
|---|---|---|---|
| **NEW v3 (80 ep, 35-cls)** | **0.4478** | **0.4478** | — |
| serving `combined_v2` (July) | 0.2848 | 0.2791 | **+0.190, wins 24 / losses 5 / ties 1** of 30 |
| archived v3-40cls (epoch 38) | 0.2738 | 0.2708 | **+0.199, wins 25 / losses 4 / ties 1** of 30 |

Aggregate caveat stands: the old models' aggregates include the 5 damage classes that have no
ground truth in this split; the shared-class column is the comparable one.
Gains are large and on common parts (Side View Mirror +0.73, Rear Bumper Cover +0.67,
Hood +0.63, Front Grille +0.60). Losses are few and on thin-support classes
(Front Control Arm −0.34, Engine Mounts −0.26, PHEV −0.16 — PHEV has 3 test images).
**Verdict: the new model is better → deploy** (the owner's stated condition).

### .4 Deployed and verified

* `best.pt` (55,872,929 B, post-strip final save) copied to `backend/models/yolo11l_parts_combined_v3.pt`;
  the run dir stays the service's first-choice source.
* `./start.sh` relaunched (backend + frontend); `/health` 200.
* Serving proof from the service log: `Part segmenter loaded: yolo_seg (yolo11l_parts_combined_v3)`;
  first live request `IMG-20260127-WA0003.jpg` → HTTP 200, 18.8 s, `status=success`, M5 `success`.
* `GET /v1/models` returns `data: []` — **by design** (OpenAI-shaped stub for a local poller,
  see `backend/app/main.py:58`), not a regression.

### .5 QuickShare sweep in progress

`run_e2e_batch.py datasets/QuickShare_2603162320 --out results/e2e/batch_v3` — **new out dir on
purpose**: `results/e2e/batch/` is the 99/99, 56-measured, 48-reference-spread-firsts baseline
served by *v2*; overwriting it would destroy the only before/after anchor. Per-image JSONs land
in `results/e2e/batch_v3/`; withhold comparison via `summarize_e2e_withholds.py` against both.

**Correction to this intent:** `--out` only relocates the per-image JSONs — `batch_summary.json`
and `.csv` are written to a **fixed path**, so the v2 sweep's *summary* was overwritten at 17:49
(the per-image files in `results/e2e/batch/`, the Oct-7 `withhold_categories` file — copied to
`withhold_categories.v2sweep_2026-10-07.json` before regeneration — and the baseline numbers
recorded in this log all survive; the loss is the v2 summary's rollup only).

### .6 Sweep results, per-image inspection, then services stopped (17:49–18:0x)

**Sweep v3 vs sweep v2 (same 99 QuickShare images, same server):**

| metric | v2 baseline | v3 now | Δ |
|---|---|---|---|
| success / m5_present | 99 / 99 | 99 / 99 | 0 |
| damages (M4, unchanged — T-02 pending) | 286 | 286 | 0 |
| **measured & published rows** | 56 | **59** | **+3** |
| **images with zero measured** | 58 | **55** | **−3** |
| wall seconds | 472.0 | 587.8 | +115.8 (system load 8–16; per-image 4.7→5.9 s) |

Withhold first-warning categories (99 images): reference_ring_spans 48→**47**, deformation
ceiling 11→15, volume implausible 13→14, not-in-part-mask 10→11, uncertainty-wide 6→7, noise
floor 7→3, ring-too-few-pixels 3→1, no-damage-supplied 1→1. So the **48 reference-spread firsts
moved by exactly 1** — as .8 predicted, T-01 helps M5 only indirectly; `_fit_reference_surface_ring`
remains the top blocker (47/286 first warnings).

**Per-image inspection** (`results/e2e/batch_v3/*.json`, the four zero-measured regressions plus
samples): WA0052 and WA0057 **recovered to published** (8.52 mm [2.12,14.92] SCREENING — Door
Handle; 19.80 mm [9.31,30.29] SCREENING — taillight). WA0091 and WA0099 stay at zero but are
**correct, evidenced withholds**, not failures: peak-below-noise-floor (7.1 mm vs 8.3 mm @2.58σ)
and ring-spans-51 cm > 40 cm ceiling. Samples: WA0003 published 92.48 mm [83.84,101.11]
MEASURABLE; WA0010 published 92.91 mm [58.27,127.55] SCREENING (morning's epoch-40 checkpoint
gave 88.25 mm [79.0,97.5] — the checkpoint improved, so the number moved; both carry intervals).
WA0030 correctly withheld at the 100 mm plausibility ceiling. Every published row has interval +
grade — the no-bare-mm rule holds across the sweep.

**Teardown (owner: "close all backend processes, free CPU and GPU").** After this entry:
`fuser -k 8000/tcp 5173/tcp` + pattern-safe pkill of uvicorn/vite, then verify zero compute
processes on the GPU and idle ports. Training wrapper/trainer were already 0 since 17:13.

## 4.21 Research-paper revision plan from the fellow researcher's review (2026-10-09)

**Owner request:** `fully.docx` is read-only — never edit it; produce a *separate* document
with all details and targeted changes for the six points a fellow researcher raised (recall
discrepancy, overclaims, costing provenance, fraud validation, "production-grade",
missing benchmark), incorporating the newly updated part-segmentation statistics. Work as a
published researcher; no changes to the main paper.

**Mapping discovered first:** the six points are exactly the issue register's section A —
P-01…P-06 (`docs/issue_register.md`), and a Phase-3 edit pass already exists
(`backend/scripts/revise_paper.py` + `results/paper/edit_schedule.json`, 42 edits applied /
10 deferred, report `results/paper/edit_report.txt`; its output `fully_revised.docx` from
Oct 1 is no longer on disk but is regenerated by one idempotent run — `fully.docx` itself is
never written by that script). The plan document builds on that machinery instead of
duplicating it.

**Evidence gathered (all files read, nothing modified):**
* M4 metric provenance — paper's 51.7 / 35.0 / 34.67 / 32.54 = epoch-133 validation row of
  `backend/runs/damage_seg/yolo11l_damage_seg_local/results.csv` (133 epochs) — real, but a
  *validation* row that Table 6 never labels as such; mask P/R 0.498/0.333 also available.
* D-01 confirmed with cell-level evidence: 61.5% = precision(B) 0.61491 @ google_video_v2
  ep13; 49.2% = precision(M) 0.49256 @ surveyor_v2 ep60 — a precision pair from two runs
  published as mAP@50. Genuine bests: combined_v2 0.486/0.423, google_video_v2 0.591/0.495.
* Fraud: `backend/models/efficientnet_b4_fraud.pt.metadata.json` — test acc 0.862 / F1 0.831
  (CASIA-2), external CG-1050 acc 0.492 / F1 0.234, promotion "experimental", "keep
  heuristic as default"; deployed behaviour = `efficientnet_b4_model_assist` 99/99 with
  `model_assist_with_metadata_guardrails`. The ">10,000+/2,000+" counts have no artifact.
* Costing: true provenance of the ₹ literals is the code comment at
  `cost_estimator_v3.py:583-593` ("average repair shop costs… Kia Seltos / Hyundai Creta
  tier") — not IRDAI; a *second* model lives in `backend/data/repair_costs_inr.json`
  (v1.0 2026-04-05, line items, labour ₹500/600/800, `irda_depreciation_schedule` 5→50%);
  neither carries a citation. Worked example verified: 8,000 × 1.4 × 0.95 × 1.1 = ₹11,704
  (matches `results/e2e/batch_v3/IMG-20260127-WA0001.json` exactly).
* Citation claim: `schemas.py:50` reserves `source_citation`, no module writes it.

**New script + saved stats:** `backend/scripts/paper_fleet_stats.py` →
`results/paper/batch_v3_paper_stats.json` — full-pipeline latency (mean 5,806 / median 5,605
/ p90 7,209 / p95 8,591 / min 2,066 / max 11,645 ms, n=99), module coverage (M0–M7 99/99),
cost sections 99/99 (286/286 rows carry base_cost), fraud coverage 99/99, **citation
coverage 0/99**, plus an m3 label scan (nc 35, 3,848/963/1,205, 0 empty-label images,
per-class image/instance counts — zero-AP classes: PHEV 1 train image, Triangle Holder 6,
Catalytic Converter 9). Honest trap logged: a naive token search reported 8/99 "citations" —
all 8 were `cite` substrings inside JPEG base64; the script strips `_b64` payloads first and
now records 0/99.

**Deliverable:** `docs/paper_revision_plan_2026-10-09.docx` (61,929 B; 177 paragraphs,
18 tables, ≈7,500 words). Contents: status matrix for the six points; per-point sections with
exact quotes from `fully.docx`, evidence, paste-ready replacement text (definition paragraph,
abstract variants A/B, field-audit rewrite, O2/§4.6 fraud rewrite with real numbers,
§4.10 costing rewrite + provenance table, limitations draft, §4.8/Table 3/Table 6/Figs
replacements); the benchmark table skeleton with our rows measured and baselines marked
TO MEASURE; experiment protocols with budgets (M3 baseline ≈4.2–5 h, M4 baseline ≈9.2 h,
stage 1 ≈27 h); ordered execution plan with gates; ESWA checklist; and three appendices
(number provenance — every figure → file → script; the 16 scheduled overclaim find/replace
pairs; register cross-reference).

**Integrity:** `fully.docx` opened read-only, SHA-256
`e0a6145169bb50e7cb5cd7966c029c4cd77666e8fc310058008c6e9b072ec067` recorded inside the
plan; verified unchanged after generation. No paper edit, no training, no service started
(this session; GPU remains idle since the 17:52 teardown).

**Now unblocked for the owner (as flagged in the plan):** D-01/D-13/D-22 (v3 numbers are
final), P-04 (metrics already on disk), P-06 (GPU free), P-01 (needs only the 5-minute
Protocol 10.1 script run or the 96.0% withdrawal).

## 4.22 Submission-day revision executed: fully_revised.docx produced (2026-10-09)

**Trigger:** the owner must submit today. Benchmarks (P-06 matched-baseline retraining) and
the P-01 image-level recompute are not computable before the deadline — the GPU baseline
chain (`results/benchmark/run_stage1.sh`, launched 17:5x) was killed after ~25 min and the
GPU is free again (only the browser holds ~913 MiB). Decision: execute the ready plan now,
withdraw anything without a retained source, disclose what was not measured.

**What ran (single pass, deadline-driven):**

1. `results/paper/edit_schedule.json` rebuilt to **89 edits** (38 carried + 51 new) covering
   the whole register: P-01/D-08/D-14 withdrawals, D-01/D-13 v3 number swaps, D-02/D-03
   PRISMA + dataset-count contradictions, D-09 (last `M0–M6` range in Table 2), D-10 triage
   router, P-02 Option-B citation wording, P-03 costing reword, P-04 fraud in-domain vs
   CG-1050 external numbers, P-05/D-19 language fixes, D-22 Limitations insert.
2. `backend/scripts/revise_paper.py` gained `insert_before`/`insert_after` paragraph modes
   (OxmlElement-based, style + lead-run formatting inherited from the anchor, single-shot
   guard so a non-consumed anchor cannot duplicate). Dry-run → 0 PROBLEMS → real run.
   **All 89 edits landed at expected counts** (`results/paper/edit_report.txt`);
   15 paragraph rebuilds (formatting-risk class, all re-verified).
3. Conflicts found and resolved during dry-runs (kept edits consuming spans the new edits
   needed): dropped `D07-latency` (stale 334.3 ms module-audit number) and
   `D05-class-names` (its class list folded into the §5 confusion rewrite); reordered the
   §5 prose rewrites before the bare Table-6 cell edits so `96.0%`/`0.981` counts resolve
   deterministically.
4. `backend/scripts/regen_paper_figures.py` regenerated Fig 4 (val box mAP50 0.5114 /
   mask 0.4435), Fig 5 (loss curves), Fig 11 (v3 35-class confusion), Fig 12 (v3 per-class
   F1, 35 classes, range 0.000–0.843; re-laid out two-column wide to match the original
   slot aspect). `/tmp/opencode/swap_figures.py` swapped the blobs behind rId7/rId8/rId14/
   rId15 **and rescaled wp:extent/a:ext** to the new aspect ratios so nothing is stretched.

**Withdrawn (honest gaps, not bad numbers):**

- P-01/D-08: 96.0% / 94.9% / 64.8% image-level recall and the "202 distinct damage
  instances" breakdown — no retained source (M4 training dataset absent from disk AND from
  `full_backup_2026-09-30.tar`; Roboflow key lost on reboot). §5 now reports the measured
  v3 field audit: **286 detections, 98/99 images, mean latency 5,806 ms** (median 5,605,
  p95 8,591), recall explicitly not claimed (no exhaustive GT).
- D-14: vehicle 0.981 / 98.1% — no retained source (archived m2 report said 66.67%);
  Table 6 vehicle cells → N/A with the reason stated.
- P-02: "zero-hallucination"/"citation-traceable" retracted — measured
  `images_with_any_citation_token_in_report: 0/99`; replaced with "auditable".
- D-10: MobileNetV3 triage router does not exist in code (`orchestrator.py` has a fixed
  module list); reworded as explicit config-track selection, scorer left to future work.

**Substituted with measured v3 numbers:** Table 3 (3,848/963/1,205, nc=35), Table 6 part
row (P 0.640, R 0.427, box mAP50 0.496, mask mAP50 0.448), conclusion, §4.8/§5/Fig 4/5/11/12
text, 35 part classes throughout (26/40-class claims removed).

**Exit gates (verified on `fully_revised.docx` after the figure swap):**
`M5` token = 0 · `M0–M6` ranges = 0 · forbidden tokens (96.0, 94.9, 64.8, 0.981, 98.1,
MobileNetV3, zero-hallucination, citation-traceable, 3,054, 202 distinct, ₹72,000) = 0 ·
all 89 scheduled finds landed · Limitations + reproducibility section present · v3 numbers
present (0.496/0.448/0.640/0.427/3,848/5,806) · 14,898 survives only as *train-split*
mentions (14,898 + 4,258 = 19,156) · zip integrity OK, 154 paragraphs / 6 tables ·
`fully.docx` SHA-256 unchanged: `e0a6145169bb50e7cb5cd7966c029c4cd77666e8fc310058008c6e9b072ec067`.

**Deliverable:** `fully_revised.docx`. Every edit went through `backend/scripts/revise_paper.py`
+ `results/paper/edit_schedule.json` (audit in `results/paper/edit_report.txt`); the source
was never written. No training, no service started; GPU idle.

**Deferred to owner timeline:** T-02 (M4 thresholds), P-03 desk research (real IRDAI
sources — the intro now says "tens of millions"/soft phrasing until sourced), P-06 matched
baselines (disclosed in Limitations as not performed), reference [3] venue verification,
and committing the large uncommitted tree (HEAD `332c2259daf0a743ff27df6d31edfada16721016`).
